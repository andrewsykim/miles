"""TPU v7x through torch_tpu."""

import math
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch_tpu  # noqa: F401  registers the tpu device with torch

from miles.platforms import Platform

# Upstream KubeRay custom resource prefix advertising each TPU slice on worker nodes.
_TPU_SLICE_PREFIX = "tpu-group-"


def _slice_sort_key(label: str) -> tuple[int, int | str]:
    suffix = label.removeprefix(_TPU_SLICE_PREFIX)
    return (0, int(suffix)) if suffix.isdigit() else (1, label)


def _discover_tpu_slices(ray_nodes: list[dict[str, Any]]) -> tuple[dict[str, int], dict[str, int], list[int]]:
    slice_capacities: dict[str, int] = {}
    slice_per_node: dict[str, int] = {}
    standalone_node_tpus: list[int] = []
    for node in ray_nodes:
        if not node.get("Alive", True):
            continue
        resources = node.get("Resources", {})
        node_tpus = int(resources.get("TPU", 0))
        if node_tpus <= 0:
            continue
        slice_labels = [k for k in resources if k.startswith(_TPU_SLICE_PREFIX) and resources[k] > 0]
        if slice_labels:
            for label in slice_labels:
                slice_capacities[label] = slice_capacities.get(label, 0) + node_tpus
                slice_per_node[label] = max(slice_per_node.get(label, 0), node_tpus)
        else:
            standalone_node_tpus.append(node_tpus)
    return slice_capacities, slice_per_node, standalone_node_tpus


class TpuPlatform(Platform):
    device_type = "tpu"
    ray_accelerator_resource = "TPU"
    default_attn_implementation = "sdpa"
    supports_pin_memory = False
    separate_role_placement_groups = True
    ray_assigns_device_ids = False
    # FSDP2 and torch_tpu require non-reentrant activation checkpointing
    gradient_checkpointing_use_reentrant = False
    # torch_tpu tensors cannot shallow-copy via .data = across CPU and TPU
    supports_cross_device_data_swap = False
    # tpu_dist requires every rank to register non-overlapping subgroups in the same order
    spmd_subgroup_creation = True
    # torch_tpu lowers compiled graphs to XLA
    compile_backend = "tpu"
    triton_kernels = False
    # torch_tpu runs FlexAttention as one dense L x L mask
    flex_attention = False
    # the encoders' FlexAttention has no TPU kernel and recompiles every step; their recompute's eager replay aborts
    trains_multimodal_encoders = False
    # tpu_dist has no rooted reduce
    rooted_reduce = False
    # tpu_dist has no PREMUL_SUM
    premul_sum_reduce = False
    # device-to-device ICI (shared slice) or host-TCP tpu-sync (cross-slice)
    weight_transfer_modes = frozenset({"ici", "tpu-sync"})
    # sglang-torchtpu has no --enable-prefill-weight-versions, so its server args lack the key
    prefill_weight_versions = False
    # the tpu compile backend takes static shapes only
    dynamic_shapes = False
    # sglang-torchtpu's true on-policy log-prob kernel returns fp32, as the trainer's same kernel does
    true_on_policy_fp32_logprobs = True
    nvml_numa_affinity = False
    # sglang-torchtpu turns "auto" into an fp8 KV cache without scales, which skews rollout logprobs against the
    # bf16 trainer; fp8 stays available through --sglang-kv-cache-dtype fp8_e4m3
    rollout_kv_cache_dtype = "bfloat16"
    titan_fp8_rowwise = True

    def bind_device_before_process_group(self, local_rank: int) -> None:
        # touching the device before init_process_group breaks the multi-process rendezvous
        pass

    def bind_device_after_process_group(self) -> None:
        # each process sees its one device, which the process group has brought up
        torch.accelerator.set_device_index(0)

    def current_device(self) -> torch.device:
        return torch.device("cpu") if not torch.accelerator.is_available() else super().current_device()

    def device_name(self) -> str | None:
        return None

    def optimization_barrier(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.device.type == "tpu" and torch.compiler.is_compiling():
            return torch.tpu.ops.optimization_barrier([tensor])[0]
        return tensor

    def ray_actor_accelerator_options(self, num_devices: float, *, claim_whole_device: bool = False) -> dict[str, Any]:
        if claim_whole_device and num_devices > 0:
            return {"resources": {self.ray_accelerator_resource: max(1, math.ceil(num_devices))}}
        return {}

    def create_placement_group_bundles(
        self,
        *,
        role: str,
        num_devices: int,
        allocated_slices: dict[str, int],
        ray_nodes: list[dict[str, Any]],
    ) -> tuple[list[dict[str, float]], str]:
        slice_capacities, slice_per_node, standalone_node_tpus = _discover_tpu_slices(ray_nodes)
        if slice_capacities:
            sorted_labels = sorted(slice_capacities, key=_slice_sort_key)
            unclaimed = [
                k for k in sorted_labels if allocated_slices.get(k, 0) == 0 and slice_capacities[k] >= num_devices
            ]
            if not unclaimed:
                raise RuntimeError(
                    f"Insufficient TPU slice capacity for role={role!r} requesting {num_devices} TPUs; "
                    f"discovered slices={slice_capacities}, already allocated={allocated_slices}"
                )
            slice_label = unclaimed[0]
            allocated_slices[slice_label] = allocated_slices.get(slice_label, 0) + num_devices
            per_node = slice_per_node.get(slice_label) or num_devices
            strategy = "STRICT_PACK" if num_devices <= per_node else "PACK"
            return [
                {"CPU": 1, self.ray_accelerator_resource: 1, slice_label: 1e-4} for _ in range(num_devices)
            ], strategy

        per_node = max(standalone_node_tpus) if standalone_node_tpus else num_devices
        strategy = "STRICT_PACK" if num_devices <= per_node else "PACK"
        return [{"CPU": 1, self.ray_accelerator_resource: 1} for _ in range(num_devices)], strategy

    def local_device_id(
        self, *, worker_in_pod_index: int | None, ray_device_ids: Callable[[], Sequence[int | str]]
    ) -> int:
        if worker_in_pod_index is not None:
            return worker_in_pod_index
        if (local_rank := os.environ.get("LOCAL_RANK")) is not None:
            return int(local_rank)
        if not (ids := ray_device_ids()):
            raise RuntimeError("no LOCAL_RANK and Ray assigned this worker no TPU; cannot pick its local device")
        return int(ids[0])
