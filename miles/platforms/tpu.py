"""TPU v7x through torch_tpu."""

import math
import os
from collections.abc import Callable, Sequence
from typing import Any

import torch
import torch_tpu  # noqa: F401  registers the tpu device with torch

from miles.platforms import Platform, tpu_shared_slice
from miles.utils.tpu_env import (
    POP_WEBHOOK_ENV_VAR,
    SLOT_DEVICE_ENV_VAR,
    SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR,
    SUBHOST_PORT_BASE_ENV_VAR,
    TPU_LOG_DIR,
)

# Upstream KubeRay custom resource prefix advertising each TPU slice on worker nodes.
_TPU_SLICE_PREFIX = "tpu-group-"
_FULL_HOST_SLICEBUILDER_PORT_BASE = 8471
_DEFAULT_INDUCTOR_CACHE_ENV: dict[str, str] = {
    "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
    "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
}
_TPU_V7X_TOPOLOGY_MAP: dict[int, str] = {
    1: "1,1,1,1",
    2: "1,1,1,2",
    4: "1,2,1,2",
    8: "2,2,1,2",
    16: "2,2,2,2",
    32: "2,2,4,2",
    64: "2,4,4,2",
    128: "4,4,4,2",
}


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


def _resolve_tpu_topology(world_size: int) -> str:
    if world_size not in _TPU_V7X_TOPOLOGY_MAP:
        raise ValueError(f"no TPU v7x topology for {world_size} cores; known sizes: {sorted(_TPU_V7X_TOPOLOGY_MAP)}")
    return _TPU_V7X_TOPOLOGY_MAP[world_size]


def _compile_cache_env_vars(role: str, slot: str, *, node_local_default: bool, vllm: bool = False) -> dict[str, str]:
    kinds = {"TORCHINDUCTOR_CACHE_DIR": "inductor_cache", "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "tpu_tier3"}
    if vllm:
        kinds["VLLM_CACHE_ROOT"] = "vllm_cache"
    if root := os.environ.get("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"):
        return {name: f"{root}/{role}_{slot}/{kind}" for name, kind in kinds.items()}
    if node_local_default:
        return {name: f"/tmp/{kind}_{slot}" for name, kind in kinds.items()}
    return {}


class TpuPlatform(Platform):
    device_type = "tpu"
    ray_accelerator_resource = "TPU"
    default_attn_implementation = "sdpa"
    supports_pin_memory = False
    separate_role_placement_groups = True
    ray_assigns_device_ids = False
    noset_visible_devices_env_vars = {"RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS": "1"}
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
    # device-to-device ICI (shared slice) or host-TCP tpu-sync (cross-slice / sub-host)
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
        devices_per_node: int,
        allocated_slices: dict[str, int],
        ray_nodes: list[dict[str, Any]],
    ) -> tuple[list[dict[str, float]], str]:
        slice_capacities, slice_per_node, standalone_node_tpus = _discover_tpu_slices(ray_nodes)
        if slice_capacities:
            sorted_labels = sorted(slice_capacities, key=_slice_sort_key)
            unclaimed = [
                k for k in sorted_labels if allocated_slices.get(k, 0) == 0 and slice_capacities[k] >= num_devices
            ]
            if unclaimed:
                slice_label = unclaimed[0]
            else:
                candidates = [
                    k for k in sorted_labels if slice_capacities[k] - allocated_slices.get(k, 0) >= num_devices
                ]
                if not candidates:
                    raise RuntimeError(
                        f"Insufficient TPU slice capacity for role={role!r} requesting {num_devices} TPUs; "
                        f"discovered slices={slice_capacities}, already allocated={allocated_slices}"
                    )
                slice_label = min(
                    candidates, key=lambda k: (allocated_slices.get(k, 0) / slice_capacities[k], _slice_sort_key(k))
                )
            allocated_slices[slice_label] = allocated_slices.get(slice_label, 0) + num_devices
            per_node = slice_per_node.get(slice_label) or devices_per_node or num_devices
            strategy = "STRICT_PACK" if num_devices <= per_node else "PACK"
            return [
                {"CPU": 1, self.ray_accelerator_resource: 1, slice_label: 1e-4} for _ in range(num_devices)
            ], strategy

        per_node = max(standalone_node_tpus) if standalone_node_tpus else (devices_per_node or num_devices)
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

    def worker_distributed_env_vars(
        self,
        *,
        bundle_node_ips: list[str],
        local_rank: int,
        world_size: int,
        local_world_size: int,
        devices_per_node: int,
        subhost_offset: int = 0,
    ) -> dict[str, str]:
        if os.environ.get(tpu_shared_slice.ENV_VAR):
            return {}
        ips = list(bundle_node_ips) if bundle_node_ips else ["127.0.0.1"] * world_size
        topology = _resolve_tpu_topology(world_size)
        inductor_env = {k: os.environ.get(k, v) for k, v in _DEFAULT_INDUCTOR_CACHE_ENV.items()}
        if (devices_per_node > 0 and local_world_size < devices_per_node) or subhost_offset > 0:
            slot_rank = subhost_offset + local_rank
            port_base = 21000 + 20 * subhost_offset
            return {
                "TORCH_TPU_TOPOLOGY": topology,
                "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
                "LOCAL_RANK": str(slot_rank),
                "LOCAL_WORLD_SIZE": str(subhost_offset + local_world_size),
                SLOT_DEVICE_ENV_VAR: str(slot_rank),
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                    f"localhost:{port_base + 300 + r}" for r in range(local_world_size)
                ),
                "MEGASCALE_COORDINATOR_ADDRESS": f"127.0.0.1:{port_base}",
                "MEGASCALE_PORT": str(port_base + 2 * local_rank),
                "MEGASCALE_DEBUG_PORT": str(port_base + 2 * local_rank + 1),
                "TPU_LOG_DIR": f"{TPU_LOG_DIR}/rank_{slot_rank}",
                **inductor_env,
                **_compile_cache_env_vars("trainer", f"w{world_size}_off{subhost_offset}", node_local_default=True),
                POP_WEBHOOK_ENV_VAR: "1",
            }
        return {
            "LOCAL_RANK": str(local_rank),
            "LOCAL_WORLD_SIZE": str(local_world_size),
            "TPU_WORKER_HOSTNAMES": ",".join(dict.fromkeys(ips)),
            "TORCH_TPU_TOPOLOGY": topology,
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                f"{ip}:{_FULL_HOST_SLICEBUILDER_PORT_BASE + (idx % local_world_size)}" for idx, ip in enumerate(ips)
            ),
            **inductor_env,
            **_compile_cache_env_vars("trainer", f"w{world_size}_off0", node_local_default=False),
        }

    def rollout_worker_env_vars(
        self, *, bundle_node_ips: list[str], tp_size: int, devices_per_node: int, subhost_offset: int = 0
    ) -> dict[str, str]:
        ips = list(bundle_node_ips) if bundle_node_ips else ["127.0.0.1"] * tp_size
        topology = _resolve_tpu_topology(tp_size)
        inductor_env = {k: os.environ.get(k, v) for k, v in _DEFAULT_INDUCTOR_CACHE_ENV.items()}
        if (devices_per_node > 0 and tp_size < devices_per_node) or subhost_offset > 0:
            port_base = 21000 + 20 * subhost_offset
            return {
                "TPU_MULTIHOST_BACKEND": "mp",
                "TORCH_TPU_TOPOLOGY": topology,
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                    f"localhost:{port_base + 300 + r}" for r in range(tp_size)
                ),
                "ALLOW_MULTIPLE_LIBTPU_LOAD": "1",
                SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR: str(subhost_offset),
                "MEGASCALE_COORDINATOR_ADDRESS": f"127.0.0.1:{port_base}",
                SUBHOST_PORT_BASE_ENV_VAR: str(port_base),
                POP_WEBHOOK_ENV_VAR: "1",
                **inductor_env,
                **_compile_cache_env_vars(
                    "rollout", f"tp{tp_size}_off{subhost_offset}", node_local_default=True, vllm=True
                ),
            }
        local_n = min(tp_size, devices_per_node) if devices_per_node > 0 else tp_size
        return {
            "TPU_MULTIHOST_BACKEND": "mp",
            "TORCH_TPU_TOPOLOGY": topology,
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                f"{ip}:{_FULL_HOST_SLICEBUILDER_PORT_BASE + (idx % local_n)}" for idx, ip in enumerate(ips)
            ),
            **inductor_env,
            **_compile_cache_env_vars("rollout", f"tp{tp_size}_off0", node_local_default=False, vllm=True),
        }
