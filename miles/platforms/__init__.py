"""The training process's platform: what differs between CUDA, TPU (torch_tpu) and Neuron (torch-neuronx), chosen
once by MILES_ACCELERATOR.

Everything `torch.accelerator` covers (synchronize, empty_cache, memory stats, the device index) is called directly.
"""

import functools
import os
from collections.abc import Callable, Sequence
from typing import Any

if os.environ.get("MILES_ACCELERATOR") == "tpu":
    from miles.utils.tpu_env import prepare_subhost_process_env

    prepare_subhost_process_env()

import torch  # noqa: E402

from miles.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST  # noqa: E402


class Platform:
    """CUDA, and the base other platforms override: every method is the call main makes on CUDA."""

    device_type = "cuda"
    ray_accelerator_resource: str = "GPU"
    default_attn_implementation: str = "flash_attention_2"
    supports_pin_memory: bool = True
    separate_role_placement_groups: bool = False
    ray_assigns_device_ids: bool = True
    noset_visible_devices_env_vars: dict[str, str] = {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST}
    # the torch.compile backend for model code
    compile_backend = "inductor"
    # Triton kernels (e.g. --log-probs-backend fused) run here
    triton_kernels = True
    # FlexAttention compiles to a block-sparse kernel here
    flex_attention = True
    # a multimodal model's encoders train here; elsewhere the trainer builds its language model alone
    trains_multimodal_encoders = True
    # the process group has a rooted reduce
    rooted_reduce = True
    # the process group has PREMUL_SUM, which FSDP picks for a gradient divide factor other than the group size
    premul_sum_reduce = True
    # the --update-weight-transfer-mode values an engine on this platform can receive; None: all of them
    weight_transfer_modes: frozenset[str] | None = None
    # the engine reports the weight version each prompt's KV was computed under (--sglang-enable-prefill-weight-versions)
    prefill_weight_versions = True
    # torch.compile(dynamic=True) works here; a platform without it runs dynamic-shape helpers eager
    dynamic_shapes = True
    # NVML sees the devices, so each training rank is pinned to its GPU's NUMA node
    nvml_numa_affinity = True
    # gather's backward (scatter_add) is ordered with the collectives around it
    gather_backward = True
    # torch._grouped_mm compiles here; elsewhere routed experts run on the platform's own MoE kernels
    grouped_mm = True
    # torchtitan trains with --tensor-model-parallel-size > 1 here
    tensor_parallel = True
    # the rollout engines' KV cache dtype when --sglang-kv-cache-dtype is left at "auto"; None keeps the engine's choice
    rollout_kv_cache_dtype: str | None = None
    # under --true-on-policy-mode the engine returns log-probs in the trainer's precision (bf16); True: in fp32
    true_on_policy_fp32_logprobs = False
    # torch_tpu lowers rowwise torch._scaled_mm and 2D x 3D torch._scaled_grouped_mm (--titan-fp8-recipe)
    titan_fp8_rowwise = False

    def bind_device_before_process_group(self, local_rank: int) -> None:
        torch.cuda.set_device(f"cuda:{local_rank}")

    def bind_device_after_process_group(self) -> None:
        pass

    def current_device(self) -> torch.device:
        return torch.device(self.device_type, torch.accelerator.current_device_index())

    @functools.cache  # noqa: B019 -- one instance per process
    def device_name(self) -> str | None:
        """The CUDA device's marketing name (for peak-FLOPs lookup); None without a CUDA device."""
        return torch.cuda.get_device_name() if torch.cuda.is_available() else None

    def optimization_barrier(self, tensor: torch.Tensor) -> torch.Tensor:
        """Keep the compiler from fusing producer/consumer layouts across `tensor` where needed."""
        return tensor

    def ray_actor_accelerator_options(self, num_devices: float, *, claim_whole_device: bool = False) -> dict[str, Any]:
        return {"num_gpus": num_devices}

    def create_placement_group_bundles(
        self,
        *,
        role: str,
        num_devices: int,
        devices_per_node: int,
        allocated_slices: dict[str, int],
        ray_nodes: list[dict[str, Any]],
    ) -> tuple[list[dict[str, float]], str]:
        return [{self.ray_accelerator_resource: 1, "CPU": 1} for _ in range(num_devices)], "PACK"

    def local_device_id(
        self, *, worker_in_pod_index: int | None, ray_device_ids: Callable[[], Sequence[int | str]]
    ) -> int:
        if worker_in_pod_index is not None:
            return worker_in_pod_index
        ray_id = ray_device_ids()[0]
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES")
        return cvd.split(",").index(str(ray_id)) if cvd else ray_id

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
        return {}

    def rollout_worker_env_vars(
        self, *, bundle_node_ips: list[str], tp_size: int, devices_per_node: int, subhost_offset: int = 0
    ) -> dict[str, str]:
        return {}


def _select_platform() -> Platform:
    device_type = os.environ.get("MILES_ACCELERATOR", "cuda")
    if device_type == "cuda":
        return Platform()
    if device_type == "tpu":
        # imports torch_tpu, which CUDA processes never load
        from miles.platforms.tpu import TpuPlatform

        return TpuPlatform()
    if device_type == "neuron":
        from miles.platforms.neuron import NeuronPlatform

        return NeuronPlatform()
    raise ValueError(f"MILES_ACCELERATOR={device_type!r}; expected cuda, tpu or neuron")


current_platform = _select_platform()
# TODO: the TPU stack's remaining call-site checks become platform capabilities, then this goes
IS_TPU = current_platform.device_type == "tpu"


def torch_compile(*, dynamic: bool):
    """`torch.compile(dynamic=dynamic)` where the platform supports it; a dynamic helper runs eager elsewhere.

    Only for helpers without data-dependent control flow (`compute_approx_kl`, `compute_policy_loss`, the entropy's
    `mul_reduce`). Eager results are numerically close to the compiled ones, not bit-identical: fusion can change
    reduction order and intermediate rounding. Eager `mul_reduce` also materializes the [rows, vocab] product the
    fused kernel avoids, one more fp32 transient per log-prob chunk.
    """

    def wrap(fn):
        if dynamic and not current_platform.dynamic_shapes:
            return fn
        return torch.compile(dynamic=dynamic)(fn)

    return wrap
