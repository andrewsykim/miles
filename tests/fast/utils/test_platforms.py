import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from miles import platforms
from miles.ray import train_actor
from miles.ray.utils import NOSET_VISIBLE_DEVICES_ENV_VARS_LIST
from miles.utils import tpu_env


def _load_tpu_platform(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location("_test_tpu_platform", Path(platforms.__file__).with_name("tpu.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TpuPlatform()


def test_an_unknown_accelerator_is_refused(monkeypatch):
    """Any value but cuda or tpu would otherwise run the CUDA platform silently."""
    monkeypatch.setenv("MILES_ACCELERATOR", "TPU")
    with pytest.raises(ValueError, match="expected cuda, tpu or neuron"):
        platforms._select_platform()


def test_a_dynamic_helper_runs_eager_where_the_platform_compiles_static_shapes_only(monkeypatch):
    """The TPU compile backend rejects dynamic shapes, so the helper must stay the plain function there."""

    def helper(x):
        return x + 1

    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    assert platforms.torch_compile(dynamic=True)(helper) is helper

    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", True)
    assert platforms.torch_compile(dynamic=True)(helper) is not helper


def test_cuda_platform_defaults_and_upstream_capabilities():
    cuda = platforms.Platform()

    assert (cuda.device_type, cuda.ray_accelerator_resource, cuda.default_attn_implementation) == (
        "cuda",
        "GPU",
        "flash_attention_2",
    )
    assert (
        cuda.supports_pin_memory,
        cuda.separate_role_placement_groups,
        cuda.ray_assigns_device_ids,
        cuda.gather_backward,
        cuda.grouped_mm,
        cuda.tensor_parallel,
        cuda.true_on_policy_fp32_logprobs,
    ) == (True, False, True, True, True, True, False)
    assert cuda.weight_transfer_modes is None
    assert cuda.noset_visible_devices_env_vars == {name: "1" for name in NOSET_VISIBLE_DEVICES_ENV_VARS_LIST}
    assert cuda.ray_actor_accelerator_options(0.4, claim_whole_device=True) == {"num_gpus": 0.4}
    assert cuda.create_placement_group_bundles(
        role="shared", num_devices=2, devices_per_node=8, allocated_slices={}, ray_nodes=[]
    ) == ([{"GPU": 1, "CPU": 1}, {"GPU": 1, "CPU": 1}], "PACK")
    assert (
        cuda.worker_distributed_env_vars(
            bundle_node_ips=["10.0.0.1"], local_rank=0, world_size=1, local_world_size=1, devices_per_node=8
        )
        == {}
    )
    assert cuda.rollout_worker_env_vars(bundle_node_ips=["10.0.0.1"], tp_size=1, devices_per_node=8) == {}


def test_tpu_platform_capabilities_device_and_ray_options(monkeypatch):
    tpu = _load_tpu_platform(monkeypatch)

    assert (
        tpu.device_type,
        tpu.ray_accelerator_resource,
        tpu.default_attn_implementation,
        tpu.supports_pin_memory,
        tpu.premul_sum_reduce,
        tpu.dynamic_shapes,
        tpu.separate_role_placement_groups,
        tpu.ray_assigns_device_ids,
        tpu.true_on_policy_fp32_logprobs,
    ) == ("tpu", "TPU", "sdpa", False, False, False, True, False, True)
    assert tpu.weight_transfer_modes == frozenset({"ici", "tpu-sync"})
    assert tpu.noset_visible_devices_env_vars == {"RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS": "1"}

    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    assert tpu.current_device() == torch.device("cpu")

    sentinel = object()
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(platforms.Platform, "current_device", lambda self: sentinel)
    assert tpu.current_device() is sentinel

    assert tpu.ray_actor_accelerator_options(0.4, claim_whole_device=True) == {"resources": {"TPU": 1}}
    assert tpu.ray_actor_accelerator_options(4, claim_whole_device=True) == {"resources": {"TPU": 4}}
    assert tpu.ray_actor_accelerator_options(0.2, claim_whole_device=False) == {}
    assert tpu.ray_actor_accelerator_options(0, claim_whole_device=True) == {}

    assert tpu.local_device_id(worker_in_pod_index=3, ray_device_ids=lambda: []) == 3
    monkeypatch.setenv("LOCAL_RANK", "6")
    assert tpu.local_device_id(worker_in_pod_index=None, ray_device_ids=lambda: []) == 6
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert tpu.local_device_id(worker_in_pod_index=None, ray_device_ids=lambda: ["5"]) == 5

    monkeypatch.setattr(train_actor, "current_platform", tpu)
    monkeypatch.setattr(
        train_actor.ray, "get_runtime_context", lambda: SimpleNamespace(get_accelerator_ids=lambda: {"TPU": ["2"]})
    )
    assert train_actor._held_gpu_ids() == [2]

    monkeypatch.setattr(
        train_actor.ray, "get_runtime_context", lambda: SimpleNamespace(get_accelerator_ids=lambda: {})
    )
    with pytest.raises(RuntimeError, match="Ray assigned this worker no TPU"):
        train_actor.get_local_gpu_id()


def test_tpu_worker_and_rollout_env_vars(monkeypatch):
    tpu = _load_tpu_platform(monkeypatch)
    monkeypatch.delenv("MILES_TPU_SHARED_SLICE", raising=False)
    monkeypatch.delenv("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", raising=False)

    full_train = tpu.worker_distributed_env_vars(
        bundle_node_ips=["10.4.17.6"] * 8, local_rank=3, world_size=8, local_world_size=8, devices_per_node=8
    )
    assert (
        full_train["LOCAL_RANK"],
        full_train["LOCAL_WORLD_SIZE"],
        full_train["TPU_WORKER_HOSTNAMES"],
        full_train["TORCH_TPU_TOPOLOGY"],
        full_train["TORCHINDUCTOR_FX_GRAPH_CACHE"],
    ) == ("3", "8", "10.4.17.6", "2,2,1,2", "0")
    assert full_train["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(f"10.4.17.6:{8471 + r}" for r in range(8))
    assert tpu_env.POP_WEBHOOK_ENV_VAR not in full_train
    assert "ALLOW_MULTIPLE_LIBTPU_LOAD" not in full_train

    full_rollout = tpu.rollout_worker_env_vars(
        bundle_node_ips=["10.4.17.7"] * 8, tp_size=8, devices_per_node=8, subhost_offset=0
    )
    assert (full_rollout["TPU_MULTIHOST_BACKEND"], full_rollout["TORCH_TPU_TOPOLOGY"]) == ("mp", "2,2,1,2")
    assert full_rollout["TORCH_TPU_SLICEBUILDER_ADDRESSES"] == ",".join(f"10.4.17.7:{8471 + r}" for r in range(8))
    assert tpu_env.POP_WEBHOOK_ENV_VAR not in full_rollout

    multihost_train = tpu.worker_distributed_env_vars(
        bundle_node_ips=["10.4.17.5"] * 8 + ["10.4.17.6"] * 8,
        local_rank=1,
        world_size=16,
        local_world_size=8,
        devices_per_node=8,
    )
    assert multihost_train["TORCH_TPU_TOPOLOGY"] == "2,2,2,2"
    assert multihost_train["TPU_WORKER_HOSTNAMES"] == "10.4.17.5,10.4.17.6"
    assert len(multihost_train["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")) == 16

    sub_train = tpu.worker_distributed_env_vars(
        bundle_node_ips=["10.4.17.6"] * 4,
        local_rank=2,
        world_size=4,
        local_world_size=4,
        devices_per_node=8,
        subhost_offset=0,
    )
    assert sub_train["TORCH_TPU_TOPOLOGY"] == "1,2,1,2"
    assert sub_train["ALLOW_MULTIPLE_LIBTPU_LOAD"] == "1"
    assert (
        sub_train[tpu_env.SLOT_DEVICE_ENV_VAR],
        sub_train["MEGASCALE_COORDINATOR_ADDRESS"],
        sub_train["MEGASCALE_PORT"],
        sub_train["MEGASCALE_DEBUG_PORT"],
    ) == ("2", "127.0.0.1:21000", "21004", "21005")
    assert sub_train[tpu_env.POP_WEBHOOK_ENV_VAR] == "1"

    sub_rollout = tpu.rollout_worker_env_vars(
        bundle_node_ips=["10.4.17.6"] * 4, tp_size=4, devices_per_node=8, subhost_offset=4
    )
    assert sub_rollout[tpu_env.SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR] == "4"
    assert sub_rollout[tpu_env.SUBHOST_PORT_BASE_ENV_VAR] == "21080"
    assert sub_rollout["VLLM_CACHE_ROOT"] == "/tmp/vllm_cache_tp4_off4"
    assert sub_rollout[tpu_env.POP_WEBHOOK_ENV_VAR] == "1"
    assert "TPU_LOCAL_RANK_OFFSET" not in sub_rollout

    monkeypatch.setenv("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "/data/cache")
    cached = tpu.rollout_worker_env_vars(
        bundle_node_ips=["10.4.17.6"] * 4, tp_size=4, devices_per_node=8, subhost_offset=4
    )
    assert cached["VLLM_CACHE_ROOT"] == "/data/cache/rollout_tp4_off4/vllm_cache"
    assert cached["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == "/data/cache/rollout_tp4_off4/tpu_tier3"

    with pytest.raises(ValueError, match="no TPU v7x topology for 3 cores"):
        tpu.worker_distributed_env_vars(
            bundle_node_ips=["10.4.17.6"] * 3, local_rank=0, world_size=3, local_world_size=3, devices_per_node=8
        )

    monkeypatch.setenv("MILES_TPU_SHARED_SLICE", "0,8,localhost:30108")
    assert (
        tpu.worker_distributed_env_vars(
            bundle_node_ips=["10.4.17.6"] * 4, local_rank=0, world_size=4, local_world_size=4, devices_per_node=8
        )
        == {}
    )


def test_tpu_env_prepare_subhost_process_env(monkeypatch, tmp_path):
    custom_env = {"TPU_WORKER_ID": "0", "TPU_HOST_BOUNDS": "1,1,1", "KEEP_ME": "yes"}
    tpu_env.pop_gke_webhook_env_vars(custom_env)
    assert custom_env == {"KEEP_ME": "yes"}

    monkeypatch.delenv(tpu_env.POP_WEBHOOK_ENV_VAR, raising=False)
    monkeypatch.setenv("TPU_WORKER_ID", "7")
    tpu_env.prepare_subhost_process_env()
    assert os.environ["TPU_WORKER_ID"] == "7"

    log_dir = tmp_path / "rank_5"
    monkeypatch.setenv(tpu_env.POP_WEBHOOK_ENV_VAR, "1")
    monkeypatch.setenv(tpu_env.SLOT_DEVICE_ENV_VAR, "5")
    monkeypatch.setenv("TPU_LOG_DIR", str(log_dir))
    monkeypatch.setenv("TPU_VISIBLE_CHIPS", "0,1,2,3,4,5,6,7")
    monkeypatch.setenv("TPU_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7")

    tpu_env.prepare_subhost_process_env()

    assert "TPU_WORKER_ID" not in os.environ
    assert (os.environ["TPU_VISIBLE_CHIPS"], os.environ["TPU_VISIBLE_DEVICES"]) == ("5", "5")
    assert log_dir.is_dir()
