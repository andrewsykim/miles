import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from miles import platforms
from miles.ray import train_actor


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
        cuda.gradient_checkpointing_use_reentrant,
        cuda.supports_cross_device_data_swap,
        cuda.spmd_subgroup_creation,
        cuda.gather_backward,
        cuda.grouped_mm,
        cuda.tensor_parallel,
        cuda.true_on_policy_fp32_logprobs,
    ) == (True, False, True, None, True, False, True, True, True, False)
    assert cuda.weight_transfer_modes is None
    assert cuda.ray_actor_accelerator_options(0.4, claim_whole_device=True) == {"num_gpus": 0.4}
    assert cuda.create_placement_group_bundles(role="shared", num_devices=2, allocated_slices={}, ray_nodes=[]) == (
        [{"GPU": 1, "CPU": 1}, {"GPU": 1, "CPU": 1}],
        "PACK",
    )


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
        tpu.gradient_checkpointing_use_reentrant,
        tpu.supports_cross_device_data_swap,
        tpu.spmd_subgroup_creation,
        tpu.true_on_policy_fp32_logprobs,
    ) == ("tpu", "TPU", "sdpa", False, False, False, True, False, False, False, True, True)
    assert tpu.weight_transfer_modes == frozenset({"ici", "tpu-sync"})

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

    monkeypatch.setattr(train_actor, "current_platform", platforms.Platform())
    monkeypatch.setattr(train_actor.ray, "get_gpu_ids", lambda: ["GPU-uuid-0"])
    assert train_actor._held_gpu_ids() == ["GPU-uuid-0"]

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
