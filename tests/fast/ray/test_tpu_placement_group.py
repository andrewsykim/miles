from __future__ import annotations

import importlib.util
import sys
from argparse import Namespace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from tests.fast.utils.workers.conftest import worker_manager_args
from tests.fast.utils.workers.fake_ray import FakeRayCluster, FakeRayModule
from tests.fast.utils.workers.fake_specs import FakeCommandSpec, FakeServeSpec

from miles import platforms
from miles.ray import placement_group as pg_mod
from miles.ray.placement_group import PlacementGroupInfo, create_placement_groups
from miles.utils import tpu_env
from miles.utils.workers import ray_worker_manager
from miles.utils.workers.ray_worker_manager import RayWorkerManager
from miles.utils.workers.types import WorkerCommBackend
from miles.utils.workers.worker_spec import PortInfo, SchedulingSpec


def _load_tpu_platform(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(sys.modules, "torch_tpu", ModuleType("torch_tpu"))
    spec = importlib.util.spec_from_file_location("_test_tpu_pg", Path(platforms.__file__).with_name("tpu.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tpu = module.TpuPlatform()
    monkeypatch.setattr(platforms, "current_platform", tpu)
    return tpu


def _node(node_id: str, ip: str, tpus: int, slice_label: str | None = None) -> dict:
    resources: dict[str, float] = {"CPU": 60.0}
    if tpus > 0:
        resources["TPU"] = float(tpus)
    if slice_label is not None:
        resources[slice_label] = 1.0
    return {"NodeID": node_id, "NodeManagerAddress": ip, "Alive": True, "Resources": resources}


def _install_fake_ray_for_pg(monkeypatch: pytest.MonkeyPatch, nodes: list[dict]) -> list[SimpleNamespace]:
    created: list[SimpleNamespace] = []
    free_tpus = {n["NodeID"]: int(n["Resources"].get("TPU", 0)) for n in nodes if n["Resources"].get("TPU", 0) > 0}

    def fake_pg(bundles: list[dict[str, float]], strategy: str = "PACK") -> SimpleNamespace:
        slice_keys = [k for k in bundles[0] if k.startswith("tpu-group-")]
        matching_nodes = [
            n
            for n in nodes
            if free_tpus.get(n["NodeID"], 0) > 0 and all(n["Resources"].get(k, 0) > 0 for k in slice_keys)
        ]
        node_ids: list[str] = []
        if strategy == "STRICT_PACK":
            node = next(n for n in matching_nodes if free_tpus[n["NodeID"]] >= len(bundles))
            free_tpus[node["NodeID"]] -= len(bundles)
            node_ids = [node["NodeID"]] * len(bundles)
        else:
            remaining = len(bundles)
            for node in matching_nodes:
                take = min(remaining, free_tpus[node["NodeID"]])
                free_tpus[node["NodeID"]] -= take
                node_ids.extend([node["NodeID"]] * take)
                remaining -= take
                if remaining == 0:
                    break
            assert remaining == 0
        pg = SimpleNamespace(
            id=f"pg-{len(created)}",
            bundles=bundles,
            strategy=strategy,
            node_ids=node_ids,
            ready=lambda: None,
        )
        created.append(pg)
        return pg

    fake_ray = SimpleNamespace(
        is_initialized=lambda: True,
        nodes=lambda: nodes,
        get=lambda ref: None,
        util=SimpleNamespace(placement_group_table=lambda pg: {"bundles_to_node_id": dict(enumerate(pg.node_ids))}),
    )
    monkeypatch.setattr(pg_mod, "ray", fake_ray)
    monkeypatch.setattr(pg_mod, "placement_group", fake_pg)
    return created


def _tpu_args(actor_gpus: int, rollout_gpus: int, *, actor_nodes: int = 1, colocate: bool = False) -> Namespace:
    return Namespace(
        actor_num_nodes=actor_nodes,
        actor_num_gpus_per_node=actor_gpus,
        rollout_num_gpus=rollout_gpus,
        num_gpus_per_node=8,
        eval_num_gpus=0,
        debug_train_only=False,
        debug_rollout_only=False,
        rollout_external=False,
        colocate=colocate,
        use_critic=False,
        deploy_component="all",
        raw_megatron=SimpleNamespace(trainers=[SimpleNamespace(role="actor")]),
    )


def test_two_kuberay_slices_pin_actor_and_rollout_separately(monkeypatch):
    _load_tpu_platform(monkeypatch)
    nodes = [
        _node("head", "10.4.2.9", 0),
        _node("node-0", "10.4.17.5", 8, "tpu-group-0"),
        _node("node-1", "10.4.17.6", 8, "tpu-group-1"),
    ]
    created = _install_fake_ray_for_pg(monkeypatch, nodes)

    pgs = create_placement_groups(_tpu_args(8, 8))

    assert len(created) == 2 and pgs["actor"].pg is not pgs["rollout"].pg
    assert (created[0].strategy, created[1].strategy) == ("STRICT_PACK", "STRICT_PACK")
    assert created[0].bundles == [{"CPU": 1, "TPU": 1, "tpu-group-0": 1e-4}] * 8
    assert created[1].bundles == [{"CPU": 1, "TPU": 1, "tpu-group-1": 1e-4}] * 8
    assert (pgs["actor"].pg_reordered_node_ips, pgs["actor"].pg_reordered_gpu_ids) == (
        ("10.4.17.5",) * 8,
        list(range(8)),
    )
    assert (pgs["rollout"].pg_reordered_node_ips, pgs["rollout"].pg_reordered_gpu_ids) == (
        ("10.4.17.6",) * 8,
        list(range(8)),
    )
    assert PlacementGroupInfo(None, [], []).pg_reordered_node_ips == ()


def test_two_kuberay_slices_pin_subhost_4_plus_4_to_distinct_slices(monkeypatch):
    _load_tpu_platform(monkeypatch)
    nodes = [
        _node("head", "10.4.2.9", 0),
        _node("node-0", "10.4.10.6", 8, "tpu-group-0"),
        _node("node-1", "10.4.3.6", 8, "tpu-group-1"),
    ]
    created = _install_fake_ray_for_pg(monkeypatch, nodes)

    pgs = create_placement_groups(_tpu_args(4, 4))

    assert len(created) == 2
    assert created[0].bundles == [{"CPU": 1, "TPU": 1, "tpu-group-0": 1e-4}] * 4
    assert created[1].bundles == [{"CPU": 1, "TPU": 1, "tpu-group-1": 1e-4}] * 4
    assert (pgs["actor"].devices_per_node, pgs["actor"].pg_reordered_gpu_ids) == (8, [0, 1, 2, 3])
    assert (pgs["rollout"].devices_per_node, pgs["rollout"].pg_reordered_gpu_ids) == (8, [0, 1, 2, 3])


def test_single_slice_subhost_fallback_and_capacity_error(monkeypatch):
    _load_tpu_platform(monkeypatch)
    nodes = [_node("head", "10.4.2.9", 0), _node("node-1", "10.4.17.6", 8, "tpu-group-1")]
    _install_fake_ray_for_pg(monkeypatch, nodes)

    pgs = create_placement_groups(_tpu_args(4, 4))
    assert (pgs["actor"].devices_per_node, pgs["actor"].pg_reordered_gpu_ids) == (8, [0, 1, 2, 3])
    assert (pgs["rollout"].devices_per_node, pgs["rollout"].pg_reordered_gpu_ids) == (8, [4, 5, 6, 7])

    _install_fake_ray_for_pg(monkeypatch, nodes)
    with pytest.raises(RuntimeError, match="Insufficient TPU slice capacity"):
        create_placement_groups(_tpu_args(8, 8))


def test_multihost_slice_uses_pack_and_standalone_nodes_omit_slice_label(monkeypatch):
    _load_tpu_platform(monkeypatch)
    multihost_nodes = [
        _node("node-0", "10.4.17.5", 8, "tpu-group-0"),
        _node("node-1", "10.4.17.6", 8, "tpu-group-0"),
        _node("node-2", "10.4.17.7", 8, "tpu-group-1"),
    ]
    created = _install_fake_ray_for_pg(monkeypatch, multihost_nodes)

    pgs = create_placement_groups(_tpu_args(8, 8, actor_nodes=2))
    assert (created[0].strategy, created[1].strategy) == ("PACK", "STRICT_PACK")
    assert len(pgs["actor"].pg_reordered_node_ips) == 16
    assert pgs["actor"].pg_reordered_node_ips == ("10.4.17.5",) * 8 + ("10.4.17.6",) * 8

    standalone_nodes = [_node("standalone-0", "10.4.17.8", 8)]
    standalone_created = _install_fake_ray_for_pg(monkeypatch, standalone_nodes)
    create_placement_groups(_tpu_args(4, 4))
    assert standalone_created[0].bundles == [{"CPU": 1, "TPU": 1}] * 4
    assert standalone_created[1].bundles == [{"CPU": 1, "TPU": 1}] * 4


def test_colocate_on_tpu_shares_one_placement_group(monkeypatch):
    _load_tpu_platform(monkeypatch)
    nodes = [_node("node-0", "10.4.17.5", 8, "tpu-group-0")]
    created = _install_fake_ray_for_pg(monkeypatch, nodes)

    pgs = create_placement_groups(_tpu_args(8, 8, colocate=True))

    assert len(created) == 1
    assert pgs["actor"].pg is pgs["rollout"].pg
    assert pgs["actor"].pg_reordered_gpu_ids == list(range(8))
    assert pgs["rollout"].pg_reordered_gpu_ids == list(range(8))


async def test_ray_worker_manager_tpu_resources_and_subhost_env(monkeypatch):
    _load_tpu_platform(monkeypatch)
    monkeypatch.setenv("MILES_ACCELERATOR", "tpu")
    monkeypatch.delenv("MILES_TPU_SHARED_SLICE", raising=False)
    monkeypatch.delenv("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", raising=False)

    cluster = FakeRayCluster()
    monkeypatch.setattr(ray_worker_manager, "ray", FakeRayModule(cluster=cluster))

    trainer_spec = FakeServeSpec(
        name="trainer-engine-actor",
        worker_class="tests.fast.utils.workers.fake_specs.FakeServeSpec",
        fixed_scheduling=SchedulingSpec(
            num_cells=1,
            num_workers_per_cell=4,
            num_gpus_per_worker=0.4,
            num_cpus_per_worker=0.4,
            num_gpu_slots_per_worker=1,
            num_gpus_per_node=4,
            pg_name="actor",
        ),
    )
    rollout_spec = FakeCommandSpec(
        name="inference-engine-all-0-0",
        port_infos=[PortInfo(name="primary", static_port=8000, allow_dynamic=True)],
        fixed_scheduling=SchedulingSpec(
            num_cells=1,
            num_workers_per_cell=1,
            num_gpus_per_worker=0.2,
            num_cpus_per_worker=0.2,
            num_gpu_slots_per_worker=4,
            num_gpus_per_node=8,
            pg_name="rollout",
        ),
        command=lambda ctx: "echo launch",
    )
    pgs = {
        "actor": PlacementGroupInfo("actor-pg", [0, 1, 2, 3], [0, 1, 2, 3], ("10.4.17.6",) * 4, 8),
        "rollout": PlacementGroupInfo("rollout-pg", [0, 1, 2, 3], [4, 5, 6, 7], ("10.4.17.6",) * 4, 8),
    }

    await RayWorkerManager().init(
        worker_manager_args(), [trainer_spec, rollout_spec], pgs, comm_backend=WorkerCommBackend.RAY
    )

    assert len(cluster.handles) == 5
    for rank, handle in enumerate(cluster.handles[:4]):
        assert "num_gpus" not in handle.options and handle.options["resources"] == {"TPU": 1}
        env = handle.options["runtime_env"]["env_vars"]
        assert (env["MILES_ACCELERATOR"], env["TORCH_TPU_TOPOLOGY"], env[tpu_env.SLOT_DEVICE_ENV_VAR]) == (
            "tpu",
            "1,2,1,2",
            str(rank),
        )
        assert env[tpu_env.POP_WEBHOOK_ENV_VAR] == "1"

    rollout_handle = cluster.handles[4]
    assert "num_gpus" not in rollout_handle.options and "resources" not in rollout_handle.options
    renv = rollout_handle.options["runtime_env"]["env_vars"]
    assert (
        renv["MILES_ACCELERATOR"],
        renv[tpu_env.SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR],
        renv[tpu_env.SUBHOST_PORT_BASE_ENV_VAR],
        renv["VLLM_CACHE_ROOT"],
    ) == ("tpu", "4", "21080", "/tmp/vllm_cache_tp4_off4")


async def test_ray_worker_manager_tpu_full_slice_8_plus_8_env(monkeypatch):
    _load_tpu_platform(monkeypatch)
    monkeypatch.setenv("MILES_ACCELERATOR", "tpu")
    monkeypatch.delenv("MILES_TPU_SHARED_SLICE", raising=False)
    monkeypatch.setenv("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT", "/data/cache")

    cluster = FakeRayCluster()
    monkeypatch.setattr(ray_worker_manager, "ray", FakeRayModule(cluster=cluster))

    trainer_spec = FakeServeSpec(
        name="trainer-engine-actor",
        worker_class="tests.fast.utils.workers.fake_specs.FakeServeSpec",
        fixed_scheduling=SchedulingSpec(
            num_cells=1,
            num_workers_per_cell=8,
            num_gpus_per_worker=0.4,
            num_cpus_per_worker=0.4,
            num_gpu_slots_per_worker=1,
            num_gpus_per_node=8,
            pg_name="actor",
        ),
    )
    rollout_spec = FakeCommandSpec(
        name="inference-engine-all-0-0",
        port_infos=[PortInfo(name="primary", static_port=8000, allow_dynamic=True)],
        fixed_scheduling=SchedulingSpec(
            num_cells=1,
            num_workers_per_cell=1,
            num_gpus_per_worker=0.2,
            num_cpus_per_worker=0.2,
            num_gpu_slots_per_worker=8,
            num_gpus_per_node=8,
            pg_name="rollout",
        ),
        command=lambda ctx: "echo launch",
    )
    pgs = {
        "actor": PlacementGroupInfo("actor-pg", list(range(8)), list(range(8)), ("10.4.10.6",) * 8, 8),
        "rollout": PlacementGroupInfo("rollout-pg", list(range(8)), list(range(8)), ("10.4.3.6",) * 8, 8),
    }

    await RayWorkerManager().init(
        worker_manager_args(), [trainer_spec, rollout_spec], pgs, comm_backend=WorkerCommBackend.RAY
    )

    assert len(cluster.handles) == 9
    for rank, handle in enumerate(cluster.handles[:8]):
        assert "num_gpus" not in handle.options and handle.options["resources"] == {"TPU": 1}
        env = handle.options["runtime_env"]["env_vars"]
        assert (
            env["TORCH_TPU_TOPOLOGY"],
            env["LOCAL_RANK"],
            env["LOCAL_WORLD_SIZE"],
            env["TPU_WORKER_HOSTNAMES"],
        ) == (
            "2,2,1,2",
            str(rank),
            "8",
            "10.4.10.6",
        )
        assert env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == "/data/cache/trainer_w8_off0/tpu_tier3"
        assert tpu_env.POP_WEBHOOK_ENV_VAR not in env

    renv = cluster.handles[8].options["runtime_env"]["env_vars"]
    assert (renv["TORCH_TPU_TOPOLOGY"], renv["TPU_MULTIHOST_BACKEND"], renv["VLLM_CACHE_ROOT"]) == (
        "2,2,1,2",
        "mp",
        "/data/cache/rollout_tp8_off0/vllm_cache",
    )
    assert tpu_env.POP_WEBHOOK_ENV_VAR not in renv


async def test_ray_worker_manager_launch_forwards_miles_accelerator(monkeypatch):
    cluster = FakeRayCluster()
    monkeypatch.setattr(ray_worker_manager, "ray", FakeRayModule(cluster=cluster))
    monkeypatch.setenv("MILES_ACCELERATOR", "tpu")

    handle = RayWorkerManager.launch(worker_manager_args(), [], {}, comm_backend=WorkerCommBackend.RAY)

    assert handle.options["runtime_env"] == {"env_vars": {"MILES_ACCELERATOR": "tpu"}}
