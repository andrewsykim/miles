"""Unit tests for the tpu-sync (Raiden) weight transfer protocol."""

import asyncio
import dataclasses
import sys
import types
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from miles.backends.training_utils.weight_update import updater as updater_mod
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol, get_weight_transfer_protocol
from miles.backends.training_utils.weight_update.protocols import tpu_sync
from miles.backends.training_utils.weight_update.protocols.tpu_sync import UpdateWeightTpuSync
from miles.backends.training_utils.weight_update.updater import WeightUpdater


@dataclasses.dataclass(frozen=True)
class _FakeRaidenId:
    job_name: str
    job_replica_id: str
    data_name: str
    data_replica_idx: int = 0


@dataclasses.dataclass
class _FakeVarProto:
    name: str
    shape: list[int]
    mesh_shape: list[int]
    layout: list[int]
    item_size: int
    layer_idx: int
    sharding_spec: list[str]
    global_shard_indices: list[int] | None = None


class _FakeTpuSyncEnv:
    """Installs mocked ``tpu_sync.*`` modules into ``sys.modules`` and records all calls."""

    def __init__(self, *, server_port: int = 41234, on_h2d_fill: float | None = None, extra_units: list | None = None):
        self.controllers, self.servers, self.synchronizers, self.registrations = [], [], [], []
        self._port, self._on_h2d_fill, self._extra_units = server_port, on_h2d_fill, list(extra_units or ())
        self.fail_on_register: Exception | None = None

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        env = self

        class _Future:
            def __init__(self, err: Exception | None = None):
                self.awaited, self._err = False, err

            async def wait(self) -> None:
                await asyncio.sleep(0)
                self.awaited = True
                if self._err is not None:
                    raise self._err

        class _Controller:
            def __init__(self, port: int = 0):
                self.registered_units = {u: {} for u in env._extra_units}
                self.transfers: list[tuple[dict, _Future]] = []

            def get_registered_units(self):
                return set(self.registered_units)

            def start_transfer(self, **kw):
                fut = _Future()
                self.transfers.append((kw, fut))
                return fut

        class _Server:
            def __init__(self, ctrl):
                self.controller, self.started, self.stopped = ctrl, False, False

            def start(self) -> int:
                self.started = True
                return env._port

            def stop(self) -> None:
                self.stopped = True

        class _WS:
            def __init__(self, device_tensors, **kw):
                self.init_kwargs, self.bound_batches = kw, [device_tensors]
                self.local_port, self.listener_port = 50000, 50001
                self.unbind_count = self.shutdown_count = self.h2d_count = 0

            def bind_weights(self, tensors) -> None:
                self.bound_batches.append(tensors)

            def unbind_weights(self) -> None:
                self.unbind_count += 1

            def h2d(self) -> None:
                self.h2d_count += 1
                if env._on_h2d_fill is not None:
                    for batch in self.bound_batches[-1]:
                        for t in batch:
                            t.fill_(env._on_h2d_fill)

            def shutdown(self) -> None:
                self.shutdown_count += 1

        class _Facade:
            def __init__(self, addr: str):
                self._addr = addr

            def register_work_unit(self, unit, shards, ctrl_addr, mesh_shape, variables, mesh_axes) -> None:
                if env.fail_on_register is not None:
                    raise env.fail_on_register
                rec = dict(
                    shards=shards, ctrl_addr=ctrl_addr, mesh_shape=mesh_shape, variables=variables, mesh_axes=mesh_axes
                )
                env.registrations.append((self._addr, unit, rec))
                if env.controllers:
                    env.controllers[-1].registered_units[unit] = rec

        ctrl_mod = types.ModuleType("tpu_sync.rpc.raiden_controller")
        ctrl_mod.RaidenController = lambda port=0: (env.controllers.append(c := _Controller(port)) or c)
        ctrl_mod.RaidenControllerServer = lambda c: (env.servers.append(s := _Server(c)) or s)
        ctrl_mod.RaidenControllerClientFacade = _Facade
        ctrl_mod.RaidenId = _FakeRaidenId
        ctrl_mod.RaidenMemoryType = SimpleNamespace(DRAM=1)
        pb2_mod = types.ModuleType("tpu_sync.rpc.raiden_service_pb2")
        pb2_mod.VariableMetadataProto = _FakeVarProto
        ws_mod = types.ModuleType("tpu_sync.api.torch.weight_synchronizer")
        ws_mod.WeightSynchronizer = lambda t, **kw: (env.synchronizers.append(w := _WS(t, **kw)) or w)

        for name, mod in {
            "tpu_sync": types.ModuleType("tpu_sync"),
            "tpu_sync.rpc": types.ModuleType("tpu_sync.rpc"),
            "tpu_sync.rpc.raiden_controller": ctrl_mod,
            "tpu_sync.rpc.raiden_service_pb2": pb2_mod,
            "tpu_sync.api": types.ModuleType("tpu_sync.api"),
            "tpu_sync.api.torch": types.ModuleType("tpu_sync.api.torch"),
            "tpu_sync.api.torch.weight_synchronizer": ws_mod,
        }.items():
            monkeypatch.setitem(sys.modules, name, mod)


def _patch_dist(monkeypatch, *, rank=0, world_size=1, broadcast_addr=None, other_errors=None, node_ip="10.4.17.6"):
    broadcasts: list = []

    class _Dist:
        get_rank = staticmethod(lambda group=None: rank)
        get_world_size = staticmethod(lambda group=None: world_size)

        @staticmethod
        def broadcast_object_list(objs, src=0, group=None):
            if rank != 0 and broadcast_addr is not None:
                objs[0] = broadcast_addr
            broadcasts.append(objs[0])

        @staticmethod
        def all_gather_object(out, val, group=None):
            vals = list(other_errors) if other_errors is not None else [None] * (world_size - 1)
            vals.insert(rank, val)
            out[:] = vals

    monkeypatch.setattr(tpu_sync, "dist", _Dist)
    monkeypatch.setattr(tpu_sync, "get_gloo_group", lambda: "gloo")
    monkeypatch.setattr(tpu_sync, "get_current_node_ip", lambda: node_ip)
    return broadcasts


class _RecordingEngine:
    def __init__(self, env: _FakeTpuSyncEnv, tp_size: int, events: list):
        self._env, self._tp_size, self._events = env, tp_size, events

    async def collective_rpc(self, method: str, *, args=None, kwargs=None, timeout=None) -> list:
        del args, timeout
        kw = dict(kwargs or {})
        if method == "init_tpu_sync_on_worker":
            self._events.append(("init", kw))
            for r in range(self._tp_size):
                self._env.controllers[-1].registered_units[_FakeRaidenId(kw["job_name"], str(r), "weights")] = {}
        elif method == "install_tpu_sync_weights":
            self._events.append(("install", {}))
        else:
            raise AssertionError(f"unexpected collective_rpc method: {method!r}")
        return [{"ok": True}]


def test_1d_whole_2d_fsdp_variable_metadata_and_buffer_ownership(monkeypatch):
    _FakeTpuSyncEnv().install(monkeypatch)
    assert isinstance(
        get_weight_transfer_protocol(Namespace(update_weight_transfer_mode="tpu-sync", colocate=False)),
        UpdateWeightTpuSync,
    )
    assert tpu_sync._trainer_variable(0, "norm", torch.randn(8, dtype=torch.bfloat16), None) == _FakeVarProto(
        "norm", [8], [1], [0], 2, 0, [""], [0]
    )
    assert tpu_sync._trainer_variable(1, "proj", torch.randn(4, 8, dtype=torch.float32), (4, 2)) == _FakeVarProto(
        "proj", [16, 8], [4, 1], [1, 0], 4, 1, ["fsdp", ""], [2]
    )

    base = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4).clone()
    seen: set[int] = set()
    normalized = [
        tpu_sync._own_contiguous_on_device(t, torch.device("cpu"), seen)
        for t in (base[:3], base[:3].detach(), base.t(), base, base)
    ]
    assert len({t.data_ptr() for t in normalized}) == len(normalized)
    for t in normalized:
        assert t.is_contiguous() and t._base is None and t.storage_offset() == 0
        assert t.untyped_storage().nbytes() == t.numel() * t.element_size()


def test_rank0_transfer_lifecycle_dtypes_reuse_reconnect_and_updater(monkeypatch):
    env = _FakeTpuSyncEnv(server_port=45678, extra_units=[_FakeRaidenId("trainer", "1", "weights")])
    env.install(monkeypatch)
    broadcasts = _patch_dist(monkeypatch, rank=0, world_size=2)
    events: list = []
    args = Namespace(ft_components=[], update_weight_engine_request_timeout=10.0)
    proto = UpdateWeightTpuSync(args)
    proto.connect(
        [_RecordingEngine(env, 4, events), _RecordingEngine(env, 2, events)],
        [4, 2],
        [0, 0],
        ["c0", "c1"],
        MagicMock(),
        MagicMock(),
        "all",
    )

    w1 = [("norm", torch.ones(8, dtype=torch.float32), None), ("q", torch.ones(4, 8, dtype=torch.bfloat16), (2, 0))]
    proto.transfer(SimpleNamespace(iter_local_weights=lambda: list(w1)))
    assert broadcasts == ["10.4.17.6:45678"] and env.servers[0].started and env.synchronizers[0].unbind_count == 1
    inits = [kw for kind, kw in events if kind == "init"]
    assert {kw["job_name"] for kw in inits} == {"sampler0_g1", "sampler1_g1"}
    assert inits[0]["weight_shapes"] == {"norm": [8], "q": [8, 8]} and inits[0]["weight_dtypes"] == {
        "norm": "float32",
        "q": "bfloat16",
    }
    assert len(env.controllers[0].transfers) == 1 and env.controllers[0].transfers[0][1].awaited

    # Step 2 reuses bind_weights without re-init; reconnect bumps generation to sampler0_g2.
    events.clear()
    proto.transfer(SimpleNamespace(iter_local_weights=lambda: list(w1)))
    assert [k for k, _ in events] == ["install", "install"] and len(env.synchronizers[0].bound_batches) == 2

    events.clear()
    proto.connect([_RecordingEngine(env, 2, events)], [2], [0], ["c0"], MagicMock(), MagicMock(), "all")
    proto.transfer(SimpleNamespace(iter_local_weights=lambda: list(w1)))
    assert [kw["job_name"] for k, kw in events if k == "init"] == ["sampler0_g2"]
    proto.close()
    assert env.synchronizers[0].shutdown_count == 1 and env.servers[0].stopped

    # WeightUpdater routes streams_buckets=False directly to protocol.transfer() without streaming buckets.
    transferred: list = []

    class _WholeProto(WeightTransferProtocol):
        streams_buckets, use_weight_update_session = False, False

        def connect(self, rollout_engines, *a, **kw):
            self.rollout_engines, self.is_sender = rollout_engines, True

        def send_bucket(self, bucket):
            raise AssertionError("must not stream buckets")

        def transfer(self, it):
            transferred.append(it)

    u_args = Namespace(
        update_weight_transfer_mode="tpu-sync",
        colocate=False,
        fully_async=False,
        pause_generation_mode="retract",
        check_lora_weight_equal=False,
        enable_mtp_training=False,
        ft_components=[],
        update_weight_engine_request_timeout=10.0,
        sglang=SimpleNamespace(base_args={"speculative_algorithm": None}),
    )
    it = MagicMock(placement=MagicMock(gather_pp=False))
    with patch.object(updater_mod, "get_weight_transfer_protocol", return_value=_WholeProto(u_args)), patch.object(
        updater_mod, "dist"
    ) as d, patch.object(updater_mod, "get_gloo_group", return_value="gloo"):
        d.get_rank.return_value, d.get_world_size.return_value = 0, 1
        d.all_gather_object.side_effect = lambda out, val, group: out.__setitem__(0, val)
        updater = WeightUpdater(
            u_args,
            [MagicMock()],
            weights_getter=lambda: {},
            model_name="qwen3",
            quantization_config=None,
            iterator_factory=lambda *a, **k: it,
            parallel_state=MagicMock(),
            is_lora=False,
        )
        updater.connect_rollout_engines([MagicMock()], [4], [0], ["c0"])
        assert updater.update_weights(weight_version=1) is True
    assert transferred == [it] and it.iter_hf_weights.assert_not_called() is None


def test_non_zero_rank_registers_without_controller(monkeypatch):
    env = _FakeTpuSyncEnv()
    env.install(monkeypatch)
    broadcasts = _patch_dist(monkeypatch, rank=2, world_size=4, broadcast_addr="10.4.17.6:41234", node_ip="10.4.17.7")
    events: list = []
    proto = UpdateWeightTpuSync(Namespace(ft_components=[], update_weight_engine_request_timeout=10.0))
    proto.connect([_RecordingEngine(env, 4, events)], [4], [0], ["c0"], MagicMock(), MagicMock(), "all")
    proto.transfer(SimpleNamespace(iter_local_weights=lambda: [("w", torch.ones(4, 8, dtype=torch.bfloat16), (4, 2))]))
    assert env.controllers == [] and env.servers == [] and events == [] and broadcasts == ["10.4.17.6:41234"]
    assert (
        env.registrations[0][1] == _FakeRaidenId("trainer", "2", "weights") and env.synchronizers[0].unbind_count == 1
    )
    proto.close()


def test_rank_failure_and_transfer_timeout_close_cleanly(monkeypatch):
    env = _FakeTpuSyncEnv()
    env.install(monkeypatch)
    _patch_dist(monkeypatch, rank=0, world_size=2, other_errors=["OSError: disk full"])
    with pytest.raises(RuntimeError, match="bind failed on rank 1: OSError: disk full"):
        with tpu_sync._fail_on_every_rank("bind"):
            pass

    _patch_dist(monkeypatch, rank=0, world_size=1)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    proto = UpdateWeightTpuSync(Namespace(ft_components=[], update_weight_engine_request_timeout=0.05))
    proto.connect([_RecordingEngine(env, 1, [])], [1], [0], ["c0"], MagicMock(), MagicMock(), "all")
    proto._ensure_controller()

    class _Hang:
        async def wait(self):
            await asyncio.sleep(5.0)

    monkeypatch.setattr(env.controllers[-1], "start_transfer", lambda **kw: _Hang())
    with pytest.raises(RuntimeError, match="TimeoutError.*timed out after 0.05s"):
        proto.transfer(
            SimpleNamespace(iter_local_weights=lambda: [("w", torch.ones(4, 4, dtype=torch.bfloat16), None)])
        )
    assert env.servers[-1].stopped and env.synchronizers[-1].shutdown_count == 1
