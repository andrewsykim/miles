"""Unit tests for vLLM (vllm-torchtpu) API client, TITO generate, tpu-sync worker extension, and launcher."""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import os
import pickle
import shlex
import sys
import types
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import torch

from miles import platforms
from miles.backends.sglang_utils import arguments as sglang_arguments
from miles.backends.sglang_utils import constants as sglang_constants
from miles.backends.sglang_utils.sglang_api_client import (
    SGLangApiClient,
    WorkerType,
    make_engine_api_client,
    probe_server_healthy,
)
from miles.backends.vllm_utils import launch_server, tpu_sync_worker_extension
from miles.backends.vllm_utils.launch_server import (
    PickleableProcessWrapper,
    compute_vllm_launch_cmd,
    install_subhost_process_patch,
    patch_vllm_tpu_worker_env,
)
from miles.backends.vllm_utils.tpu_sync_worker_extension import (
    WEIGHT_FLIPPED_ATTR,
    VllmTpuSyncWorkerExtension,
    compute_receiver_sharding,
    install_weights_into_model,
)
from miles.backends.vllm_utils.vllm_api_client import VllmApiClient
from miles.ray.rollout.inference_controller import _compute_server_cell_meta_from_info
from miles.ray.rollout.server_cell import ServerCell, ServerCellMetadata
from miles.ray.specs.inference import compute_inference_engine_env_vars
from miles.rollout.base_types import GenerateFnInput
from miles.rollout.generate_hub import vllm_single_turn
from miles.rollout.inference_rollout.compatibility import load_generate_function
from miles.router.backend import RouterKind
from miles.utils import arguments as arguments_mod
from miles.utils import dumper_utils
from miles.utils.args.configs.rollout import RolloutRelatedConfig
from miles.utils.arguments import _VLLM_GENERATE_FUNCTION_PATH, miles_validate_args, parse_args_and_get_parser
from miles.utils.chat_template_utils import deepseek, template
from miles.utils.http_utils import GeneralHttpClientProvider
from miles.utils.output_store import config as output_store_config
from miles.utils.tpu_env import GKE_WEBHOOK_ENV_VARS, SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR, SUBHOST_PORT_BASE_ENV_VAR
from miles.utils.types import Sample
from miles.utils.weight_version import assert_samples_weight_version_sane

SERVER_URL = "http://127.0.0.1:30000"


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


class _FakeWorkerTpuSyncEnv:
    """Installs mocked ``tpu_sync.*`` modules into ``sys.modules`` for worker extension tests."""

    def __init__(self, *, on_h2d_fill: float | None = None):
        self.synchronizers: list = []
        self.registrations: list = []
        self._on_h2d_fill = on_h2d_fill
        self.fail_on_register: Exception | None = None

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        env = self

        class _WS:
            def __init__(self, device_tensors, **kw):
                self.init_kwargs = kw
                self.device_tensors = device_tensors
                self.local_port = 50000
                self.listener_port = 50001
                self.shutdown_count = 0
                self.h2d_count = 0
                env.synchronizers.append(self)

            def h2d(self) -> None:
                self.h2d_count += 1
                if env._on_h2d_fill is not None:
                    for bucket in self.device_tensors:
                        for tensor in bucket:
                            tensor.fill_(env._on_h2d_fill)

            def shutdown(self) -> None:
                self.shutdown_count += 1

        class _ClientFacade:
            def __init__(self, addr: str):
                self.addr = addr

            def register_work_unit(self, raiden_id, addresses, listener_addr, **kw):
                if env.fail_on_register is not None:
                    raise env.fail_on_register
                env.registrations.append((self.addr, raiden_id, addresses, listener_addr, kw))

        ws_mod = types.ModuleType("tpu_sync.api.torch.weight_synchronizer")
        ws_mod.WeightSynchronizer = _WS
        rc_mod = types.ModuleType("tpu_sync.rpc.raiden_controller")
        rc_mod.RaidenId = _FakeRaidenId
        rc_mod.RaidenControllerClientFacade = _ClientFacade
        pb_mod = types.ModuleType("tpu_sync.rpc.raiden_service_pb2")
        pb_mod.VariableMetadataProto = _FakeVarProto
        rpc_mod = types.ModuleType("tpu_sync.rpc")
        rpc_mod.raiden_controller = rc_mod
        rpc_mod.raiden_service_pb2 = pb_mod

        for name, mod in [
            ("tpu_sync", types.ModuleType("tpu_sync")),
            ("tpu_sync.api", types.ModuleType("tpu_sync.api")),
            ("tpu_sync.api.torch", types.ModuleType("tpu_sync.api.torch")),
            ("tpu_sync.api.torch.weight_synchronizer", ws_mod),
            ("tpu_sync.rpc", rpc_mod),
            ("tpu_sync.rpc.raiden_controller", rc_mod),
            ("tpu_sync.rpc.raiden_service_pb2", pb_mod),
        ]:
            monkeypatch.setitem(sys.modules, name, mod)


def _patch_http(monkeypatch: pytest.MonkeyPatch, handler) -> list[httpx.Request]:
    reqs: list[httpx.Request] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: (reqs.append(r), handler(r))[1]))
    monkeypatch.setattr(GeneralHttpClientProvider, "client", classmethod(lambda cls: client))
    return reqs


async def test_api_client_factory_health_and_core_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    sglang_client = make_engine_api_client("sglang", SERVER_URL, api_key="k", admin_api_key="adm")
    vllm_client = make_engine_api_client("vllm", SERVER_URL, api_key="k", admin_api_key="adm")
    assert isinstance(sglang_client, SGLangApiClient)
    assert isinstance(vllm_client, VllmApiClient)
    assert (vllm_client.api_key, vllm_client.admin_api_key) == ("k", "adm")
    assert "k" not in repr(vllm_client) and "adm" not in repr(vllm_client)
    with pytest.raises(ValueError, match="Unsupported rollout engine_type"):
        make_engine_api_client("invalid", SERVER_URL)

    flush_calls = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal flush_calls
        p = req.url.path
        if p in ("/health_generate", "/health"):
            return httpx.Response(200, text="OK")
        if p == "/server_info":
            return httpx.Response(200, json={"vllm_config": {}})
        if p == "/get_world_size":
            return httpx.Response(200, json={"world_size": 4})
        if p in ("/pause", "/resume", "/abort_requests"):
            return httpx.Response(200, json={"status": "ok"})
        if p == "/reset_prefix_cache":
            flush_calls += 1
            return httpx.Response(200, json={"success": False}) if flush_calls == 1 else httpx.Response(200, text="OK")
        if p == "/start_weight_update":
            return httpx.Response(404)
        if p == "/finish_weight_update":
            return httpx.Response(501)
        if p == "/update_weight_version":
            return httpx.Response(200, json={"success": True, "new_version": json.loads(req.content)["new_version"]})
        if p == "/weight_info":
            return httpx.Response(200, json={"weight_version": "7"})
        if p == "/collective_rpc":
            return httpx.Response(200, json={"results": [{"ok": True}]})
        raise AssertionError(req.url)

    monkeypatch.setattr("miles.backends.vllm_utils.vllm_api_client.asyncio.sleep", AsyncMock())
    reqs = _patch_http(monkeypatch, _handler)
    assert await probe_server_healthy(SERVER_URL, api_key="sec", engine_type="sglang") is True
    assert await probe_server_healthy(SERVER_URL, api_key=None, engine_type="vllm") is True
    assert reqs[0].headers["Authorization"] == "Bearer sec" and "Authorization" not in reqs[1].headers

    # Normal routes use api_key; admin/dev routes prefer admin_api_key.
    await vllm_client.get_server_info()
    await vllm_client.pause_generation("retract")
    assert reqs[-3].headers["Authorization"] == "Bearer k"
    assert reqs[-2].headers["Authorization"] == "Bearer k"
    assert reqs[-1].headers["Authorization"] == "Bearer adm"

    client = VllmApiClient(SERVER_URL)
    info = await client.get_server_info()
    assert WorkerType.from_server_info(info) == WorkerType.REGULAR and info["internal_states"] == [{"world_size": 4}]
    await client.pause_generation("retract")
    await client.continue_generation()
    await client.flush_cache()
    await client.abort_all_requests()
    assert flush_calls == 2
    assert (await client.begin_weight_update())["success"] and (await client.end_weight_update())["success"]
    assert (await client.update_weight_version("7"))["new_version"] == "7" and await client.get_weight_version() == "7"
    assert (
        await client.init_tpu_sync_receiver(
            controller_address="10.0.0.1:5000", job_name="s0", weight_shapes={"a": [4]}, weight_dtypes={"a": "float32"}
        )
    )["success"]
    assert (await client.install_tpu_sync_weights())["success"]
    rpc_body = json.loads([r for r in reqs if r.url.path == "/collective_rpc"][0].content)
    assert rpc_body["method"] == "init_tpu_sync_on_worker" and rpc_body["kwargs"]["weight_dtypes"] == {"a": "float32"}


async def test_vllm_single_turn_generate_tito_and_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    assert load_generate_function("miles.rollout.generate_hub.vllm_single_turn.generate") is vllm_single_turn.generate

    class _Tok:
        encode = staticmethod(lambda text, add_special_tokens=False: [10 + i for i in range(len(text.split()))])
        decode = staticmethod(lambda ids, skip_special_tokens=False: " ".join(f"t{i}" for i in ids))

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=8000,
        router="miles",
        sglang=SimpleNamespace(models=[], common_value=lambda _k: False),
        rollout_max_response_len=64,
        max_seq_len=20,
        vllm_max_model_len=10,
        multimodal_token_space_processing=False,
        debug_rollout_only=False,
        debug_skip_weight_update=False,
        lora_rank=0,
        lora_adapter_path=None,
    )
    captured: list[dict] = []

    async def _fake_post(_url, payload, headers=None):
        captured.append(payload)
        return {
            "prompt_token_ids": [10, 11],
            "usage": {"prompt_tokens": 2, "prompt_tokens_details": {"cached_tokens": 1}},
            "choices": [
                {
                    "finish_reason": "stop",
                    "text": "",
                    "token_ids": [101, 102],
                    "logprobs": {"content": [{"token_id": 101, "logprob": -0.25}, {"token_id": 102, "logprob": -0.5}]},
                    "weight_versions": [{"version": "3", "start": 0, "end": 2}],
                }
            ],
        }

    monkeypatch.setattr(vllm_single_turn, "post", _fake_post)
    state = SimpleNamespace(args=args, tokenizer=_Tok(), processor=None)
    sample = Sample(index=0, prompt="hello world", kv_cache_namespace="train:-:0")
    await vllm_single_turn.generate(
        GenerateFnInput(
            state=state,
            sample=sample,
            sampling_params={"max_new_tokens": 32, "temperature": 0.7, "no_stop_trim": True, "sampling_seed": 7},
            evaluation=False,
        )
    )
    assert captured[0]["sampling_params"] == {
        "logprobs": 1,
        "max_tokens": 8,
        "temperature": 0.7,
        "include_stop_str_in_output": True,
        "seed": 7,
    }
    assert captured[0]["cache_salt"] == "train:-:0" and sample.tokens == [10, 11, 101, 102]
    assert (
        sample.response == "t101 t102"
        and sample.rollout_log_probs == [-0.25, -0.5]
        and sample.oldest_weight_version == 3
    )
    sample.validate()
    assert_samples_weight_version_sane(args, [sample])

    monkeypatch.setattr(
        vllm_single_turn,
        "post",
        AsyncMock(return_value={"choices": [{"finish_reason": "stop", "token_ids": [5], "logprobs": None}]}),
    )
    with pytest.raises(ValueError, match="invalid logprobs"):
        await vllm_single_turn.generate(
            GenerateFnInput(state=state, sample=Sample(index=1, prompt="hi"), sampling_params={}, evaluation=False)
        )


async def test_vllm_single_turn_partial_rollout_resume_and_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Tok:
        encode = staticmethod(lambda text, add_special_tokens=False: [10 + i for i in range(len(text.split()))])
        decode = staticmethod(lambda ids, skip_special_tokens=False: " ".join(f"t{i}" for i in ids))

    args = Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=8000,
        router="miles",
        sglang=SimpleNamespace(models=[], common_value=lambda _k: False),
        rollout_max_response_len=6,
        max_seq_len=None,
        vllm_max_model_len=20,
        multimodal_token_space_processing=False,
        debug_rollout_only=False,
        debug_skip_weight_update=False,
        lora_rank=0,
        lora_adapter_path=None,
    )
    responses = [
        {
            "prompt_token_ids": [10, 11],
            "usage": {"prompt_tokens": 2},
            "choices": [
                {
                    "finish_reason": "abort",
                    "text": "part1 ",
                    "token_ids": [101, 102],
                    "logprobs": {"content": [{"token_id": 101, "logprob": -0.25}, {"token_id": 102, "logprob": -0.5}]},
                    "weight_versions": [{"version": "1", "start": 0, "end": 2}],
                }
            ],
        },
        {
            "prompt_token_ids": [10, 11, 101, 102],
            "usage": {"prompt_tokens": 4},
            "choices": [
                {
                    "finish_reason": "stop",
                    "text": "part2",
                    "token_ids": [103, 104],
                    "logprobs": {"content": [{"token_id": 103, "logprob": -0.1}, {"token_id": 104, "logprob": -0.2}]},
                    "weight_versions": [{"version": "2", "start": 0, "end": 2}],
                }
            ],
        },
    ]
    captured: list[dict] = []

    async def _fake_post(_url, payload, headers=None):
        captured.append(payload)
        return responses[len(captured) - 1]

    monkeypatch.setattr(vllm_single_turn, "post", _fake_post)
    state = SimpleNamespace(args=args, tokenizer=_Tok(), processor=None)
    sample = Sample(index=0, prompt="hello world")
    caller_sp = {"max_new_tokens": 6, "temperature": 0.7}

    await vllm_single_turn.generate(
        GenerateFnInput(state=state, sample=sample, sampling_params=caller_sp, evaluation=False)
    )
    assert sample.status == Sample.Status.ABORTED and sample.response_length == 2
    assert captured[0]["token_ids"] == [10, 11] and captured[0]["sampling_params"]["max_tokens"] == 6

    await vllm_single_turn.generate(
        GenerateFnInput(state=state, sample=sample, sampling_params=caller_sp, evaluation=False)
    )
    assert caller_sp == {"max_new_tokens": 6, "temperature": 0.7}
    assert captured[1]["token_ids"] == [10, 11, 101, 102]
    assert captured[1]["sampling_params"]["max_tokens"] == 4
    assert sample.status == Sample.Status.COMPLETED
    assert sample.tokens == [10, 11, 101, 102, 103, 104]
    assert sample.response == "part1 part2" and sample.response_length == 4
    assert sample.rollout_log_probs == [-0.25, -0.5, -0.1, -0.2]
    sample.validate()
    assert_samples_weight_version_sane(args, [sample])

    exhausted = Sample(
        index=1,
        prompt="hello world",
        tokens=[10, 11, 101, 102, 103, 104],
        response="part1 part2",
        response_length=4,
        status=Sample.Status.ABORTED,
    )
    tight_sp = {"max_new_tokens": 4}
    await vllm_single_turn.generate(
        GenerateFnInput(state=state, sample=exhausted, sampling_params=tight_sp, evaluation=False)
    )
    assert exhausted.status == Sample.Status.TRUNCATED
    assert len(captured) == 2 and tight_sp == {"max_new_tokens": 4}


def test_receiver_sharding_and_install_weights() -> None:
    assert compute_receiver_sharding("model.norm.weight", [1024], tp_rank=2, tp_size=4).mesh_shape == [1]
    assert compute_receiver_sharding("model.embed_tokens.weight", [1024, 64], tp_rank=2, tp_size=4).mesh_shape == [
        1,
        1,
    ]
    s_o = compute_receiver_sharding("model.layers.0.self_attn.o_proj.weight", [1024, 2048], tp_rank=2, tp_size=4)
    assert s_o.local_shape == [1024, 512] and s_o.sharding_spec == ["", "tp"] and s_o.global_shard_indices == [2]
    s_q = compute_receiver_sharding("model.layers.0.self_attn.q_proj.weight", [1024, 1024], tp_rank=3, tp_size=4)
    assert s_q.local_shape == [256, 1024] and s_q.sharding_spec == ["tp", ""]
    with pytest.raises(ValueError, match="not divisible"):
        compute_receiver_sharding("model.layers.0.self_attn.o_proj.weight", [1024, 10], tp_rank=0, tp_size=4)

    def _lin(shape, flipped=False):
        m = torch.nn.Module()
        m.weight = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
        setattr(m, WEIGHT_FLIPPED_ATTR, flipped)
        return m

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    model.model.embed_tokens = _lin((8, 4))
    model.model.embed_tokens.shard_indices = SimpleNamespace(org_vocab_start_index=4, org_vocab_end_index=8)
    layer = torch.nn.Module()
    layer.self_attn, layer.mlp = torch.nn.Module(), torch.nn.Module()
    layer.self_attn.qkv_proj, layer.self_attn.o_proj = _lin((4, 6), flipped=True), _lin((2, 4), flipped=True)
    layer.mlp.gate_up_proj = _lin((6, 4), flipped=False)
    model.model.layers = torch.nn.ModuleList([layer])
    model.lm_head = _lin((4, 8), flipped=True)

    q, k, v = [torch.full((2, 4), float(i), dtype=torch.bfloat16) for i in (1, 2, 3)]
    o, gate, up = (
        torch.ones(4, 2, dtype=torch.bfloat16),
        torch.ones(3, 4, dtype=torch.bfloat16),
        torch.full((3, 4), 2.0, dtype=torch.bfloat16),
    )
    embed = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    staging = {
        "model.embed_tokens.weight": embed,
        "model.layers.0.self_attn.q_proj.weight": q,
        "model.layers.0.self_attn.k_proj.weight": k,
        "model.layers.0.self_attn.v_proj.weight": v,
        "model.layers.0.self_attn.o_proj.weight": o,
        "model.layers.0.mlp.gate_proj.weight": gate,
        "model.layers.0.mlp.up_proj.weight": up,
    }
    assert install_weights_into_model(model, staging) == 5
    assert torch.equal(layer.self_attn.qkv_proj.weight, torch.cat([q, k, v], dim=0).t())
    assert torch.equal(layer.mlp.gate_up_proj.weight, torch.cat([gate, up], dim=0))
    assert torch.equal(model.model.embed_tokens.weight[:4], embed[4:8])
    assert torch.equal(model.lm_head.weight, embed.t())
    with pytest.raises(ValueError, match="no matching vLLM parameter"):
        install_weights_into_model(model, {**staging, "unexpected.weight": torch.ones(2, 2, dtype=torch.bfloat16)})


def test_worker_extension_init_install_cleanup_and_reset_encoder_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _FakeWorkerTpuSyncEnv(on_h2d_fill=2.5)
    env.install(monkeypatch)
    monkeypatch.setattr(tpu_sync_worker_extension, "_get_tp_rank_and_size", lambda: (1, 4))
    monkeypatch.setattr(tpu_sync_worker_extension, "_resolve_bind_ip", lambda _addr: "10.0.0.9")

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 2, bias=False, dtype=torch.bfloat16)
            self.norm = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))

    worker = VllmTpuSyncWorkerExtension()
    worker.model_runner = SimpleNamespace(model=_Model())
    res = worker.init_tpu_sync_on_worker(
        "10.0.0.1:40000",
        "sampler0_g1",
        {"proj.weight": [8, 4], "norm": [4]},
        weight_dtypes={"proj.weight": "float16", "norm": "float32"},
    )
    assert res == {"job_name": "sampler0_g1", "tp_rank": 1, "tp_size": 4, "num_tensors": 2}
    assert (
        worker._tpu_sync_buffers["proj.weight"].dtype is torch.float16
        and worker._tpu_sync_buffers["norm"].dtype is torch.float32
    )
    assert worker.install_tpu_sync_weights() == {"updated": 2, "tp_rank": 1}
    assert torch.all(worker.model_runner.model.proj.weight == 2.5)

    env.fail_on_register = RuntimeError("ctrl down")
    with pytest.raises(RuntimeError, match="ctrl down"):
        worker.init_tpu_sync_on_worker("10.0.0.1:40000", "sampler0_g2", {"norm": [4]})
    assert env.synchronizers[0].shutdown_count == 1 and env.synchronizers[1].shutdown_count == 1
    assert worker._tpu_sync_ws is None and worker._tpu_sync_buffers is None

    worker.reset_encoder_cache()
    called: list[bool] = []
    worker.model_runner.reset_encoder_cache = lambda: called.append(True)
    worker.reset_encoder_cache()
    assert called == [True]


def _dummy_target(x: int) -> int:
    return x + 1


def test_launch_server_subhost_patch_wrapper_and_cmd(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int, int, int]] = []
    fake_worker = types.ModuleType("vllm_torchtpu.worker.tpu_worker")
    fake_worker._configure_tpu_process_env = lambda r, lr, ws, lws: calls.append((r, lr, ws, lws))
    for k, m in [
        ("vllm_torchtpu", types.ModuleType("vllm_torchtpu")),
        ("vllm_torchtpu.worker", types.ModuleType("vllm_torchtpu.worker")),
        ("vllm_torchtpu.worker.tpu_worker", fake_worker),
    ]:
        monkeypatch.setitem(sys.modules, k, m)
    for key in GKE_WEBHOOK_ENV_VARS:
        monkeypatch.setenv(key, "pod")
    monkeypatch.setenv(SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR, "2")
    monkeypatch.setenv(SUBHOST_PORT_BASE_ENV_VAR, "21040")
    monkeypatch.setattr(launch_server.os, "makedirs", lambda *_a, **_kw: None)

    assert patch_vllm_tpu_worker_env() is True and patch_vllm_tpu_worker_env() is True
    devs, ports = [], []
    for rank, passed_lr in ((0, 0), (1, 1), (2, 2), (3, 5)):
        fake_worker._configure_tpu_process_env(rank, passed_lr, 4, 8)
        devs.append(os.environ["TPU_VISIBLE_DEVICES"])
        ports.append((os.environ["MEGASCALE_PORT"], os.environ["MEGASCALE_DEBUG_PORT"]))
    assert devs == ["2", "3", "4", "5"] and ports == [
        ("21040", "21041"),
        ("21042", "21043"),
        ("21044", "21045"),
        ("21046", "21047"),
    ]
    assert "MEGASCALE_NUM_SLICES" not in os.environ and os.environ["TPU_LOG_DIR"] == "/tmp/tpu_logs/rank_5"

    restored = pickle.loads(pickle.dumps(PickleableProcessWrapper(_dummy_target)))
    monkeypatch.setattr(launch_server, "install_subhost_process_patch", lambda: None)
    monkeypatch.setattr(launch_server, "patch_vllm_tpu_worker_env", lambda: True)
    assert restored(41) == 42
    monkeypatch.setattr(multiprocessing.process.BaseProcess, "__init__", multiprocessing.process.BaseProcess.__init__)
    monkeypatch.setattr(launch_server, "_orig_base_process_init", None)
    install_subhost_process_patch()
    assert isinstance(multiprocessing.Process(target=_dummy_target, args=(1,))._target, PickleableProcessWrapper)

    cmd = shlex.split(
        compute_vllm_launch_cmd(
            Namespace(vllm_gpu_memory_utilization=0.8, vllm_max_model_len=2048, vllm_max_num_seqs=32),
            interpreter_prefix=["python3"],
            model_path="/m",
            tp_size=4,
            host="[::1]",
            port=8123,
            random_seed=7,
        )
    )
    assert cmd[:4] == ["python3", "-m", "miles.backends.vllm_utils.launch_server", "/m"]
    assert (
        cmd[cmd.index("--host") + 1] == "::1"
        and cmd[cmd.index("--logprobs-mode") + 1] == "processed_logprobs"
        and "--enable-scale-out" in cmd
    )


def test_sglang_constants_and_fallback_server_args(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sglang_constants.GPU_MEMORY_TYPE_WEIGHTS == "weights"
    assert sglang_constants.GPU_MEMORY_TYPE_KV_CACHE == "kv_cache"
    assert sglang_constants.GPU_MEMORY_TYPE_CUDA_GRAPH == "cuda_graph"

    monkeypatch.setattr(sglang_arguments, "ServerArgs", None)
    parser = argparse.ArgumentParser()
    sglang_arguments._add_prefixed_server_args(
        parser, flag_prefix="sglang", dest_prefix="sglang_", skipped_args=[], inherit=False
    )
    parsed = parser.parse_args(["--sglang-api-key", "k1", "--sglang-admin-api-key", "adm1", "--sglang-tp-size", "4"])
    assert (parsed.sglang_api_key, parsed.sglang_admin_api_key, parsed.sglang_tp_size) == ("k1", "adm1", 4)
    defaults = parser.parse_args([])
    assert (defaults.sglang_api_key, defaults.sglang_admin_api_key) == (None, None)

    assert template.Tool is deepseek.Tool
    monkeypatch.setattr(output_store_config, "ServerArgs", None)
    assert output_store_config._sglang_has_output_store() is False
    monkeypatch.setattr(dumper_utils, "DumperConfig", None)
    assert dumper_utils._get_phase_override_configs(
        Namespace(dumper_enable=False, dumper_inference=None), dumper_utils.DumperPhase.INFERENCE
    ) == {"enable": False}


async def test_server_cell_and_inference_spec_vllm_wiring(monkeypatch: pytest.MonkeyPatch) -> None:
    info = SimpleNamespace(
        cell_id="inference-engine-0-0-0",
        worker_names=["inference-engine-0-0-0-0"],
        workers_hash="h0",
        meta={
            "model_id": "default",
            "worker_type": "regular",
            "num_gpus_per_engine": 4,
            "gpu_offset": 0,
            "sglang_api_key": "k-norm",
            "sglang_admin_api_key": "k-admin",
            "needs_offload": False,
            "update_weights": True,
            "health_check_timeout_seconds": 20.0,
            "engine_type": "vllm",
        },
    )
    meta = _compute_server_cell_meta_from_info(info)
    assert isinstance(meta, ServerCellMetadata)
    assert (meta.engine_type, meta.sglang_api_key, meta.sglang_admin_api_key) == ("vllm", "k-norm", "k-admin")

    cell = ServerCell(
        args=Namespace(env_report_interval_seconds=3600.0, ft_components=[]),
        meta=meta,
        router_api_client=None,
        provider=None,
    )
    try:
        client = cell._build_api_client(SERVER_URL)
        assert isinstance(client, VllmApiClient)
        assert (client.api_key, client.admin_api_key) == ("k-norm", "k-admin")
    finally:
        await cell.dispose()

    monkeypatch.setattr(
        platforms.current_platform,
        "noset_visible_devices_env_vars",
        {"RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS": "1"},
        raising=False,
    )
    envs = compute_inference_engine_env_vars(
        Namespace(rollout_engine="vllm"), tp_size=4, pp_size=1, health_check_timeout_seconds=20
    )
    assert envs == {"RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS": "1", "VLLM_SERVER_DEV_MODE": "1"}


def test_vllm_rollout_cli_args_and_transfer_mode_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = argparse.ArgumentParser()
    RolloutRelatedConfig.add_arguments(parser)
    parsed = parser.parse_args(
        [
            "--rollout-engine",
            "vllm",
            "--vllm-max-model-len",
            "2048",
            "--vllm-gpu-memory-utilization",
            "0.7",
            "--vllm-max-num-seqs",
            "64",
            "--update-weight-transfer-mode",
            "tpu-sync",
            "--update-weight-disk-reload-wave",
            "2",
        ]
    )
    assert (
        parsed.rollout_engine,
        parsed.vllm_max_model_len,
        parsed.vllm_gpu_memory_utilization,
        parsed.vllm_max_num_seqs,
        parsed.update_weight_transfer_mode,
        parsed.update_weight_disk_reload_wave,
    ) == ("vllm", 2048, 0.7, 64, "tpu-sync", 2)

    args = Namespace(
        custom_config_path=None,
        length_penalty_coeff=0.0,
        length_penalty_min_tokens=1,
        rollout_engine="vllm",
        router=RouterKind.SGLANG,
        custom_generate_function_path=None,
        update_weight_transfer_mode="tpu-sync",
        debug_rollout_only=False,
        colocate=False,
    )
    monkeypatch.setattr(platforms.current_platform, "weight_transfer_modes", None, raising=False)
    with pytest.raises(ValueError, match="not supported"):
        miles_validate_args(args)
    assert args.router is RouterKind.MILES
    assert args.custom_generate_function_path == _VLLM_GENERATE_FUNCTION_PATH


@pytest.mark.parametrize(
    ("extra_argv", "exc_type", "match"),
    [
        (["--train-backend", "torchtitan", "--seq-length", "2048"], AssertionError, "FSDP trainer only"),
        (["--rollout-engine", "sglang"], AssertionError, "--rollout-engine vllm"),
        (["--colocate"], ValueError, "not supported"),
        (["--prefill-num-servers", "1"], AssertionError, "prefill/decode"),
        (["--lora-rank", "8"], AssertionError, "LoRA"),
        (["--use-tis"], ValueError, "--use-tis"),
    ],
)
def test_tpu_sync_startup_validation_rejects_unsupported_combinations(
    monkeypatch: pytest.MonkeyPatch, extra_argv: list[str], exc_type: type[Exception], match: str
) -> None:
    monkeypatch.setattr(platforms.current_platform, "weight_transfer_modes", frozenset({"ici", "tpu-sync"}))
    monkeypatch.setattr(platforms.current_platform, "dynamic_shapes", False)
    monkeypatch.setattr(platforms.current_platform, "device_type", "tpu")
    monkeypatch.setattr(
        arguments_mod,
        "load_hf_config",
        lambda *_a, **_kw: SimpleNamespace(num_hidden_layers=28, get_text_config=lambda: SimpleNamespace()),
    )

    base_argv = [
        "train.py",
        "--hf-checkpoint",
        "/fake/Qwen3-0.6B",
        "--prompt-data",
        "/fake/train.parquet",
        "--rollout-engine",
        "vllm",
        "--rollout-num-gpus",
        "4",
        "--rollout-num-gpus-per-engine",
        "4",
        "--update-weight-transfer-mode",
        "tpu-sync",
        "--train-backend",
        "fsdp",
        "--distributed-backend",
        "tpu_dist",
        "--num-rollout",
        "2",
        "--rollout-batch-size",
        "8",
        "--n-samples-per-prompt",
        "4",
        "--rollout-max-response-len",
        "1024",
        "--global-batch-size",
        "32",
        "--advantage-estimator",
        "grpo",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "2048",
        "--actor-num-nodes",
        "1",
        "--actor-num-gpus-per-node",
        "4",
        "--num-gpus-per-node",
        "8",
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    parsed, _ = parse_args_and_get_parser()
    assert parsed.update_weight_transfer_mode == "tpu-sync" and parsed.rollout_engine == "vllm"

    monkeypatch.setattr(sys, "argv", [*base_argv, *extra_argv])
    with pytest.raises(exc_type, match=match):
        parse_args_and_get_parser()
