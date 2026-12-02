"""CPU unit tests for FSDP TPU support: 4D packed mask, static padding, FSDP2 premove, PaddedRows, local export."""

from __future__ import annotations

import gc
import sys
import weakref
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor, Replicate, Shard
from transformers import Qwen3Config, Qwen3ForCausalLM

from miles import platforms
from miles.backends.fsdp_utils import actor as actor_module
from miles.backends.fsdp_utils import hf_weight_iterator as iterator_module
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.fsdp_utils.arguments import FSDPArgs, parse_fsdp_cli
from miles.backends.training_utils.loss.hub.response_layout import PackedSlices, PaddedRows
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement

_CPU = torch.device("cpu")


def _fake_platform(device_type: str, *, device: torch.device = _CPU) -> platforms.Platform:
    is_cuda = device_type == "cuda"
    target_device_type = device_type

    class _FakePlatform(platforms.Platform):
        device_type = target_device_type
        default_attn_implementation = "flash_attention_2" if is_cuda else "sdpa"
        supports_pin_memory = is_cuda
        gradient_checkpointing_use_reentrant = None if is_cuda else False
        supports_cross_device_data_swap = is_cuda
        spmd_subgroup_creation = not is_cuda
        premul_sum_reduce = is_cuda
        dynamic_shapes = is_cuda

        def current_device(self) -> torch.device:
            return device

    return _FakePlatform()


class _FakeDTensor(DTensor):
    @staticmethod
    def __new__(cls, local_tensor: torch.Tensor, global_shape: tuple[int, ...], mesh, placements):
        t = torch.Tensor._make_subclass(cls, torch.empty(global_shape, dtype=local_tensor.dtype), require_grad=False)
        t._fake_local, t._fake_mesh, t._fake_placements = local_tensor, mesh, tuple(placements)
        return t

    @property
    def device_mesh(self):
        return self._fake_mesh

    @property
    def placements(self):
        return self._fake_placements

    def to_local(self):
        return self._fake_local


class _FakeMesh:
    def __init__(self, shape: tuple[int, ...], local_rank: int = 0):
        self._shape, self._local_rank = shape, local_rank

    @property
    def ndim(self) -> int:
        return len(self._shape)

    def size(self, dim: int = 0) -> int:
        return self._shape[dim]

    def get_local_rank(self, mesh_dim: int = 0) -> int:
        return self._local_rank


def test_packed_causal_mask_and_qwen3_sdpa_zero_leakage() -> None:
    mask = actor_module.build_packed_causal_mask(
        (0, 3, 5, 8), num_documents=2, seq_len=8, dtype=torch.bfloat16, device=_CPU
    )
    probs = torch.softmax((torch.randn(1, 2, 8, 8, dtype=torch.bfloat16) + mask).float(), dim=-1)
    assert mask.shape == (1, 1, 8, 8) and torch.isfinite(probs).all()
    assert (probs[:, :, :3, 3:] == 0).all() and (probs[:, :, 3:5, :3] == 0).all()
    assert all(probs[0, 0, p, p].item() == pytest.approx(1.0) for p in range(5, 8))
    with pytest.raises(ValueError, match="exceeds mask sequence length"):
        actor_module.build_packed_causal_mask((0, 3, 6), num_documents=2, seq_len=5, dtype=torch.float32, device=_CPU)

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attn_implementation="sdpa",
    )
    model = Qwen3ForCausalLM(cfg).train()
    doc0, doc1_a, doc1_b = (
        torch.tensor([[1, 2, 3, 4, 5]]),
        torch.tensor([[10, 11, 12, 13]]),
        torch.tensor([[25, 26, 27, 28]]),
    )
    pad = torch.zeros((1, 7), dtype=torch.long)
    pos = torch.cat([torch.arange(5), torch.arange(4), torch.zeros(7, dtype=torch.long)]).unsqueeze(0)
    m16 = actor_module.build_packed_causal_mask(
        (0, 5, 9, 16), num_documents=2, seq_len=16, dtype=torch.float32, device=_CPU
    )
    with torch.no_grad():
        out_a = model(
            input_ids=torch.cat([doc0, doc1_a, pad], dim=1), position_ids=pos, attention_mask=m16, use_cache=False
        ).logits
        out_b = model(
            input_ids=torch.cat([doc0, doc1_b, pad], dim=1), position_ids=pos, attention_mask=m16, use_cache=False
        ).logits
        out_doc0 = model(input_ids=doc0, position_ids=torch.arange(5).unsqueeze(0), use_cache=False).logits
        out_doc1 = model(input_ids=doc1_a, position_ids=torch.arange(4).unsqueeze(0), use_cache=False).logits
    assert torch.equal(out_a[:, :5], out_b[:, :5])
    torch.testing.assert_close(out_a[:, :5], out_doc0, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_a[:, 5:9], out_doc1, atol=1e-5, rtol=1e-5)
    logits = model(
        input_ids=torch.cat([doc0, doc1_a, pad], dim=1), position_ids=pos, attention_mask=m16, use_cache=False
    ).logits
    logits[:, :9].sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_static_seq_len_padding_and_sdpa_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "argv", ["prog"])
    monkeypatch.setattr(platforms, "current_platform", _fake_platform("cuda"))
    assert FSDPArgs().attn_implementation == "flash_attention_2"
    assert (
        actor_module.resolve_static_seq_len(Namespace(max_tokens_per_gpu=1000, data_pad_size_multiplier=128)) is None
    )

    monkeypatch.setattr(platforms, "current_platform", _fake_platform("tpu"))
    assert parse_fsdp_cli().attn_implementation == "sdpa"
    assert (
        actor_module.resolve_static_seq_len(Namespace(max_tokens_per_gpu=1000, data_pad_size_multiplier=128)) == 1024
    )
    with pytest.raises(ValueError, match="requires --max-tokens-per-gpu"):
        actor_module.resolve_static_seq_len(Namespace(max_tokens_per_gpu=None, data_pad_size_multiplier=128))

    pad_t, pad_p = actor_module.pad_packed_inputs(torch.tensor([[1, 2, 3]]), torch.tensor([[0, 1, 2]]), target_len=5)
    assert pad_t.tolist() == [[1, 2, 3, 0, 0]] and pad_p.tolist() == [[0, 1, 2, 0, 0]]
    with pytest.raises(ValueError, match="exceeds static padded length 2"):
        actor_module.pad_packed_inputs(torch.tensor([[1, 2, 3]]), torch.tensor([[0, 1, 2]]), target_len=2)


def test_apply_fsdp2_tpu_knobs_and_incremental_premove_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeFSDP(FSDPModule):
        def __new__(cls, *a, **kw):
            return object.__new__(cls)

    class _Block(torch.nn.Module, _FakeFSDP):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 4, bias=False)
            self.force_sum: list[bool] = []

        def set_force_sum_reduction_for_comms(self, enable: bool) -> None:
            self.force_sum.append(enable)

    class _Model(torch.nn.Module, _FakeFSDP):
        _no_split_modules = ["_Block"]

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=True)
            self.emb = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8, bias=False)
            self.head.weight = self.emb.weight
            shared_buf = torch.ones(2)
            self.register_buffer("buf_a", shared_buf)
            self.register_buffer("buf_b", shared_buf)
            self.b0, self.b1 = _Block(), _Block()
            self.force_sum: list[bool] = []

        def set_force_sum_reduction_for_comms(self, enable: bool) -> None:
            self.force_sum.append(enable)

    model = _Model()
    snapshots, captured_kw, b0_ref, b0_freed = [], [], None, False

    def fake_fully_shard(mod, **kw):
        nonlocal b0_ref, b0_freed
        captured_kw.append(kw)
        tag = "root" if mod is model else ("b0" if mod is model.b0 else "b1")
        if tag == "b1":
            gc.collect()
            b0_freed = b0_ref is not None and b0_ref() is None
        snapshots.append(
            (tag, model.b0.linear.weight.device.type, model.b1.linear.weight.device.type, model.emb.weight.device.type)
        )
        if mod is not model:
            if tag == "b0":
                b0_ref = weakref.ref(mod.linear.weight)
            mod.linear.weight = torch.nn.Parameter(torch.zeros(4, 4))

    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(platforms, "current_platform", _fake_platform("tpu", device=torch.device("meta")))
    monkeypatch.setattr("torch.distributed.fsdp.fully_shard", fake_fully_shard)
    actor_module.apply_fsdp2(model, cpu_offload=True, args=SimpleNamespace(backend=SimpleNamespace(fp16=False)))

    assert snapshots == [("b0", "meta", "cpu", "cpu"), ("b1", "cpu", "meta", "cpu"), ("root", "cpu", "cpu", "meta")]
    assert b0_freed is True
    assert all(kw["offload_policy"].pin_memory is False for kw in captured_kw)
    assert model.force_sum == [True] and model.b0.force_sum == [True]
    assert model.head.weight is model.emb.weight and model.emb.weight.device.type == "meta"
    assert model.buf_a is model.buf_b and model.buf_a.device.type == "meta"

    # On CUDA (supports_cross_device_data_swap=True), apply_fsdp2 skips premove and never touches current_device().
    cuda_model = _Model()
    cuda_sharded: list[torch.nn.Module] = []

    class _CudaNoDeviceProbe(platforms.Platform):
        def current_device(self) -> torch.device:
            raise AssertionError("CUDA apply_fsdp2 must not probe current_device()")

    monkeypatch.setattr(platforms, "current_platform", _CudaNoDeviceProbe())
    monkeypatch.setattr("torch.distributed.fsdp.fully_shard", lambda mod, **kw: cuda_sharded.append(mod))
    actor_module.apply_fsdp2(cuda_model, cpu_offload=True, args=SimpleNamespace(backend=SimpleNamespace(fp16=False)))
    assert cuda_sharded == [cuda_model.b0, cuda_model.b1, cuda_model]
    assert cuda_model.b0.linear.weight.device.type == "cpu"
    assert cuda_model.force_sum == [] and cuda_model.b0.force_sum == []

    # _rebind_buffers_to_device runs under no_grad and copies shared buffers only once.
    buf_model = torch.nn.Module()
    shared = torch.ones(2, requires_grad=True)
    buf_model.register_buffer("a", shared)
    buf_model.register_buffer("b", shared)
    to_calls = 0
    orig_to = torch.Tensor.to

    def _counting_to(self, *args, **kwargs):
        nonlocal to_calls
        if self is shared:
            to_calls += 1
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _counting_to)
    actor_module._rebind_buffers_to_device(buf_model, torch.device("meta"))
    assert to_calls == 1
    assert buf_model.a is buf_model.b and buf_model.a.device.type == "meta" and buf_model.a.grad_fn is None


def test_fsdp_4d_mask_forward_matches_packed_slices_with_padded_rows(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(platforms, "current_platform", _fake_platform("tpu"))
    created_pg = not dist.is_initialized()
    if created_pg:
        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'pg'}", rank=0, world_size=1)
    try:
        t = GroupInfo(rank=0, size=1, group=dist.group.WORLD)
        set_parallel_state(ParallelState(intra_dp=t, intra_dp_cp=t, cp=t, tp=t, pp=t, ep=t, etp=t, indep_dp=t))
        torch.manual_seed(7)
        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            attn_implementation="sdpa",
        )
        model = Qwen3ForCausalLM(cfg).eval()
        actor = object.__new__(actor_module.FSDPTrainRayActor)
        actor.arch_adapter, actor._uses_4d_packed_mask, actor._static_seq_len, actor._packed_mask_dtype = (
            resolve_arch_adapter(cfg),
            True,
            16,
            torch.float32,
        )
        s0, s1 = torch.tensor([1, 2, 3, 4, 5]), torch.tensor([6, 7, 8, 9])
        batch = {
            "tokens": torch.cat([s0, s1]).unsqueeze(0),
            "position_ids": torch.cat([torch.arange(5), torch.arange(4)]).unsqueeze(0),
            "cu_seqlens": torch.tensor((0, 5, 9), dtype=torch.int32),
            "cu_seqlens_host": (0, 5, 9),
            "max_seqlen": 5,
            "unconcat_tokens": [s0, s1],
            "total_lengths": [5, 4],
            "response_lengths": [2, 2],
            "loss_masks": [torch.ones(2, dtype=torch.int), torch.ones(2, dtype=torch.int)],
        }
        model_args = actor._get_model_inputs_args(batch)
        assert "cu_seq_lens_q" not in model_args and model_args["attention_mask"].shape == (1, 1, 16, 16)
        with torch.no_grad():
            logits = model(**model_args).logits
        fsdp_args = Namespace(
            train_backend="fsdp",
            loss_type="policy_loss",
            qkv_format="thd",
            rollout_temperature=1.0,
            entropy_coef=0.0,
            log_probs_backend="torch",
            log_probs_chunk_size=32,
            allgather_cp=False,
            true_on_policy_mode=False,
            vocab_size=32,
            debug_unified_grad_fused_logprob=False,
        )
        (padded_out,) = PaddedRows.finish_forward_pass(
            [
                PaddedRows.build(fsdp_args, batch, logits).forward_log_probs(
                    logits, with_entropy=True, use_sampling_mask=False
                )
            ]
        )
        packed_out = PackedSlices.build(fsdp_args, batch, logits[:, :9]).forward_log_probs(
            logits[:, :9], with_entropy=True, use_sampling_mask=False
        )
        for key in ("log_probs", "entropy"):
            for got, want in zip(padded_out[key], packed_out[key], strict=True):
                torch.testing.assert_close(got.reshape(-1), want.reshape(-1), rtol=1e-5, atol=1e-5)
    finally:
        if created_pg and dist.is_initialized():
            dist.destroy_process_group()


def test_iter_local_weights_sharded_views_and_tied_lm_head(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(platforms, "current_platform", _fake_platform("tpu"))
    mesh4 = _FakeMesh((4,), local_rank=2)
    backing = torch.arange(32, dtype=torch.bfloat16).reshape(8, 4)
    sharded_2d = _FakeDTensor(backing[2:4], (8, 4), mesh4, (Shard(0),))
    sharded_1d = _FakeDTensor(torch.ones(2), (8,), mesh4, (Shard(0),))
    uneven_2d = _FakeDTensor(torch.ones(2, 4), (7, 4), mesh4, (Shard(0),))
    hsdp_2d = _FakeDTensor(torch.ones(2, 4), (8, 4), _FakeMesh((2, 4), 1), (Replicate(), Shard(0)))
    tied = torch.randn(4, 4, dtype=torch.bfloat16)
    state = {
        "a_2d": sharded_2d,
        "b_1d": sharded_1d,
        "c_uneven": uneven_2d,
        "d_hsdp": hsdp_2d,
        "e_tied1": tied,
        "f_tied2": tied,
        "g_detached_slice": backing[:2].detach(),
    }
    full_map = {id(sharded_1d): torch.arange(8.0), id(uneven_2d): torch.ones(7, 4), id(hsdp_2d): torch.ones(8, 4)}
    gathered: list[int] = []

    def _build_it(sd, *, tie=False, sync_dtypes=None):
        m = SimpleNamespace(config=SimpleNamespace(model_type="qwen3", tie_word_embeddings=tie), state_dict=lambda: sd)
        if sync_dtypes is not None:
            m._fsdp_sync_dtypes = sync_dtypes
        return iterator_module.FSDPHfWeightIterator.build(
            Namespace(update_weight_buffer_size=1 << 30),
            m,
            required_placement=WeightUpdatePlacement(gather_pp=True),
            model_name="qwen3forcausallm",
            quantization_config=None,
        )

    it = _build_it(state, sync_dtypes={k: torch.bfloat16 for k in state})
    with patch.object(
        iterator_module,
        "gather_full_param",
        side_effect=lambda p, **_: (gathered.append(id(p)), full_map.get(id(p), p))[1],
    ):
        results = list(it.iter_local_weights())
    assert id(sharded_2d) not in gathered and {id(sharded_1d), id(uneven_2d), id(hsdp_2d)} <= set(gathered)
    by_name = {n: (t, blk) for n, t, blk in results}
    assert by_name["a_2d"][1] == (4, 2) and all(by_name[k][1] is None for k in state if k != "a_2d")
    for n, t, _ in results:
        assert t.dtype is torch.bfloat16 and not t.requires_grad, n

    emb = _FakeDTensor(backing[:2].clone(), (8, 4), mesh4, (Shard(0),))
    head_alias = _FakeDTensor(emb.to_local(), (8, 4), mesh4, (Shard(0),))
    assert [
        n
        for n, _, _ in _build_it(
            {"model.embed_tokens.weight": emb, "lm_head.weight": head_alias}, tie=True
        ).iter_local_weights()
    ] == ["model.embed_tokens.weight"]
    assert [
        n
        for n, _, _ in _build_it(
            {"model.embed_tokens.weight": emb, "lm_head.weight": head_alias}, tie=False
        ).iter_local_weights()
    ] == ["lm_head.weight", "model.embed_tokens.weight"]
    assert [
        n
        for n, _, _ in _build_it(
            {"model.embed_tokens.weight": emb, "lm_head.weight": head_alias},
            tie=True,
            sync_dtypes={"model.embed_tokens.weight": torch.bfloat16, "lm_head.weight": torch.float32},
        ).iter_local_weights()
    ] == ["lm_head.weight", "model.embed_tokens.weight"]
