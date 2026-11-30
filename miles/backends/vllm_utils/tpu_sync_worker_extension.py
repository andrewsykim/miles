"""vLLM worker extension for receiving trainer weights over tpu-sync (Raiden)."""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

logger = logging.getLogger(__name__)

try:
    from vllm_torchtpu.layers.adapter.linear_common import WEIGHT_FLIPPED_ATTR
except ImportError:
    WEIGHT_FLIPPED_ATTR = "_tpu_weight_flipped"

_ROW_PARALLEL_SUFFIXES = (".o_proj.weight", ".down_proj.weight")
_VOCAB_PARALLEL_NAMES = ("model.embed_tokens.weight", "lm_head.weight")
_TIED_LM_HEAD = "lm_head.weight"
_EMBED_TOKENS = "model.embed_tokens.weight"
_FUSED_PROJECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("qkv_proj", ("q_proj", "k_proj", "v_proj")),
    ("gate_up_proj", ("gate_proj", "up_proj")),
)


@dataclass(frozen=True)
class ReceiverSharding:
    local_shape: list[int]
    mesh_shape: list[int]
    sharding_spec: list[str]
    global_shard_indices: list[int] | None


def compute_receiver_sharding(name: str, full_shape: Sequence[int], *, tp_rank: int, tp_size: int) -> ReceiverSharding:
    shape = [int(d) for d in full_shape]
    ndim = len(shape)
    if ndim <= 1 or tp_size <= 1 or name in _VOCAB_PARALLEL_NAMES:
        return ReceiverSharding(list(shape), [1] * ndim, [""] * ndim, [0] if ndim > 0 else None)
    if ndim == 2 and name.endswith(_ROW_PARALLEL_SUFFIXES):
        if shape[1] % tp_size != 0:
            raise ValueError(f"Row-parallel {name!r} shape {shape} not divisible by tp_size={tp_size}")
        return ReceiverSharding([shape[0], shape[1] // tp_size], [1, tp_size], ["", "tp"], [tp_rank])
    if shape[0] % tp_size == 0:
        return ReceiverSharding(
            [shape[0] // tp_size, *shape[1:]], [tp_size] + [1] * (ndim - 1), ["tp"] + [""] * (ndim - 1), [tp_rank]
        )
    return ReceiverSharding(list(shape), [1] * ndim, [""] * ndim, [0])


def _is_flipped(module: torch.nn.Module | None, param: torch.nn.Parameter | None = None) -> bool:
    return any(
        bool(getattr(obj, WEIGHT_FLIPPED_ATTR, False))  # config-access-exempt: vllm-torchtpu flip marker
        for obj in (module, param)
        if obj is not None
    )


def _copy_into_param(target: torch.nn.Parameter, source: torch.Tensor, *, param_name: str) -> None:
    if target.shape != source.shape:
        raise ValueError(f"Shape mismatch installing {param_name!r}: {tuple(source.shape)} vs {tuple(target.shape)}")
    target.data.copy_(source.to(dtype=target.dtype, device=target.device))


def _install_vocab_parallel(
    target: torch.nn.Parameter, source: torch.Tensor, module: torch.nn.Module | None, *, param_name: str
) -> None:
    flipped = _is_flipped(module, target)
    target_rows = target.shape[1] if flipped else target.shape[0]
    shard_indices = getattr(
        module, "shard_indices", None
    )  # config-access-exempt: vLLM VocabParallelEmbedding exposes shard_indices
    if shard_indices is not None:
        rows = source[shard_indices.org_vocab_start_index : shard_indices.org_vocab_end_index]
        assert rows.shape[0] <= target_rows, f"{param_name!r}: {rows.shape[0]} rows > shard {target_rows}"
    elif target_rows == source.shape[0]:
        rows = source
    else:
        raise ValueError(f"{param_name!r} holds {target_rows} rows, got {source.shape[0]}, and has no shard_indices")
    rows = rows.to(dtype=target.dtype, device=target.device)
    if flipped:
        target.data[:, : rows.shape[0]].copy_(rows.t())
    else:
        target.data[: rows.shape[0]].copy_(rows)


@torch.no_grad()
def install_weights_into_model(model: torch.nn.Module, staging_buffers: Mapping[str, torch.Tensor]) -> int:
    """Copy staged HF-named weights into a vLLM model, fusing QKV/gate-up and handling flips/ties."""
    named_params = dict(model.named_parameters())
    named_modules = dict(model.named_modules())

    fused: list[tuple[str, str, list[str]]] = []
    consumed: set[str] = set()
    for packed_name, sub_names in _FUSED_PROJECTIONS:
        marker = f".{sub_names[0]}."
        for key in staging_buffers:
            if marker not in key:
                continue
            prefix, suffix = key.rsplit(marker, 1)
            target_name = f"{prefix}.{packed_name}.{suffix}"
            if target_name not in named_params:
                continue
            member_keys = [f"{prefix}.{sub}.{suffix}" for sub in sub_names]
            missing = [k for k in member_keys if k not in staging_buffers]
            if missing:
                raise ValueError(f"{target_name!r} fuses {member_keys}, missing {missing}")
            fused.append((target_name, f"{prefix}.{packed_name}", member_keys))
            consumed.update(member_keys)

    unmatched = sorted(k for k in staging_buffers if k not in consumed and k not in named_params)
    if _TIED_LM_HEAD in unmatched and _EMBED_TOKENS in named_params:
        unmatched.remove(_TIED_LM_HEAD)
    if unmatched:
        raise ValueError(f"tpu-sync received weights with no matching vLLM parameter: {unmatched}")

    for target_name, parent_name, member_keys in fused:
        target = named_params[target_name]
        cat = torch.cat([staging_buffers[k] for k in member_keys], dim=0)
        if cat.ndim == 2 and _is_flipped(named_modules.get(parent_name), target):
            cat = cat.t().contiguous()
        _copy_into_param(target, cat, param_name=target_name)

    singles = [k for k in staging_buffers if k not in consumed and k in named_params]
    for name in singles:
        target = named_params[name]
        parent = named_modules.get(name.rsplit(".", 1)[0] if "." in name else "")
        buf = staging_buffers[name]
        if name in _VOCAB_PARALLEL_NAMES:
            _install_vocab_parallel(target, buf, parent, param_name=name)
        else:
            if buf.ndim == 2 and _is_flipped(parent, target):
                buf = buf.t().contiguous()
            _copy_into_param(target, buf, param_name=name)
    updated = len(fused) + len(singles)

    # Tied embeddings kept as a separate lm_head tensor: trainer omits lm_head, so embed_tokens fills it.
    if _TIED_LM_HEAD in named_params and _TIED_LM_HEAD not in staging_buffers and _EMBED_TOKENS in staging_buffers:
        lm_head = named_params[_TIED_LM_HEAD]
        embed = named_params.get(_EMBED_TOKENS)
        if embed is None or lm_head.data_ptr() != embed.data_ptr():
            _install_vocab_parallel(
                lm_head, staging_buffers[_EMBED_TOKENS], named_modules.get("lm_head"), param_name=_TIED_LM_HEAD
            )
            updated += 1

    if torch.accelerator.is_available():
        torch.accelerator.synchronize()
    return updated


def _resolve_bind_ip(controller_address: str) -> str:
    host = controller_address.rsplit(":", 1)[0].strip("[]")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((host, 80))
            if ip := sock.getsockname()[0]:
                return ip
    except OSError:
        pass
    return os.environ.get("MILES_HOST_IP") or socket.gethostbyname(socket.gethostname())


def _get_tp_rank_and_size() -> tuple[int, int]:
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

    return int(get_tensor_model_parallel_rank()), int(get_tensor_model_parallel_world_size())


def _resolve_staging_dtype(name: str, weight_dtypes: Mapping[str, Any] | None) -> torch.dtype:
    if weight_dtypes is None:
        return torch.bfloat16
    if name not in weight_dtypes:
        raise ValueError(f"weight_dtypes is missing an entry for {name!r}")
    raw = weight_dtypes[name]
    if isinstance(raw, torch.dtype):
        return raw
    resolved = (
        getattr(torch, raw.removeprefix("torch."), None)  # config-access-exempt: resolve torch.dtype from wire name
        if isinstance(raw, str) and raw
        else None
    )
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f"Unsupported torch dtype {raw!r} for {name!r}")
    return resolved


class VllmTpuSyncWorkerExtension:
    """vLLM worker extension mixin receiving TP-sharded weights via tpu-sync."""

    def start_weight_update(self, *args: Any, **kwargs: Any) -> None:
        return None

    def finish_weight_update(self, *args: Any, **kwargs: Any) -> None:
        return None

    def reset_encoder_cache(self) -> None:
        """Hook EngineCore calls during /pause cache clear; TPUWorker omits it."""
        reset = getattr(
            self.model_runner, "reset_encoder_cache", None
        )  # config-access-exempt: only multimodal runners expose reset_encoder_cache
        if callable(reset):
            reset()

    def init_tpu_sync_on_worker(
        self,
        controller_address: str,
        job_name: str,
        weight_shapes: dict[str, list[int]],
        parallelism: int = 8,
        weight_dtypes: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        from tpu_sync.api.torch.weight_synchronizer import WeightSynchronizer
        from tpu_sync.rpc import raiden_controller, raiden_service_pb2

        model = self.model_runner.model
        tp_rank, tp_size = _get_tp_rank_and_size()
        device = next((p.device for p in model.parameters()), torch.device("cpu"))
        self._shutdown_tpu_sync_ws()

        staging_buffers: dict[str, torch.Tensor] = {}
        variable_protos: list[Any] = []
        for idx, (name, raw_shape) in enumerate(weight_shapes.items()):
            full_shape = [int(d) for d in raw_shape]
            sharding = compute_receiver_sharding(name, full_shape, tp_rank=tp_rank, tp_size=tp_size)
            buf = torch.empty(sharding.local_shape, dtype=_resolve_staging_dtype(name, weight_dtypes), device=device)
            staging_buffers[name] = buf
            proto_kw: dict[str, Any] = dict(
                name=name,
                shape=full_shape,
                layout=list(range(len(full_shape) - 1, -1, -1)),
                item_size=buf.element_size(),
                layer_idx=idx,
                mesh_shape=sharding.mesh_shape,
                sharding_spec=sharding.sharding_spec,
            )
            if sharding.global_shard_indices is not None:
                proto_kw["global_shard_indices"] = sharding.global_shard_indices
            variable_protos.append(raiden_service_pb2.VariableMetadataProto(**proto_kw))

        bind_ip = _resolve_bind_ip(controller_address)
        ws = WeightSynchronizer(
            [[buf] for buf in staging_buffers.values()],
            local_port=0,
            listener_port=0,
            parallelism=parallelism,
            bind_ip=bind_ip,
            unsafe_skip_buffer_lock=True,
            auto_h2d=False,
        )
        try:
            raiden_controller.RaidenControllerClientFacade(controller_address).register_work_unit(
                raiden_controller.RaidenId(job_name=job_name, job_replica_id=str(tp_rank), data_name="weights"),
                [f"{bind_ip}:{ws.local_port}"],
                f"{bind_ip}:{ws.listener_port}",
                mesh_shape=[1, tp_size],
                variables=variable_protos,
                mesh_axes=["fsdp", "tp"],
            )
        except Exception:
            ws.shutdown()
            raise

        self._tpu_sync_ws = ws
        self._tpu_sync_buffers = staging_buffers
        self._tpu_sync_tp_rank = tp_rank
        return {"job_name": job_name, "tp_rank": tp_rank, "tp_size": tp_size, "num_tensors": len(staging_buffers)}

    def install_tpu_sync_weights(self) -> dict[str, Any]:
        ws = getattr(
            self, "_tpu_sync_ws", None
        )  # config-access-exempt: vLLM worker extension state is lazily initialized
        if ws is None:
            raise RuntimeError("tpu-sync receiver not initialized on worker; call init_tpu_sync_on_worker first")
        ws.h2d()
        updated = install_weights_into_model(self.model_runner.model, self._tpu_sync_buffers)
        return {"updated": updated, "tp_rank": self._tpu_sync_tp_rank}

    def _shutdown_tpu_sync_ws(self) -> None:
        ws = getattr(
            self, "_tpu_sync_ws", None
        )  # config-access-exempt: vLLM worker extension state is lazily initialized
        self._tpu_sync_ws = None
        self._tpu_sync_buffers = None
        if ws is not None:
            try:
                ws.shutdown()
            except Exception:
                logger.warning("WeightSynchronizer.shutdown() failed on vLLM worker", exc_info=True)
