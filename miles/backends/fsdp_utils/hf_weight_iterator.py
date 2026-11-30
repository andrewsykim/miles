from collections import deque
from collections.abc import Iterator

import torch
from torch.distributed._functional_collectives import AsyncCollectiveTensor
from torch.distributed.tensor import DTensor, Shard

from miles import platforms
from miles.backends.fsdp_utils.adaptations.specs import resolve_arch_adapter
from miles.backends.fsdp_utils.dtensor import gather_full_param
from miles.backends.training_utils.weight_update.hf_weight_iterator import HfWeightIteratorBase
from miles.backends.training_utils.weight_update.hf_weight_iterator.atomic_groups import get_hf_atomic_update_groups

_TIED_EMBED_TOKENS = "model.embed_tokens.weight"
_TIED_LM_HEAD = "lm_head.weight"


def _aliases_param(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a is b:
        return True
    al = a.to_local() if isinstance(a, DTensor) else a
    bl = b.to_local() if isinstance(b, DTensor) else b
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and al.data_ptr() == bl.data_ptr()
        and al.storage_offset() == bl.storage_offset()
    )


def _fsdp_dim0_block(param: torch.Tensor) -> tuple[int, int] | None:
    if not isinstance(param, DTensor) or param.ndim < 2 or param.device_mesh.ndim != 1:
        return None
    (placement,) = param.placements
    if type(placement) is not Shard or placement.dim != 0:
        return None
    count = param.device_mesh.size(0)
    if count <= 1 or param.shape[0] % count or param.to_local().shape[0] != param.shape[0] // count:
        return None
    return count, param.device_mesh.get_local_rank()


def _own_contiguous_on_device(tensor: torch.Tensor, device: torch.device, seen_ptrs: set[int]) -> torch.Tensor:
    needs_clone = (
        tensor._base is not None
        or tensor.storage_offset() != 0
        or tensor.untyped_storage().nbytes() != tensor.numel() * tensor.element_size()
    )
    tensor = tensor.detach()
    if tensor.device != device:
        tensor, needs_clone = tensor.to(device), False
    if not tensor.is_contiguous():
        tensor, needs_clone = tensor.contiguous(), False
    if needs_clone or tensor.data_ptr() in seen_ptrs:
        tensor = tensor.clone()
    seen_ptrs.add(tensor.data_ptr())
    return tensor


class FSDPHfWeightIterator(HfWeightIteratorBase):
    forced_placement = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sync_dtypes: dict[str, torch.dtype] = (
            getattr(self.model, "_fsdp_sync_dtypes", None)
            or {}  # config-access-exempt: only mixed-precision FSDP models carry original sync dtypes
        )
        self._arch_adapter = resolve_arch_adapter(self.model.config)

    def _iter_hf_param_units(self, weights, *, materialize):
        pending: deque[tuple[str, torch.Tensor, torch.Tensor]] = deque()
        pending_bytes = 0
        for name, param in self.model.state_dict().items():
            pending.append((name, param, gather_full_param(param, async_op=True)))
            pending_bytes += param.numel() * param.element_size()
            if pending_bytes >= self.args.update_weight_buffer_size:
                yield from self._drain(pending, materialize=materialize)
                pending_bytes = 0
        yield from self._drain(pending, materialize=materialize)

    def _drain(self, pending: deque, *, materialize: bool) -> Iterator[list[tuple[str, torch.Tensor]]]:
        while pending:
            name, param, full = pending.popleft()
            if isinstance(full, AsyncCollectiveTensor):
                full = full.wait()
            if not materialize:
                continue
            full = self._to_sync_dtype(name, full)
            expand = self._arch_adapter.param_transform(name, param)
            if expand is None:
                yield [(name, full)]
            else:
                yield [
                    (hf_name, self._to_sync_dtype(hf_name, tensor))
                    for hf_name, tensor in expand(name, full, self.model)
                ]

    def iter_local_weights(self) -> Iterator[tuple[str, torch.Tensor, tuple[int, int] | None]]:
        """Yield ``(hf_name, local_tensor, dim0_shard)`` for resharding transfers (e.g. tpu-sync)."""
        device = platforms.current_platform.current_device()
        seen_ptrs: set[int] = set()
        state_dict = self.model.state_dict()
        tied_embed = state_dict.get(_TIED_EMBED_TOKENS)
        skip_tied_lm_head = (
            bool(
                getattr(self.model.config, "tie_word_embeddings", False)
            )  # config-access-exempt: non-causal-LM HF configs may omit tie_word_embeddings
            and tied_embed is not None
            and _TIED_LM_HEAD in state_dict
            and _aliases_param(state_dict[_TIED_LM_HEAD], tied_embed)
            and self._sync_dtypes.get(_TIED_LM_HEAD, state_dict[_TIED_LM_HEAD].dtype)
            == self._sync_dtypes.get(_TIED_EMBED_TOKENS, tied_embed.dtype)
        )
        for name, param in sorted(state_dict.items()):
            if skip_tied_lm_head and name == _TIED_LM_HEAD:
                continue
            expand = self._arch_adapter.param_transform(name, param)
            block = _fsdp_dim0_block(param) if expand is None else None
            if block is not None:
                yield name, _own_contiguous_on_device(
                    self._to_sync_dtype(name, param.to_local()), device, seen_ptrs
                ), block
                continue
            full = self._to_sync_dtype(name, gather_full_param(param))
            if expand is None:
                yield name, _own_contiguous_on_device(full, device, seen_ptrs), None
            else:
                for hf_name, tensor in expand(name, full, self.model):
                    yield hf_name, _own_contiguous_on_device(
                        self._to_sync_dtype(hf_name, tensor), device, seen_ptrs
                    ), None

    def _to_sync_dtype(self, name: str, tensor: torch.Tensor) -> torch.Tensor:
        target = self._sync_dtypes.get(name)
        return tensor if target is None or tensor.dtype == target else tensor.to(target)

    def _hf_atomic_update_groups(self):
        return get_hf_atomic_update_groups(
            self.model_name,
            q_lora_rank=getattr(self.model.config, "q_lora_rank", None)
            or None,  # config-access-exempt: HF models without query LoRA omit q_lora_rank
        )

    def _iter_hf_adapter_units(self, lora_name, adapter, *, materialize) -> Iterator:
        raise NotImplementedError("the FSDP backend has no LoRA weight sync")
