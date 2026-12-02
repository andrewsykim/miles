"""SGLang GPU memory tag constants with fallbacks when ``sglang`` is not installed."""

try:
    from sglang.srt.constants import (
        GPU_MEMORY_TYPE_CUDA_GRAPH,
        GPU_MEMORY_TYPE_KV_CACHE,
        GPU_MEMORY_TYPE_WEIGHTS,
    )
except ModuleNotFoundError as exc:
    if exc.name is None or exc.name.split(".", 1)[0] != "sglang":
        raise
    GPU_MEMORY_TYPE_WEIGHTS = "weights"
    GPU_MEMORY_TYPE_KV_CACHE = "kv_cache"
    GPU_MEMORY_TYPE_CUDA_GRAPH = "cuda_graph"

__all__ = [
    "GPU_MEMORY_TYPE_CUDA_GRAPH",
    "GPU_MEMORY_TYPE_KV_CACHE",
    "GPU_MEMORY_TYPE_WEIGHTS",
]
