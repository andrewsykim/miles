"""Build the launch command for vLLM (including vllm-torchtpu) rollout servers."""

from __future__ import annotations

import shlex
from typing import Any

VLLM_TPU_SYNC_WORKER_EXTENSION_CLS = "miles.backends.vllm_utils.tpu_sync_worker_extension.VllmTpuSyncWorkerExtension"


def compute_vllm_launch_cmd(
    args: Any,
    *,
    interpreter_prefix: list[str],
    model_path: str,
    tp_size: int,
    host: str,
    port: int,
    random_seed: int | None = None,
) -> str:
    """Build the shell command that starts ``python -m vllm.entrypoints.cli.main serve``."""
    argv = [
        *interpreter_prefix,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        model_path,
        "--host",
        host.strip("[]"),
        "--port",
        str(port),
        "--tensor-parallel-size",
        str(tp_size),
        "--distributed-executor-backend",
        "mp",
        "--worker-extension-cls",
        VLLM_TPU_SYNC_WORKER_EXTENSION_CLS,
        "--trust-remote-code",
        "--dtype",
        "bfloat16",
        "--gpu-memory-utilization",
        str(args.vllm_gpu_memory_utilization),
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-scale-out",
    ]
    if random_seed is not None:
        argv.extend(["--seed", str(random_seed)])
    if args.vllm_max_model_len is not None:
        argv.extend(["--max-model-len", str(args.vllm_max_model_len)])
    if args.vllm_max_num_seqs is not None:
        argv.extend(["--max-num-seqs", str(args.vllm_max_num_seqs)])
    return shlex.join(argv)
