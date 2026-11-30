"""Launcher entrypoint for vLLM (including vllm-torchtpu) rollout servers with sub-host TPU isolation."""

from __future__ import annotations

import multiprocessing.process
import os
import shlex
import sys
from collections.abc import Callable
from typing import Any

from miles.utils.tpu_env import (
    POP_WEBHOOK_ENV_VAR,
    SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR,
    SUBHOST_PORT_BASE_ENV_VAR,
    TPU_LOG_DIR,
    pop_gke_webhook_env_vars,
)

VLLM_TPU_SYNC_WORKER_EXTENSION_CLS = "miles.backends.vllm_utils.tpu_sync_worker_extension.VllmTpuSyncWorkerExtension"
_orig_base_process_init: Callable[..., Any] | None = None


def patch_vllm_tpu_worker_env() -> bool:
    """Idempotently wrap ``vllm_torchtpu.worker.tpu_worker._configure_tpu_process_env`` for sub-host TPUs."""
    pop_gke_webhook_env_vars()
    try:
        from vllm_torchtpu.worker import tpu_worker
    except ImportError:
        return False

    orig = tpu_worker._configure_tpu_process_env
    if getattr(
        orig, "_miles_subhost_patched", False
    ):  # config-access-exempt: idempotency sentinel on patched function
        return True

    def _wrapped(rank: int, local_rank: int, world_size: int, local_world_size: int) -> None:
        del local_rank
        pop_gke_webhook_env_vars()
        offset = int(os.environ.get(SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR, "0"))
        effective_local_rank = offset + rank
        orig(rank, effective_local_rank, world_size, max(local_world_size, offset + world_size))
        port_base = int(os.environ[SUBHOST_PORT_BASE_ENV_VAR])
        tpu_log_dir = f"{TPU_LOG_DIR}/rank_{effective_local_rank}"
        os.makedirs(tpu_log_dir, exist_ok=True)
        os.environ["TPU_VISIBLE_DEVICES"] = str(effective_local_rank)
        os.environ["TPU_VISIBLE_CHIPS"] = str(effective_local_rank)
        os.environ["MEGASCALE_PORT"] = str(port_base + 2 * rank)
        os.environ["MEGASCALE_DEBUG_PORT"] = str(port_base + 2 * rank + 1)
        os.environ["TPU_LOG_DIR"] = tpu_log_dir

    _wrapped._miles_subhost_patched = True  # type: ignore[attr-defined]
    tpu_worker._configure_tpu_process_env = _wrapped
    return True


class PickleableProcessWrapper:
    """Picklable target wrapper propagating TPU sub-host env patches to spawned children."""

    def __init__(self, target: Callable[..., Any]) -> None:
        self._target = target

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        install_subhost_process_patch()
        patch_vllm_tpu_worker_env()
        return self._target(*args, **kwargs)


def install_subhost_process_patch() -> None:
    """Idempotently wrap ``multiprocessing.process.BaseProcess.__init__`` for sub-host TPU."""
    global _orig_base_process_init
    if _orig_base_process_init is not None:
        return
    orig_init = multiprocessing.process.BaseProcess.__init__
    _orig_base_process_init = orig_init

    def _patched_init(
        self: multiprocessing.process.BaseProcess,
        group: Any = None,
        target: Callable[..., Any] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if target is not None and not isinstance(target, PickleableProcessWrapper):
            target = PickleableProcessWrapper(target)
        orig_init(self, group, target, *args, **kwargs)

    multiprocessing.process.BaseProcess.__init__ = _patched_init  # type: ignore[method-assign]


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
    """Build the shell command that starts ``miles.backends.vllm_utils.launch_server``."""
    argv = [
        *interpreter_prefix,
        "-m",
        "miles.backends.vllm_utils.launch_server",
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


def main(argv: list[str] | None = None) -> None:
    if os.environ.get(POP_WEBHOOK_ENV_VAR) == "1":
        pop_gke_webhook_env_vars()
        install_subhost_process_patch()
        patch_vllm_tpu_worker_env()
    sys.argv = ["vllm", "serve", *(sys.argv[1:] if argv is None else argv)]
    from vllm.entrypoints.cli.main import main as vllm_cli_main

    vllm_cli_main()


if __name__ == "__main__":
    main()
