"""Qwen3-0.6B GRPO on gsm8k on a KubeRay TPU v7x cluster: FSDP trainer + vllm-torchtpu rollout over tpu-sync.

Run from the KubeRay head pod with this checkout staged on shared storage (e.g. /data) and
MILES_SCRIPT_EXTERNAL_RAY=1 exported; see docs/hardware-platforms/google-tpus.md#kuberay-on-gke-tpu7x.

Args:
  --model-dir / --data-dir: directories holding Qwen3-0.6B / gsm8k on shared storage.
  --compile-cache-dir: shared root for TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT (empty uses default local cache).
  --devices-per-node: TPU TensorCores per host (8 for v7x 2x2x1: 4 chips x 2 TensorCores).
  --actor-num-nodes / --num-trainer-devices: trainer node count and TPU devices per trainer node.
  --rollout-num-devices / --engine-tp-size: total vLLM rollout TPU devices and tensor-parallel size per engine.
  --num-rollout: number of rollout iterations.
  --eval-data: optional gsm8k eval dataset path (parquet or jsonl); enables eval every --eval-interval rollouts.
  --eval-interval: rollout interval between eval runs when --eval-data is set.
  --extra-args: additional train.py flags, appended last.

Examples:
  MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/tpu/run_qwen3_0_6b_kuberay.py prepare
  MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/tpu/run_qwen3_0_6b_kuberay.py train \
    --compile-cache-dir /data/tmp/miles-cache
  MILES_SCRIPT_EXTERNAL_RAY=1 python3 scripts/tpu/run_qwen3_0_6b_kuberay.py train \
    --num-trainer-devices 8 --rollout-num-devices 8 --engine-tp-size 8 \
    --eval-data /data/datasets/gsm8k/test.parquet
"""

import os
from dataclasses import dataclass, field

import typer

from miles.utils.external_utils import command_utils as U

HF_REPO = "Qwen/Qwen3-0.6B"
MODEL_NAME = "Qwen3-0.6B"
SEQ_LEN = 2048
# TpuPlatform.weight_transfer_modes; the launcher does not import torch_tpu to read it
WEIGHT_TRANSFER_MODE = "tpu-sync"

# PROMOTE_F32 prevents bf16 transcendental skew; scan emitter miscompiles cumulative ops on libtpu >= 0.0.44
_LIBTPU_ARGS = (
    "--xla_tpu_bf16_emission_mode=PROMOTE_F32 "
    "--xla_tpu_use_enhanced_launch_barrier=false "
    "--xla_tpu_use_associative_scan_emitter=false"
)


@dataclass
class ScriptArgs(U.ExecuteTrainConfig):
    run_id: str = field(default_factory=lambda: U.create_run_id())
    model_dir: str = "/data/assets/hf"
    data_dir: str = "/data/datasets"
    compile_cache_dir: str = ""
    devices_per_node: int = 8  # v7x 2x2x1: 4 chips x 2 TensorCores
    actor_num_nodes: int = 1
    num_trainer_devices: int = 8
    rollout_num_devices: int = 8
    engine_tp_size: int = 8
    num_rollout: int = 3
    eval_data: str = ""
    eval_interval: int = 1
    extra_args: str = ""
    graceful_ray_stop: bool = True  # avoid SIGKILL wedging VFIO TPU devices

    def __post_init__(self) -> None:
        for name, value in (
            ("devices_per_node", self.devices_per_node),
            ("actor_num_nodes", self.actor_num_nodes),
            ("num_trainer_devices", self.num_trainer_devices),
            ("rollout_num_devices", self.rollout_num_devices),
            ("engine_tp_size", self.engine_tp_size),
            ("num_rollout", self.num_rollout),
            ("eval_interval", self.eval_interval),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.rollout_num_devices % self.engine_tp_size != 0:
            raise ValueError(
                f"rollout_num_devices ({self.rollout_num_devices}) must be divisible by "
                f"engine_tp_size ({self.engine_tp_size})"
            )


def _assert_external_ray_on_kuberay() -> None:
    if os.environ.get("KUBERAY_GEN_RAY_START_CMD") and not os.environ.get("MILES_SCRIPT_EXTERNAL_RAY"):
        raise RuntimeError(
            "This pod belongs to a KubeRay cluster: export MILES_SCRIPT_EXTERNAL_RAY=1 so the launcher submits to "
            "the running Ray instead of stopping it and starting its own"
        )


def _prepare(args: ScriptArgs) -> None:
    backend = args.create_backend()
    backend.exec_command_cpu(f"mkdir -p {args.model_dir} {args.data_dir}")
    backend.exec_command_cpu(f"hf download {HF_REPO} --local-dir {args.model_dir}/{MODEL_NAME}")
    backend.hf_download_dataset("zhuzilin/gsm8k", data_dir=args.data_dir)


def _train_env(args: ScriptArgs) -> dict[str, str]:
    compile_cache = (
        {"TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": args.compile_cache_dir} if args.compile_cache_dir else {}
    )
    return {
        "MILES_ACCELERATOR": "tpu",
        "LIBTPU_INIT_ARGS": os.environ.get("LIBTPU_INIT_ARGS", _LIBTPU_ARGS),
        **compile_cache,
        "TORCHINDUCTOR_FX_GRAPH_CACHE": "0",
        "TORCHINDUCTOR_AUTOGRAD_CACHE": "0",
        "TPU_STDERR_LOG_LEVEL": os.environ.get("TPU_STDERR_LOG_LEVEL", "1"),
        "TPU_MIN_LOG_LEVEL": os.environ.get("TPU_MIN_LOG_LEVEL", "1"),
        "WANDB_X_DISABLE_STATS": "true",
    }


def _execute(args: ScriptArgs) -> None:
    backend = args.create_backend()
    # exported rather than passed as extra_env_vars so execute_train skips its nvidia-smi probe
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")

    ckpt_args = f"--hf-checkpoint {args.model_dir}/{MODEL_NAME} "

    rollout_args = (
        f"--prompt-data {args.data_dir}/gsm8k/train.parquet "
        "--input-key messages "
        "--label-key label "
        "--apply-chat-template "
        """--apply-chat-template-kwargs '{"enable_thinking":false}' """
        "--rollout-shuffle "
        "--rm-type math "
        f"--num-rollout {args.num_rollout} "
        "--rollout-batch-size 8 "
        "--n-samples-per-prompt 4 "
        "--rollout-max-response-len 1024 "
        "--rollout-temperature 1 "
        "--global-batch-size 32 "
    )

    eval_args = ""
    if args.eval_data:
        eval_args = (
            f"--eval-interval {args.eval_interval} "
            f"--eval-prompt-data gsm8k {args.eval_data} "
            "--n-samples-per-eval-prompt 1 "
            "--eval-max-response-len 512 "
            "--eval-top-p 1 "
        )

    grpo_args = "--advantage-estimator grpo --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 "

    optimizer_args = (
        "--optimizer adam "
        "--lr 1e-6 "
        "--lr-decay-style constant "
        "--weight-decay 0.1 "
        "--adam-beta1 0.9 "
        "--adam-beta2 0.98 "
    )

    vllm_args = (
        "--rollout-engine vllm "
        f"--rollout-num-gpus {args.rollout_num_devices} "
        f"--rollout-num-gpus-per-engine {args.engine_tp_size} "
        f"--vllm-max-model-len {SEQ_LEN} "
        "--vllm-gpu-memory-utilization 0.7 "
        "--vllm-max-num-seqs 64 "
        f"--update-weight-transfer-mode {WEIGHT_TRANSFER_MODE} "
    )

    train_backend_args = (
        "--train-backend fsdp "
        "--gradient-checkpointing "
        "--distributed-backend tpu_dist "
        "--use-dynamic-batch-size "
        f"--max-tokens-per-gpu {SEQ_LEN} "
    )

    misc_args = (
        f"--actor-num-nodes {args.actor_num_nodes} "
        f"--actor-num-gpus-per-node {args.num_trainer_devices} "
        f"--num-gpus-per-node {args.devices_per_node} "
    )

    train_args = (
        f"{ckpt_args}"
        f"{rollout_args}"
        f"{eval_args}"
        f"{grpo_args}"
        f"{optimizer_args}"
        f"{U.get_default_wandb_args(__file__, run_id=args.run_id)} "
        f"{vllm_args}"
        f"{train_backend_args}"
        f"{misc_args}"
        f"{args.extra_args}"
    )

    backend.execute_train(
        train_args=train_args,
        num_gpus_per_node=args.devices_per_node,
        megatron_model_type=None,
        extra_env_vars=_train_env(args),
    )


app = typer.Typer()


@app.command()
@U.dataclass_cli
def prepare(args: ScriptArgs):
    """Download Qwen3-0.6B and gsm8k into --model-dir and --data-dir."""
    _prepare(args)


@app.command()
@U.dataclass_cli
def train(args: ScriptArgs):
    """Download model/dataset if needed, then submit the run to the cluster's Ray."""
    _assert_external_ray_on_kuberay()
    _prepare(args)
    _execute(args)


@app.callback()
def _callback() -> None:
    pass


if __name__ == "__main__":
    app()
