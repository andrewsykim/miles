"""TPU process env layout shared by trainers and rollout launchers, kept free of torch / torch_tpu."""

import os
from collections.abc import MutableMapping

GKE_WEBHOOK_ENV_VARS: tuple[str, ...] = (
    "MEGASCALE_NUM_SLICES",
    "MEGASCALE_SLICE_ID",
    "TPU_WORKER_HOSTNAMES",
    "TPU_WORKER_ID",
    "TPU_PROCESS_ADDRESSES",
    "TPU_PROCESS_PORT",
    "TPU_RUNTIME_METRICS_PORTS",
    "TORCH_TPU_DEVICES_PER_HOST",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_HOST_BOUNDS",
)

SLOT_DEVICE_ENV_VAR = "MILES_TPU_SLOT_DEVICE"
POP_WEBHOOK_ENV_VAR = "MILES_TPU_POP_WEBHOOK_ENV"
SUBHOST_PORT_BASE_ENV_VAR = "MILES_TPU_SUBHOST_PORT_BASE"
SUBHOST_LOCAL_RANK_OFFSET_ENV_VAR = "MILES_TPU_SUBHOST_LOCAL_RANK_OFFSET"
TPU_LOG_DIR = "/tmp/tpu_logs"


def pop_gke_webhook_env_vars(env: MutableMapping[str, str] | None = None) -> None:
    target = os.environ if env is None else env
    for name in GKE_WEBHOOK_ENV_VARS:
        target.pop(name, None)


def expose_slot_device() -> None:
    if (device := os.environ.get(SLOT_DEVICE_ENV_VAR)) is not None:
        os.environ["TPU_VISIBLE_DEVICES"] = device
        os.environ["TPU_VISIBLE_CHIPS"] = device


def prepare_subhost_process_env() -> None:
    if os.environ.get(POP_WEBHOOK_ENV_VAR) != "1":
        return
    pop_gke_webhook_env_vars()
    expose_slot_device()
    if tpu_log_dir := os.environ.get("TPU_LOG_DIR"):
        os.makedirs(tpu_log_dir, exist_ok=True)
