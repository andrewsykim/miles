---
title: Google TPUs
description: Run Miles on Google Cloud TPU v7x through torch_tpu, on one host with sglang-torchtpu or on KubeRay with vllm-torchtpu.
---
Miles runs on Google Cloud TPU v7x through [torch_tpu](https://github.com/google-pytorch/torch_tpu).
The torchtitan backend trains with [sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu)
on one host over ICI, or the FSDP backend trains with [vllm-torchtpu](https://github.com/vllm-project/vllm-torchtpu)
on KubeRay over tpu-sync ([KubeRay on GKE (TPU7x)](#kuberay-on-gke-tpu7x)). Megatron-LM is not supported on TPU.

## Layout

One v7x 2x2x1 host has 4 chips with 2 TensorCores each, so 8 devices. The trainer runs as 4 ranks
on devices 0-3 and the engine serves on devices 4-7. Both jobs share the host's slice, so weights
move from trainer to engine over ICI (`--update-weight-transfer-mode ici`) without touching disk.

## Image

The engine and the trainer share one Python environment, built by `docker/Dockerfile.tpu` on
sglang-torchtpu's release image. CI rebuilds it next to the CUDA image and publishes it as
`radixark/miles:dev-tpu` (and `latest-tpu`). To build it yourself:

```bash
python docker/build.py --variant tpu --image-tag dev    # radixark/miles:dev-tpu
```

To set the environment up by hand instead, see
[`scripts/tpu/README.md`](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md#environment).

## Launch training

The TPU launchers live under `scripts/tpu/`, one per model family: Qwen3-4B, Qwen3-30B-A3B, a 4-layer
GLM-4.7-Flash, and `run_qwen3_5_torchtitan.py` for Qwen3.5 / Qwen3.6 / Qwen3.8, which picks its row with
`--model-name` (`Qwen3.5-2B`, `Qwen3.5-4B`, `Qwen3.5-27B`, `Qwen3.6-35B-A3B` or `Qwen3.8-27B`). Each launcher has a `prepare`, a `sglang` and a `train` command. `prepare` fetches the model and
datasets. Start the engine in its own shell, then start training a minute or two later without waiting for the
engine's `/health`: the engine compiles only after the trainer has joined the slice.

```bash
python3 scripts/tpu/run_qwen3_4b_torchtitan.py prepare
python3 scripts/tpu/run_qwen3_4b_torchtitan.py sglang               # devices 4-7
python3 scripts/tpu/run_qwen3_4b_torchtitan.py train --recipe full  # devices 0-3
```

Pass `--rollout-fp8` to both `sglang` and `train` to serve rollouts in channelwise W8A8 FP8 from the same BF16
checkpoint, and add `--train-fp8` (`--titan-fp8-recipe rowwise_with_gw_hp` or `rowwise`) to run matching rowwise W8A8
FP8 GEMMs in the TorchTitan trainer; see [Low Precision RL](/advanced/low-precision#6-channelwise-w8a8-fp8-on-tpu-v7x).

The first step of a cold run compiles the trainer's programs, and sglang has to be restarted with
every training run. The
[README](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md) covers both, along with
the recipes, the compile cache, and per-model trainer settings.

## KubeRay on GKE (TPU7x)

[`scripts/tpu/run_qwen3_0_6b_kuberay.py`](https://github.com/radixark/miles/blob/main/scripts/tpu/run_qwen3_0_6b_kuberay.py)
runs FSDP + `vllm-torchtpu` GRPO on Qwen3-0.6B against an existing KubeRay `RayCluster`, syncing
weights host to host with `--update-weight-transfer-mode tpu-sync`.

### Cluster shape and layouts

- **Head**: CPU pod running `train.py`, the Miles router, and the rollout controller (`MILES_ACCELERATOR=tpu`
  is safe without a TPU).
- **TPU workers**: v7x `2x2x1` hosts (`google.com/tpu: 4`) started with `--resources='{"TPU": 8}'` and
  KubeRay `tpu-group-<n>` labels; Miles pins trainer and engine placement groups to separate slices when available.
- **Shared storage & image**: a volume mounted at the same path on every pod (e.g. GCS FUSE at `/data`),
  and an image with `torch_tpu`, `vllm-torchtpu`, `tpu-sync`, and Miles' Python dependencies.

| Live 2x2x1 slices | Default 4+4 (`--num-trainer-devices 4 --rollout-num-devices 4`) | Full-slice 8+8 (`--num-trainer-devices 8 --rollout-num-devices 8`) |
|---|---|---|
| Two or more | trainer on devices 0-3 of one slice, engine on devices 0-3 of another | trainer on full slice A (0-7), engine(s) on full slice B (0-7) |
| One | trainer on devices 0-3 (offset 0), engine on devices 4-7 (offset 4) | requires two slices |

### Submit a run

Stage the checkout on the shared volume and run the launcher inside the head pod with
`MILES_SCRIPT_EXTERNAL_RAY=1` (required so the launcher submits to the running Ray instead of restarting it).
See [`scripts/tpu/run_qwen3_0_6b_kuberay.py`](https://github.com/radixark/miles/blob/main/scripts/tpu/run_qwen3_0_6b_kuberay.py)
for all CLI flags (including TPU counts, `--eval-data`, and `--extra-args`):

```bash
HEAD=$(kubectl get pod -l ray.io/cluster=<cluster>,ray.io/node-type=head -o name)
# stage excluding .git/caches; use a fresh path (e.g. tmp/miles-v2) when re-staging over GCS FUSE
gcloud storage rsync -r -x '(^|.*/)(\.git|__pycache__|\.pytest_cache)(/|$)' . gs://<bucket>/tmp/miles
kubectl exec -it "$HEAD" -c ray-head -- bash -c '
  pip install --target /data/tmp/miles-pydeps --no-deps polars==1.42.1 polars-runtime-32==1.42.1 &&
  cd /data/tmp/miles &&
  PYTHONPATH=.:/data/tmp/miles-pydeps${PYTHONPATH:+:$PYTHONPATH} MILES_SCRIPT_EXTERNAL_RAY=1 \
    python3 scripts/tpu/run_qwen3_0_6b_kuberay.py train --compile-cache-dir /data/tmp/miles-cache'
```

### Caveats

- **Spot preemption & compile cache**: keep `--compile-cache-dir` on shared storage so trainer and vLLM
  caches survive preemptions; use a fresh cache dir per `torch_tpu`/`vllm` build.
- **`LIBTPU_INIT_ARGS`**: the launcher sets `--xla_tpu_bf16_emission_mode=PROMOTE_F32`,
  `--xla_tpu_use_enhanced_launch_barrier=false`, and `--xla_tpu_use_associative_scan_emitter=false`;
  keep all three if overriding `LIBTPU_INIT_ARGS`.
- **Pod-wide GKE env**: Miles strips whole-host GKE TPU env vars inside each sub-host process before
  `torch_tpu` initializes; do not try to clear them via Ray's `runtime_env`.
- **Stopping & TPU counts**: stop runs with `ray job stop` (not `kill -9`, which can wedge VFIO devices),
  and never request fractional TPU quantities from Ray.

## Next steps

- [`scripts/tpu/README.md`](https://github.com/radixark/miles/blob/main/scripts/tpu/README.md) — the full recipe and operating notes.
- [Docker build](/developer/ci/02-docker-build) — the TPU Dockerfile, variants, and tags.
