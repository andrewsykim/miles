"""Single-turn token-in-token-out (TITO) generation against vLLM's ``/inference/v1/generate``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from miles.rollout.base_types import GenerateFnInput, GenerateFnOutput
from miles.rollout.generate_utils.generate_endpoint_utils import (
    compute_prompt_ids_from_sample,
    compute_routing_headers,
)
from miles.utils.http_utils import post
from miles.utils.types import Sample, WeightVersionsPerCall

_PASSTHROUGH_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "stop",
    "stop_token_ids",
    "skip_special_tokens",
    "spaces_between_special_tokens",
)


def build_vllm_generate_payload(
    args: Any,
    *,
    input_ids: list[int],
    sampling_params: Mapping[str, Any],
    kv_cache_namespace: str | None = None,
) -> tuple[dict[str, Any] | None, Sample.Status | None]:
    max_new_tokens = sampling_params.get("max_new_tokens")
    if max_new_tokens is None:
        max_new_tokens = args.rollout_max_response_len
    seq_limits = [lim for lim in (args.max_seq_len, args.vllm_max_model_len) if lim is not None]
    if seq_limits:
        seq_budget = min(seq_limits) - len(input_ids)
        max_new_tokens = seq_budget if max_new_tokens is None else min(max_new_tokens, seq_budget)
    if max_new_tokens is not None and max_new_tokens <= 0:
        return None, Sample.Status.TRUNCATED

    vllm_sp: dict[str, Any] = {"logprobs": 1}
    if max_new_tokens is not None:
        vllm_sp["max_tokens"] = int(max_new_tokens)
    for key in _PASSTHROUGH_KEYS:
        if (val := sampling_params.get(key)) is not None:
            vllm_sp[key] = val
    if sampling_params.get("no_stop_trim"):
        vllm_sp["include_stop_str_in_output"] = True
    seed = sampling_params.get("sampling_seed")
    if seed is None:
        seed = sampling_params.get("seed")
    if seed is not None:
        vllm_sp["seed"] = seed

    payload: dict[str, Any] = {
        "token_ids": list(input_ids),
        "sampling_params": vllm_sp,
        "output_mode": "tokens",
        "return_token_ids": True,
    }
    if kv_cache_namespace:
        payload["cache_salt"] = kv_cache_namespace
    return payload, None


def _normalize_weight_version_spans(raw_spans: Any) -> list[dict[str, Any]] | None:
    if not raw_spans:
        return None
    normalized: list[dict[str, Any]] = []
    expected_start = 0
    for span in raw_spans:
        start, end = int(span["start"]), int(span["end"])
        if start >= end:
            continue
        version = span["version"]
        if version is None or str(version) == "" or start != expected_start:
            return None
        normalized.append({"version": str(version), "start": start, "end": end})
        expected_start = end
    return normalized or None


def _status_from_finish_reason(raw_finish_reason: Any) -> Sample.Status:
    reason = (
        raw_finish_reason.get("type", "stop")
        if isinstance(raw_finish_reason, Mapping)
        else (raw_finish_reason or "stop")
    )
    if reason == "length":
        return Sample.Status.TRUNCATED
    if reason in ("abort", "cancelled"):
        return Sample.Status.ABORTED
    return Sample.Status.COMPLETED


def _to_int_list(raw: Any) -> list[int]:
    if hasattr(raw, "tolist"):  # config-access-exempt: tokenizers may return tensor/ndarray/list
        raw = raw.tolist()
    return [int(t) for t in raw]


def apply_vllm_generate_response(
    sample: Sample,
    *,
    input_ids: list[int],
    output: Mapping[str, Any],
    tokenizer: Any,
    skip_special_tokens: bool = False,
) -> Sample:
    if sample.response_length == 0 and not sample.tokens:
        raw_prompt = output.get("prompt_token_ids")
        sample.tokens = _to_int_list(raw_prompt) if raw_prompt is not None else list(input_ids)

    choices = output.get("choices")
    if not choices:
        raise ValueError(f"vLLM /inference/v1/generate response has no choices: {output!r}")
    choice = choices[0]

    new_tokens = [int(t) for t in (choice.get("token_ids") or [])]
    if new_tokens:
        logprobs_obj = choice.get("logprobs")
        content = logprobs_obj.get("content") if isinstance(logprobs_obj, Mapping) else None
        if content is None or len(content) != len(new_tokens):
            raise ValueError(f"vLLM /inference/v1/generate returned invalid logprobs for {len(new_tokens)} tokens")
        new_log_probs = [float(entry["logprob"]) for entry in content]
    else:
        new_log_probs = []

    if text := choice.get("text"):
        new_text = str(text)
    elif new_tokens:
        new_text = tokenizer.decode(new_tokens, skip_special_tokens=skip_special_tokens)
    else:
        new_text = ""

    sample.tokens = sample.tokens + new_tokens
    sample.response_length += len(new_tokens)
    sample.response += new_text
    sample.rollout_log_probs = (sample.rollout_log_probs or []) + new_log_probs
    if sample.loss_mask is not None:
        sample.loss_mask += [1] * len(new_tokens)

    usage = output.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is not None:
        cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        sample.prefix_cache_info.add({"prompt_tokens": int(prompt_tokens), "cached_tokens": int(cached_tokens)})

    meta_info: dict[str, Any] = {
        "output_token_logprobs": list(zip(new_log_probs, new_tokens, strict=True)),
        "prompt_tokens": int(prompt_tokens) if prompt_tokens is not None else len(input_ids),
    }
    if spans := _normalize_weight_version_spans(choice.get("weight_versions")):
        meta_info["weight_versions"] = spans
    sample.weight_versions.append(WeightVersionsPerCall.from_meta_info(meta_info, output_end=len(sample.tokens)))
    sample.status = _status_from_finish_reason(choice.get("finish_reason"))
    return sample


async def generate(input: GenerateFnInput, url: str | None = None) -> GenerateFnOutput:
    args, sample = input.args, input.sample
    assert sample.status in {Sample.Status.PENDING, Sample.Status.ABORTED}, f"{sample.status=}"
    url = url or f"http://{args.sglang_router_ip}:{args.sglang_router_port}/inference/v1/generate"

    sampling_params = dict(input.sampling_params)
    if sample.response_length > 0:
        input_ids = _to_int_list(sample.tokens)
        base_max_new_tokens = sampling_params.get("max_new_tokens")
        if base_max_new_tokens is None:
            base_max_new_tokens = args.rollout_max_response_len
        if base_max_new_tokens is not None:
            remaining = base_max_new_tokens - sample.response_length
            if remaining <= 0:
                sample.status = Sample.Status.TRUNCATED
                return GenerateFnOutput(samples=sample)
            sampling_params["max_new_tokens"] = remaining
    else:
        input_ids = _to_int_list(compute_prompt_ids_from_sample(input.state, sample))

    payload, halt_status = build_vllm_generate_payload(
        args, input_ids=input_ids, sampling_params=sampling_params, kv_cache_namespace=sample.kv_cache_namespace
    )
    if payload is None:
        sample.status = halt_status
        return GenerateFnOutput(samples=sample)

    output = await post(url, payload, headers=compute_routing_headers(args, sample))
    apply_vllm_generate_response(
        sample,
        input_ids=input_ids,
        output=output,
        tokenizer=input.state.tokenizer,
        skip_special_tokens=bool(sampling_params.get("skip_special_tokens", False)),
    )
    return GenerateFnOutput(samples=sample)
