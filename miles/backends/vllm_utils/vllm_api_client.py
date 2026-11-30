"""HTTP API client for vLLM servers (including vllm-torchtpu) with VLLM_SERVER_DEV_MODE=1."""

import asyncio
import dataclasses
import logging
from typing import Any

import httpx

from miles.utils.http_utils import GeneralHttpClientProvider

logger = logging.getLogger(__name__)

_VLLM_PAUSE_MODE_MAP: dict[str, tuple[str, bool]] = {
    "abort": ("abort", True),
    "retract": ("wait", True),
    "in_place": ("keep", False),
}
_FLUSH_CACHE_MAX_ATTEMPTS = 60


def _compute_vllm_headers(api_key: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json; charset=utf-8"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


@dataclasses.dataclass(frozen=True)
class VllmApiClient:
    """Async HTTP client implementing Miles's rollout engine API against vLLM 0.32+."""

    server_url: str
    # kept out of repr, which tracebacks and logs print
    api_key: str | None = dataclasses.field(default=None, repr=False)
    admin_api_key: str | None = dataclasses.field(default=None, repr=False)

    @property
    def _normal_headers(self) -> dict[str, str]:
        return _compute_vllm_headers(self.api_key)

    @property
    def _headers(self) -> dict[str, str]:
        return _compute_vllm_headers(self.admin_api_key or self.api_key)

    async def _request(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, Any] | None = None,
        *,
        params: dict[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
        parse_json: bool = True,
        headers: dict[str, str] | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {"headers": self._headers if headers is None else headers}
        if payload is not None:
            kwargs["json"] = payload
        if params is not None:
            kwargs["params"] = params
        if timeout is not None:
            kwargs["timeout"] = timeout
        response = await GeneralHttpClientProvider.client().request(method, f"{self.server_url}/{endpoint}", **kwargs)
        response.raise_for_status()
        return response.json() if (parse_json and response.content) else None

    async def _post_optional(self, endpoint: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            res = await self._request("POST", endpoint, payload=payload)
            return res if isinstance(res, dict) else {"success": True}
        except httpx.HTTPStatusError as err:
            if err.response.status_code in (404, 405, 501):
                return {"success": True}
            raise

    async def health_generate(self, timeout: float | httpx.Timeout = 5.0) -> bool:
        await self._request("GET", "health", timeout=timeout, parse_json=False, headers=self._normal_headers)
        return True

    async def get_server_info(self, timeout: float = 5.0) -> dict[str, Any]:
        raw = await self._request(
            "GET", "server_info", params={"config_format": "json"}, timeout=timeout, headers=self._normal_headers
        )
        info = dict(raw) if isinstance(raw, dict) else {}
        ws_resp = await self._request(
            "GET", "get_world_size", params={"include_dp": "true"}, timeout=timeout, headers=self._normal_headers
        )
        if not isinstance(ws_resp, dict) or "world_size" not in ws_resp:
            raise RuntimeError(f"Unexpected /get_world_size response from {self.server_url}: {ws_resp!r}")
        info.setdefault("disaggregation_mode", "null")
        info.setdefault("pp_size", 1)
        info["internal_states"] = [{"world_size": int(ws_resp["world_size"])}]
        return info

    async def pause_generation(self, mode: str = "retract") -> Any:
        if mode not in _VLLM_PAUSE_MODE_MAP:
            raise ValueError(f"Unsupported pause_generation mode for vLLM: {mode!r}")
        vllm_mode, clear_cache = _VLLM_PAUSE_MODE_MAP[mode]
        return await self._request(
            "POST", "pause", params={"mode": vllm_mode, "clear_cache": str(clear_cache).lower()}
        )

    async def continue_generation(self) -> Any:
        return await self._request("POST", "resume")

    async def flush_cache(self) -> None:
        last_message = None
        for _ in range(_FLUSH_CACHE_MAX_ATTEMPTS):
            try:
                resp = await GeneralHttpClientProvider.client().post(
                    f"{self.server_url}/reset_prefix_cache", headers=self._headers
                )
                if resp.status_code == 200:
                    if not resp.content:
                        return
                    try:
                        body = resp.json()
                    except ValueError:
                        return
                    if not isinstance(body, dict) or body.get("success", True):
                        return
                    last_message = str(body)
                else:
                    last_message = resp.text
            except Exception as err:
                last_message = str(err)
            await asyncio.sleep(1)
        raise TimeoutError(f"Timeout while resetting vLLM prefix cache: {last_message}")

    async def abort_all_requests(self, timeout: float | None = None) -> Any:
        return await self._request("POST", "abort_requests", payload={}, timeout=timeout)

    async def begin_weight_update(self, selector: str = "all", sync_base: bool = True) -> dict[str, Any]:
        del selector, sync_base
        return await self._post_optional("start_weight_update")

    async def end_weight_update(self, expected_lora_checksums: Any = None) -> dict[str, Any]:
        del expected_lora_checksums
        return await self._post_optional("finish_weight_update", payload={})

    async def update_weight_version(self, weight_version: str, abort_all_requests: bool = False) -> dict[str, Any]:
        if abort_all_requests:
            await self.abort_all_requests()
        res = await self._request("POST", "update_weight_version", payload={"new_version": str(weight_version)})
        return res if isinstance(res, dict) else {"success": True, "new_version": str(weight_version)}

    async def get_weight_version(self) -> str:
        res = await self._request("GET", "weight_info", headers=self._normal_headers)
        if isinstance(res, dict) and "weight_version" in res:
            return str(res["weight_version"])
        raise RuntimeError(f"Unexpected /weight_info response from {self.server_url}: {res!r}")

    async def collective_rpc(
        self,
        method: str,
        *,
        args: list[Any] | None = None,
        kwargs: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> list[Any]:
        payload = {"method": method, "args": list(args or ()), "kwargs": dict(kwargs or {}), "timeout": timeout}
        res = await self._request("POST", "collective_rpc", payload=payload, timeout=timeout)
        if isinstance(res, list):
            return res
        if isinstance(res, dict) and "results" in res:
            return list(res["results"])
        raise RuntimeError(f"Unexpected /collective_rpc response from {self.server_url}: {res!r}")

    async def init_tpu_sync_receiver(
        self,
        *,
        controller_address: str,
        job_name: str,
        weight_shapes: dict[str, list[int]],
        weight_dtypes: dict[str, str] | None = None,
        parallelism: int = 8,
    ) -> dict[str, Any]:
        kw: dict[str, Any] = {
            "controller_address": controller_address,
            "job_name": job_name,
            "weight_shapes": weight_shapes,
            "parallelism": parallelism,
        }
        if weight_dtypes is not None:
            kw["weight_dtypes"] = weight_dtypes
        return {"success": True, "results": await self.collective_rpc("init_tpu_sync_on_worker", kwargs=kw)}

    async def install_tpu_sync_weights(self) -> dict[str, Any]:
        return {"success": True, "results": await self.collective_rpc("install_tpu_sync_weights")}
