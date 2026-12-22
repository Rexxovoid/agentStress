"""OpenAI-compatible LLM Gateway adapter with SSE token-level latency telemetry."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import httpx

from agentstress.adapters._common import classify_error, resolve_httpx_verify
from agentstress.config import TargetConfig
from agentstress.models import ErrorCategory, RequestRecord, StreamingMetrics


def _percentile(values: list[float], pct: float) -> float | None:
    """Compute a linear-interpolated percentile over a list of floats."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _estimate_text_tokens(text: str) -> int:
    """Lightweight heuristic token estimator for mixed CJK/ASCII text."""
    stripped = text.strip()
    if not stripped:
        return 0
    non_ascii = sum(1 for ch in stripped if ord(ch) > 127)
    ascii_chars = len(stripped) - non_ascii
    return max(1, non_ascii + math.ceil(ascii_chars / 4))


def _estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate prompt tokens across OpenAI chat message dicts when usage is absent."""
    if not messages:
        return 0
    total = 0
    for msg in messages:
        content = msg.get("content", "")
        if isinstance(content, str):
            total += _estimate_text_tokens(content)
        total += 3
    return max(1, total)


def _extract_gateway_error(parsed: Any, raw_text: str, status_code: int | None) -> str:
    """Extract a concise error message from an OpenAI-compatible error payload."""
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type") or err.get("code")
            if isinstance(msg, str) and msg.strip():
                return msg.strip()[:500]
        elif isinstance(err, str) and err.strip():
            return err.strip()[:500]
        for key in ("detail", "message"):
            val = parsed.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()[:500]
    snippet = raw_text.strip()
    if snippet:
        return snippet[:500]
    return f"HTTP {status_code}" if status_code is not None else "Gateway request failed"


class OpenAIGatewayClient:
    """Async OpenAI-compatible ``/v1/chat/completions`` client with SSE streaming metrics."""

    def __init__(
        self,
        base_url: str,
        *,
        chat_path: str = "/v1/chat/completions",
        api_key: str | None = None,
        api_key_env: str = "LLM_GATEWAY_API_KEY",
        timeout_seconds: float = 60.0,
        connect_timeout_seconds: float = 10.0,
        max_connections: int = 100,
        max_keepalive_connections: int = 50,
        verify_tls: bool = True,
        extra_headers: dict[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url: str = base_url.rstrip("/")
        self.chat_path: str = chat_path if chat_path.startswith("/") else f"/{chat_path}"
        self._api_key_env: str = api_key_env
        self._api_key: str | None = self._resolve_api_key(api_key, api_key_env)
        self._extra_headers: dict[str, str] = dict(extra_headers) if extra_headers else {}

        timeout = httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds)
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_keepalive_connections,
        )
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            limits=limits,
            verify=resolve_httpx_verify(verify_tls, self.base_url),
            transport=transport,
        )

    @staticmethod
    def _resolve_api_key(api_key: str | None, api_key_env: str) -> str | None:
        if api_key and api_key.strip():
            return api_key.strip()
        if api_key_env:
            env_val = os.environ.get(api_key_env, "").strip()
            if env_val:
                return env_val
        return None

    @classmethod
    def from_target_config(
        cls,
        target: TargetConfig,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> OpenAIGatewayClient:
        """Instantiate an OpenAIGatewayClient from a TargetConfig."""
        return cls(
            base_url=target.base_url,
            chat_path=target.chat_path,
            api_key=target.api_key,
            api_key_env=target.api_key_env,
            timeout_seconds=target.timeout_seconds,
            connect_timeout_seconds=target.connect_timeout_seconds,
            max_connections=target.max_connections,
            max_keepalive_connections=target.max_keepalive_connections,
            verify_tls=target.verify_tls,
            extra_headers=target.extra_headers,
            transport=transport,
        )

    async def __aenter__(self) -> OpenAIGatewayClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying httpx.AsyncClient."""
        await self._client.aclose()

    def _build_headers(self, *, stream: bool) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        if self._extra_headers:
            headers.update(self._extra_headers)
        return headers

    async def chat_completion(
        self,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        *,
        model: str,
        messages: list[dict[str, str]],
        stream: bool = True,
        max_tokens: int | None = None,
        temperature: float | None = None,
        step: str = "chat_completions",
        tags: dict[str, str] | None = None,
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        """Call ``POST <chat_path>`` in streaming (SSE) or non-streaming mode."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if temperature is not None:
            payload["temperature"] = temperature

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = self._build_headers(stream=stream)
        rec_tags = {"model": model, "stream": str(stream).lower()}
        if tags:
            rec_tags.update(tags)

        if stream:
            return await self._execute_streaming(
                run_id=run_id,
                vu_id=vu_id,
                iteration=iteration,
                scenario=scenario,
                model=model,
                messages=messages,
                body_bytes=body_bytes,
                headers=headers,
                step=step,
                tags=rec_tags,
            )
        return await self._execute_non_streaming(
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            model=model,
            messages=messages,
            body_bytes=body_bytes,
            headers=headers,
            step=step,
            tags=rec_tags,
        )

    async def _execute_streaming(
        self,
        *,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        model: str,
        messages: list[dict[str, str]],
        body_bytes: bytes,
        headers: dict[str, str],
        step: str,
        tags: dict[str, str],
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        started_at = time.time()
        t0 = time.perf_counter()

        status_code: int | None = None
        request_id: str | None = None
        bytes_received = 0
        line_bytes = 0
        exc: Exception | None = None
        protocol_error_detail: str | None = None
        parsed_result: dict[str, Any] | None = None

        ttft_ms: float | None = None
        first_token_ts: float | None = None
        last_token_ts: float | None = None
        itl_samples: list[float] = []
        non_empty_chunks = 0
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        finish_reason: str | None = None
        response_model: str | None = None
        saw_done = False

        try:
            async with self._client.stream(
                "POST",
                self.chat_path,
                content=body_bytes,
                headers=headers,
            ) as response:
                status_code = response.status_code
                request_id = response.headers.get("x-request-id") or None

                if status_code != 200:
                    raw_err = await response.aread()
                    bytes_received = len(raw_err)
                    err_parsed: Any = None
                    raw_text = raw_err.decode("utf-8", errors="replace")
                    if raw_err:
                        try:
                            err_parsed = json.loads(raw_text)
                        except (ValueError, json.JSONDecodeError):
                            err_parsed = None
                    if request_id is None and isinstance(err_parsed, dict):
                        rid = err_parsed.get("id") or err_parsed.get("request_id")
                        if isinstance(rid, str) and rid:
                            request_id = rid
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    record = RequestRecord(
                        run_id=run_id,
                        vu_id=vu_id,
                        iteration=iteration,
                        scenario=scenario,
                        step=step,
                        method="POST",
                        endpoint=self.chat_path,
                        started_at=started_at,
                        ended_at=started_at + (latency_ms / 1000.0),
                        latency_ms=latency_ms,
                        status_code=status_code,
                        success=False,
                        expected_status=False,
                        error_category=classify_error(status_code, None, expected=False),
                        error_detail=_extract_gateway_error(err_parsed, raw_text, status_code),
                        request_id=request_id,
                        bytes_sent=len(body_bytes),
                        bytes_received=bytes_received,
                        tags=tags,
                    )
                    return record, err_parsed if isinstance(err_parsed, dict) else None

                async for line in response.aiter_lines():
                    line_bytes += len(line.encode("utf-8")) + 1
                    stripped = line.strip()
                    if not stripped or stripped.startswith(":"):
                        continue
                    if not stripped.startswith("data:"):
                        continue

                    data_str = stripped[5:].strip()
                    if not data_str:
                        continue
                    if data_str == "[DONE]":
                        saw_done = True
                        break

                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError as parse_err:
                        exc = parse_err
                        protocol_error_detail = f"Malformed SSE JSON chunk: {parse_err.msg}"
                        break

                    if not isinstance(chunk, dict):
                        protocol_error_detail = "Malformed SSE chunk: expected JSON object"
                        break

                    if chunk.get("error"):
                        protocol_error_detail = _extract_gateway_error(chunk, data_str, status_code)
                        break

                    if request_id is None:
                        chunk_id = chunk.get("id")
                        if isinstance(chunk_id, str) and chunk_id:
                            request_id = chunk_id

                    if response_model is None:
                        c_model = chunk.get("model")
                        if isinstance(c_model, str) and c_model:
                            response_model = c_model

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])

                    choices = chunk.get("choices")
                    if isinstance(choices, list) and choices:
                        choice0 = choices[0]
                        if isinstance(choice0, dict):
                            delta = choice0.get("delta")
                            content_piece = ""
                            reasoning_piece = ""
                            if isinstance(delta, dict):
                                raw_c = delta.get("content")
                                raw_r = delta.get("reasoning_content")
                                if isinstance(raw_c, str):
                                    content_piece = raw_c
                                if isinstance(raw_r, str):
                                    reasoning_piece = raw_r
                            if content_piece or reasoning_piece:
                                now = time.perf_counter()
                                if first_token_ts is None:
                                    first_token_ts = now
                                    ttft_ms = (first_token_ts - t0) * 1000.0
                                elif last_token_ts is not None:
                                    itl_samples.append((now - last_token_ts) * 1000.0)
                                last_token_ts = now
                                non_empty_chunks += 1
                                if content_piece:
                                    content_parts.append(content_piece)
                                if reasoning_piece:
                                    reasoning_parts.append(reasoning_piece)

                            raw_finish = choice0.get("finish_reason")
                            if isinstance(raw_finish, str) and raw_finish:
                                finish_reason = raw_finish

                bytes_received = response.num_bytes_downloaded or line_bytes
        except Exception as err:
            exc = err

        total_ms = (time.perf_counter() - t0) * 1000.0
        duration_s = total_ms / 1000.0
        full_content = "".join(content_parts)
        full_reasoning = "".join(reasoning_parts)

        if exc is None and protocol_error_detail is None:
            if not saw_done and finish_reason is None:
                protocol_error_detail = (
                    "Broken or truncated SSE stream: missing [DONE] and finish_reason"
                )

        if completion_tokens is None:
            if non_empty_chunks > 0:
                completion_tokens = non_empty_chunks
            elif full_content or full_reasoning:
                completion_tokens = _estimate_text_tokens(full_content + full_reasoning)
            elif exc is None and protocol_error_detail is None:
                completion_tokens = 0

        if prompt_tokens is None and exc is None and protocol_error_detail is None:
            prompt_tokens = _estimate_messages_tokens(messages)

        tpot_ms: float | None = None
        if (
            ttft_ms is not None
            and completion_tokens is not None
            and completion_tokens >= 2
        ):
            tpot_ms = max(0.0, total_ms - ttft_ms) / max(1, completion_tokens - 1)

        tokens_per_second: float | None = None
        if completion_tokens is not None and completion_tokens > 0 and duration_s > 0:
            tokens_per_second = completion_tokens / duration_s

        streaming_metrics: StreamingMetrics | None = None
        if (
            ttft_ms is not None
            or completion_tokens is not None
            or prompt_tokens is not None
        ):
            streaming_metrics = StreamingMetrics(
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                itl_p50_ms=_percentile(itl_samples, 50.0),
                itl_p95_ms=_percentile(itl_samples, 95.0),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_per_second=tokens_per_second,
            )

        success = exc is None and protocol_error_detail is None and status_code == 200
        error_category: ErrorCategory
        error_detail: str | None
        if success:
            error_category = "none"
            error_detail = None
            parsed_result = {
                "id": request_id,
                "model": response_model or model,
                "content": full_content,
                "reasoning_content": full_reasoning,
                "finish_reason": finish_reason,
                "chunks": non_empty_chunks,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                },
            }
        elif protocol_error_detail is not None:
            error_category = "protocol_error"
            error_detail = protocol_error_detail
        else:
            error_category = classify_error(status_code, exc, expected=False)
            error_detail = f"{type(exc).__name__}: {exc}"[:500] if exc else "Streaming failed"

        record = RequestRecord(
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=step,
            method="POST",
            endpoint=self.chat_path,
            started_at=started_at,
            ended_at=started_at + duration_s,
            latency_ms=total_ms,
            status_code=status_code,
            success=success,
            expected_status=success,
            error_category=error_category,
            error_detail=error_detail,
            request_id=request_id,
            bytes_sent=len(body_bytes),
            bytes_received=bytes_received,
            streaming=streaming_metrics,
            tags=tags,
        )
        return record, parsed_result

    async def _execute_non_streaming(
        self,
        *,
        run_id: str,
        vu_id: int,
        iteration: int,
        scenario: str,
        model: str,
        messages: list[dict[str, str]],
        body_bytes: bytes,
        headers: dict[str, str],
        step: str,
        tags: dict[str, str],
    ) -> tuple[RequestRecord, dict[str, Any] | None]:
        started_at = time.time()
        t0 = time.perf_counter()

        status_code: int | None = None
        request_id: str | None = None
        bytes_received = 0
        parsed: Any = None
        raw_text = ""
        exc: Exception | None = None

        try:
            response = await self._client.post(
                self.chat_path,
                content=body_bytes,
                headers=headers,
            )
            status_code = response.status_code
            bytes_received = len(response.content)
            request_id = response.headers.get("x-request-id") or None
            raw_text = response.content.decode("utf-8", errors="replace")
            if response.content:
                try:
                    parsed = response.json()
                except (ValueError, json.JSONDecodeError) as parse_err:
                    if status_code == 200:
                        exc = parse_err
                    parsed = None
            elif status_code == 200:
                exc = json.JSONDecodeError("Empty JSON response", "", 0)
        except Exception as err:
            exc = err

        total_ms = (time.perf_counter() - t0) * 1000.0
        duration_s = total_ms / 1000.0

        if request_id is None and isinstance(parsed, dict):
            rid = parsed.get("id") or parsed.get("request_id")
            if isinstance(rid, str) and rid:
                request_id = rid

        expected_ok = exc is None and status_code == 200 and isinstance(parsed, dict)
        if exc is None and status_code == 200 and not isinstance(parsed, dict):
            exc = json.JSONDecodeError("Expected JSON object response", raw_text, 0)

        streaming_metrics: StreamingMetrics | None = None
        if expected_ok and isinstance(parsed, dict):
            usage = parsed.get("usage")
            prompt_tokens: int | None = None
            completion_tokens: int | None = None
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])

            if completion_tokens is None:
                content_text = ""
                choices = parsed.get("choices")
                if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                    msg = choices[0].get("message")
                    if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                        content_text = msg["content"]
                completion_tokens = _estimate_text_tokens(content_text)

            if prompt_tokens is None:
                prompt_tokens = _estimate_messages_tokens(messages)

            tps = (
                completion_tokens / duration_s
                if completion_tokens and duration_s > 0
                else None
            )
            streaming_metrics = StreamingMetrics(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_per_second=tps,
            )

        error_category = classify_error(status_code, exc, expected=expected_ok)
        error_detail: str | None = None
        if not expected_ok:
            if exc is not None:
                error_detail = f"{type(exc).__name__}: {exc}"[:500]
            else:
                error_detail = _extract_gateway_error(parsed, raw_text, status_code)

        record = RequestRecord(
            run_id=run_id,
            vu_id=vu_id,
            iteration=iteration,
            scenario=scenario,
            step=step,
            method="POST",
            endpoint=self.chat_path,
            started_at=started_at,
            ended_at=started_at + duration_s,
            latency_ms=total_ms,
            status_code=status_code,
            success=expected_ok,
            expected_status=expected_ok,
            error_category=error_category,
            error_detail=error_detail,
            request_id=request_id,
            bytes_sent=len(body_bytes),
            bytes_received=bytes_received,
            streaming=streaming_metrics,
            tags=tags,
        )
        return record, parsed if isinstance(parsed, dict) else None
