from __future__ import annotations

import json
import logging
import re
from typing import AsyncIterator, Dict, Optional, Tuple

import httpx

from deepseek_reasoning_proxy.reasoning_store import store
from deepseek_reasoning_proxy.response_record import (
    ChoiceAccumulator,
    parse_sse_json_payload,
    record_from_chat_response_json,
    record_from_stream_finish,
)

log = logging.getLogger(__name__)

_SSE_SPLIT = re.compile(br"(?:\r\n\r\n|\n\n)")


def split_sse_complete_events(buf: bytes) -> Tuple[list[bytes], bytes]:
    """Split into complete SSE event frames; last piece may be incomplete."""
    if not buf:
        return [], b""
    parts = _SSE_SPLIT.split(buf)
    if len(parts) == 1:
        return [], buf
    *complete, rest = parts
    return list(complete), rest


async def sse_passthrough_and_record(
    upstream: httpx.Response,
    *,
    session_id: Optional[str],
) -> AsyncIterator[bytes]:
    """
    Forward upstream SSE bytes to the client while recording reasoning deltas.
    """
    buf = b""
    acc: Dict[int, ChoiceAccumulator] = {}
    recorded_choice: set[int] = set()

    async for chunk in upstream.aiter_raw():
        buf += chunk
        frames, buf = split_sse_complete_events(buf)
        for frame in frames:
            yield frame + b"\n\n"

            obj = parse_sse_json_payload(frame + b"\n\n")
            if obj is None:
                continue

            choices = obj.get("choices")
            if not isinstance(choices, list):
                continue

            for i, choice in enumerate(choices):
                if not isinstance(choice, dict):
                    continue
                idx = choice.get("index")
                if not isinstance(idx, int):
                    idx = i

                delta = choice.get("delta")
                if isinstance(delta, dict):
                    a = acc.setdefault(idx, ChoiceAccumulator())
                    a.apply_delta(delta)

                message = choice.get("message")
                if isinstance(message, dict) and message.get("role") == "assistant":
                    a = acc.setdefault(idx, ChoiceAccumulator())
                    a.apply_delta(message)

                fr = choice.get("finish_reason")
                if fr and idx not in recorded_choice:
                    recorded_choice.add(idx)
                    single = acc.get(idx) or ChoiceAccumulator()
                    record_from_stream_finish({idx: single}, session_id=session_id, store=store)

    if buf:
        yield buf

    pending = {idx: acc[idx] for idx in acc if idx not in recorded_choice}
    if pending:
        record_from_stream_finish(pending, session_id=session_id, store=store)


async def buffer_json_and_record(upstream: httpx.Response, *, session_id: Optional[str]) -> Tuple[int, dict, bytes]:
    body = await upstream.aread()
    try:
        data = json.loads(body.decode("utf-8"))
        if isinstance(data, dict):
            record_from_chat_response_json(data, session_id=session_id, store=store)
        return upstream.status_code, dict(upstream.headers), body
    except Exception:
        log.debug("Could not JSON-record response; passing through", exc_info=True)
        return upstream.status_code, dict(upstream.headers), body
