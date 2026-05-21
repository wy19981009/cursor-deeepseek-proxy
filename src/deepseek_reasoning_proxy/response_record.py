from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from deepseek_reasoning_proxy.normalize import normalize_assistant_message
from deepseek_reasoning_proxy.reasoning_store import ReasoningStore

log = logging.getLogger(__name__)


def _merge_tool_call_delta(existing: Dict[str, Any], delta: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(existing)
    for k, v in delta.items():
        if k in ("function",):
            fn = dict(out.get("function") or {})
            if isinstance(v, dict):
                for fk, fv in v.items():
                    if fk == "arguments":
                        fn[fk] = str(fn.get("arguments", "")) + str(fv or "")
                    elif fv is not None:
                        fn[fk] = fv
            out["function"] = fn
        elif v is not None:
            out[k] = v
    return out


@dataclass
class ChoiceAccumulator:
    reasoning_parts: List[str] = field(default_factory=list)
    content_parts: List[str] = field(default_factory=list)
    tool_calls_by_index: Dict[int, Dict[str, Any]] = field(default_factory=dict)

    def apply_delta(self, delta: Dict[str, Any]) -> None:
        rc = delta.get("reasoning_content")
        if rc is None:
            rc = delta.get("reasoning")
        if isinstance(rc, str) and rc:
            # Full assistant `message` chunks (not incremental deltas) replace reasoning.
            if delta.get("tool_calls") is not None:
                self.reasoning_parts = [rc]
            else:
                self.reasoning_parts.append(rc)

        c = delta.get("content")
        if isinstance(c, str) and c:
            self.content_parts.append(c)

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index")
                if not isinstance(idx, int):
                    continue
                prev = self.tool_calls_by_index.get(idx, {})
                self.tool_calls_by_index[idx] = _merge_tool_call_delta(prev, tc)

    def build_assistant_message(self) -> Dict[str, Any]:
        tool_calls: Optional[List[Dict[str, Any]]] = None
        if self.tool_calls_by_index:
            tool_calls = []
            for i in sorted(self.tool_calls_by_index.keys()):
                tool_calls.append(self.tool_calls_by_index[i])

        msg: Dict[str, Any] = {
            "role": "assistant",
            "content": "".join(self.content_parts) if self.content_parts else "",
        }
        if tool_calls:
            msg["tool_calls"] = tool_calls

        reasoning = "".join(self.reasoning_parts)
        # Always set when we had tool calls (DeepSeek replay requires the field).
        if reasoning or tool_calls:
            msg["reasoning_content"] = reasoning
        return msg

    def reasoning_joined(self) -> str:
        return "".join(self.reasoning_parts)


def record_from_chat_response_json(data: Any, *, session_id: Optional[str], store: ReasoningStore) -> None:
    if not isinstance(data, dict):
        return
    choices = data.get("choices")
    if not isinstance(choices, list):
        return

    for ch in choices:
        if not isinstance(ch, dict):
            continue
        msg = ch.get("message")
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "assistant":
            continue

        rc = msg.get("reasoning_content")
        reasoning_str: Optional[str]
        if isinstance(rc, str):
            reasoning_str = rc
        elif rc is None:
            reasoning_str = ""
        else:
            reasoning_str = str(rc)

        try:
            store.record_assistant(
                session_id=session_id,
                message=normalize_assistant_message(msg),
                reasoning_content=reasoning_str,
            )
        except Exception:
            log.exception("Failed to record assistant reasoning from JSON response")


def record_from_stream_finish(
    accumulators: Dict[int, ChoiceAccumulator],
    *,
    session_id: Optional[str],
    store: ReasoningStore,
) -> None:
    """Persist reasoning after a streaming generation completes."""

    # For tool-call heavy turns, content may be empty; still record reasoning if present.
    for _idx, acc in accumulators.items():
        msg = acc.build_assistant_message()
        reasoning = msg.get("reasoning_content")
        if reasoning is None:
            reasoning = acc.reasoning_joined()
        try:
            store.record_assistant(
                session_id=session_id,
                message=normalize_assistant_message(msg),
                reasoning_content=reasoning,
            )
        except Exception:
            log.exception("Failed to record assistant reasoning from stream end")


def parse_sse_json_payload(event: bytes) -> Optional[Dict[str, Any]]:
    """
    Parse a single SSE `data: ...` JSON chunk (OpenAI-style stream).
    Returns None for [DONE] / ignorable events.
    """
    text = event.decode("utf-8", errors="replace")
    data_payload: Optional[str] = None
    for line in text.splitlines():
        line = line.rstrip("\r")
        if not line.startswith("data:"):
            continue
        data_payload = line[len("data:") :].lstrip()
        break
    if data_payload is None:
        return None
    if data_payload.strip() == "[DONE]":
        return None
    try:
        obj = json.loads(data_payload)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        log.debug("Skipping non-JSON SSE payload: %r", data_payload[:200])
        return None