from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from deepseek_reasoning_proxy.config import settings
from deepseek_reasoning_proxy.content_sanitize import sanitize_messages_for_upstream
from deepseek_reasoning_proxy.normalize import normalize_assistant_message
from deepseek_reasoning_proxy.reasoning_store import ReasoningStore, message_content_fingerprint

log = logging.getLogger(__name__)


def assistant_had_tool_calls(message: Dict[str, Any]) -> bool:
    if message.get("function_call"):
        return True
    tcs = message.get("tool_calls")
    return isinstance(tcs, list) and len(tcs) > 0


def _reasoning_field_absent(message: Dict[str, Any]) -> bool:
    return "reasoning_content" not in message or message.get("reasoning_content") is None


def _reasoning_field_empty(message: Dict[str, Any]) -> bool:
    rc = message.get("reasoning_content")
    return rc is None or (isinstance(rc, str) and rc == "")


def needs_reasoning_injection(message: Dict[str, Any]) -> bool:
    """
    DeepSeek thinking + tool_calls: prior assistant turns with tool_calls must include
    reasoning_content on replay. Cursor often omits the key or sends "".
    """
    if message.get("role") != "assistant":
        return False

    if assistant_had_tool_calls(message):
        return _reasoning_field_absent(message) or _reasoning_field_empty(message)

    if _reasoning_field_absent(message):
        return settings.inject_empty_reasoning_when_missing

    return False


def inject_reasoning_into_messages(
    messages: List[Dict[str, Any]],
    *,
    session_id: Optional[str],
    store: ReasoningStore,
) -> Tuple[List[Dict[str, Any]], int]:
    injected = 0
    assistant_index = 0
    out: List[Dict[str, Any]] = []

    for msg in messages:
        if msg.get("role") != "assistant":
            out.append(msg)
            continue

        if not needs_reasoning_injection(msg):
            assistant_index += 1
            out.append(msg)
            continue

        reasoning: Optional[str] = None
        if session_id:
            reasoning = store.get_for_session_index(session_id, assistant_index)

        if reasoning is None:
            fp_msg = normalize_assistant_message(msg)
            reasoning = store.get_for_fingerprint(message_content_fingerprint(fp_msg))

        if reasoning is None and settings.inject_empty_reasoning_when_missing:
            reasoning = ""

        if reasoning is not None:
            new_msg = dict(msg)
            new_msg["reasoning_content"] = reasoning
            injected += 1
            log.info(
                "Injected reasoning_content (len=%s) assistant_index=%s session=%s tool_calls=%s",
                len(reasoning),
                assistant_index,
                session_id or "-",
                assistant_had_tool_calls(msg),
            )
            out.append(new_msg)
        else:
            log.warning(
                "Missing reasoning_content and no cache hit assistant_index=%s tool_calls=%s",
                assistant_index,
                assistant_had_tool_calls(msg),
            )
            out.append(msg)

        assistant_index += 1

    return out, injected


def build_patched_body(body: bytes, *, session_id: Optional[str], store: ReasoningStore) -> bytes:
    try:
        data = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return body

    messages = data.get("messages")
    if not isinstance(messages, list):
        return body

    normalized: List[Dict[str, Any]] = []
    for m in messages:
        if isinstance(m, dict):
            normalized.append(m)

    sanitized, media_converted = sanitize_messages_for_upstream(normalized)
    patched, inject_count = inject_reasoning_into_messages(sanitized, session_id=session_id, store=store)

    if inject_count == 0 and media_converted == 0:
        return body

    data["messages"] = patched
    return json.dumps(data, ensure_ascii=False).encode("utf-8")
