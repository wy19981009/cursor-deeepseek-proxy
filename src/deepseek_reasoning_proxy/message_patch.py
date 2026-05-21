from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from deepseek_reasoning_proxy.config import settings
from deepseek_reasoning_proxy.reasoning_store import ReasoningStore, message_content_fingerprint

log = logging.getLogger(__name__)


def _has_nonempty_reasoning(message: Dict[str, Any]) -> bool:
    rc = message.get("reasoning_content", None)
    if rc is None:
        return False
    if isinstance(rc, str):
        return True
    return bool(rc)


def count_assistant_messages(messages: List[Dict[str, Any]]) -> int:
    return sum(1 for m in messages if m.get("role") == "assistant")


def inject_reasoning_into_messages(
    messages: List[Dict[str, Any]],
    *,
    session_id: Optional[str],
    store: ReasoningStore,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Return (possibly shallow-copied messages, number of injected fields).
    """
    injected = 0
    assistant_index = 0
    out: List[Dict[str, Any]] = []

    for msg in messages:
        if msg.get("role") != "assistant":
            out.append(msg)
            continue

        if _has_nonempty_reasoning(msg):
            assistant_index += 1
            out.append(msg)
            continue

        reasoning: Optional[str] = None
        if session_id:
            reasoning = store.get_for_session_index(session_id, assistant_index)

        if reasoning is None:
            reasoning = store.get_for_fingerprint(message_content_fingerprint(msg))

        if reasoning is None and settings.inject_empty_reasoning_when_missing:
            reasoning = ""

        if reasoning is not None:
            new_msg = dict(msg)
            new_msg["reasoning_content"] = reasoning
            injected += 1
            log.debug(
                "Injected reasoning_content for assistant turn index=%s session=%s",
                assistant_index,
                session_id or "-",
            )
            out.append(new_msg)
        else:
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

    patched, count = inject_reasoning_into_messages(normalized, session_id=session_id, store=store)
    if count == 0:
        return body

    data["messages"] = patched
    return json.dumps(data, ensure_ascii=False).encode("utf-8")
