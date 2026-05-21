from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from deepseek_reasoning_proxy.config import settings
from deepseek_reasoning_proxy.ttl_cache import TTLCache


def _stable_json_for_fingerprint(obj: Any) -> str:
    """Deterministic JSON for hashing assistant message bodies."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def message_content_fingerprint(message: Dict[str, Any]) -> str:
    """
    Fingerprint an assistant message for caching. Uses content + tool_calls if present.
    """
    payload = {
        "role": message.get("role"),
        "content": message.get("content"),
        "tool_calls": message.get("tool_calls"),
        "function_call": message.get("function_call"),
    }
    raw = _stable_json_for_fingerprint(payload)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class SessionReasoningState:
    """Tracks assistant turns in-order for a session id."""

    assistant_reasonings: List[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def snapshot_pairs(self) -> int:
        with self._lock:
            return len(self.assistant_reasonings)

    def get_reasoning_for_index(self, assistant_index: int) -> Optional[str]:
        with self._lock:
            if assistant_index < 0 or assistant_index >= len(self.assistant_reasonings):
                return None
            return self.assistant_reasonings[assistant_index]

    def append_assistant_reasoning(self, reasoning: Optional[str]) -> None:
        r = reasoning if reasoning is not None else ""
        with self._lock:
            self.assistant_reasonings.append(r)

    def reset(self) -> None:
        with self._lock:
            self.assistant_reasonings.clear()


class ReasoningStore:
    """
    Stores reasoning_content from upstream so later rounds can patch client omissions.

    Two retrieval strategies:
    - Session-ordered list (requires stable `X-Reasoning-Session-Id`-style header)
    - Content fingerprint map (works without session ids for typical chat history replay)
    """

    def __init__(self) -> None:
        self._sessions: TTLCache[str, SessionReasoningState] = TTLCache(
            max_items=max(1, settings.cache_max_entries // 2),
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self._by_fingerprint: TTLCache[str, str] = TTLCache(
            max_items=settings.cache_max_entries,
            ttl_seconds=settings.cache_ttl_seconds,
        )
        self._session_lock = threading.Lock()

    def _get_or_create_session(self, session_id: str) -> SessionReasoningState:
        existing = self._sessions.get(session_id)
        if existing is not None:
            return existing
        with self._session_lock:
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing
            state = SessionReasoningState()
            self._sessions.set(session_id, state)
            return state

    def get_for_session_index(self, session_id: str, assistant_index: int) -> Optional[str]:
        state = self._sessions.get(session_id)
        if state is None:
            return None
        return state.get_reasoning_for_index(assistant_index)

    def get_for_fingerprint(self, fingerprint: str) -> Optional[str]:
        return self._by_fingerprint.get(fingerprint)

    def record_assistant(
        self,
        *,
        session_id: Optional[str],
        message: Dict[str, Any],
        reasoning_content: Optional[str],
    ) -> None:
        fp = message_content_fingerprint(message)
        rc = reasoning_content if reasoning_content is not None else ""
        self._by_fingerprint.set(fp, rc)

        if session_id:
            state = self._get_or_create_session(session_id)
            state.append_assistant_reasoning(rc)


store = ReasoningStore()
