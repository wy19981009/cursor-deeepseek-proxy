from __future__ import annotations

from deepseek_reasoning_proxy.message_patch import inject_reasoning_into_messages
from deepseek_reasoning_proxy.reasoning_store import ReasoningStore


def test_inject_from_fingerprint_cache() -> None:
    store = ReasoningStore()

    assistant_msg = {"role": "assistant", "content": "hi", "reasoning_content": "think"}
    store.record_assistant(session_id=None, message=assistant_msg, reasoning_content="think")

    messages = [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "hi"},
    ]

    patched, n = inject_reasoning_into_messages(messages, session_id=None, store=store)
    assert n == 1
    assert patched[1]["reasoning_content"] == "think"


def test_session_index_precedence() -> None:
    store = ReasoningStore()

    store.record_assistant(
        session_id="s1",
        message={"role": "assistant", "content": "a"},
        reasoning_content="rA",
    )
    store.record_assistant(
        session_id="s1",
        message={"role": "assistant", "content": "b"},
        reasoning_content="rB",
    )

    messages = [
        {"role": "assistant", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]
    patched, n = inject_reasoning_into_messages(messages, session_id="s1", store=store)
    assert n == 2
    assert patched[0]["reasoning_content"] == "rA"
    assert patched[1]["reasoning_content"] == "rB"
