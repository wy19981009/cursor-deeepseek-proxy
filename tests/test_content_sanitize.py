from __future__ import annotations

import json

from deepseek_reasoning_proxy.content_sanitize import content_to_text_only, sanitize_messages_for_upstream
from deepseek_reasoning_proxy.message_patch import build_patched_body
from deepseek_reasoning_proxy.reasoning_store import ReasoningStore


def test_image_url_array_becomes_text() -> None:
    content = [
        {"type": "text", "text": "see this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
    ]
    out, changed = content_to_text_only(content)
    assert changed is True
    assert isinstance(out, str)
    assert "see this" in out
    assert "Image" in out or "omitted" in out


def test_build_patched_body_strips_images_without_reasoning_inject() -> None:
    store = ReasoningStore()
    body = json.dumps(
        {
            "model": "deepseek-v4-pro",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hi"},
                        {"type": "image_url", "image_url": {"url": "http://x"}},
                    ],
                }
            ],
        }
    ).encode()

    patched = build_patched_body(body, session_id=None, store=store)
    assert patched != body
    data = json.loads(patched.decode())
    assert isinstance(data["messages"][0]["content"], str)
    assert "image_url" not in patched.decode()


def test_sanitize_many_messages_index() -> None:
    messages = [{"role": "user", "content": "ok"}] * 63
    messages.append(
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "data:x"}}],
        }
    )
    out, n = sanitize_messages_for_upstream(messages)
    assert n == 1
    assert isinstance(out[63]["content"], str)
