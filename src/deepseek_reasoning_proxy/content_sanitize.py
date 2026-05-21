from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from deepseek_reasoning_proxy.config import settings

log = logging.getLogger(__name__)

# OpenAI-style multimodal part types Cursor may send that DeepSeek chat API rejects.
_UNSUPPORTED_PART_TYPES = frozenset(
    {
        "image_url",
        "image",
        "input_audio",
        "audio",
        "video",
        "file",
        "document",
    }
)


def _text_from_part(part: Dict[str, Any]) -> Tuple[str, bool]:
    """Return (text, was_converted_from_non_text)."""
    ptype = part.get("type")
    if ptype == "text":
        text = part.get("text")
        return (text if isinstance(text, str) else str(text or "")), False

    if ptype in _UNSUPPORTED_PART_TYPES:
        return settings.multimodal_placeholder, True

    if ptype:
        return f"[{settings.multimodal_placeholder} type={ptype}]", True

    return settings.multimodal_placeholder, True


def content_to_text_only(content: Any) -> Tuple[Any, bool]:
    """
    DeepSeek chat completions expect string `content` (text only).
    Cursor may send OpenAI multimodal arrays with image_url parts.
    """
    if content is None:
        return "", False

    if isinstance(content, str):
        return content, False

    if isinstance(content, dict):
        # Rare single-part object
        text, changed = _text_from_part(content)
        return text, changed

    if not isinstance(content, list):
        return str(content), True

    texts: List[str] = []
    changed = False
    for part in content:
        if isinstance(part, str):
            texts.append(part)
            continue
        if not isinstance(part, dict):
            changed = True
            continue
        text, part_changed = _text_from_part(part)
        texts.append(text)
        changed = changed or part_changed

    if not texts:
        return settings.multimodal_placeholder, True

    merged = "\n".join(t for t in texts if t)
    if not merged.strip():
        return settings.multimodal_placeholder, True

    return merged, changed


def sanitize_message_content(message: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
    """Return (message, number_of_content_fields converted)."""
    if "content" not in message:
        return message, 0

    new_content, changed = content_to_text_only(message.get("content"))
    if not changed:
        return message, 0

    out = dict(message)
    out["content"] = new_content
    return out, 1


def sanitize_messages_for_upstream(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    if not settings.strip_multimodal_content:
        return messages, 0

    out: List[Dict[str, Any]] = []
    converted = 0
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        new_msg, n = sanitize_message_content(msg)
        if n:
            log.info("Converted multimodal content to text at messages[%s] role=%s", i, msg.get("role"))
            converted += n
        out.append(new_msg)

    return out, converted
