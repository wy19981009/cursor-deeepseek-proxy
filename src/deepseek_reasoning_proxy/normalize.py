from __future__ import annotations

import json
from typing import Any, Dict, List, Optional


def normalize_content(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        # OpenAI multimodal content parts
        try:
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            return str(value)
    return str(value)


def normalize_tool_calls(tool_calls: Any) -> Optional[List[Dict[str, Any]]]:
    if not tool_calls or not isinstance(tool_calls, list):
        return None

    normalized: List[Dict[str, Any]] = []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function")
        if not isinstance(fn, dict):
            fn = {}
        args = fn.get("arguments")
        if args is not None and not isinstance(args, str):
            try:
                args = json.dumps(args, ensure_ascii=False, sort_keys=True)
            except (TypeError, ValueError):
                args = str(args)
        normalized.append(
            {
                "id": tc.get("id"),
                "type": tc.get("type") or "function",
                "function": {
                    "name": fn.get("name"),
                    "arguments": args if args is not None else "",
                },
            }
        )

    if not normalized:
        return None

    normalized.sort(key=lambda x: str(x.get("id") or ""))
    return normalized


def normalize_assistant_message(message: Dict[str, Any]) -> Dict[str, Any]:
    """Canonical shape for fingerprinting and cache lookup."""
    out: Dict[str, Any] = {
        "role": "assistant",
        "content": normalize_content(message.get("content")),
    }
    tcs = normalize_tool_calls(message.get("tool_calls"))
    if tcs:
        out["tool_calls"] = tcs
    fc = message.get("function_call")
    if isinstance(fc, dict) and fc:
        out["function_call"] = fc
    return out
