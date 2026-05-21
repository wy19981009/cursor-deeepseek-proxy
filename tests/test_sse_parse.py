from __future__ import annotations

from deepseek_reasoning_proxy.response_record import parse_sse_json_payload

def test_parse_sse_json_payload_basic() -> None:
    event = b'data: {"choices":[{"delta":{"reasoning_content":"abc"}}]}\n'
    obj = parse_sse_json_payload(event + b"\n\n")
    assert obj is not None
    assert obj["choices"][0]["delta"]["reasoning_content"] == "abc"


def test_parse_sse_done() -> None:
    assert parse_sse_json_payload(b"data: [DONE]\n\n") is None
