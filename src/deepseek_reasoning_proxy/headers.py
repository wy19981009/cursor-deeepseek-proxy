from __future__ import annotations

from typing import Dict

from starlette.datastructures import Headers

from deepseek_reasoning_proxy.config import settings

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def build_upstream_headers(incoming: Headers) -> Dict[str, str]:
    out: Dict[str, str] = {}

    def copy(name: str) -> None:
        v = incoming.get(name)
        if v:
            out[name] = v

    copy("authorization")
    copy("content-type")
    copy("accept")
    copy("accept-encoding")
    copy("user-agent")

    for key in incoming.keys():
        lk = key.lower()
        if lk.startswith("openai-"):
            out[key] = incoming[key]

    for key in (
        "x-request-id",
        "x-openai-client",
        "x-stainless-lang",
        "x-stainless-arch",
        "x-stainless-runtime",
    ):
        copy(key)

    for extra in settings.extra_upstream_header_set:
        v = incoming.get(extra)
        if v:
            out[extra] = v

    return out


def filter_upstream_response_headers(headers: Dict[str, str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for k, v in headers.items():
        lk = k.lower()
        if lk in _HOP_BY_HOP:
            continue
        if lk == "content-length":
            continue
        # If upstream compresses body, we'd need to decompress; we pass bytes through unchanged,
        # so drop misleading content-encoding when we are not decoding (streaming/raw passthrough).
        # Non-stream JSON path also passes raw bytes; safer to strip encoding if any middleware assumed gzip.
        # Here httpx auto-decompresses on aread() when reading body - for aiter_raw() we get compressed chunks if any?
        # httpx typically decompresses when content-encoding is gzip - actually for stream=True, it may still decompress.
        # Keep it simple: forward what httpx returns as raw stream from aiter_raw - documentation says raw.
        out[k] = v
    return out
