from __future__ import annotations

import logging
from typing import AsyncIterator, Optional

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from deepseek_reasoning_proxy import __version__
from deepseek_reasoning_proxy.chat import buffer_json_and_record, sse_passthrough_and_record
from deepseek_reasoning_proxy.config import settings
from deepseek_reasoning_proxy.headers import build_upstream_headers, filter_upstream_response_headers
from deepseek_reasoning_proxy.message_patch import build_patched_body
from deepseek_reasoning_proxy.reasoning_store import store

log = logging.getLogger(__name__)

app = FastAPI(
    title="DeepSeek Reasoning Proxy",
    version=__version__,
    summary="OpenAI-compatible proxy that backfills reasoning_content for DeepSeek-style thinking models",
)


def _cors_origins() -> list[str]:
    v = settings.cors_origins.strip()
    if v == "*":
        return ["*"]
    return [p.strip() for p in v.split(",") if p.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=True if settings.cors_origins.strip() != "*" else False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _startup() -> None:
    logging.basicConfig(level=settings.log_level.upper())


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


def _upstream_url(request: Request, upstream_path: str) -> str:
    base = settings.upstream_base_url.rstrip("/")
    q = request.url.query
    url = f"{base}{upstream_path}"
    if q:
        url = f"{url}?{q}"
    return url


def _session_id(request: Request) -> Optional[str]:
    sid = request.headers.get(settings.session_header)
    if sid and sid.strip():
        return sid.strip()
    return None


def _is_sse(upstream: httpx.Response) -> bool:
    ct = (upstream.headers.get("content-type") or "").lower()
    return "text/event-stream" in ct or "event-stream" in ct


@app.api_route("/v1/chat/completions", methods=["POST"])
async def chat_completions(request: Request) -> Response:
    body = await request.body()
    sid = _session_id(request)
    patched = build_patched_body(body, session_id=sid, store=store)
    if patched != body:
        log.info("Patched chat/completions request body (%s -> %s bytes)", len(body), len(patched))

    url = _upstream_url(request, "/v1/chat/completions")
    headers = build_upstream_headers(request.headers)
    timeout = httpx.Timeout(settings.request_timeout_seconds)

    client = httpx.AsyncClient(timeout=timeout, http2=True, follow_redirects=True)
    try:
        req = client.build_request("POST", url, headers=headers, content=patched)
        upstream = await client.send(req, stream=True)
    except Exception:
        await client.aclose()
        raise

    if _is_sse(upstream):

        async def gen() -> AsyncIterator[bytes]:
            try:
                async for part in sse_passthrough_and_record(upstream, session_id=sid):
                    yield part
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(
            gen(),
            status_code=upstream.status_code,
            headers=filter_upstream_response_headers(dict(upstream.headers)),
            media_type=upstream.headers.get("content-type") or "text/event-stream",
        )

    try:
        status, hdrs, out_body = await buffer_json_and_record(upstream, session_id=sid)
    finally:
        await upstream.aclose()
        await client.aclose()

    return Response(
        content=out_body,
        status_code=status,
        headers=filter_upstream_response_headers(hdrs),
    )


@app.api_route("/v1/{rest:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"])
async def forward_v1(rest: str, request: Request) -> Response:
    path = f"/v1/{rest}"
    method = request.method.upper()

    body = b""
    if method in ("POST", "PUT", "PATCH", "DELETE"):
        body = await request.body()

    url = _upstream_url(request, path)
    hdrs = build_upstream_headers(request.headers)
    timeout = httpx.Timeout(settings.request_timeout_seconds)

    client = httpx.AsyncClient(timeout=timeout, http2=True, follow_redirects=True)
    try:
        req = client.build_request(method, url, headers=hdrs, content=body or None)
        upstream = await client.send(req, stream=True)
    except Exception:
        await client.aclose()
        raise

    if _is_sse(upstream):

        async def passthrough() -> AsyncIterator[bytes]:
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await client.aclose()

        return StreamingResponse(
            passthrough(),
            status_code=upstream.status_code,
            headers=filter_upstream_response_headers(dict(upstream.headers)),
            media_type=upstream.headers.get("content-type") or "text/event-stream",
        )

    try:
        content = await upstream.aread()
        status_code = upstream.status_code
        out_hdrs = dict(upstream.headers)
    finally:
        await upstream.aclose()
        await client.aclose()

    return Response(
        content=content,
        status_code=status_code,
        headers=filter_upstream_response_headers(out_hdrs),
    )


@app.exception_handler(Exception)
async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
    log.exception("Unhandled error")
    return JSONResponse(status_code=500, content={"error": {"message": str(exc), "type": "proxy_error"}})
