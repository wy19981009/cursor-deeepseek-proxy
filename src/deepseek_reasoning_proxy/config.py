from __future__ import annotations

from typing import FrozenSet

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DSP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Upstream OpenAI-compatible API base, no trailing slash.
    upstream_base_url: str = Field(
        default="https://api.deepseek.com",
        description="Base URL for the upstream API (DeepSeek or compatible).",
    )

    # Where our proxy listens.
    host: str = "0.0.0.0"
    port: int = 18080

    # Prefer passing a stable id from the client (or a gateway). If absent, content-hash fallback is used.
    session_header: str = "X-Reasoning-Session-Id"

    # Cache sizing (in-memory).
    cache_max_entries: int = 100_000
    cache_ttl_seconds: int = 7 * 24 * 60 * 60

    # If true, inject "" when cache misses on non-tool assistant turns (tool-call turns always get injection attempt).
    inject_empty_reasoning_when_missing: bool = True

    # Cursor may attach screenshots as image_url; DeepSeek chat API only accepts text content.
    strip_multimodal_content: bool = True
    multimodal_placeholder: str = (
        "[Image or non-text attachment omitted by proxy — upstream API accepts text only.]"
    )

    log_level: str = "INFO"

    # Forward these request header names to upstream (lowercase keys compared case-insensitively).
    extra_upstream_headers: str = ""

    cors_origins: str = "*"

    # Streaming: max buffered bytes per upstream chunk before forcing flush (safety valve).
    max_stream_copy_chunk: int = 1024 * 1024

    request_timeout_seconds: float = 600.0

    @property
    def extra_upstream_header_set(self) -> FrozenSet[str]:
        if not self.extra_upstream_headers.strip():
            return frozenset()
        parts = [p.strip().lower() for p in self.extra_upstream_headers.split(",")]
        return frozenset(p for p in parts if p)


settings = Settings()
