from __future__ import annotations

import uvicorn

from deepseek_reasoning_proxy.config import settings


def main() -> None:
    uvicorn.run(
        "deepseek_reasoning_proxy.app:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )


if __name__ == "__main__":
    main()
