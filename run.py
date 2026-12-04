"""One-command launcher for Video AutoCut Studio UI and FastAPI server."""

from __future__ import annotations

import uvicorn

from app.config import settings


def main() -> None:
    print(f"Starting Video AutoCut Studio at http://{settings.app_host}:{settings.app_port}")
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
