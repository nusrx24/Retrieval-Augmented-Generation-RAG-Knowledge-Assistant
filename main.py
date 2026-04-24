"""
main.py
--------
ASGI entrypoint for the RAG Knowledge Assistant.

Usage:
  Development:  uvicorn main:app --reload --host 0.0.0.0 --port 8000
  Production:   uvicorn main:app --workers 4 --host 0.0.0.0 --port 8000
"""

from app.api.server import create_app

app = create_app()


if __name__ == "__main__":
    import uvicorn
    from app.core.config import get_settings

    settings = get_settings()
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        log_level=settings.log_level,
        reload=False,  # Set to True for development
    )
