"""ASGI entrypoint: `uvicorn app.asgi:app`. Kept separate so importing `app.main` has no side effects."""
import os

from .main import create_app

app = create_app(db_path=os.getenv("DB_PATH", "agentnet.db"))
