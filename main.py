"""Launcher so `uvicorn main:app` works from the project root.

Run from this directory:
  uvicorn main:app --reload --host 0.0.0.0 --port 8000

Alternatively, run from the app directory:
  cd app && uvicorn main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import sys
from pathlib import Path

# Set Vertex/Gemini env from app/.env BEFORE any google.* code is loaded
_app_dir = Path(__file__).resolve().parent / "app"
_env_file = _app_dir / ".env"
if _env_file.exists():
    from dotenv import load_dotenv
    load_dotenv(_env_file)
    use_vertex = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().upper() in ("TRUE", "1", "YES")
    if use_vertex:
        os.environ.pop("GOOGLE_API_KEY", None)
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "True"

sys.path.insert(0, str(_app_dir))

from main import app  # noqa: E402  # resolves to app/main.py

__all__ = ["app"]
