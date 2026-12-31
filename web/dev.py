"""Runs the site on your own PC: python dev.py, then open http://localhost:8000

Vercel doesn't use this file. It serves public/ itself and runs app.py.
"""
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).parent
load_dotenv(HERE.parent / ".env")  # before importing app, which needs the keys

import uvicorn  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from app import app  # noqa: E402

app.mount("/", StaticFiles(directory=HERE / "public"))

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
