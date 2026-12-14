"""FastAPI application entry point.

Run from the backend folder:
    uvicorn app.main:app --reload --port 8000

(backend/main.py re-exports this same `app`, so `uvicorn main:app` also works.)
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.endpoints import cardiac, demo, fusion, neuro_tests, neurological
from app.core.config import get_settings
from app.core.logging import logger
from app.db.session import init_db

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Tables are created on startup if they do not exist; nothing is dropped.
    init_db()
    logger.info("Stroke Shield API starting (env=%s)", settings.app_env)
    yield


app = FastAPI(
    title=settings.app_name,
    debug=settings.debug,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.effective_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cardiac.router, prefix="/api/cardiac", tags=["cardiac"])
app.include_router(demo.router, prefix="/api/demo", tags=["demo"])
app.include_router(fusion.router, prefix="/api/fusion", tags=["fusion"])
app.include_router(neurological.router, prefix="/api/neurological", tags=["neurological"])
app.include_router(neuro_tests.router, prefix="/api/neuro-tests", tags=["neuro-tests"])


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    return {"status": "ok"}
