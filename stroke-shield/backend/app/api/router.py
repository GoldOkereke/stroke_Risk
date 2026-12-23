"""API router.

This collects all endpoint routers under one top-level router so `main.py` only
needs to include a single object.
"""

from __future__ import annotations

from fastapi import APIRouter

from app.api.endpoints import cardiac, demo, fusion, neurological, neuro_tests


api_router = APIRouter()

# Each router already has its own prefix (e.g. `/api/cardiac`).
api_router.include_router(cardiac.router)
api_router.include_router(neurological.router)
api_router.include_router(neuro_tests.router)
api_router.include_router(fusion.router)
api_router.include_router(demo.router)

