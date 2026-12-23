"""FastAPI main application.

This file wires together:
- the FastAPI app object
- CORS middleware
- endpoint routers

Order matters:
1) create the app
2) add middleware (CORS)
3) include routers
4) define root/health endpoints
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.endpoints import cardiac, demo, fusion, neurological, neuro_tests
from app.core.config import get_settings
from app.db.session import Base, engine

# 1) Create app FIRST.
settings = get_settings()

# Create tables on startup (simple dev-friendly approach).
Base.metadata.create_all(bind=engine)

app = FastAPI(
    title=settings.app_name,
    description="Multi-modal TIA screening system",
    version="1.0.0",
)

# 2) Configure CORS (use config; defaults include Vite + React dev ports).
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.effective_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 2b) Global exception handler — ensures CORS headers appear even on unhandled 500s.
@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    origin = request.headers.get("origin", "*")
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {exc}"},
        headers={"Access-Control-Allow-Origin": origin, "Access-Control-Allow-Credentials": "true"},
    )

# 3) THEN include routers.
app.include_router(cardiac.router, prefix="/api/cardiac", tags=["cardiac"])
app.include_router(neurological.router, prefix="/api/neurological", tags=["neurological"])
app.include_router(neuro_tests.router, prefix="/api/neuro-tests", tags=["neuro-tests"])
app.include_router(fusion.router, prefix="/api/fusion", tags=["fusion"])
app.include_router(demo.router, prefix="/api/demo", tags=["demo"])


# 4) Root endpoint.
@app.get("/")
async def root() -> dict[str, str]:
    return {"message": "Stroke Shield API", "status": "running"}


# 5) Health check.
@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy"}

