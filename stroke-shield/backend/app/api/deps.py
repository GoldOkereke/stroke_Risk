"""Shared API dependencies.

Right now we keep "authentication" extremely simple:
- if `X-User-Id` header is provided, we use it
- otherwise we fall back to a stable "demo" user id

This keeps endpoints usable before you build a full auth UI.
"""

from __future__ import annotations

from fastapi import Header


def get_user_id(x_user_id: str | None = Header(default=None)) -> str:
    """Return a user id string for personalization/history."""
    return x_user_id or "demo"

