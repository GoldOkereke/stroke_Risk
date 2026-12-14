"""FastAPI dependencies shared by the routers."""

from __future__ import annotations

from fastapi import Header

# Auth is not wired into the endpoints yet. Requests without a user header use
# this identity so the UI and tests work before login exists.
DEFAULT_USER_ID = "demo-user"


def get_user_id(x_user_id: str | None = Header(default=None, alias="X-User-Id")) -> str:
    """Resolve the user id for a request.

    A client may send `X-User-Id`; otherwise the demo user is used. When real
    authentication lands, this is the single place to read the JWT subject
    instead of the header.
    """
    return (x_user_id or DEFAULT_USER_ID).strip() or DEFAULT_USER_ID
