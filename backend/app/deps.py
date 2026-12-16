"""Shared FastAPI dependencies and HMAC bearer token helpers."""

import hashlib
import hmac

from fastapi import Header, HTTPException, status

from app.config import settings


def sign_token(user_id: str) -> str:
    """Create a deterministic HMAC-SHA256 signed bearer token for a user_id."""
    sig = hmac.new(
        settings.auth_secret.encode("utf-8"),
        user_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return f"{user_id}.{sig}"


def verify_token(token: str) -> str | None:
    """Verify an HMAC-SHA256 bearer token and return the user_id if valid."""
    if "." not in token:
        return None
    user_id, sig = token.rsplit(".", 1)
    if not user_id or not sig:
        return None
    expected = hmac.new(
        settings.auth_secret.encode("utf-8"),
        user_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    if hmac.compare_digest(sig, expected):
        return user_id
    return None


def get_current_user_id(
    authorization: str | None = Header(default=None),
    x_user_id: str | None = Header(default=None),
) -> str:
    """Resolve the active user_id from Bearer token, X-User-Id header, or local founder default."""
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        uid = verify_token(token)
        if not uid:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired session token",
            )
        return uid
    if x_user_id and x_user_id.strip():
        return x_user_id.strip()
    return settings.default_user_id
