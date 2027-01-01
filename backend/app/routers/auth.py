"""Authentication endpoints for Mobile Number and Gmail/Email login."""

from datetime import date, datetime, timedelta, timezone
import secrets
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.deps import get_current_user_id, sign_token
from app.models import OtpChallenge, User
from app.services.learning import sync_self_profile

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class OtpRequest(BaseModel):
    """Request an OTP code for a phone number, Gmail, or Apple email address."""

    identifier: str = Field(..., min_length=3, max_length=255)
    channel: str = Field(..., pattern="^(phone|gmail|apple)$")


class OtpVerifyRequest(BaseModel):
    """Verify OTP and issue a session token."""

    identifier: str = Field(..., min_length=3, max_length=255)
    channel: str = Field(..., pattern="^(phone|gmail|apple)$")
    otp: str = Field(..., min_length=4, max_length=8)


class UserProfileUpdate(BaseModel):
    """Basic personal details and storage preferences collected after sign-in or in Profile settings."""

    display_name: str | None = Field(default=None, max_length=128)
    gender: str | None = Field(default=None, max_length=32)
    date_of_birth: str | None = Field(default=None, max_length=16)
    storage_location: str | None = Field(default=None, max_length=512)
    google_drive_enabled: bool | None = Field(default=None)
    google_drive_folder: str | None = Field(default=None, max_length=128)
    llm_provider: str | None = Field(default=None, pattern="^(auto|ollama|gemini|openrouter)$")
    llm_model: str | None = Field(default=None, max_length=128)


def _calculate_age(dob_iso: str | None) -> int | None:
    if not dob_iso:
        return None
    try:
        dob = date.fromisoformat(dob_iso.strip())
    except ValueError:
        return None
    today = date.today()
    age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    return age if age >= 0 else None


def _serialize_user(user: User) -> dict:
    prefs = user.settings_json or {}
    return {
        "id": user.id,
        "email": user.email,
        "phone_number": user.phone_number,
        "auth_provider": user.auth_provider,
        "display_name": user.display_name,
        "gender": user.gender,
        "date_of_birth": user.date_of_birth,
        "age": _calculate_age(user.date_of_birth),
        "storage_location": prefs.get("storage_location"),
        "google_drive_enabled": bool(prefs.get("google_drive_enabled", False)),
        "google_drive_folder": prefs.get("google_drive_folder") or "Mimo Memory Palace",
        "llm_provider": prefs.get("llm_provider") or "auto",
        "llm_model": prefs.get("llm_model") or "",
    }


def _normalize_identifier(identifier: str, channel: str) -> str:
    cleaned = identifier.strip()
    if channel in {"gmail", "apple"}:
        return cleaned.lower()
    return "".join(ch for ch in cleaned if ch.isdigit() or ch == "+")


@router.post("/request-otp")
def request_otp(payload: OtpRequest, db: Session = Depends(get_db)) -> dict[str, str]:
    """Generate a persistent one-time verification code for phone, Gmail, or Apple login."""
    norm = _normalize_identifier(payload.identifier, payload.channel)
    if payload.channel in {"gmail", "apple"} and "@" not in norm:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter a valid email address")
    if payload.channel == "phone" and len(norm) < 7:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Enter a valid mobile number")

    code = f"{secrets.randbelow(900000) + 100000}"
    expires = datetime.now(timezone.utc) + timedelta(minutes=10)
    challenge = db.get(OtpChallenge, norm)
    if challenge:
        challenge.code = code
        challenge.expires_at = expires
    else:
        db.add(OtpChallenge(identifier=norm, code=code, expires_at=expires))
    db.commit()
    return {
        "status": "otp_sent",
        "identifier": norm,
        "channel": payload.channel,
        "dev_otp_code": code,
    }


@router.post("/verify")
def verify_otp(payload: OtpVerifyRequest, db: Session = Depends(get_db)) -> dict:
    """Verify OTP, create or load the User account, and return a session token."""
    norm = _normalize_identifier(payload.identifier, payload.channel)
    challenge = db.get(OtpChallenge, norm)
    now_utc = datetime.now(timezone.utc)
    if (
        not challenge
        or challenge.code != payload.otp.strip()
        or challenge.expires_at.replace(tzinfo=timezone.utc) < now_utc
    ):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired verification code")

    db.delete(challenge)
    db.commit()

    if payload.channel in {"gmail", "apple"}:
        user = db.scalar(select(User).where(User.email == norm))
        if user is None:
            user = User(id=str(uuid4()), email=norm, auth_provider=payload.channel)
            db.add(user)
            db.commit()
            db.refresh(user)
    else:
        user = db.scalar(select(User).where(User.phone_number == norm))
        if user is None:
            user = User(id=str(uuid4()), phone_number=norm, auth_provider="phone")
            db.add(user)
            db.commit()
            db.refresh(user)

    return {
        "access_token": sign_token(user.id),
        "user": _serialize_user(user),
    }


@router.get("/me")
def get_user_basics(
    user_id: str | None = Query(default=None),
    auth_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict:
    """Return basic user profile details including auto-calculated age."""
    if user_id and user_id != auth_user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You can only open your own profile")
    user = db.get(User, auth_user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return _serialize_user(user)


@router.patch("/me")
def update_user_basics(
    payload: UserProfileUpdate,
    user_id: str | None = Query(default=None),
    auth_user_id: str = Depends(get_current_user_id),
    db: Session = Depends(get_db),
) -> dict:
    """Update basic profile fields (name, gender, DOB) with automatic age calculation."""
    if user_id and user_id != auth_user_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You can only open your own profile")
    user = db.get(User, auth_user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    if payload.display_name is not None:
        user.display_name = payload.display_name.strip() or None
    if payload.gender is not None:
        user.gender = payload.gender.strip() or None
    if payload.date_of_birth is not None:
        cleaned_dob = payload.date_of_birth.strip()
        if cleaned_dob and _calculate_age(cleaned_dob) is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Date of birth must be YYYY-MM-DD",
            )
        user.date_of_birth = cleaned_dob or None
    prefs = dict(user.settings_json or {})
    if payload.storage_location is not None:
        prefs["storage_location"] = payload.storage_location.strip() or None
    if payload.google_drive_enabled is not None:
        prefs["google_drive_enabled"] = payload.google_drive_enabled
    if payload.google_drive_folder is not None:
        prefs["google_drive_folder"] = payload.google_drive_folder.strip() or "Mimo Memory Palace"
    if payload.llm_provider is not None:
        prefs["llm_provider"] = payload.llm_provider
    if payload.llm_model is not None:
        prefs["llm_model"] = payload.llm_model.strip()
    user.settings_json = prefs
    sync_self_profile(db, user.id, user.display_name, user.gender, user.date_of_birth)
    db.commit()
    db.refresh(user)
    return _serialize_user(user)
