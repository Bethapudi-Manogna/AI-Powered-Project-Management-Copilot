"""Authentication API routes: register, login, logout, and current user."""

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException, status
from pymongo.errors import DuplicateKeyError

from app.auth.dependencies import get_current_auth, get_current_user
from app.auth.schemas import (
    AuthTokenResponse,
    ChangePasswordRequest,
    PasswordChangeResponse,
    UserLoginRequest,
    UserProfileUpdateRequest,
    UserPublic,
    UserRegisterRequest,
)
from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.security import create_access_token, hash_password, verify_password

router = APIRouter(prefix="/auth", tags=["auth"])


def _to_public_user(user_doc: dict[str, Any]) -> UserPublic:
    return UserPublic(
        id=str(user_doc["_id"]),
        full_name=user_doc["full_name"],
        email=user_doc["email"],
        role=user_doc.get("role", "researcher"),
        created_at=user_doc["created_at"],
    )


@router.post(
    "/register",
    response_model=AuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
)
async def register_user(
    payload: UserRegisterRequest,
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
) -> AuthTokenResponse:
    """Register a new user account and issue an initial JWT access token."""
    normalized_email = payload.email.lower().strip()
    existing = await db["users"].find_one({"email": normalized_email})
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    now = datetime.now(timezone.utc)
    user_doc: dict[str, Any] = {
        "full_name": payload.full_name,
        "email": normalized_email,
        "password_hash": hash_password(payload.password),
        "role": "researcher",
        "created_at": now,
    }
    try:
        result = await db["users"].insert_one(user_doc)
    except DuplicateKeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        ) from exc

    user_doc["_id"] = result.inserted_id
    token, _, _ = create_access_token(
        user_id=str(result.inserted_id),
        email=normalized_email,
        settings=settings,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_to_public_user(user_doc),
    )


@router.post("/login", response_model=AuthTokenResponse)
async def login_user(
    payload: UserLoginRequest,
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticate credentials and issue a JWT access token."""
    normalized_email = payload.email.lower().strip()
    user_doc = await db["users"].find_one({"email": normalized_email})
    if user_doc is None or not verify_password(payload.password, user_doc["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token, _, _ = create_access_token(
        user_id=str(user_doc["_id"]),
        email=normalized_email,
        settings=settings,
    )
    return AuthTokenResponse(
        access_token=token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_to_public_user(user_doc),
    )


@router.post("/logout", status_code=status.HTTP_200_OK)
async def logout_user(
    auth_pair: tuple[dict[str, Any], dict[str, Any]] = Depends(get_current_auth),
    db: Any = Depends(get_db),
) -> dict[str, str]:
    """Revoke the active JWT token so it cannot be used for subsequent requests."""
    _, token_payload = auth_pair
    expires_at = datetime.fromtimestamp(token_payload["exp"], tz=timezone.utc)
    await db["revoked_tokens"].update_one(
        {"jti": token_payload["jti"]},
        {"$set": {"jti": token_payload["jti"], "expires_at": expires_at}},
        upsert=True,
    )
    return {"message": "Logged out successfully."}


@router.get("/me", response_model=UserPublic)
async def read_current_user(
    current_user: dict[str, Any] = Depends(get_current_user),
) -> UserPublic:
    """Return the authenticated user's profile."""
    return UserPublic(**current_user)


@router.patch("/me", response_model=UserPublic)
async def update_current_user_profile(
    payload: UserProfileUpdateRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
    db: Any = Depends(get_db),
) -> UserPublic:
    """Update editable profile fields for the authenticated user without altering role."""
    user_oid = ObjectId(current_user["id"])
    now = datetime.now(timezone.utc)
    await db["users"].update_one(
        {"_id": user_oid},
        {"$set": {"full_name": payload.full_name, "updated_at": now}},
    )
    updated_doc = await db["users"].find_one({"_id": user_oid})
    if updated_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User account not found.",
        )
    return _to_public_user(updated_doc)


@router.post("/change-password", response_model=PasswordChangeResponse)
async def change_password(
    payload: ChangePasswordRequest,
    auth_pair: tuple[dict[str, Any], dict[str, Any]] = Depends(get_current_auth),
    settings: Settings = Depends(get_settings),
    db: Any = Depends(get_db),
) -> PasswordChangeResponse:
    """Verify current password, store a new Argon2 hash, revoke old token, and issue a fresh token."""
    current_user, token_payload = auth_pair
    user_oid = ObjectId(current_user["id"])
    user_doc = await db["users"].find_one({"_id": user_oid})
    if user_doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User account not found.",
        )

    if not verify_password(payload.current_password, user_doc["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Current password is incorrect.",
        )

    now = datetime.now(timezone.utc)
    await db["users"].update_one(
        {"_id": user_oid},
        {"$set": {"password_hash": hash_password(payload.new_password), "updated_at": now}},
    )

    expires_at = datetime.fromtimestamp(token_payload["exp"], tz=timezone.utc)
    await db["revoked_tokens"].update_one(
        {"jti": token_payload["jti"]},
        {"$set": {"jti": token_payload["jti"], "expires_at": expires_at}},
        upsert=True,
    )

    new_token, _, _ = create_access_token(
        user_id=current_user["id"],
        email=user_doc["email"],
        settings=settings,
    )
    return PasswordChangeResponse(
        message="Password updated successfully. Active session refreshed.",
        access_token=new_token,
        expires_in_minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES,
        user=_to_public_user(user_doc),
    )
