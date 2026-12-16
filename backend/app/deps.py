"""Shared FastAPI dependencies: current user, role guards, active dataset."""
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from .database import get_db
from .models import Dataset, RevokedToken, User
from .security import decode_token

bearer = HTTPBearer(auto_error=False)


def get_token_payload(creds: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
    if creds is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Not authenticated")
    payload = decode_token(creds.credentials)
    if payload is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")
    return payload


def get_current_user(payload: dict = Depends(get_token_payload), db: Session = Depends(get_db)) -> User:
    if db.get(RevokedToken, payload.get("jti", "")) is not None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Session has been logged out")
    user = db.get(User, int(payload["sub"]))
    if user is None or not user.is_active:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found or disabled")
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Administrator permission required")
    return user


def get_active_dataset(db: Session = Depends(get_db)) -> Dataset:
    ds = db.scalar(select(Dataset).where(Dataset.is_active.is_(True)))
    if ds is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "No dataset loaded. An administrator must upload student_data.csv on the Dataset Management page.",
        )
    return ds


def get_active_dataset_optional(db: Session = Depends(get_db)) -> Dataset | None:
    return db.scalar(select(Dataset).where(Dataset.is_active.is_(True)))
