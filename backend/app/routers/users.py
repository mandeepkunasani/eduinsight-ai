"""Admin-only user management and application settings; notifications for all users."""
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_current_user, require_admin
from ..models import AppSetting, ModelRun, UploadHistory, User
from ..schemas import SettingsIn, UserCreateIn, UserOut, UserUpdateIn
from ..security import hash_password

router = APIRouter(prefix="/api", tags=["users"])


@router.get("/users", response_model=list[UserOut])
def list_users(_: User = Depends(require_admin), db: Session = Depends(get_db)):
    return db.scalars(select(User).order_by(User.created_at)).all()


@router.post("/users", response_model=UserOut, status_code=201)
def create_user(body: UserCreateIn, _: User = Depends(require_admin), db: Session = Depends(get_db)):
    if db.scalar(select(User).where(func.lower(User.email) == body.email.lower())):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with this email already exists")
    user = User(name=body.name.strip(), email=body.email.lower(), password_hash=hash_password(body.password), role=body.role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _admin_count(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(User).where(User.role == "admin", User.is_active.is_(True)))


@router.put("/users/{user_id}", response_model=UserOut)
def update_user(user_id: int, body: UserUpdateIn, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    demoting = (body.role == "faculty" or body.is_active is False) and user.role == "admin"
    if demoting and _admin_count(db) <= 1:
        raise HTTPException(400, "At least one active administrator is required")
    for field, value in body.model_dump(exclude_none=True).items():
        setattr(user, field, value)
    db.commit()
    return user


@router.delete("/users/{user_id}")
def delete_user(user_id: int, admin: User = Depends(require_admin), db: Session = Depends(get_db)):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(404, "User not found")
    if user.id == admin.id:
        raise HTTPException(400, "You cannot delete your own account")
    if user.role == "admin" and _admin_count(db) <= 1:
        raise HTTPException(400, "At least one active administrator is required")
    db.delete(user)
    db.commit()
    return {"detail": "User deleted"}


@router.get("/settings")
def get_settings(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(AppSetting, "allow_registration")
    return {"allow_registration": bool(row and row.value.get("enabled"))}


@router.put("/settings")
def update_settings(body: SettingsIn, _: User = Depends(require_admin), db: Session = Depends(get_db)):
    row = db.get(AppSetting, "allow_registration")
    if row is None:
        db.add(AppSetting(key="allow_registration", value={"enabled": body.allow_registration}))
    else:
        row.value = {"enabled": body.allow_registration}
    db.commit()
    return {"allow_registration": body.allow_registration}


ALGO_NAMES = {"kmeans": "K-Means", "gmm": "Gaussian Mixture", "hierarchical": "Hierarchical (Ward)", "pca": "PCA", "hmm": "Hidden Markov Model"}


@router.get("/notifications")
def notifications(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Recent activity feed built from real upload and model-run events."""
    items = []
    for up in db.scalars(select(UploadHistory).order_by(UploadHistory.uploaded_at.desc()).limit(8)):
        items.append({
            "id": f"u{up.id}", "kind": "upload", "status": up.status, "time": up.uploaded_at,
            "title": f"Dataset {up.status}: {up.original_filename}", "detail": up.message,
        })
    for run in db.scalars(select(ModelRun).order_by(ModelRun.created_at.desc()).limit(8)):
        items.append({
            "id": f"r{run.id}", "kind": "model", "status": run.execution_status, "time": run.completed_at or run.created_at,
            "title": f"{ALGO_NAMES.get(run.algorithm, run.algorithm)} run #{run.id} {run.execution_status}",
            "detail": run.error or run.message,
        })
    items.sort(key=lambda x: x["time"], reverse=True)
    return items[:10]
