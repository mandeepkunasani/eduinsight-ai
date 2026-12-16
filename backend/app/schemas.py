"""Pydantic request/response schemas."""
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    email: str
    role: str
    is_active: bool
    created_at: datetime | None = None


class LoginIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=128)


class RegisterIn(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserOut


class PasswordChangeIn(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)


class UserCreateIn(BaseModel):
    name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    role: Literal["admin", "faculty"] = "faculty"


class UserUpdateIn(BaseModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    role: Literal["admin", "faculty"] | None = None
    is_active: bool | None = None


class SettingsIn(BaseModel):
    allow_registration: bool


class StudentUpdateIn(BaseModel):
    first_name: str | None = Field(default=None, max_length=120)
    last_name: str | None = Field(default=None, max_length=120)
    email: str | None = Field(default=None, max_length=255)
    attendance: float | None = Field(default=None, ge=0, le=100)
    assignments_avg: float | None = Field(default=None, ge=0, le=100)
    quizzes_avg: float | None = Field(default=None, ge=0, le=100)
    midterm_score: float | None = Field(default=None, ge=0, le=100)
    projects_score: float | None = Field(default=None, ge=0, le=100)
    participation_score: float | None = Field(default=None, ge=0, le=100)
    final_score: float | None = Field(default=None, ge=0, le=100)
    total_score: float | None = Field(default=None, ge=0)
    grade: str | None = Field(default=None, max_length=20)


class KMeansIn(BaseModel):
    k: int = Field(default=5, ge=2, le=15)
    k_min: int = Field(default=2, ge=2, le=15)
    k_max: int = Field(default=10, ge=2, le=20)
    n_init: int = Field(default=10, ge=1, le=50)
    random_state: int = 42


class GMMIn(BaseModel):
    n_components: int = Field(default=5, ge=1, le=15)
    sweep_min: int = Field(default=1, ge=1, le=15)
    sweep_max: int = Field(default=10, ge=1, le=20)
    covariance_type: Literal["full", "tied", "diag", "spherical"] = "full"
    n_init: int = Field(default=3, ge=1, le=20)
    max_iter: int = Field(default=200, ge=10, le=2000)
    random_state: int = 42


class HierarchicalIn(BaseModel):
    n_clusters: int = Field(default=5, ge=2, le=15)
    sample_size: int = Field(default=3000, ge=100, le=10000)
    random_state: int = 42


class PCAIn(BaseModel):
    random_state: int = 42


class HMMTrainIn(BaseModel):
    n_states: int = Field(default=2, ge=2, le=8)
    max_iter: int = Field(default=200, ge=5, le=2000)
    n_restarts: int = Field(default=5, ge=1, le=50)
    tol: float = Field(default=1e-4, gt=0, le=1.0)
    test_fraction: float = Field(default=0.2, ge=0.05, le=0.5)
    random_state: int = 42


class HMMDecodeIn(BaseModel):
    """Decode either an existing student (by DB id) or a custom 6-step observation sequence."""
    student_pk: int | None = None
    observations: list[Literal["Low", "Medium", "High"]] | None = Field(default=None, min_length=1, max_length=50)


class ReportIn(BaseModel):
    report_type: Literal[
        "overall", "clustering", "gmm", "hierarchical", "pca", "hmm", "at_risk", "complete"
    ]
    format: Literal["pdf", "csv", "xlsx"]
