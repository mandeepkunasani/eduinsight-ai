"""ORM models (PostgreSQL).

Table overview
--------------
users               application accounts (admin / faculty)
revoked_tokens      JWT ids invalidated by logout
app_settings        key/value settings (e.g. allow_registration)
datasets            one row per imported CSV; exactly one is "active"
upload_history      every upload attempt, including failed ones
students            cleaned student records of a dataset
model_runs          every ML execution: config, metrics, status, progress
clustering_results  per-student cluster label for a K-Means / GMM / Ward run
gmm_probabilities   per-student posterior membership probability per component
hmm_models          trained HMM parameters
hmm_student_results per-student observation sequence + Viterbi path
reports             generated report files (stored in DB so they survive redeploys)
"""
from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    LargeBinary,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .database import Base


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(20), nullable=False, default="faculty")
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"
    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AppSetting(Base):
    __tablename__ = "app_settings"
    key: Mapped[str] = mapped_column(String(80), primary_key=True)
    value: Mapped[dict] = mapped_column(JSONB, nullable=False)


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_name: Mapped[str] = mapped_column(String(200), nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    total_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    total_columns: Mapped[int] = mapped_column(Integer, nullable=False)
    valid_rows: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    upload_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    # Incremented when student records are edited/deleted so stale model results can be flagged
    data_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    summary_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    preprocessing_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    column_order: Mapped[list] = mapped_column(JSONB, nullable=False, default=list)

    uploader = relationship("User")


class UploadHistory(Base):
    __tablename__ = "upload_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    status: Mapped[str] = mapped_column(String(20), nullable=False)  # success | failed | replaced | deleted
    message: Mapped[str] = mapped_column(Text, default="")
    rows: Mapped[int | None] = mapped_column(Integer)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"))

    uploader = relationship("User")


class Student(Base):
    __tablename__ = "students"
    __table_args__ = (
        UniqueConstraint("dataset_id", "student_id", name="uq_student_dataset_sid"),
        Index("ix_students_dataset_final", "dataset_id", "final_score"),
        Index("ix_students_dataset_grade", "dataset_id", "grade"),
        Index("ix_students_dataset_attendance", "dataset_id", "attendance"),
        Index("ix_students_dataset_name", "dataset_id", "last_name", "first_name"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    row_number: Mapped[int] = mapped_column(Integer, nullable=False)
    student_id: Mapped[str] = mapped_column(String(64), nullable=False)
    first_name: Mapped[str | None] = mapped_column(String(120))
    last_name: Mapped[str | None] = mapped_column(String(120))
    email: Mapped[str | None] = mapped_column(String(255))
    attendance: Mapped[float | None] = mapped_column(Float)
    assignments_avg: Mapped[float | None] = mapped_column(Float)
    quizzes_avg: Mapped[float | None] = mapped_column(Float)
    midterm_score: Mapped[float | None] = mapped_column(Float)
    projects_score: Mapped[float | None] = mapped_column(Float)
    participation_score: Mapped[float | None] = mapped_column(Float)
    final_score: Mapped[float | None] = mapped_column(Float)
    total_score: Mapped[float | None] = mapped_column(Float)
    grade: Mapped[str | None] = mapped_column(String(20))
    # Every other CSV column (e.g. Gender, Department, Study hours) kept verbatim
    extra: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class ModelRun(Base):
    __tablename__ = "model_runs"
    __table_args__ = (Index("ix_model_runs_dataset_algo", "dataset_id", "algorithm", "execution_status"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    algorithm: Mapped[str] = mapped_column(String(30), nullable=False)  # kmeans|gmm|hierarchical|pca|hmm
    configuration_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    metrics_json: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    execution_status: Mapped[str] = mapped_column(String(20), nullable=False, default="queued")
    progress: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    message: Mapped[str] = mapped_column(Text, default="")
    error: Mapped[str | None] = mapped_column(Text)
    data_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ClusteringResult(Base):
    __tablename__ = "clustering_results"
    __table_args__ = (Index("ix_clustering_run_student", "model_run_id", "student_pk"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_pk: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    algorithm: Mapped[str] = mapped_column(String(30), nullable=False)
    cluster_id: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    model_run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class GMMProbability(Base):
    __tablename__ = "gmm_probabilities"
    __table_args__ = (Index("ix_gmm_run_student", "model_run_id", "student_pk"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_pk: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    component_id: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    membership_probability: Mapped[float] = mapped_column(Float, nullable=False)
    model_run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False)


class HMMModel(Base):
    __tablename__ = "hmm_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_run_id: Mapped[int] = mapped_column(ForeignKey("model_runs.id", ondelete="CASCADE"), nullable=False, unique=True)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    hidden_state_count: Mapped[int] = mapped_column(Integer, nullable=False)
    training_log_likelihood: Mapped[float] = mapped_column(Float, nullable=False)
    parameters_json: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class HMMStudentResult(Base):
    __tablename__ = "hmm_student_results"
    __table_args__ = (Index("ix_hmm_model_student", "model_id", "student_pk"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    student_pk: Mapped[int] = mapped_column(ForeignKey("students.id", ondelete="CASCADE"), nullable=False, index=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("hmm_models.id", ondelete="CASCADE"), nullable=False)
    observation_sequence: Mapped[list[int]] = mapped_column(ARRAY(SmallInteger), nullable=False)
    decoded_state_sequence: Mapped[list[int]] = mapped_column(ARRAY(SmallInteger), nullable=False)
    dominant_state: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    log_likelihood: Mapped[float] = mapped_column(Float, nullable=False)
    split: Mapped[str] = mapped_column(String(10), nullable=False, default="train")  # train | test


class Report(Base):
    __tablename__ = "reports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    report_type: Mapped[str] = mapped_column(String(40), nullable=False)
    format: Mapped[str] = mapped_column(String(10), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    file_bytes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)
    dataset_id: Mapped[int | None] = mapped_column(ForeignKey("datasets.id", ondelete="SET NULL"))
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    creator = relationship("User")
