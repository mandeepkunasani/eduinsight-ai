"""Helpers for loading dataset records and the latest model results into pandas."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ..ml.preprocessing import AT_RISK_THRESHOLD, FEATURE_KEYS
from ..models import Dataset, HMMModel, ModelRun

STUDENT_COLS = ["id", "student_id", "first_name", "last_name", "email", *FEATURE_KEYS,
                "final_score", "total_score", "grade", "extra"]


def load_students_df(db: Session, dataset_id: int, with_extra: bool = False) -> pd.DataFrame:
    cols = [c for c in STUDENT_COLS if with_extra or c != "extra"]
    sql = text(f"SELECT {', '.join(cols)} FROM students WHERE dataset_id = :d ORDER BY id")
    df = pd.read_sql(sql, db.connection(), params={"d": dataset_id})
    df["at_risk"] = np.where(df["final_score"].isna(), None, df["final_score"] < AT_RISK_THRESHOLD)
    return df


def latest_run(db: Session, dataset_id: int, algorithm: str) -> ModelRun | None:
    return db.scalar(
        select(ModelRun)
        .where(ModelRun.dataset_id == dataset_id, ModelRun.algorithm == algorithm,
               ModelRun.execution_status == "completed")
        .order_by(ModelRun.completed_at.desc(), ModelRun.id.desc())
        .limit(1)
    )


def latest_hmm(db: Session, dataset_id: int) -> tuple[ModelRun | None, HMMModel | None]:
    run = latest_run(db, dataset_id, "hmm")
    if run is None:
        return None, None
    return run, db.scalar(select(HMMModel).where(HMMModel.model_run_id == run.id))


def cluster_labels(db: Session, run_id: int) -> pd.Series:
    rows = db.execute(text("SELECT student_pk, cluster_id FROM clustering_results WHERE model_run_id = :r"), {"r": run_id}).all()
    return pd.Series({r[0]: r[1] for r in rows}, dtype="Int64")


def hmm_dominant(db: Session, model_id: int) -> pd.Series:
    rows = db.execute(text("SELECT student_pk, dominant_state FROM hmm_student_results WHERE model_id = :m"), {"m": model_id}).all()
    return pd.Series({r[0]: r[1] for r in rows}, dtype="Int64")


def attach_labels(db: Session, ds: Dataset, df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Add kmeans / gmm / hierarchical / hmm_state columns from the latest completed runs."""
    info = {}
    for algo in ("kmeans", "gmm", "hierarchical"):
        run = latest_run(db, ds.id, algo)
        info[algo] = run.id if run else None
        df[algo] = df["id"].map(cluster_labels(db, run.id)) if run else pd.Series([pd.NA] * len(df), dtype="Int64")
    hrun, hm = latest_hmm(db, ds.id)
    info["hmm"] = hrun.id if hrun else None
    df["hmm_state"] = df["id"].map(hmm_dominant(db, hm.id)) if hm else pd.Series([pd.NA] * len(df), dtype="Int64")
    return df, info


def stale(run: ModelRun | None, ds: Dataset) -> bool:
    return bool(run and run.data_version != ds.data_version)
