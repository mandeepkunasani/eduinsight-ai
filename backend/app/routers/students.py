"""Student records: server-side paginated list, profile, update, delete, CSV export."""
import io
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import and_, asc, desc, func, or_, select, text
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_active_dataset, get_current_user, require_admin
from ..ml.preprocessing import AT_RISK_THRESHOLD, FEATURE_KEYS, FEATURE_LABELS
from ..models import ClusteringResult, Dataset, GMMProbability, HMMStudentResult, Student, User
from ..schemas import StudentUpdateIn
from ..services.data import latest_hmm, latest_run, stale

router = APIRouter(prefix="/api/students", tags=["students"])

SORTABLE = {"student_id", "first_name", "last_name", "attendance", "assignments_avg", "quizzes_avg", "midterm_score",
            "projects_score", "participation_score", "final_score", "total_score", "grade", "row_number"}


def _student_dict(s: Student) -> dict:
    d = {c: getattr(s, c) for c in ["id", "student_id", "first_name", "last_name", "email", *FEATURE_KEYS,
                                    "final_score", "total_score", "grade"]}
    d["at_risk"] = None if s.final_score is None else s.final_score < AT_RISK_THRESHOLD
    return d


def _filters(ds: Dataset, search, grade, min_att, max_att, risk):
    conds = [Student.dataset_id == ds.id]
    if search:
        like = f"%{search.strip()}%"
        conds.append(or_(Student.student_id.ilike(like), Student.first_name.ilike(like), Student.last_name.ilike(like),
                         (func.coalesce(Student.first_name, "") + " " + func.coalesce(Student.last_name, "")).ilike(like),
                         Student.email.ilike(like)))
    if grade:
        conds.append(Student.grade.in_([g.strip() for g in grade.split(",") if g.strip()]))
    if min_att is not None:
        conds.append(Student.attendance >= min_att)
    if max_att is not None:
        conds.append(Student.attendance <= max_att)
    if risk == "at_risk":
        conds.append(Student.final_score < AT_RISK_THRESHOLD)
    elif risk == "not_at_risk":
        conds.append(Student.final_score >= AT_RISK_THRESHOLD)
    return and_(*conds)


@router.get("")
def list_students(
    page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=200),
    search: str | None = Query(None, max_length=100), grade: str | None = None,
    min_att: float | None = Query(None, ge=0, le=100), max_att: float | None = Query(None, ge=0, le=100),
    risk: Literal["all", "at_risk", "not_at_risk"] = "all",
    sort_by: str = "row_number", sort_dir: Literal["asc", "desc"] = "asc",
    ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db),
):
    if sort_by not in SORTABLE:
        raise HTTPException(400, f"sort_by must be one of {sorted(SORTABLE)}")
    where = _filters(ds, search, grade, min_att, max_att, risk)
    total = db.scalar(select(func.count()).select_from(Student).where(where))
    col = getattr(Student, sort_by)
    order = (asc(col) if sort_dir == "asc" else desc(col)).nulls_last()
    rows = db.scalars(select(Student).where(where).order_by(order, Student.id).offset((page - 1) * page_size).limit(page_size)).all()
    items = [_student_dict(s) for s in rows]
    # attach latest K-Means cluster + HMM dominant state for the rows on this page only
    km = latest_run(db, ds.id, "kmeans")
    _, hm = latest_hmm(db, ds.id)
    ids = [s.id for s in rows]
    kmap = dict(db.execute(select(ClusteringResult.student_pk, ClusteringResult.cluster_id)
                           .where(ClusteringResult.model_run_id == km.id, ClusteringResult.student_pk.in_(ids))).all()) if km and ids else {}
    hmap = dict(db.execute(select(HMMStudentResult.student_pk, HMMStudentResult.dominant_state)
                           .where(HMMStudentResult.model_id == hm.id, HMMStudentResult.student_pk.in_(ids))).all()) if hm and ids else {}
    for it in items:
        it["kmeans_cluster"] = kmap.get(it["id"])
        it["hmm_state"] = hmap.get(it["id"])
    grades = [g for (g,) in db.execute(select(Student.grade).where(Student.dataset_id == ds.id, Student.grade.isnot(None))
                                       .distinct().order_by(Student.grade)).all()]
    return {"items": items, "total": total, "page": page, "page_size": page_size,
            "pages": max(1, -(-total // page_size)), "grades": grades}


@router.get("/export")
def export(search: str | None = None, grade: str | None = None, min_att: float | None = None,
           max_att: float | None = None, risk: Literal["all", "at_risk", "not_at_risk"] = "all",
           ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    where = _filters(ds, search, grade, min_att, max_att, risk)
    rows = db.scalars(select(Student).where(where).order_by(Student.row_number)).all()
    df = pd.DataFrame([_student_dict(s) for s in rows]).drop(columns=["id"], errors="ignore")
    df = df.rename(columns={"at_risk": "at_risk_final_lt_50", **{k: v for k, v in FEATURE_LABELS.items()}})
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": 'attachment; filename="students_export.csv"'})


def _get_student(db: Session, ds: Dataset, pk: int) -> Student:
    s = db.get(Student, pk)
    if s is None or s.dataset_id != ds.id:
        raise HTTPException(404, "Student not found in the active dataset")
    return s


@router.get("/{pk}")
def profile(pk: int, ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user),
            db: Session = Depends(get_db)):
    s = _get_student(db, ds, pk)
    out = _student_dict(s)
    out["extra"] = s.extra
    out["row_number"] = s.row_number
    # dataset averages for the radar chart (raw units, nulls ignored)
    avgs = db.execute(text("SELECT " + ", ".join(f"avg({k})" for k in FEATURE_KEYS) +
                           " FROM students WHERE dataset_id = :d"), {"d": ds.id}).one()
    out["dataset_averages"] = {k: (float(v) if v is not None else None) for k, v in zip(FEATURE_KEYS, avgs)}
    # percentile rank of each feature
    pct = {}
    for k in FEATURE_KEYS:
        v = getattr(s, k)
        if v is None:
            pct[k] = None
            continue
        below = db.scalar(select(func.count()).select_from(Student).where(Student.dataset_id == ds.id, getattr(Student, k) < v))
        total = db.scalar(select(func.count()).select_from(Student).where(Student.dataset_id == ds.id, getattr(Student, k).isnot(None)))
        pct[k] = below / total * 100 if total else None
    out["percentiles"] = pct

    clusters = {}
    for algo in ("kmeans", "gmm", "hierarchical"):
        run = latest_run(db, ds.id, algo)
        cid = db.scalar(select(ClusteringResult.cluster_id).where(ClusteringResult.model_run_id == run.id,
                                                                  ClusteringResult.student_pk == s.id)) if run else None
        prof = None
        if run and cid is not None:
            prof = next((p for p in run.metrics_json.get("profiles", []) if p["cluster"] == cid), None)
        clusters[algo] = {"run_id": run.id if run else None, "cluster": cid, "profile": prof,
                          "stale": stale(run, ds), "in_sample": cid is not None if run else None}
    out["clusters"] = clusters
    gmm_run = latest_run(db, ds.id, "gmm")
    out["gmm_probabilities"] = [
        {"component": c, "probability": p} for c, p in db.execute(
            select(GMMProbability.component_id, GMMProbability.membership_probability)
            .where(GMMProbability.model_run_id == gmm_run.id, GMMProbability.student_pk == s.id)
            .order_by(GMMProbability.component_id)).all()
    ] if gmm_run else []
    hrun, hm = latest_hmm(db, ds.id)
    if hm:
        r = db.scalar(select(HMMStudentResult).where(HMMStudentResult.model_id == hm.id, HMMStudentResult.student_pk == s.id))
        out["hmm"] = {
            "run_id": hrun.id, "stages": hm.parameters_json["stages"], "state_names": hm.parameters_json["state_names"],
            "observations": [["Low", "Medium", "High"][o] for o in r.observation_sequence] if r else None,
            "states": r.decoded_state_sequence if r else None, "dominant_state": r.dominant_state if r else None,
            "log_likelihood": r.log_likelihood if r else None, "split": r.split if r else None, "stale": stale(hrun, ds),
        }
    else:
        out["hmm"] = None
    return out


@router.put("/{pk}")
def update(pk: int, body: StudentUpdateIn, ds: Dataset = Depends(get_active_dataset), _: User = Depends(require_admin),
           db: Session = Depends(get_db)):
    s = _get_student(db, ds, pk)
    changes = body.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(400, "No fields to update")
    for k, v in changes.items():
        setattr(s, k, v)
    ds.data_version += 1
    db.commit()
    return _student_dict(s)


@router.delete("/{pk}")
def remove(pk: int, ds: Dataset = Depends(get_active_dataset), _: User = Depends(require_admin), db: Session = Depends(get_db)):
    s = _get_student(db, ds, pk)
    db.delete(s)
    ds.valid_rows = max(0, ds.valid_rows - 1)
    ds.data_version += 1
    db.commit()
    return {"detail": f"Student {s.student_id} deleted"}
