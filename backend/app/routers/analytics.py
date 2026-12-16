"""Descriptive analytics computed live from the database (cheap aggregations, no model training)."""
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_active_dataset, get_current_user
from ..ml.preprocessing import AT_RISK_THRESHOLD, FEATURE_KEYS, FEATURE_LABELS, SHORT_LABELS
from ..models import Dataset, Student, User
from ..services.data import attach_labels, latest_hmm, latest_run, load_students_df, stale

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


def _f(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)


def _hist(s: pd.Series, lo=0, hi=100, step=10):
    s = s.dropna()
    edges = np.arange(lo, hi + step, step)
    counts, _ = np.histogram(s.clip(lo, hi), bins=edges)
    return [{"bin": f"{int(edges[i])}–{int(edges[i + 1])}", "count": int(counts[i])} for i in range(len(counts))]


def _dist(series: pd.Series, n: int) -> list[dict]:
    vc = series.dropna().astype(int).value_counts().sort_index()
    return [{"label": int(k), "count": int(v), "share": float(v / n)} for k, v in vc.items()]


@router.get("/overview")
def overview(ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    df = load_students_df(db, ds.id)
    df, runs = attach_labels(db, ds, df)
    n = len(df)
    has_final = df["final_score"].notna()
    risk = df.loc[has_final, "final_score"] < AT_RISK_THRESHOLD
    at_risk = int(risk.sum())

    kpis = {
        "total_students": n,
        **{f"avg_{k}": _f(df[k].mean()) for k in FEATURE_KEYS},
        "avg_final_score": _f(df["final_score"].mean()),
        "students_with_final_score": int(has_final.sum()),
        "at_risk": at_risk,
        "at_risk_pct": float(at_risk / has_final.sum() * 100) if has_final.any() else None,
    }
    grade_counts = df["grade"].fillna("—").value_counts().sort_index()
    trend = []
    for k in FEATURE_KEYS:
        trend.append({
            "stage": SHORT_LABELS[k],
            "all": _f(df[k].mean()),
            "at_risk": _f(df.loc[has_final & (df["final_score"] < AT_RISK_THRESHOLD), k].mean()),
            "not_at_risk": _f(df.loc[has_final & (df["final_score"] >= AT_RISK_THRESHOLD), k].mean()),
        })
    hrun, hm = latest_hmm(db, ds.id)
    state_names = hm.parameters_json["state_names"] if hm else []
    return {
        "dataset": {"id": ds.id, "name": ds.dataset_name, "rows": ds.valid_rows, "upload_date": ds.upload_date},
        "kpis": kpis,
        "at_risk_rule": f"Final_Score < {AT_RISK_THRESHOLD:g}",
        "final_score_distribution": _hist(df["final_score"]),
        "attendance_distribution": _hist(df["attendance"], 0, 100, 5) if df["attendance"].max() > 0 else [],
        "grade_distribution": [{"grade": g, "count": int(c)} for g, c in grade_counts.items()],
        "risk_split": [{"label": "At risk", "count": at_risk},
                       {"label": "Not at risk", "count": int(has_final.sum() - at_risk)}]
                      + ([{"label": "No Final_Score", "count": int((~has_final).sum())}] if (~has_final).any() else []),
        "assessment_averages": [{"feature": SHORT_LABELS[k], "key": k, "mean": _f(df[k].mean()),
                                 "median": _f(df[k].median())} for k in FEATURE_KEYS],
        "stage_trend": trend,
        "cluster_distribution": {
            algo: _dist(df[algo], int(df[algo].notna().sum()) or 1) for algo in ("kmeans", "gmm", "hierarchical")
        },
        "hmm_state_distribution": [{**d, "name": state_names[d["label"]] if d["label"] < len(state_names) else None}
                                   for d in _dist(df["hmm_state"], int(df["hmm_state"].notna().sum()) or 1)],
        "model_runs": runs,
    }


@router.get("/performance")
def performance(ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    df = load_students_df(db, ds.id, with_extra=True)
    extra = pd.DataFrame(list(df.pop("extra").apply(lambda d: d or {})))
    stats = []
    for k in FEATURE_KEYS + ["final_score", "total_score"]:
        s = df[k].dropna()
        if s.empty:
            continue
        q = s.quantile([0, .25, .5, .75, 1]).tolist()
        stats.append({"key": k, "label": FEATURE_LABELS.get(k, k.replace("_", " ").title()),
                      "count": int(s.size), "missing": int(df[k].isna().sum()), "mean": float(s.mean()),
                      "std": float(s.std()), "min": q[0], "q1": q[1], "median": q[2], "q3": q[3], "max": q[4]})
    hi = max(100.0, float(np.nanmax(df[FEATURE_KEYS].values)))
    histograms = {k: _hist(df[k], 0, 100 if hi <= 100 else hi, 10) for k in FEATURE_KEYS + ["final_score"]}

    num_extra = [c for c in extra.columns if pd.api.types.is_numeric_dtype(extra[c]) and extra[c].nunique() > 2]
    corr_df = pd.concat([df[FEATURE_KEYS + ["final_score", "total_score"]], extra[num_extra]], axis=1)
    corr_df = corr_df.loc[:, corr_df.notna().any()]
    corr = corr_df.corr(numeric_only=True)
    labels = [SHORT_LABELS.get(c, c.replace("_", " ").title()) for c in corr.columns]
    correlation = {"labels": labels, "matrix": [[_f(v) for v in row] for row in corr.values]}

    cat_cols = [c for c in extra.columns if not pd.api.types.is_numeric_dtype(extra[c]) and 1 < extra[c].nunique() <= 12]
    categorical = {}
    for c in cat_cols:
        g = pd.DataFrame({"v": extra[c].fillna("Missing").astype(str), "fs": df["final_score"]})
        rows = []
        for val, sub in g.groupby("v"):
            fs = sub["fs"].dropna()
            rows.append({"value": val, "students": int(len(sub)), "mean_final_score": _f(fs.mean()),
                         "at_risk_rate": float((fs < AT_RISK_THRESHOLD).mean()) if len(fs) else None})
        categorical[c] = sorted(rows, key=lambda r: -r["students"])
    # scatter sample: midterm vs final for a quick visual of association (post-hoc)
    sample = df[["midterm_score", "final_score", "attendance"]].dropna().sample(n=min(800, len(df)), random_state=0)
    return {
        "stats": stats, "histograms": histograms, "correlation": correlation, "categorical": categorical,
        "scatter_sample": sample.round(2).to_dict(orient="records"),
        "numeric_extra_columns": num_extra,
    }


@router.get("/at-risk")
def at_risk(algorithm: Literal["kmeans", "gmm", "hierarchical"] = "kmeans", ds: Dataset = Depends(get_active_dataset),
            _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    df = load_students_df(db, ds.id)
    df, runs = attach_labels(db, ds, df)
    has_final = df["final_score"].notna()
    d = df[has_final].copy()
    d["risk"] = d["final_score"] < AT_RISK_THRESHOLD

    def crosstab(col):
        rows = []
        for c, sub in d[d[col].notna()].groupby(col):
            rows.append({"group": int(c), "students": int(len(sub)), "at_risk": int(sub["risk"].sum()),
                         "not_at_risk": int((~sub["risk"]).sum()), "at_risk_rate": float(sub["risk"].mean())})
        return rows

    profile = []
    for k in FEATURE_KEYS:
        profile.append({"feature": SHORT_LABELS[k], "at_risk": _f(d.loc[d["risk"], k].mean()),
                        "not_at_risk": _f(d.loc[~d["risk"], k].mean())})
    hrun, hm = latest_hmm(db, ds.id)
    run = latest_run(db, ds.id, algorithm)
    return {
        "rule": f"Final_Score < {AT_RISK_THRESHOLD:g}",
        "available": bool(has_final.any()),
        "total": int(len(df)), "with_final_score": int(has_final.sum()),
        "at_risk": int(d["risk"].sum()), "not_at_risk": int((~d["risk"]).sum()),
        "at_risk_pct": float(d["risk"].mean() * 100) if len(d) else None,
        "by_cluster": crosstab(algorithm), "cluster_algorithm": algorithm,
        "cluster_run_id": run.id if run else None, "cluster_stale": stale(run, ds),
        "by_hmm_state": crosstab("hmm_state"),
        "hmm_state_names": hm.parameters_json["state_names"] if hm else [],
        "profile": profile,
        "final_score_histogram": _hist(d["final_score"], 0, 100, 5),
        "note": ("The at-risk label is a fixed rule on Final_Score. Clusters and HMM states are unsupervised "
                 "descriptions learned without Final_Score; their at-risk rates are post-hoc associations, "
                 "not validated predictions."),
    }


@router.get("/at-risk/students")
def at_risk_students(page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=200),
                     search: str | None = Query(None, max_length=100),
                     status: Literal["at_risk", "not_at_risk", "all"] = "at_risk",
                     sort_by: Literal["final_score", "attendance", "student_id", "midterm_score"] = "final_score",
                     sort_dir: Literal["asc", "desc"] = "asc",
                     ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user),
                     db: Session = Depends(get_db)):
    df = load_students_df(db, ds.id)
    df, _runs = attach_labels(db, ds, df)
    hrun, hm = latest_hmm(db, ds.id)
    paths = {}
    if hm:
        from ..models import HMMStudentResult
        paths = dict(db.execute(select(HMMStudentResult.student_pk, HMMStudentResult.decoded_state_sequence)
                                .where(HMMStudentResult.model_id == hm.id)).all())
    df = df[df["final_score"].notna()]
    if status == "at_risk":
        df = df[df["final_score"] < AT_RISK_THRESHOLD]
    elif status == "not_at_risk":
        df = df[df["final_score"] >= AT_RISK_THRESHOLD]
    if search:
        s = search.strip().lower()
        name = (df["first_name"].fillna("") + " " + df["last_name"].fillna("")).str.lower()
        df = df[df["student_id"].str.lower().str.contains(s, regex=False) | name.str.contains(s, regex=False)]
    df = df.sort_values(sort_by, ascending=sort_dir == "asc", na_position="last")
    total = len(df)
    page_df = df.iloc[(page - 1) * page_size: page * page_size]
    items = []
    for r in page_df.itertuples(index=False):
        p = paths.get(r.id)
        items.append({
            "id": int(r.id), "student_id": r.student_id,
            "name": " ".join(x for x in [r.first_name, r.last_name] if isinstance(x, str)) or None,
            **{k: _f(getattr(r, k)) for k in FEATURE_KEYS}, "final_score": _f(r.final_score),
            "kmeans_cluster": None if pd.isna(r.kmeans) else int(r.kmeans),
            "gmm_component": None if pd.isna(r.gmm) else int(r.gmm),
            "hmm_state": None if pd.isna(r.hmm_state) else int(r.hmm_state),
            "hmm_path": "".join(str(x) for x in p) if p else None,
            "at_risk": bool(r.final_score < AT_RISK_THRESHOLD),
        })
    return {"items": items, "total": total, "page": page, "page_size": page_size, "pages": max(1, -(-total // page_size))}
