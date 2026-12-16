"""Machine-learning endpoints: start runs (admin), poll progress, read stored results (all users)."""
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from sklearn.metrics import adjusted_rand_score
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..database import get_db
from ..deps import get_active_dataset, get_current_user, require_admin
from ..ml import clustering, hmm
from ..ml.preprocessing import FEATURE_KEYS, impute_features, transform_features
from ..models import Dataset, HMMStudentResult, ModelRun, Student, User
from ..schemas import GMMIn, HierarchicalIn, HMMDecodeIn, HMMTrainIn, KMeansIn, PCAIn
from ..services.data import attach_labels, latest_hmm, latest_run, load_students_df, stale
from ..services.ml_service import create_run, execute_pipeline, execute_run

router = APIRouter(prefix="/api/models", tags=["models"])


def _run_out(run: ModelRun | None, ds: Dataset | None = None, include_metrics: bool = True) -> dict | None:
    if run is None:
        return None
    out = {"id": run.id, "algorithm": run.algorithm, "status": run.execution_status, "progress": run.progress,
           "message": run.message, "error": run.error, "configuration": run.configuration_json,
           "created_at": run.created_at, "started_at": run.started_at, "completed_at": run.completed_at,
           "dataset_id": run.dataset_id, "stale": stale(run, ds) if ds else False}
    if include_metrics:
        out["metrics"] = run.metrics_json
    return out


def _busy(db: Session, ds: Dataset):
    if db.scalar(select(ModelRun).where(ModelRun.dataset_id == ds.id, ModelRun.execution_status.in_(["queued", "running"]))):
        raise HTTPException(409, "Another model run is in progress for this dataset. Wait for it to finish.")


def _start(algorithm: str, cfg: dict, bg: BackgroundTasks, ds: Dataset, user: User, db: Session) -> dict:
    _busy(db, ds)
    run = create_run(db, ds, algorithm, cfg, user.id)
    bg.add_task(execute_run, run.id)
    return _run_out(run, ds, include_metrics=False)


@router.post("/kmeans/run", status_code=202)
def run_kmeans(body: KMeansIn, bg: BackgroundTasks, ds: Dataset = Depends(get_active_dataset),
               user: User = Depends(require_admin), db: Session = Depends(get_db)):
    if body.k_min > body.k_max:
        raise HTTPException(422, "k_min must be ≤ k_max")
    return _start("kmeans", body.model_dump(), bg, ds, user, db)


@router.post("/gmm/run", status_code=202)
def run_gmm(body: GMMIn, bg: BackgroundTasks, ds: Dataset = Depends(get_active_dataset),
            user: User = Depends(require_admin), db: Session = Depends(get_db)):
    if body.sweep_min > body.sweep_max:
        raise HTTPException(422, "sweep_min must be ≤ sweep_max")
    return _start("gmm", body.model_dump(), bg, ds, user, db)


@router.post("/hierarchical/run", status_code=202)
def run_hier(body: HierarchicalIn, bg: BackgroundTasks, ds: Dataset = Depends(get_active_dataset),
             user: User = Depends(require_admin), db: Session = Depends(get_db)):
    return _start("hierarchical", body.model_dump(), bg, ds, user, db)


@router.post("/pca/run", status_code=202)
def run_pca(body: PCAIn, bg: BackgroundTasks, ds: Dataset = Depends(get_active_dataset),
            user: User = Depends(require_admin), db: Session = Depends(get_db)):
    return _start("pca", body.model_dump(), bg, ds, user, db)


@router.post("/hmm/train", status_code=202)
def train_hmm(body: HMMTrainIn, bg: BackgroundTasks, ds: Dataset = Depends(get_active_dataset),
              user: User = Depends(require_admin), db: Session = Depends(get_db)):
    return _start("hmm", body.model_dump(), bg, ds, user, db)


@router.post("/run-all", status_code=202)
def run_all(bg: BackgroundTasks, ds: Dataset = Depends(get_active_dataset), user: User = Depends(require_admin),
            db: Session = Depends(get_db)):
    """Run the full pipeline with default settings: PCA → K-Means → GMM → Ward → HMM."""
    _busy(db, ds)
    runs = [create_run(db, ds, "pca", PCAIn().model_dump(), user.id),
            create_run(db, ds, "kmeans", KMeansIn().model_dump(), user.id),
            create_run(db, ds, "gmm", GMMIn().model_dump(), user.id),
            create_run(db, ds, "hierarchical", HierarchicalIn().model_dump(), user.id),
            create_run(db, ds, "hmm", HMMTrainIn().model_dump(), user.id)]
    bg.add_task(execute_pipeline, [r.id for r in runs])
    return [_run_out(r, ds, include_metrics=False) for r in runs]


@router.get("/runs")
def list_runs(algorithm: str | None = None, limit: int = Query(30, ge=1, le=200), ds: Dataset = Depends(get_active_dataset),
              _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    q = select(ModelRun).where(ModelRun.dataset_id == ds.id)
    if algorithm:
        q = q.where(ModelRun.algorithm == algorithm)
    return [_run_out(r, ds, include_metrics=False) for r in db.scalars(q.order_by(ModelRun.id.desc()).limit(limit))]


@router.get("/runs/{run_id}")
def get_run(run_id: int, _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    run = db.get(ModelRun, run_id)
    if run is None:
        raise HTTPException(404, "Run not found")
    return _run_out(run, db.get(Dataset, run.dataset_id))


@router.get("/clustering/results")
def clustering_results(algorithm: Literal["kmeans", "gmm", "hierarchical"] | None = None,
                       ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user),
                       db: Session = Depends(get_db)):
    algos = [algorithm] if algorithm else ["kmeans", "gmm", "hierarchical"]
    return {a: _run_out(latest_run(db, ds.id, a), ds) for a in algos}


@router.get("/pca/results")
def pca_results(ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _run_out(latest_run(db, ds.id, "pca"), ds)


@router.get("/pca/scatter")
def pca_scatter(sample: int = Query(2500, ge=100, le=10000), ds: Dataset = Depends(get_active_dataset),
                _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """2-D PCA projection (stored PCA components) of a random sample, labelled by every clustering model."""
    run = latest_run(db, ds.id, "pca")
    if run is None:
        raise HTTPException(409, "PCA has not been run yet.")
    df = load_students_df(db, ds.id)
    df, _info = attach_labels(db, ds, df)
    X = transform_features(df, ds.preprocessing_json)
    P = clustering.pca_project(X, run.metrics_json, 2)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(df), size=min(sample, len(df)), replace=False))
    pts = []
    for i in idx:
        r = df.iloc[i]
        pts.append({"id": int(r["id"]), "student_id": r["student_id"], "pc1": float(P[i, 0]), "pc2": float(P[i, 1]),
                    "kmeans": None if pd.isna(r["kmeans"]) else int(r["kmeans"]),
                    "gmm": None if pd.isna(r["gmm"]) else int(r["gmm"]),
                    "hierarchical": None if pd.isna(r["hierarchical"]) else int(r["hierarchical"]),
                    "hmm_state": None if pd.isna(r["hmm_state"]) else int(r["hmm_state"]),
                    "at_risk": None if r["at_risk"] is None else bool(r["at_risk"])})
    evr = run.metrics_json["explained_variance_ratio"]
    return {"points": pts, "explained": evr[:2], "pca_run_id": run.id, "n_total": len(df)}


@router.get("/hmm/results")
def hmm_results(ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    run, hm = latest_hmm(db, ds.id)
    return _run_out(run, ds)


@router.get("/hmm/transition-matrix")
def transition_matrix(ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    run, hm = latest_hmm(db, ds.id)
    if hm is None:
        raise HTTPException(409, "No trained HMM yet.")
    p = hm.parameters_json
    return {"model_id": hm.id, "run_id": run.id, "state_names": p["state_names"], "A": p["A"], "B": p["B"], "pi": p["pi"],
            "symbols": p["symbols"]}


@router.get("/hmm/sequences")
def hmm_sequences(page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100), search: str | None = None,
                  state: int | None = None, ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    run, hm = latest_hmm(db, ds.id)
    if hm is None:
        raise HTTPException(409, "No trained HMM yet.")
    q = (select(HMMStudentResult, Student).join(Student, Student.id == HMMStudentResult.student_pk)
         .where(HMMStudentResult.model_id == hm.id))
    if search:
        like = f"%{search}%"
        q = q.where(Student.student_id.ilike(like) | Student.first_name.ilike(like) | Student.last_name.ilike(like))
    if state is not None:
        q = q.where(HMMStudentResult.dominant_state == state)
    from sqlalchemy import func
    total = db.scalar(select(func.count()).select_from(q.subquery()))
    rows = db.execute(q.order_by(Student.row_number).offset((page - 1) * page_size).limit(page_size)).all()
    sym = hmm.SYMBOLS
    items = [{"id": s.id, "student_id": s.student_id, "name": " ".join(x for x in [s.first_name, s.last_name] if x) or None,
              "observations": [sym[o] for o in r.observation_sequence], "states": r.decoded_state_sequence,
              "dominant_state": r.dominant_state, "log_likelihood": r.log_likelihood, "split": r.split,
              "final_score": s.final_score} for r, s in rows]
    return {"items": items, "total": total, "page": page, "pages": max(1, -(-total // page_size)),
            "stages": hm.parameters_json["stages"]}


@router.post("/hmm/decode")
def hmm_decode(body: HMMDecodeIn, ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user),
               db: Session = Depends(get_db)):
    """Run Forward, Backward and Viterbi on one sequence and return every intermediate quantity."""
    run, hm = latest_hmm(db, ds.id)
    if hm is None:
        raise HTTPException(409, "No trained HMM yet. Train the HMM first.")
    p = hm.parameters_json
    params = hmm.HMMParams.from_dict(p)
    student = None
    if body.student_pk is not None:
        s = db.get(Student, body.student_pk)
        if s is None or s.dataset_id != ds.id:
            raise HTTPException(404, "Student not found")
        row = pd.DataFrame([{k: getattr(s, k) for k in FEATURE_KEYS}])
        raw = impute_features(row, ds.preprocessing_json).values
        cuts = np.array([[p["cutpoints"][st]["low_max"], p["cutpoints"][st]["medium_max"]] for st in p["stages"]])
        obs = hmm.discretise(raw, cuts)[0]
        student = {"id": s.id, "student_id": s.student_id, "raw": raw[0].tolist(), "final_score": s.final_score}
    elif body.observations:
        obs = np.array([hmm.SYMBOLS.index(o) for o in body.observations])
    else:
        raise HTTPException(422, "Provide student_pk or observations")
    O = obs[None, :]
    gamma, xi, ll, alpha, beta, c = hmm.posteriors(params, O)
    path, best = hmm.viterbi(params, O)
    T = O.shape[1]
    stages = p["stages"] if T == len(p["stages"]) else [f"t={t + 1}" for t in range(T)]
    return {
        "student": student, "stages": stages, "observations": [hmm.SYMBOLS[o] for o in obs],
        "state_names": p["state_names"],
        "forward": {"alpha_scaled": alpha[0].tolist(), "scaling": c[0].tolist(), "log_likelihood": float(ll[0]),
                    "likelihood": float(np.exp(ll[0]))},
        "backward": {"beta_scaled": beta[0].tolist()},
        "posterior": gamma[0].tolist(),
        "viterbi": {"path": path[0].tolist(), "log_prob": float(best[0]), "prob": float(np.exp(best[0]))},
        "model_id": hm.id, "run_id": run.id,
    }


@router.get("/comparison")
def comparison(ds: Dataset = Depends(get_active_dataset), _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Side-by-side metrics of the latest clustering runs, pairwise ARI, and HMM vs baselines."""
    df = load_students_df(db, ds.id)
    df, info = attach_labels(db, ds, df)
    algos = ["kmeans", "gmm", "hierarchical"]
    rows = []
    for a in algos:
        run = latest_run(db, ds.id, a)
        if run is None:
            rows.append({"algorithm": a, "available": False})
            continue
        m = run.metrics_json
        sizes = [p["size"] for p in m.get("profiles", [])]
        rows.append({"algorithm": a, "available": True, "run_id": run.id, "stale": stale(run, ds),
                     "n_clusters": len(sizes), "n_samples": m.get("n_samples"),
                     "silhouette": m.get("silhouette"), "davies_bouldin": m.get("davies_bouldin"),
                     "calinski_harabasz": m.get("calinski_harabasz"), "sizes": sizes,
                     "min_cluster_share": min(sizes) / sum(sizes) if sizes else None})
    ari = []
    for i, a in enumerate(algos):
        for b in algos[i + 1:]:
            m = df[a].notna() & df[b].notna()
            ari.append({"pair": f"{a} vs {b}", "a": a, "b": b, "n_students": int(m.sum()),
                        "ari": float(adjusted_rand_score(df.loc[m, a].astype(int), df.loc[m, b].astype(int))) if m.sum() > 1 else None})
    hrun, hm = latest_hmm(db, ds.id)
    hmm_part = None
    if hrun:
        mm = hrun.metrics_json
        hmm_part = {"run_id": hrun.id, "comparison": mm["comparison"], "best_heldout_model": mm["best_heldout_model"],
                    "converged": mm["converged"], "n_iter": mm["n_iter"], "n_states": mm["n_states"],
                    "dominant_state_counts": mm["dominant_state_counts"], "state_names": mm["parameters"]["state_names"],
                    "n_test": mm["n_test"], "stale": stale(hrun, ds)}
    return {"clustering": rows, "ari": ari, "hmm": hmm_part}
