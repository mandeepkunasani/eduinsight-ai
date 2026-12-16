"""Model execution: background jobs that train models, persist results and report progress."""
from __future__ import annotations

import logging
import traceback
from datetime import datetime, timezone

import numpy as np
from sqlalchemy import insert
from sqlalchemy.orm import Session

from ..database import SessionLocal
from ..ml import clustering, hmm
from ..ml.preprocessing import FEATURE_KEYS, SHORT_LABELS, impute_features, transform_features
from ..ml.preprocessing import AT_RISK_THRESHOLD
from ..models import ClusteringResult, Dataset, GMMProbability, HMMModel, HMMStudentResult, ModelRun
from .data import load_students_df

log = logging.getLogger("eduinsight.ml")


def refresh_preprocessing(db: Session, ds: Dataset, df) -> dict:
    """Refit imputer/scaler if student records were edited since the last fit."""
    pre = ds.preprocessing_json
    if pre.get("data_version") == ds.data_version:
        return pre
    from sklearn.preprocessing import StandardScaler
    feat = df[FEATURE_KEYS].astype(float)
    med = feat.median()
    sc = StandardScaler().fit(feat.fillna(med).values)
    pre = {**pre, "imputation": {"strategy": "median", "values": {k: float(med[k]) for k in FEATURE_KEYS}},
           "scaler": {"type": "StandardScaler", "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
                      "var": sc.var_.tolist(), "n_samples_seen": int(sc.n_samples_seen_)},
           "data_version": ds.data_version}
    ds.preprocessing_json = pre
    db.commit()
    return pre


def create_run(db: Session, ds: Dataset, algorithm: str, config: dict, user_id: int | None) -> ModelRun:
    run = ModelRun(algorithm=algorithm, configuration_json=config, dataset_id=ds.id, execution_status="queued",
                   progress=0, message="Queued", created_by=user_id, data_version=ds.data_version)
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


class _Progress:
    def __init__(self, run_id: int):
        self.run_id = run_id

    def __call__(self, pct: int, msg: str) -> None:
        with SessionLocal() as s:
            s.query(ModelRun).filter(ModelRun.id == self.run_id).update({"progress": int(pct), "message": msg})
            s.commit()


def execute_run(run_id: int) -> None:
    """Entry point for background execution of any model run."""
    db = SessionLocal()
    progress = _Progress(run_id)
    try:
        run = db.get(ModelRun, run_id)
        ds = db.get(Dataset, run.dataset_id)
        run.execution_status = "running"
        run.started_at = datetime.now(timezone.utc)
        run.message = "Loading student records"
        db.commit()

        df = load_students_df(db, ds.id)
        pre = refresh_preprocessing(db, ds, df)
        X = transform_features(df, pre)
        raw = impute_features(df, pre).values
        pks = df["id"].to_numpy()
        cfg = run.configuration_json
        algo = run.algorithm
        progress(3, f"Preprocessed {len(df)} students (median imputation + StandardScaler)")

        if algo == "kmeans":
            res = clustering.run_kmeans(X, raw, progress=progress, **cfg)
            _store_labels(db, run, pks, res["labels"])
        elif algo == "gmm":
            res = clustering.run_gmm(X, raw, progress=progress, **cfg)
            _store_labels(db, run, pks, res["labels"])
            progress(95, "Saving posterior membership probabilities")
            post = res["posteriors"]
            rows = [{"student_pk": int(pks[i]), "component_id": j, "membership_probability": float(post[i, j]),
                     "model_run_id": run.id} for i in range(len(pks)) for j in range(post.shape[1])]
            for i in range(0, len(rows), 10000):
                db.execute(insert(GMMProbability), rows[i:i + 10000])
        elif algo == "hierarchical":
            res = clustering.run_hierarchical(X, raw, progress=progress, **cfg)
            _store_labels(db, run, pks[res["sample_index"]], res["labels"])
        elif algo == "pca":
            res = clustering.run_pca(X, progress=progress, **cfg)
        elif algo == "hmm":
            res = _train_hmm(db, run, df, raw, pks, cfg, progress)
        else:
            raise ValueError(f"Unknown algorithm {algo}")

        metrics = res["metrics"]
        metrics["at_risk_crosstab"] = _risk_crosstab(df, res.get("labels"), res.get("sample_index")) if algo in (
            "kmeans", "gmm", "hierarchical") else metrics.get("at_risk_crosstab")
        run.metrics_json = metrics
        run.execution_status = "completed"
        run.progress = 100
        run.message = "Completed"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        log.info("Model run %s (%s) completed", run.id, algo)
    except Exception as e:  # noqa: BLE001
        db.rollback()
        log.error("Model run %s failed: %s\n%s", run_id, e, traceback.format_exc())
        run = db.get(ModelRun, run_id)
        if run:
            run.execution_status = "failed"
            run.error = f"{type(e).__name__}: {e}"
            run.message = "Failed"
            run.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


def execute_pipeline(run_ids: list[int]) -> None:
    for rid in run_ids:
        execute_run(rid)


def _store_labels(db: Session, run: ModelRun, pks: np.ndarray, labels: np.ndarray) -> None:
    rows = [{"student_pk": int(p), "algorithm": run.algorithm, "cluster_id": int(l), "model_run_id": run.id}
            for p, l in zip(pks, labels)]
    for i in range(0, len(rows), 5000):
        db.execute(insert(ClusteringResult), rows[i:i + 5000])


def _risk_crosstab(df, labels, sample_index=None) -> list[dict] | None:
    """Post-hoc only: share of Final_Score < 50 within each cluster. Final_Score is never a model input."""
    if labels is None or df["final_score"].isna().all():
        return None
    sub = df.iloc[sample_index] if sample_index is not None else df
    fs = sub["final_score"].to_numpy(dtype=float)
    out = []
    for c in sorted(np.unique(labels)):
        m = (labels == c) & ~np.isnan(fs)
        n = int(m.sum())
        r = int((fs[m] < AT_RISK_THRESHOLD).sum())
        out.append({"cluster": int(c), "students": n, "at_risk": r, "at_risk_rate": (r / n) if n else None,
                    "mean_final_score": float(fs[m].mean()) if n else None})
    return out


def _train_hmm(db: Session, run: ModelRun, df, raw: np.ndarray, pks: np.ndarray, cfg: dict, progress) -> dict:
    rng = np.random.default_rng(cfg["random_state"])
    n = len(raw)
    perm = rng.permutation(n)
    n_test = max(1, int(round(n * cfg["test_fraction"])))
    test_idx, train_idx = np.sort(perm[:n_test]), np.sort(perm[n_test:])

    progress(5, "Discretising six assessment stages into Low / Medium / High (tertiles of training split)")
    cuts = hmm.tertile_cutpoints(raw[train_idx])
    O = hmm.discretise(raw, cuts)
    O_train, O_test = O[train_idx], O[test_idx]

    fit = hmm.fit_hmm(O_train, cfg["n_states"], 3, cfg["max_iter"], cfg["tol"], cfg["n_restarts"],
                      cfg["random_state"], progress)
    params, order = hmm.order_states(fit.params)
    progress(75, "Running forward-backward and Viterbi decoding for every student")

    gamma, _, ll_all, *_ = hmm.posteriors(params, O)
    paths, best_logp = hmm.viterbi(params, O)
    N = params.n_states
    dominant = np.array([np.bincount(p, minlength=N).argmax() for p in paths])

    # held-out comparison
    ll_test_hmm = ll_all[test_idx]
    iid = hmm.iid_baseline(O_train, O_test)
    mk = hmm.markov_baseline(O_train, O_test)
    T = O.shape[1]

    def summ(name, ll, k):
        return {"model": name, "n_params": k, "heldout_loglik_total": float(ll.sum()),
                "heldout_loglik_per_sequence": float(ll.mean()),
                "heldout_loglik_per_observation": float(ll.sum() / (len(ll) * T)),
                "perplexity_per_observation": float(np.exp(-ll.sum() / (len(ll) * T)))}

    comparison = [
        summ(f"HMM ({N} hidden states)", ll_test_hmm, hmm.hmm_param_count(N)),
        summ("i.i.d. categorical baseline", iid["loglik"], iid["n_params"]),
        summ("Observed first-order Markov baseline", mk["loglik"], mk["n_params"]),
    ]
    best = max(comparison, key=lambda c: c["heldout_loglik_total"])

    # state occupancy per stage + per-state symbol distribution of Viterbi-assigned observations
    stages = [SHORT_LABELS[k] for k in FEATURE_KEYS]
    occupancy = [{"stage": stages[t], **{f"S{s}": int((paths[:, t] == s).sum()) for s in range(N)}} for t in range(T)]
    posterior_occ = [{"stage": stages[t], **{f"S{s}": float(gamma[:, t, s].mean()) for s in range(N)}} for t in range(T)]
    viterbi_symbols = []
    for s in range(N):
        m = paths == s
        counts = [int(((O == k) & m).sum()) for k in range(3)]
        tot = sum(counts) or 1
        viterbi_symbols.append({"state": s, "Low": counts[0] / tot, "Medium": counts[1] / tot, "High": counts[2] / tot,
                                "observations": sum(counts)})
    dom_counts = [{"state": s, "students": int((dominant == s).sum())} for s in range(N)]

    # post-hoc risk by dominant state
    fs = df["final_score"].to_numpy(dtype=float)
    risk = []
    for s in range(N):
        m = (dominant == s) & ~np.isnan(fs)
        k = int(m.sum())
        r = int((fs[m] < AT_RISK_THRESHOLD).sum())
        risk.append({"state": s, "students": k, "at_risk": r, "at_risk_rate": r / k if k else None,
                     "mean_final_score": float(fs[m].mean()) if k else None})

    pattern_counts = {}
    for p in paths:
        key = "".join(str(x) for x in p)
        pattern_counts[key] = pattern_counts.get(key, 0) + 1
    top_paths = sorted(pattern_counts.items(), key=lambda kv: -kv[1])[:10]

    names = hmm.state_names(params)
    param_json = {
        **params.to_dict(),
        "state_names": names,
        "state_order_from_training": order,
        "symbols": hmm.SYMBOLS,
        "stages": stages,
        "cutpoints": {stages[t]: {"low_max": float(cuts[t, 0]), "medium_max": float(cuts[t, 1])} for t in range(T)},
    }
    hm = HMMModel(model_run_id=run.id, model_name=f"Categorical HMM, {N} states (run #{run.id})",
                  hidden_state_count=N, training_log_likelihood=float(fit.log_likelihood), parameters_json=param_json)
    db.add(hm)
    db.flush()
    progress(90, "Saving decoded sequences")
    split = np.array(["train"] * n, dtype=object)
    split[test_idx] = "test"
    rows = [{"student_pk": int(pks[i]), "model_id": hm.id, "observation_sequence": O[i].tolist(),
             "decoded_state_sequence": paths[i].tolist(), "dominant_state": int(dominant[i]),
             "log_likelihood": float(ll_all[i]), "split": split[i]} for i in range(n)]
    for i in range(0, len(rows), 5000):
        db.execute(insert(HMMStudentResult), rows[i:i + 5000])

    return {"metrics": {
        "hmm_model_id": hm.id,
        "n_states": N,
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "training_log_likelihood": float(fit.log_likelihood),
        "training_log_likelihood_per_sequence": float(fit.log_likelihood / len(train_idx)),
        "converged": fit.converged, "n_iter": fit.n_iter,
        "history": fit.history,
        "restarts": fit.restarts,
        "parameters": param_json,
        "comparison": comparison,
        "best_heldout_model": best["model"],
        "state_occupancy_viterbi": occupancy,
        "state_occupancy_posterior": posterior_occ,
        "viterbi_symbol_distribution": viterbi_symbols,
        "dominant_state_counts": dom_counts,
        "top_viterbi_paths": [{"path": k, "students": v} for k, v in top_paths],
        "at_risk_crosstab": risk if not np.isnan(fs).all() else None,
        "observation_symbol_share": {stages[t]: [float((O[:, t] == k).mean()) for k in range(3)] for t in range(T)},
    }}
