"""Report generation (PDF / CSV / Excel) from stored dataset records and model results.

Every number in a report is read from the database or computed from stored results at
generation time; nothing is hard-coded. Each report type is assembled from "sections"
(paragraphs + tables + charts) which are then rendered by a format-specific writer.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ..ml import clustering  # noqa: E402
from ..ml.preprocessing import AT_RISK_THRESHOLD, FEATURE_KEYS, FEATURE_LABELS, SHORT_LABELS, transform_features  # noqa: E402
from ..models import Dataset  # noqa: E402
from .data import attach_labels, latest_hmm, latest_run, load_students_df  # noqa: E402

PROJECT_TITLE = ("EduInsight AI – Student Academic Performance Prediction and At-Risk Student "
                 "Classification Using Machine Learning")
REPORT_TITLES = {
    "overall": "Overall Student Performance Report",
    "clustering": "Clustering Analysis Report (K-Means)",
    "gmm": "Gaussian Mixture Model Analysis Report",
    "hierarchical": "Hierarchical Clustering Report (Ward)",
    "pca": "Principal Component Analysis Report",
    "hmm": "Hidden Markov Model Analysis Report",
    "at_risk": "At-Risk Student Report",
    "complete": "Complete Project Analysis Report",
}
LIMITATIONS = [
    "The dataset is synthetic; patterns may not reflect real institutions.",
    "The HMM assessment order (Attendance → Assignments → Quizzes → Midterm → Projects → Participation) "
    "is assumed; the data has no timestamps, so the 'sequence' is not true longitudinal progress.",
    "Tertile discretisation (Low / Medium / High) discards numerical detail within each band.",
    "Hierarchical clustering is fitted on a random subsample for computational efficiency; only sampled "
    "students receive a Ward cluster label.",
    "Clusters and hidden states are unsupervised descriptions. They are not validated academic-risk predictions; "
    "the at-risk label is a fixed rule (Final_Score < 50) used only for post-hoc interpretation.",
]
PALETTE = ["#3b82f6", "#8b5cf6", "#14b8a6", "#f59e0b", "#ef4444", "#ec4899", "#22c55e", "#64748b", "#0ea5e9", "#a855f7"]


class MissingResults(Exception):
    pass


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    charts: list[tuple[str, bytes]] = field(default_factory=list)


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return buf.getvalue()


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    return f"{v:,.{nd}f}"


class Ctx:
    """Lazy access to everything a report may need."""

    def __init__(self, db: Session, ds: Dataset):
        self.db, self.ds = db, ds
        df = load_students_df(db, ds.id)
        self.df, _ = attach_labels(db, ds, df)
        self.runs = {a: latest_run(db, ds.id, a) for a in ("kmeans", "gmm", "hierarchical", "pca")}
        self.hrun, self.hm = latest_hmm(db, ds.id)

    def need(self, algo):
        run = self.hrun if algo == "hmm" else self.runs[algo]
        if run is None:
            raise MissingResults(f"No completed {algo} run exists yet. Run it on the "
                                 f"{'HMM' if algo == 'hmm' else 'Clustering'} page first.")
        return run


# ------------------------------------------------------------------------------------------------ sections
def sec_dataset(c: Ctx) -> Section:
    ds, s = c.ds, c.ds.summary_json
    cl = s.get("cleaning", {})
    t = pd.DataFrame([
        ["Dataset name", ds.dataset_name], ["Original file", ds.original_filename],
        ["Uploaded", ds.upload_date.strftime("%Y-%m-%d %H:%M UTC") if ds.upload_date else "—"],
        ["Rows in file", _fmt(ds.total_rows)], ["Columns in file", _fmt(ds.total_columns)],
        ["Rows used after cleaning", _fmt(len(c.df))],
        ["Exact duplicate rows removed", _fmt(cl.get("removed_exact_duplicates", 0))],
        ["Repeated Student_IDs removed", _fmt(cl.get("removed_duplicate_ids", 0))],
        ["Missing cells in raw file", _fmt(s.get("missing_total", 0))],
    ], columns=["Item", "Value"])
    cols = pd.DataFrame([{"Column": x["name"], "Type": x["kind"], "Missing": x["missing"], "Unique": x["unique"],
                          "Model input": "Yes" if x["used_in_models"] else "No"} for x in s.get("columns", [])])
    return Section("Dataset details", tables=[("Dataset summary", t), ("Columns", cols)])


def sec_preprocessing(c: Ctx) -> Section:
    pre = c.ds.preprocessing_json
    t = pd.DataFrame([{"Feature": FEATURE_LABELS[k], "Median used for imputation": round(pre["imputation"]["values"][k], 3),
                       "Scaler mean": round(m, 3), "Scaler std": round(sd, 3)}
                      for k, m, sd in zip(FEATURE_KEYS, pre["scaler"]["mean"], pre["scaler"]["scale"])])
    miss = c.ds.summary_json.get("cleaning", {}).get("feature_missing_after_cleaning_imputed_with_median", {})
    return Section("Preprocessing methodology", paragraphs=[
        "Six model inputs were used: " + ", ".join(FEATURE_LABELS[k] for k in FEATURE_KEYS) + ".",
        "Excluded from every model: " + ", ".join(pre.get("excluded_from_models", [])) +
        ". Final_Score is used only for post-hoc interpretation through the at-risk rule (Final_Score < 50).",
        "Cleaning: exact duplicate rows and repeated Student_IDs were removed; non-numeric, negative or >100 "
        "values in score columns were treated as missing; remaining missing feature values were imputed with the "
        "column median. Features were standardised with StandardScaler (z = (x − mean) / std); the fitted "
        "parameters are stored with the dataset so every run uses the same transformation.",
        "Missing feature values imputed: " + ", ".join(f"{k}: {v}" for k, v in miss.items()) + "." if miss else "",
    ], tables=[("Fitted preprocessing parameters", t)])


def sec_overall(c: Ctx) -> Section:
    df = c.df
    rows = []
    for k in FEATURE_KEYS + ["final_score", "total_score"]:
        x = df[k].dropna()
        if len(x):
            rows.append({"Measure": FEATURE_LABELS.get(k, k.replace("_", " ").title()), "N": len(x),
                         "Mean": round(x.mean(), 2), "Std": round(x.std(), 2), "Min": round(x.min(), 2),
                         "Median": round(x.median(), 2), "Max": round(x.max(), 2)})
    stats = pd.DataFrame(rows)
    grades = df["grade"].fillna("—").value_counts().sort_index().rename_axis("Grade").reset_index(name="Students")
    fs = df["final_score"].dropna()
    n_risk = int((fs < AT_RISK_THRESHOLD).sum())
    charts = []
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].hist(fs, bins=20, color=PALETTE[0], edgecolor="white")
    ax[0].axvline(AT_RISK_THRESHOLD, color="#ef4444", ls="--", lw=1)
    ax[0].set_title("Final_Score distribution"); ax[0].set_xlabel("Final_Score")
    means = [df[k].mean() for k in FEATURE_KEYS]
    ax[1].bar([SHORT_LABELS[k] for k in FEATURE_KEYS], means, color=PALETTE[1])
    ax[1].set_title("Average of each model input"); ax[1].tick_params(axis="x", rotation=30)
    charts.append(("Score distributions", _png(fig)))
    if len(grades):
        fig, ax = plt.subplots(figsize=(5, 2.8))
        ax.bar(grades["Grade"].astype(str), grades["Students"], color=PALETTE[2])
        ax.set_title("Grade distribution")
        charts.append(("Grade distribution", _png(fig)))
    return Section("Overall student performance", paragraphs=[
        f"{len(df):,} students were analysed. Mean attendance is {_fmt(df['attendance'].mean(), 1)}% and the mean "
        f"Final_Score is {_fmt(fs.mean(), 1)}.",
        f"Under the rule Final_Score < {AT_RISK_THRESHOLD:g}, {n_risk:,} of {len(fs):,} students "
        f"({n_risk / len(fs) * 100:.1f}%) are labelled at risk." if len(fs) else "Final_Score is not available.",
    ], tables=[("Descriptive statistics", stats), ("Grade distribution", grades)], charts=charts)


def _profiles_df(profiles) -> pd.DataFrame:
    return pd.DataFrame([{"Cluster": p["cluster"], "Students": p["size"], "Share %": round(p["share"] * 100, 1),
                          **{SHORT_LABELS[k]: round(p["feature_means"][k], 1) for k in FEATURE_KEYS},
                          "Description": p["description"]} for p in profiles])


def _risk_df(rows, key="cluster") -> pd.DataFrame | None:
    if not rows:
        return None
    return pd.DataFrame([{key.title(): r[key], "Students": r["students"], "At risk": r["at_risk"],
                          "At-risk rate %": round((r["at_risk_rate"] or 0) * 100, 1),
                          "Mean Final_Score": round(r["mean_final_score"], 1) if r["mean_final_score"] is not None else None}
                         for r in rows])


def _metrics_df(m: dict, extra: list[tuple[str, object]] = ()) -> pd.DataFrame:
    rows = [("Silhouette (higher is better)", m.get("silhouette")), ("Davies-Bouldin (lower is better)", m.get("davies_bouldin")),
            ("Calinski-Harabasz (higher is better)", m.get("calinski_harabasz")), *extra]
    return pd.DataFrame([{"Metric": a, "Value": _fmt(b) if not isinstance(b, str) else b} for a, b in rows])


def _scatter_png(c: Ctx, color_by: str, title: str) -> bytes | None:
    pca = c.runs.get("pca")
    if pca is None:
        return None
    X = transform_features(c.df, c.ds.preprocessing_json)
    P = clustering.pca_project(X, pca.metrics_json, 2)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(P), size=min(3000, len(P)), replace=False)
    lab = c.df[color_by].to_numpy()[idx]
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, g in enumerate(sorted(pd.Series(lab).dropna().unique())):
        m = lab == g
        ax.scatter(P[idx][m, 0], P[idx][m, 1], s=5, alpha=0.6, color=PALETTE[int(g) % 10], label=f"{int(g)}")
    evr = pca.metrics_json["explained_variance_ratio"]
    ax.set_xlabel(f"PC1 ({evr[0] * 100:.1f}%)"); ax.set_ylabel(f"PC2 ({evr[1] * 100:.1f}%)")
    ax.set_title(title); ax.legend(markerscale=3, fontsize=7, title="Group")
    return _png(fig)


def sec_kmeans(c: Ctx) -> Section:
    run = c.need("kmeans"); m = run.metrics_json
    el = pd.DataFrame(m["elbow"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(el["k"], el["inertia"], "o-", color=PALETTE[0]); ax[0].set_title("Elbow method (inertia)"); ax[0].set_xlabel("k")
    ax[1].plot(el["k"], el["silhouette"], "o-", color=PALETTE[1]); ax[1].set_title("Silhouette by k"); ax[1].set_xlabel("k")
    charts = [("K selection", _png(fig))]
    sc = _scatter_png(c, "kmeans", "K-Means clusters in PCA space")
    if sc:
        charts.append(("PCA scatter", sc))
    best_sil = el.loc[el["silhouette"].idxmax()]
    tables = [("Configuration", pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in run.configuration_json.items()])),
              ("Evaluation metrics", _metrics_df(m, [("Inertia", m["inertia"]), ("Iterations", m["n_iter"])])),
              ("Elbow sweep", el.round(4)), ("Cluster profiles (raw-unit means)", _profiles_df(m["profiles"]))]
    r = _risk_df(m.get("at_risk_crosstab"))
    if r is not None:
        tables.append(("Post-hoc at-risk rate by cluster", r))
    return Section("K-Means clustering", paragraphs=[
        f"K-Means was fitted with k = {m['k']} on {m['n_samples']:,} standardised students (run #{run.id}). "
        f"Silhouette = {_fmt(m['silhouette'])}, Davies-Bouldin = {_fmt(m['davies_bouldin'])}, "
        f"Calinski-Harabasz = {_fmt(m['calinski_harabasz'], 1)}.",
        f"In the sweep, the highest silhouette was at k = {int(best_sil['k'])} ({_fmt(best_sil['silhouette'])}). "
        "Silhouette values close to 0 indicate overlapping groups rather than well-separated clusters.",
        "Clusters are numbered by mean standardised score, so Cluster 0 has the lowest overall standing.",
    ], tables=tables, charts=charts)


def sec_gmm(c: Ctx) -> Section:
    run = c.need("gmm"); m = run.metrics_json
    sw = pd.DataFrame(m["sweep"])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    ax[0].plot(sw["n_components"], sw["bic"], "o-", color=PALETTE[0], label="BIC")
    ax[0].plot(sw["n_components"], sw["aic"], "s-", color=PALETTE[1], label="AIC")
    ax[0].set_title("Information criteria (lower is better)"); ax[0].legend(); ax[0].set_xlabel("components")
    h = pd.DataFrame(m["confidence"]["histogram"])
    ax[1].bar(h["bin"], h["count"], color=PALETTE[2]); ax[1].set_title("Max posterior probability"); ax[1].tick_params(axis="x", rotation=45)
    charts = [("BIC / AIC and confidence", _png(fig))]
    sc = _scatter_png(c, "gmm", "GMM components in PCA space")
    if sc:
        charts.append(("PCA scatter", sc))
    best_bic = sw.loc[sw["bic"].idxmin()]
    tables = [("Configuration", pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in run.configuration_json.items()])),
              ("Fit & evaluation", _metrics_df(m, [("Converged", str(m["converged"])), ("EM iterations", m["n_iter"]),
                                                    ("BIC", m["bic"]), ("AIC", m["aic"]),
                                                    ("Mean max posterior", m["confidence"]["mean"]),
                                                    ("Share with posterior ≥ 0.9", m["confidence"]["share_above_0_9"])])),
              ("BIC / AIC sweep", sw.round(2)),
              ("Component profiles", _profiles_df(m["profiles"]))]
    r = _risk_df(m.get("at_risk_crosstab"))
    if r is not None:
        tables.append(("Post-hoc at-risk rate by component", r))
    return Section("Gaussian Mixture Model (EM)", paragraphs=[
        f"A {m['covariance_type']}-covariance GMM with {m['n_components']} components was fitted by "
        f"Expectation-Maximisation (run #{run.id}); converged = {m['converged']} after {m['n_iter']} iterations.",
        f"Across the sweep, BIC was lowest at {int(best_bic['n_components'])} components. "
        f"Average membership confidence (max posterior) is {_fmt(m['confidence']['mean'])}; "
        f"{m['confidence']['share_below_0_6'] * 100:.1f}% of students have confidence below 0.6, i.e. ambiguous membership.",
    ], tables=tables, charts=charts)


def sec_hier(c: Ctx) -> Section:
    run = c.need("hierarchical"); m = run.metrics_json
    d = m["dendrogram"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for xs, ys, col in zip(d["icoord"], d["dcoord"], d["color_list"]):
        ax.plot(xs, ys, color="#475569" if col in ("C0", "b") else PALETTE[int(col[1:]) % 10] if col.startswith("C") else col, lw=1)
    ax.axhline(m["cut_height"], color="#ef4444", ls="--", lw=1)
    ax.set_xticks(np.arange(5, len(d["ivl"]) * 10 + 5, 10)); ax.set_xticklabels(d["ivl"], rotation=90, fontsize=6)
    ax.set_title("Dendrogram (last 30 merges, Ward linkage)"); ax.set_ylabel("Merge distance")
    charts = [("Dendrogram", _png(fig))]
    df = c.df
    ari_rows = []
    for other in ("kmeans", "gmm"):
        mm = df["hierarchical"].notna() & df[other].notna()
        if mm.sum() > 1:
            ari_rows.append({"Compared with": other, "Students": int(mm.sum()),
                             "Adjusted Rand Index": round(adjusted_rand_score(df.loc[mm, "hierarchical"].astype(int), df.loc[mm, other].astype(int)), 4)})
    tables = [("Configuration", pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in run.configuration_json.items()])),
              ("Evaluation (on sample)", _metrics_df(m, [("Sample size", m["sample_size"]), ("Cut height", m["cut_height"])])),
              ("Cluster profiles", _profiles_df(m["profiles"]))]
    if ari_rows:
        tables.append(("Agreement with other models", pd.DataFrame(ari_rows)))
    r = _risk_df(m.get("at_risk_crosstab"))
    if r is not None:
        tables.append(("Post-hoc at-risk rate by cluster", r))
    return Section("Agglomerative hierarchical clustering (Ward)", paragraphs=[
        f"Ward-linkage agglomerative clustering with Euclidean distance was fitted on a random sample of "
        f"{m['sample_size']:,} of {m['population_size']:,} students (run #{run.id}) and cut into {m['n_clusters']} clusters.",
        "Adjusted Rand Index (ARI) measures agreement between two labelings: 1 = identical, ≈0 = chance-level.",
    ], tables=tables, charts=charts)


def sec_pca(c: Ctx) -> Section:
    run = c.need("pca"); m = run.metrics_json
    evr, cum = np.array(m["explained_variance_ratio"]), np.array(m["cumulative_variance_ratio"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    xs = np.arange(1, len(evr) + 1)
    ax.bar(xs, evr * 100, color=PALETTE[0], label="Explained %")
    ax.plot(xs, cum * 100, "o-", color=PALETTE[1], label="Cumulative %")
    ax.set_xlabel("Principal component"); ax.set_title("Scree plot"); ax.legend()
    charts = [("Scree plot", _png(fig))]
    sc = _scatter_png(c, "kmeans", "Students in PC1–PC2 space (coloured by K-Means)") if c.runs.get("kmeans") else None
    if sc:
        charts.append(("PCA scatter", sc))
    var = pd.DataFrame({"Component": [f"PC{i}" for i in xs], "Explained %": (evr * 100).round(2),
                        "Cumulative %": (cum * 100).round(2)})
    load = pd.DataFrame(m["loadings"])
    load["feature"] = load["feature"].map(SHORT_LABELS)
    load = load[["feature"] + [c for c in load.columns if c != "feature"]].rename(columns={"feature": "Feature"}).round(3)
    return Section("Principal Component Analysis", paragraphs=[
        f"PCA on the six standardised inputs (run #{run.id}): PC1 explains {evr[0] * 100:.1f}% and PC2 "
        f"{evr[1] * 100:.1f}% of variance (together {cum[1] * 100:.1f}%). {m['components_for_80pct']} components "
        "are needed to reach 80%. A low two-component share means 2-D scatter plots show only part of the structure.",
    ], tables=[("Explained variance", var), ("Loadings", load)], charts=charts)


def _heatmap(ax, M, xl, yl, title, cmap="Blues"):
    M = np.asarray(M)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(len(xl))); ax.set_xticklabels(xl, fontsize=7)
    ax.set_yticks(range(len(yl))); ax.set_yticklabels(yl, fontsize=7)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > .5 else "black")
    ax.set_title(title, fontsize=9)
    return im


def sec_hmm(c: Ctx) -> Section:
    run = c.need("hmm"); m = run.metrics_json; p = m["parameters"]
    N = m["n_states"]; S = [f"S{i}" for i in range(N)]
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
    ax[0].plot(np.arange(len(m["history"])), m["history"], color=PALETTE[0]); ax[0].set_title("Baum-Welch log-likelihood", fontsize=9)
    ax[0].set_xlabel("iteration")
    _heatmap(ax[1], p["A"], S, S, "Transition matrix A")
    _heatmap(ax[2], p["B"], p["symbols"], S, "Emission matrix B", "Purples")
    charts = [("HMM parameters", _png(fig))]
    occ = pd.DataFrame(m["state_occupancy_viterbi"])
    fig, ax = plt.subplots(figsize=(7, 3))
    bottom = np.zeros(len(occ))
    for i in range(N):
        ax.bar(occ["stage"], occ[f"S{i}"], bottom=bottom, color=PALETTE[i], label=f"S{i}")
        bottom += occ[f"S{i}"].values
    ax.set_title("Viterbi state occupancy by assessment stage"); ax.legend()
    charts.append(("State occupancy", _png(fig)))
    comp = pd.DataFrame(m["comparison"]).rename(columns={
        "model": "Model", "n_params": "Free parameters", "heldout_loglik_total": "Held-out LL (total)",
        "heldout_loglik_per_sequence": "LL / sequence", "heldout_loglik_per_observation": "LL / observation",
        "perplexity_per_observation": "Perplexity"}).round(4)
    params = pd.DataFrame({"State": S, "Name": p["state_names"], "π (initial)": np.round(p["pi"], 4),
                           **{f"P({s})": np.round(np.array(p["B"])[:, j], 4) for j, s in enumerate(p["symbols"])}})
    cuts = pd.DataFrame([{"Stage": k, "Low if ≤": round(v["low_max"], 2), "Medium if ≤": round(v["medium_max"], 2)}
                         for k, v in p["cutpoints"].items()])
    tables = [("Configuration", pd.DataFrame([{"Parameter": k, "Value": str(v)} for k, v in run.configuration_json.items()])),
              ("Tertile cut-points (from training split)", cuts),
              ("Initial and emission probabilities", params),
              ("Transition matrix A", pd.DataFrame(np.round(p["A"], 4), index=S, columns=S).reset_index().rename(columns={"index": "From \\ To"})),
              ("Held-out comparison", comp),
              ("Dominant state counts", pd.DataFrame(m["dominant_state_counts"]))]
    r = _risk_df(m.get("at_risk_crosstab"), "state")
    if r is not None:
        tables.append(("Post-hoc at-risk rate by dominant HMM state", r))
    best = m["best_heldout_model"]
    hm_ll = m["comparison"][0]["heldout_loglik_total"]
    others = {x["model"]: x["heldout_loglik_total"] for x in m["comparison"][1:]}
    diffs = "; ".join(f"HMM − {k} = {hm_ll - v:+.2f}" for k, v in others.items())
    return Section("Hidden Markov Model", paragraphs=[
        f"A {N}-state categorical HMM was trained with Baum-Welch on {m['n_train']:,} training sequences "
        f"({run.configuration_json['n_restarts']} random restarts; best run converged = {m['converged']} after "
        f"{m['n_iter']} iterations; training log-likelihood {m['training_log_likelihood']:.2f}). Each sequence is "
        "a student's six assessment stages discretised into Low/Medium/High tertiles.",
        "Forward (scaled) gives log P(O); Backward combined with Forward gives state posteriors used in the "
        "E-step; Viterbi gives each student's most likely state path.",
        f"On {m['n_test']:,} held-out sequences the highest log-likelihood belongs to: {best}. Differences: {diffs}. "
        "Higher (less negative) is better; the HMM has more free parameters than both baselines.",
    ], tables=tables, charts=charts)


def sec_at_risk(c: Ctx) -> Section:
    df = c.df[c.df["final_score"].notna()].copy()
    if df.empty:
        return Section("At-risk analysis", paragraphs=["Final_Score is not available, so the at-risk rule cannot be applied."])
    df["risk"] = df["final_score"] < AT_RISK_THRESHOLD
    prof = pd.DataFrame([{"Feature": SHORT_LABELS[k], "At-risk mean": round(df.loc[df["risk"], k].mean(), 2),
                          "Not-at-risk mean": round(df.loc[~df["risk"], k].mean(), 2)} for k in FEATURE_KEYS])
    tables = [("Assessment profile", prof)]
    for col, name in (("kmeans", "K-Means cluster"), ("gmm", "GMM component"), ("hmm_state", "HMM dominant state")):
        if df[col].notna().any():
            g = df[df[col].notna()].groupby(col)["risk"].agg(["count", "sum", "mean"]).reset_index()
            g.columns = [name, "Students", "At risk", "Rate"]
            g["Rate"] = (g["Rate"] * 100).round(1)
            tables.append((f"At-risk by {name}", g))
    lst = df[df["risk"]].sort_values("final_score").head(60)
    tables.append(("Lowest Final_Score at-risk students (first 60)", pd.DataFrame({
        "Student_ID": lst["student_id"], "Name": (lst["first_name"].fillna("") + " " + lst["last_name"].fillna("")).str.strip(),
        **{SHORT_LABELS[k]: lst[k].round(1) for k in FEATURE_KEYS}, "Final": lst["final_score"].round(1),
        "KMeans": lst["kmeans"], "HMM": lst["hmm_state"]})))
    fig, ax = plt.subplots(figsize=(7, 3))
    x = np.arange(len(FEATURE_KEYS))
    ax.bar(x - .2, prof["At-risk mean"], .4, color="#ef4444", label="At risk")
    ax.bar(x + .2, prof["Not-at-risk mean"], .4, color=PALETTE[0], label="Not at risk")
    ax.set_xticks(x); ax.set_xticklabels(prof["Feature"], rotation=20); ax.legend(); ax.set_title("Mean inputs by at-risk label")
    n = int(df["risk"].sum())
    return Section("At-risk analysis", paragraphs=[
        f"Rule: Final_Score < {AT_RISK_THRESHOLD:g}. {n:,} of {len(df):,} students ({n / len(df) * 100:.1f}%) are at risk.",
        "This is a monitoring view, not a validated prediction system. Cluster and HMM-state at-risk rates are "
        "post-hoc associations: Final_Score was not used to train any model.",
    ], tables=tables, charts=[("At-risk profile", _png(fig))])


def sec_algorithms() -> Section:
    return Section("Algorithms used", bullets=[
        "K-Means: alternates assigning each student to the nearest centroid and recomputing centroids to minimise within-cluster squared distance (inertia).",
        "Gaussian Mixture Model: models data as a weighted sum of Gaussians; EM alternates computing posterior responsibilities (E-step) and re-estimating weights, means and covariances (M-step).",
        "Agglomerative clustering (Ward): starts with every student as a cluster and repeatedly merges the pair whose merge least increases total within-cluster variance.",
        "PCA: eigen-decomposition of the covariance of standardised features; components are ordered by explained variance.",
        "HMM Forward: α_t(j) = [Σ_i α_{t−1}(i) A_ij] B_j(o_t), normalised at each step; log P(O) = Σ_t log c_t.",
        "HMM Backward: β_t(i) = Σ_j A_ij B_j(o_{t+1}) β_{t+1}(j), scaled by the same c_t.",
        "Baum-Welch: EM for HMMs using γ_t(i) and ξ_t(i,j) from forward-backward to re-estimate π, A and B until the log-likelihood gain is below tolerance.",
        "Viterbi: dynamic programming over log-probabilities with back-pointers to recover the single most likely hidden-state path.",
    ])


def sec_limitations() -> Section:
    return Section("Limitations", bullets=LIMITATIONS)


BUILDERS = {
    "overall": [sec_dataset, sec_preprocessing, sec_overall, sec_at_risk],
    "clustering": [sec_dataset, sec_preprocessing, sec_kmeans],
    "gmm": [sec_dataset, sec_preprocessing, sec_gmm],
    "hierarchical": [sec_dataset, sec_preprocessing, sec_hier],
    "pca": [sec_dataset, sec_preprocessing, sec_pca],
    "hmm": [sec_dataset, sec_preprocessing, sec_hmm],
    "at_risk": [sec_dataset, sec_at_risk],
    "complete": [sec_dataset, sec_preprocessing, sec_overall, sec_kmeans, sec_gmm, sec_hier, sec_pca, sec_hmm, sec_at_risk],
}


def _student_table(c: Ctx, report_type: str) -> pd.DataFrame:
    df = c.df.copy()
    base = pd.DataFrame({"Student_ID": df["student_id"], "First_Name": df["first_name"], "Last_Name": df["last_name"],
                         **{FEATURE_LABELS[k]: df[k] for k in FEATURE_KEYS}, "Final_Score": df["final_score"],
                         "Grade": df["grade"], "At_Risk (Final<50)": df["at_risk"]})
    lab = {"kmeans": "KMeans_Cluster", "gmm": "GMM_Component", "hierarchical": "Ward_Cluster", "hmm_state": "HMM_Dominant_State"}
    want = {"clustering": ["kmeans"], "gmm": ["gmm"], "hierarchical": ["hierarchical"], "hmm": ["hmm_state"],
            "at_risk": list(lab), "complete": list(lab), "overall": list(lab), "pca": ["kmeans"]}[report_type]
    for k in want:
        base[lab[k]] = df[k]
    if report_type == "gmm" and c.runs["gmm"] is not None:
        from sqlalchemy import text
        rows = c.db.execute(text("SELECT student_pk, component_id, membership_probability FROM gmm_probabilities WHERE model_run_id=:r"),
                            {"r": c.runs["gmm"].id}).all()
        pv = pd.DataFrame(rows, columns=["id", "comp", "p"]).pivot(index="id", columns="comp", values="p")
        for comp in pv.columns:
            base[f"P(component {comp})"] = df["id"].map(pv[comp]).round(4).values
    if report_type == "hmm" and c.hm is not None:
        from sqlalchemy import text
        rows = c.db.execute(text("SELECT student_pk, observation_sequence, decoded_state_sequence, log_likelihood, split "
                                 "FROM hmm_student_results WHERE model_id=:m"), {"m": c.hm.id}).all()
        sym = ["L", "M", "H"]
        mp = {r[0]: r for r in rows}
        base["Observation_Sequence"] = df["id"].map(lambda i: "-".join(sym[o] for o in mp[i][1]) if i in mp else None).values
        base["Viterbi_Path"] = df["id"].map(lambda i: "-".join(f"S{s}" for s in mp[i][2]) if i in mp else None).values
        base["Sequence_LogLik"] = df["id"].map(lambda i: round(mp[i][3], 4) if i in mp else None).values
        base["Split"] = df["id"].map(lambda i: mp[i][4] if i in mp else None).values
    if report_type == "hierarchical":
        base = base[base["Ward_Cluster"].notna()]
    if report_type == "at_risk":
        base = base[base["At_Risk (Final<50)"] == True]  # noqa: E712
    return base


# ------------------------------------------------------------------------------------------------ writers
def _pdf(title: str, sections: list[Section], ds: Dataset, generated: datetime) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                    SimpleDocTemplate, Spacer, Table, TableStyle)

    ss = getSampleStyleSheet()
    navy = colors.HexColor("#0f172a")
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=navy, fontSize=20, leading=24)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1e3a8a"), spaceBefore=10)
    cap = ParagraphStyle("cap", parent=ss["Normal"], fontSize=8.5, textColor=colors.HexColor("#475569"), spaceBefore=6)
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=9.5, leading=13)
    cell = ParagraphStyle("c", parent=ss["Normal"], fontSize=7, leading=8.5)
    centre = ParagraphStyle("ce", parent=body, alignment=TA_CENTER, textColor=colors.HexColor("#334155"))

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.6 * cm,
                            bottomMargin=1.6 * cm, title=title, author="EduInsight AI")
    width = A4[0] - 3.2 * cm

    def footer(canvas, d):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(1.6 * cm, 1 * cm, f"EduInsight AI · {title}")
        canvas.drawRightString(A4[0] - 1.6 * cm, 1 * cm, f"Page {d.page}")
        canvas.restoreState()

    story = [Spacer(1, 2.2 * cm), Paragraph("EduInsight AI", ParagraphStyle("brand", parent=centre, fontSize=11,
                                                                             textColor=colors.HexColor("#6d28d9"))),
             Spacer(1, 6), Paragraph(title, ParagraphStyle("t", parent=h1, alignment=TA_CENTER)), Spacer(1, 10),
             Paragraph(PROJECT_TITLE, centre), Spacer(1, 18),
             Paragraph(f"Dataset: <b>{ds.dataset_name}</b> ({ds.original_filename})", centre),
             Paragraph(f"Generated: {generated.strftime('%d %B %Y, %H:%M UTC')}", centre), PageBreak()]

    def table(df: pd.DataFrame):
        df = df.copy()
        if len(df) > 80:
            df = df.head(80)
        data = [[Paragraph(f"<b>{c}</b>", cell) for c in df.columns]]
        for row in df.itertuples(index=False):
            data.append([Paragraph(_fmt(v, 3) if isinstance(v, float) else ("—" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)), cell) for v in row])
        t = Table(data, repeatRows=1, colWidths=[width / len(df.columns)] * len(df.columns))
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#cbd5e1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ]))
        return t

    for s in sections:
        story.append(Paragraph(s.title, h2))
        for ptxt in s.paragraphs:
            if ptxt:
                story.append(Paragraph(ptxt, body)); story.append(Spacer(1, 4))
        if s.bullets:
            story.append(ListFlowable([ListItem(Paragraph(b, body), leftIndent=10) for b in s.bullets], bulletType="bullet", start="•"))
        for capt, png in s.charts:
            img = Image(io.BytesIO(png))
            ratio = img.imageHeight / img.imageWidth
            img.drawWidth = width; img.drawHeight = width * ratio
            if img.drawHeight > 11 * cm:
                img.drawHeight = 11 * cm; img.drawWidth = 11 * cm / ratio
            story.append(KeepTogether([img, Paragraph(capt, cap)]))
        for capt, df in s.tables:
            if df is None or df.empty:
                continue
            story.append(Paragraph(capt + (f" (first 80 of {len(df)} rows)" if len(df) > 80 else ""), cap))
            story.append(table(df)); story.append(Spacer(1, 6))
    doc.build(story, onFirstPage=lambda c_, d_: None, onLaterPages=footer)
    return buf.getvalue()


def _xlsx(title: str, sections: list[Section], students: pd.DataFrame, generated: datetime, ds: Dataset) -> bytes:
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image as XLImage
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    ws = wb.active; ws.title = "Report"
    ws["A1"] = title; ws["A1"].font = Font(size=16, bold=True, color="1E3A8A")
    ws["A2"] = PROJECT_TITLE
    ws["A3"] = f"Dataset: {ds.dataset_name} ({ds.original_filename}) · Generated {generated.strftime('%Y-%m-%d %H:%M UTC')}"
    r = 5
    for s in sections:
        ws.cell(r, 1, s.title).font = Font(size=12, bold=True); r += 1
        for t in s.paragraphs + [f"• {b}" for b in s.bullets]:
            if t:
                c = ws.cell(r, 1, t); c.alignment = Alignment(wrap_text=True, vertical="top"); r += 1
        r += 1
    ws.column_dimensions["A"].width = 140
    used = {"Report"}
    head = PatternFill("solid", fgColor="1E293B")
    for s in sections:
        for capt, df in s.tables:
            if df is None or df.empty:
                continue
            name = "".join(ch for ch in capt if ch not in "[]:*?/\\")[:28]
            base, i = name, 2
            while name in used:
                name = f"{base[:25]}_{i}"; i += 1
            used.add(name)
            sh = wb.create_sheet(name)
            sh.append(list(map(str, df.columns)))
            for cell in sh[1]:
                cell.font = Font(bold=True, color="FFFFFF"); cell.fill = head
            for row in df.itertuples(index=False):
                sh.append([None if (v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NA) else
                           (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v) for v in row])
            for col in sh.columns:
                sh.column_dimensions[col[0].column_letter].width = min(45, max(10, max(len(str(c.value or "")) for c in col[:50]) + 2))
    charts = [png for s in sections for _, png in s.charts]
    if charts:
        ch = wb.create_sheet("Charts"); row = 1
        for png in charts:
            img = XLImage(io.BytesIO(png)); scale = 720 / img.width
            img.width, img.height = 720, int(img.height * scale)
            ch.add_image(img, f"A{row}"); row += int(img.height / 20) + 2
    sh = wb.create_sheet("Student data")
    sh.append(list(students.columns))
    for cell in sh[1]:
        cell.font = Font(bold=True, color="FFFFFF"); cell.fill = head
    for row in students.itertuples(index=False):
        sh.append([None if (v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))) else
                   (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else
                    bool(v) if isinstance(v, np.bool_) else v) for v in row])
    buf = io.BytesIO(); wb.save(buf)
    return buf.getvalue()


def build_report(db: Session, ds: Dataset, report_type: str, fmt: str) -> tuple[bytes, str, str]:
    c = Ctx(db, ds)
    title = REPORT_TITLES[report_type]
    generated = datetime.now(timezone.utc)
    stamp = generated.strftime("%Y%m%d_%H%M")
    if fmt == "csv":
        builders = BUILDERS[report_type]
        for b in builders:  # verify required runs exist
            if b in (sec_kmeans, sec_gmm, sec_hier, sec_pca, sec_hmm):
                c.need({sec_kmeans: "kmeans", sec_gmm: "gmm", sec_hier: "hierarchical", sec_pca: "pca", sec_hmm: "hmm"}[b])
        df = _student_table(c, report_type)
        buf = io.StringIO()
        buf.write(f"# {title}\n# {PROJECT_TITLE}\n# Dataset: {ds.dataset_name}; generated {generated.isoformat()}\n")
        df.to_csv(buf, index=False)
        return buf.getvalue().encode("utf-8"), f"eduinsight_{report_type}_{stamp}.csv", title
    sections = [b(c) for b in BUILDERS[report_type]]
    if report_type in ("complete", "overall"):
        sections.insert(2, sec_algorithms())
    sections.append(sec_limitations())
    if fmt == "pdf":
        return _pdf(title, sections, ds, generated), f"eduinsight_{report_type}_{stamp}.pdf", title
    return _xlsx(title, sections, _student_table(c, report_type), generated, ds), f"eduinsight_{report_type}_{stamp}.xlsx", title
