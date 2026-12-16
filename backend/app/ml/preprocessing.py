"""Reusable preprocessing pipeline.

1. Map raw CSV headers onto canonical field names (tolerant of case / spacing / symbols).
2. Profile the raw file (dtypes, missing values, duplicates, numeric vs categorical).
3. Clean records: drop exact duplicate rows and repeated Student_IDs, coerce the six
   model features to numbers, mark impossible values (non-numeric, negative, > 100) as missing.
4. Fit the imputer (median) and StandardScaler on the six features and keep their
   parameters so every model run uses the identical, reproducible transformation.

Model inputs are ONLY the six features below. Final_Score, Total_Score, Grade and
identity columns are never passed to any model.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Order matters: this is also the assumed HMM assessment sequence.
FEATURES: list[tuple[str, str]] = [
    ("attendance", "Attendance (%)"),
    ("assignments_avg", "Assignments_Avg"),
    ("quizzes_avg", "Quizzes_Avg"),
    ("midterm_score", "Midterm_Score"),
    ("projects_score", "Projects_Score"),
    ("participation_score", "Participation_Score"),
]
FEATURE_KEYS = [k for k, _ in FEATURES]
FEATURE_LABELS = dict(FEATURES)
SHORT_LABELS = {
    "attendance": "Attendance", "assignments_avg": "Assignments", "quizzes_avg": "Quizzes",
    "midterm_score": "Midterm", "projects_score": "Projects", "participation_score": "Participation",
}
EXCLUDED_FROM_MODELS = ["Final_Score", "Total_Score", "Grade", "Student_ID", "First_Name", "Last_Name", "Email"]
AT_RISK_THRESHOLD = 50.0

# normalised header -> canonical field
_ALIASES = {
    "studentid": "student_id", "id": "student_id", "sid": "student_id",
    "firstname": "first_name", "fname": "first_name",
    "lastname": "last_name", "lname": "last_name", "surname": "last_name",
    "email": "email", "emailaddress": "email",
    "attendance": "attendance", "attendancepercent": "attendance", "attendancepct": "attendance",
    "attendancerate": "attendance",
    "assignmentsavg": "assignments_avg", "assignmentavg": "assignments_avg", "assignments": "assignments_avg",
    "assignmentscore": "assignments_avg", "assignmentsscore": "assignments_avg",
    "quizzesavg": "quizzes_avg", "quizavg": "quizzes_avg", "quizzes": "quizzes_avg", "quizscore": "quizzes_avg",
    "midtermscore": "midterm_score", "midterm": "midterm_score", "midtermexam": "midterm_score",
    "projectsscore": "projects_score", "projectscore": "projects_score", "projects": "projects_score",
    "participationscore": "participation_score", "participation": "participation_score",
    "finalscore": "final_score", "final": "final_score", "finalexam": "final_score", "finalexamscore": "final_score",
    "totalscore": "total_score", "total": "total_score",
    "grade": "grade", "finalgrade": "grade", "lettergrade": "grade",
}
NUMERIC_FIELDS = FEATURE_KEYS + ["final_score", "total_score"]
TEXT_FIELDS = ["student_id", "first_name", "last_name", "email", "grade"]


def normalise_header(h: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(h).lower())


def map_columns(columns: list[str]) -> dict[str, str]:
    """Return {original_header: canonical_field} for recognised columns (first match wins)."""
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for col in columns:
        canon = _ALIASES.get(normalise_header(col))
        if canon and canon not in used:
            mapping[col] = canon
            used.add(canon)
    return mapping


def json_safe(v):
    """Convert numpy / pandas scalars to JSON-serialisable Python values."""
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


@dataclass
class CleanResult:
    records: pd.DataFrame  # canonical columns + 'extra' dict + row_number
    summary: dict
    preprocessing: dict
    column_order: list[str]
    warnings: list[str] = field(default_factory=list)


class DatasetValidationError(ValueError):
    pass


def profile_and_clean(df: pd.DataFrame) -> CleanResult:
    if df.empty or len(df.columns) == 0:
        raise DatasetValidationError("The CSV file contains no data rows.")

    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise DatasetValidationError("The CSV has duplicate column headers; each column name must be unique.")

    mapping = map_columns(list(df.columns))
    reverse = {v: k for k, v in mapping.items()}
    missing_features = [FEATURE_LABELS[k] for k in FEATURE_KEYS if k not in reverse]

    # ---------- profile the raw file ----------
    numeric_cols, categorical_cols, columns_info = [], [], []
    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s)
        (numeric_cols if is_num else categorical_cols).append(col)
        columns_info.append({
            "name": col,
            "dtype": str(s.dtype),
            "kind": "numerical" if is_num else "categorical",
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "unique": int(s.nunique(dropna=True)),
            "mapped_to": mapping.get(col),
            "used_in_models": mapping.get(col) in FEATURE_KEYS,
        })

    exact_dupes = int(df.duplicated().sum())
    sid_col = reverse.get("student_id")
    dup_ids = int(df[sid_col].duplicated(keep="first").sum()) if sid_col else 0

    describe = {}
    for col in numeric_cols:
        d = df[col].describe()
        describe[col] = {k: json_safe(d.get(k)) for k in ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]}
    categorical_summary = {}
    for col in categorical_cols:
        if mapping.get(col) in ("student_id", "first_name", "last_name", "email"):
            continue
        vc = df[col].value_counts(dropna=True).head(12)
        categorical_summary[col] = [{"value": str(k), "count": int(v)} for k, v in vc.items()]

    preview = [{k: json_safe(v) for k, v in row.items()} for row in df.head(10).to_dict(orient="records")]

    validation = {
        "required_features": [FEATURE_LABELS[k] for k in FEATURE_KEYS],
        "missing_features": missing_features,
        "has_student_id": sid_col is not None,
        "has_final_score": "final_score" in reverse,
        "excluded_from_models": EXCLUDED_FROM_MODELS,
        "is_valid": not missing_features,
    }
    if missing_features:
        raise DatasetValidationError(
            "Required ML columns are missing: " + ", ".join(missing_features)
            + ". Found columns: " + ", ".join(df.columns)
        )

    warnings: list[str] = []
    # ---------- clean ----------
    work = df.copy()
    work["__row"] = np.arange(1, len(work) + 1)
    before = len(work)
    work = work.drop_duplicates(subset=[c for c in df.columns])
    removed_exact = before - len(work)

    if sid_col:
        work[sid_col] = work[sid_col].astype("string").str.strip()
        blank_id = work[sid_col].isna() | (work[sid_col] == "")
        if blank_id.any():
            warnings.append(f"{int(blank_id.sum())} rows had no Student_ID and were given ROW-<n> identifiers.")
            work.loc[blank_id, sid_col] = "ROW-" + work.loc[blank_id, "__row"].astype(str)
        before = len(work)
        work = work.drop_duplicates(subset=[sid_col], keep="first")
        removed_dup_ids = before - len(work)
    else:
        warnings.append("No Student_ID column found; records were identified by row number (ROW-<n>).")
        removed_dup_ids = 0

    invalid_counts = {}
    for key in NUMERIC_FIELDS:
        col = reverse.get(key)
        if not col:
            continue
        raw = work[col]
        num = pd.to_numeric(raw, errors="coerce")
        non_numeric = int((num.isna() & raw.notna()).sum())
        out_of_range = (num < 0) | (num > 100) if key != "total_score" else (num < 0)
        oor = int(out_of_range.sum())
        num = num.mask(out_of_range)
        num = num.where(np.isfinite(num))
        work[col] = num
        if non_numeric or oor:
            invalid_counts[col] = {"non_numeric": non_numeric, "out_of_range": oor}

    feat_cols = [reverse[k] for k in FEATURE_KEYS]
    all_missing = work[feat_cols].isna().all(axis=1)
    removed_empty = int(all_missing.sum())
    work = work[~all_missing]
    if len(work) < 20:
        raise DatasetValidationError(f"Only {len(work)} usable rows remain after cleaning; at least 20 are required.")

    missing_after = {FEATURE_LABELS[k]: int(work[reverse[k]].isna().sum()) for k in FEATURE_KEYS}

    # ---------- fit imputer + scaler on the six features ----------
    feat = work[feat_cols].astype(float)
    medians = feat.median()
    imputed = feat.fillna(medians)
    scaler = StandardScaler().fit(imputed.values)

    preprocessing = {
        "features": FEATURE_KEYS,
        "feature_labels": [FEATURE_LABELS[k] for k in FEATURE_KEYS],
        "source_columns": feat_cols,
        "imputation": {"strategy": "median", "values": {k: float(medians[reverse[k]]) for k in FEATURE_KEYS}},
        "scaler": {
            "type": "StandardScaler",
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
            "var": scaler.var_.tolist(),
            "n_samples_seen": int(scaler.n_samples_seen_),
        },
        "excluded_from_models": EXCLUDED_FROM_MODELS,
        "at_risk_rule": f"Final_Score < {AT_RISK_THRESHOLD:g}",
    }

    # ---------- build canonical records ----------
    out = pd.DataFrame({"row_number": work["__row"].astype(int).values})
    out["student_id"] = (work[sid_col].astype(str).values if sid_col else ("ROW-" + work["__row"].astype(str)).values)
    for key in ["first_name", "last_name", "email", "grade"]:
        col = reverse.get(key)
        out[key] = work[col].astype("string").str.strip().replace({"": None}).values if col else None
    for key in NUMERIC_FIELDS:
        col = reverse.get(key)
        out[key] = work[col].astype(float).values if col else np.nan
    extra_cols = [c for c in df.columns if c not in mapping]
    out["extra"] = [
        {c: json_safe(v) for c, v in zip(extra_cols, vals)} for vals in work[extra_cols].itertuples(index=False, name=None)
    ] if extra_cols else [{} for _ in range(len(work))]

    summary = {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "valid_rows": int(len(out)),
        "columns": columns_info,
        "numerical_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "missing_total": int(df.isna().sum().sum()),
        "missing_by_column": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
        "duplicates": {"exact_duplicate_rows": exact_dupes, "duplicate_student_ids": dup_ids},
        "cleaning": {
            "removed_exact_duplicates": int(removed_exact),
            "removed_duplicate_ids": int(removed_dup_ids),
            "removed_rows_without_features": removed_empty,
            "invalid_values_set_to_missing": invalid_counts,
            "feature_missing_after_cleaning_imputed_with_median": missing_after,
        },
        "describe": describe,
        "categorical_summary": categorical_summary,
        "preview": preview,
        "column_mapping": mapping,
        "extra_columns": extra_cols,
        "validation": validation,
        "warnings": warnings,
    }
    return CleanResult(records=out, summary=summary, preprocessing=preprocessing, column_order=list(df.columns), warnings=warnings)


def transform_features(df: pd.DataFrame, preprocessing: dict) -> np.ndarray:
    """Impute (stored medians) and standardise (stored scaler) the six features of `df`."""
    med = preprocessing["imputation"]["values"]
    X = df[FEATURE_KEYS].astype(float).copy()
    for k in FEATURE_KEYS:
        X[k] = X[k].fillna(med[k])
    mean = np.asarray(preprocessing["scaler"]["mean"])
    scale = np.asarray(preprocessing["scaler"]["scale"])
    scale = np.where(scale == 0, 1.0, scale)
    return (X.values - mean) / scale


def impute_features(df: pd.DataFrame, preprocessing: dict) -> pd.DataFrame:
    med = preprocessing["imputation"]["values"]
    X = df[FEATURE_KEYS].astype(float).copy()
    for k in FEATURE_KEYS:
        X[k] = X[k].fillna(med[k])
    return X
