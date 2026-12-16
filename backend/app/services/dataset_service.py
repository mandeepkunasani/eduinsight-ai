"""CSV import: parse -> validate -> clean -> store in PostgreSQL."""
from __future__ import annotations

import io
import logging

import numpy as np
import pandas as pd
from sqlalchemy import delete, insert, update
from sqlalchemy.orm import Session

from ..ml.preprocessing import DatasetValidationError, NUMERIC_FIELDS, profile_and_clean
from ..models import Dataset, Student, UploadHistory, User

log = logging.getLogger("eduinsight.dataset")


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    if not content or not content.strip():
        raise DatasetValidationError("The uploaded file is empty.")
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(content), encoding=enc, sep=None, engine="python")
            break
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as e:
            raise DatasetValidationError(f"Could not parse CSV: {e}") from e
    else:  # pragma: no cover
        raise DatasetValidationError("Could not decode file; please save it as UTF-8 CSV.")
    if df.shape[1] < 2:
        raise DatasetValidationError("The file does not look like a comma-separated table (fewer than 2 columns).")
    return df


def _none(v):
    if v is None:
        return None
    if isinstance(v, float) and np.isnan(v):
        return None
    if v is pd.NA:
        return None
    return v


def import_dataset(db: Session, content: bytes, filename: str, dataset_name: str | None, user: User,
                   replace: bool) -> Dataset:
    try:
        df = read_csv_bytes(content)
        result = profile_and_clean(df)
    except DatasetValidationError as e:
        db.add(UploadHistory(original_filename=filename, uploaded_by=user.id, status="failed", message=str(e)))
        db.commit()
        raise

    previous = db.query(Dataset).filter(Dataset.is_active.is_(True)).all()
    ds = Dataset(
        dataset_name=(dataset_name or filename.rsplit(".", 1)[0])[:200],
        original_filename=filename[:255],
        total_rows=result.summary["total_rows"],
        total_columns=result.summary["total_columns"],
        valid_rows=result.summary["valid_rows"],
        uploaded_by=user.id,
        is_active=False,
        summary_json=result.summary,
        preprocessing_json={**result.preprocessing, "data_version": 1},
        column_order=result.column_order,
    )
    db.add(ds)
    db.flush()

    recs = result.records
    rows = []
    for r in recs.itertuples(index=False):
        d = r._asdict()
        row = {"dataset_id": ds.id, "row_number": int(d["row_number"]), "student_id": str(d["student_id"])[:64],
               "extra": d["extra"]}
        for k in ("first_name", "last_name", "email", "grade"):
            v = _none(d[k])
            row[k] = None if v is None else str(v)[:255]
        for k in NUMERIC_FIELDS:
            row[k] = _none(d[k])
            if row[k] is not None:
                row[k] = float(row[k])
        rows.append(row)
    for i in range(0, len(rows), 2000):
        db.execute(insert(Student), rows[i:i + 2000])

    # activate the new dataset; previous active dataset is either deleted (replace) or kept as history
    for p in previous:
        if replace:
            db.add(UploadHistory(original_filename=p.original_filename, uploaded_by=user.id, status="replaced",
                                 message=f"Replaced by {filename}", rows=p.valid_rows))
            db.delete(p)
        else:
            p.is_active = False
    ds.is_active = True
    msg = f"Imported {ds.valid_rows} of {ds.total_rows} rows ({ds.total_columns} columns)."
    if result.warnings:
        msg += " " + " ".join(result.warnings)
    db.add(UploadHistory(original_filename=filename, uploaded_by=user.id, status="success", message=msg,
                         rows=ds.valid_rows, dataset_id=ds.id))
    db.commit()
    log.info("Dataset %s imported: %s", ds.id, msg)
    return ds


def activate_dataset(db: Session, ds: Dataset) -> None:
    db.execute(update(Dataset).values(is_active=False))
    ds.is_active = True
    db.commit()


def delete_dataset(db: Session, ds: Dataset, user: User) -> None:
    db.add(UploadHistory(original_filename=ds.original_filename, uploaded_by=user.id, status="deleted",
                         message=f"Dataset '{ds.dataset_name}' deleted", rows=ds.valid_rows))
    db.execute(delete(Student).where(Student.dataset_id == ds.id))
    db.delete(ds)
    db.commit()
