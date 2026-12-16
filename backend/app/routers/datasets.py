"""Dataset management: upload, preview, history, activate, delete, download processed CSV."""
import io

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..database import get_db
from ..deps import get_active_dataset_optional, get_current_user, require_admin
from ..ml.preprocessing import DatasetValidationError
from ..models import Dataset, UploadHistory, User
from ..services.data import attach_labels, load_students_df
from ..services.dataset_service import activate_dataset, delete_dataset, import_dataset

router = APIRouter(prefix="/api/datasets", tags=["datasets"])
settings = get_settings()


def _ds_out(ds: Dataset) -> dict:
    return {
        "id": ds.id, "dataset_name": ds.dataset_name, "original_filename": ds.original_filename,
        "total_rows": ds.total_rows, "total_columns": ds.total_columns, "valid_rows": ds.valid_rows,
        "upload_date": ds.upload_date, "uploaded_by": ds.uploader.name if ds.uploader else None,
        "is_active": ds.is_active, "data_version": ds.data_version,
    }


@router.post("/upload", status_code=201)
async def upload(file: UploadFile = File(...), dataset_name: str | None = Form(None), replace: bool = Form(True),
                 user: User = Depends(require_admin), db: Session = Depends(get_db)):
    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Only .csv files are accepted.")
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File exceeds the {settings.max_upload_mb} MB limit.")
    try:
        ds = import_dataset(db, content, file.filename, dataset_name, user, replace)
    except DatasetValidationError as e:
        raise HTTPException(422, str(e)) from e
    db.refresh(ds)
    return {"dataset": _ds_out(ds), "summary": ds.summary_json}


@router.get("")
def list_datasets(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return [_ds_out(d) for d in db.scalars(select(Dataset).order_by(Dataset.upload_date.desc()))]


@router.get("/active")
def active(ds: Dataset | None = Depends(get_active_dataset_optional), _: User = Depends(get_current_user)):
    return _ds_out(ds) if ds else None


@router.get("/history")
def history(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(UploadHistory).order_by(UploadHistory.uploaded_at.desc()).limit(100))
    return [{"id": h.id, "original_filename": h.original_filename, "uploaded_at": h.uploaded_at, "status": h.status,
             "message": h.message, "rows": h.rows, "dataset_id": h.dataset_id,
             "uploaded_by": h.uploader.name if h.uploader else None} for h in rows]


def _get(db: Session, dataset_id: int) -> Dataset:
    ds = db.get(Dataset, dataset_id)
    if ds is None:
        raise HTTPException(404, "Dataset not found")
    return ds


@router.get("/{dataset_id}/preview")
def preview(dataset_id: int, _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    ds = _get(db, dataset_id)
    return {"dataset": _ds_out(ds), "summary": ds.summary_json, "preprocessing": ds.preprocessing_json}


@router.post("/{dataset_id}/activate")
def activate(dataset_id: int, _: User = Depends(require_admin), db: Session = Depends(get_db)):
    ds = _get(db, dataset_id)
    activate_dataset(db, ds)
    return _ds_out(ds)


@router.delete("/{dataset_id}")
def remove(dataset_id: int, user: User = Depends(require_admin), db: Session = Depends(get_db)):
    ds = _get(db, dataset_id)
    delete_dataset(db, ds, user)
    return {"detail": "Dataset and all of its student records and model results were deleted."}


@router.get("/{dataset_id}/download")
def download(dataset_id: int, _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Processed dataset: cleaned records + original extra columns + at-risk flag + latest model labels."""
    ds = _get(db, dataset_id)
    df = load_students_df(db, ds.id, with_extra=True)
    df, _info = attach_labels(db, ds, df)
    extra = df.pop("extra").apply(lambda d: d or {}).apply(lambda d: d)
    import pandas as pd
    extra_df = pd.DataFrame(list(extra))
    out = pd.concat([df.drop(columns=["id"]), extra_df], axis=1)
    out = out.rename(columns={"kmeans": "kmeans_cluster", "gmm": "gmm_component", "hierarchical": "ward_cluster",
                              "hmm_state": "hmm_dominant_state", "at_risk": "at_risk_final_lt_50"})
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    name = f"{ds.dataset_name}_processed.csv".replace(" ", "_")
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{name}"'})
