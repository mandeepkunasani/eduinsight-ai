"""Report generation and download."""
import logging

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session, defer

from ..database import get_db
from ..deps import get_active_dataset, get_current_user
from ..models import Dataset, Report, User
from ..schemas import ReportIn
from ..services.report_service import MissingResults, build_report

router = APIRouter(prefix="/api/reports", tags=["reports"])
log = logging.getLogger("eduinsight.reports")
MEDIA = {"pdf": "application/pdf", "csv": "text/csv",
         "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}


def _out(r: Report) -> dict:
    return {"id": r.id, "title": r.title, "report_type": r.report_type, "format": r.format, "filename": r.filename,
            "size_bytes": r.size_bytes, "created_at": r.created_at, "dataset_id": r.dataset_id,
            "created_by": r.creator.name if r.creator else None}


@router.post("/generate", status_code=201)
def generate(body: ReportIn, ds: Dataset = Depends(get_active_dataset), user: User = Depends(get_current_user),
             db: Session = Depends(get_db)):
    try:
        content, filename, title = build_report(db, ds, body.report_type, body.format)
    except MissingResults as e:
        raise HTTPException(409, str(e)) from e
    r = Report(title=title, report_type=body.report_type, format=body.format, filename=filename,
               size_bytes=len(content), file_bytes=content, dataset_id=ds.id, created_by=user.id)
    db.add(r); db.commit(); db.refresh(r)
    log.info("Report %s generated (%s, %d bytes)", filename, body.format, len(content))
    return _out(r)


@router.get("")
def list_reports(_: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.scalars(select(Report).options(defer(Report.file_bytes)).order_by(Report.created_at.desc()).limit(100))
    return [_out(r) for r in rows]


@router.get("/{report_id}/download")
def download(report_id: int, _: User = Depends(get_current_user), db: Session = Depends(get_db)):
    r = db.get(Report, report_id)
    if r is None:
        raise HTTPException(404, "Report not found")
    return Response(content=r.file_bytes, media_type=MEDIA[r.format],
                    headers={"Content-Disposition": f'attachment; filename="{r.filename}"'})


@router.delete("/{report_id}")
def delete(report_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    r = db.get(Report, report_id)
    if r is None:
        raise HTTPException(404, "Report not found")
    if user.role != "admin" and r.created_by != user.id:
        raise HTTPException(403, "You can only delete reports you generated")
    db.delete(r); db.commit()
    return {"detail": "Report deleted"}
