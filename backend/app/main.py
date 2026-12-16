"""EduInsight AI – FastAPI application entry point."""
import logging
import os
from logging.handlers import RotatingFileHandler

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from .config import get_settings
from .database import SessionLocal, engine
from .models import AppSetting, User
from .routers import analytics, auth, datasets, models_ml, reports, students, users
from .security import hash_password

settings = get_settings()

# ---------------------------------------------------------------- logging
os.makedirs(settings.log_dir, exist_ok=True)
fmt = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
root = logging.getLogger("eduinsight")
root.setLevel(settings.log_level)
if not root.handlers:
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = RotatingFileHandler(os.path.join(settings.log_dir, "app.log"), maxBytes=2_000_000, backupCount=3)
    fh.setFormatter(fmt)
    root.addHandler(sh)
    root.addHandler(fh)
log = logging.getLogger("eduinsight.api")

app = FastAPI(title="EduInsight AI API", version="1.0.0",
              description="Student academic performance analytics: clustering, PCA and Hidden Markov Models.")
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origin_list, allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"], expose_headers=["Content-Disposition"])

for r in (auth.router, users.router, datasets.router, students.router, analytics.router, models_ml.router, reports.router):
    app.include_router(r)


# ---------------------------------------------------------------- error handling
@app.exception_handler(OperationalError)
async def db_unavailable(request: Request, exc: OperationalError):
    log.error("Database unavailable on %s %s: %s", request.method, request.url.path, exc.orig)
    return JSONResponse(status_code=503, content={"detail": "Database is unavailable. Check DATABASE_URL and that PostgreSQL is running."})


@app.exception_handler(SQLAlchemyError)
async def db_error(request: Request, exc: SQLAlchemyError):
    log.exception("Database error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "A database error occurred. See server logs for details."})


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    msgs = []
    for e in exc.errors():
        loc = ".".join(str(x) for x in e["loc"] if x not in ("body", "query"))
        msgs.append(f"{loc}: {e['msg']}" if loc else e["msg"])
    return JSONResponse(status_code=422, content={"detail": "; ".join(msgs), "errors": jsonable(exc.errors())})


def jsonable(errors):
    out = []
    for e in errors:
        out.append({k: (str(v) if k == "ctx" else v) for k, v in e.items() if k != "input"})
    return out


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    log.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Unexpected server error. See server logs for details."})


# ---------------------------------------------------------------- startup
@app.on_event("startup")
def seed() -> None:
    try:
        with SessionLocal() as db:
            if db.scalar(select(func.count()).select_from(User)) == 0:
                db.add(User(name=settings.admin_name, email=settings.admin_email.lower(),
                            password_hash=hash_password(settings.admin_password), role="admin"))
                log.info("Created initial admin account %s", settings.admin_email)
            if db.get(AppSetting, "allow_registration") is None:
                db.add(AppSetting(key="allow_registration", value={"enabled": False}))
            # runs interrupted by a server restart can never finish
            db.execute(text("UPDATE model_runs SET execution_status='failed', message='Interrupted by server restart' "
                            "WHERE execution_status IN ('queued','running')"))
            db.commit()
    except SQLAlchemyError as e:
        log.error("Startup seeding skipped (database not ready / not migrated): %s", e)


@app.get("/api/health")
def health():
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        return {"status": "ok", "database": "connected"}
    except SQLAlchemyError:
        return JSONResponse(status_code=503, content={"status": "degraded", "database": "unavailable"})
