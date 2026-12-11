from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.api import datasets as datasets_api
from app.api import diagnostics as diagnostics_api
from app.api import evaluation as evaluation_api
from app.api import experiments as experiments_api
from app.api import models as models_api
from app.api import replay as replay_api
from app.auth import routes as auth_routes
from app.core.config import get_settings
from app.core.permissions import get_current_session_optional
from app.core.security import SecurityHeadersMiddleware
from app.database.database import get_db
from app.database.migrations.init_db import init_db
from app.database.models import (
    AuditEvent,
    CounterfactualTrial,
    DatasetRecord,
    DiagnosisRecord,
    Experiment,
    FaultInjection,
    PipelineRun,
    User,
    UserRole,
)
from app.services.dataset_service import load_dataset_arrays
from app.services.evaluation_service import compute_benchmark_summary
from app.services.fault_service import FAULT_CATALOG
from app.services.training_service import get_active_model

APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="EDGECAUSE-ID",
    description="Cross-Stage Fault Identifiability in Edge-AI Inference Pipelines",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(SecurityHeadersMiddleware)
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")

app.include_router(auth_routes.router)
app.include_router(datasets_api.router)
app.include_router(models_api.router)
app.include_router(experiments_api.router)
app.include_router(diagnostics_api.router)
app.include_router(replay_api.router)
app.include_router(evaluation_api.router)


def _page_ctx(request: Request, db: Session, user: User, title: str, active_page: str) -> dict:
    ds = db.query(DatasetRecord).order_by(DatasetRecord.id.asc()).first()
    return {
        "request": request,
        "user": user,
        "page_title": title,
        "active_page": active_page,
        "env_name": get_settings().env,
        "current_dataset_name": ds.name if ds else None,
        "dataset": ds,
    }


def _require_page_user(request: Request, db: Session) -> Optional[User]:
    user, _sess = get_current_session_optional(request, db)
    return user


@app.get("/health")
def health():
    return {"status": "ok", "service": "EDGECAUSE-ID"}


@app.get("/", response_class=HTMLResponse)
def root(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    return RedirectResponse(url="/overview" if user else "/login", status_code=302)


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if user:
        return RedirectResponse(url="/overview", status_code=302)
    return templates.TemplateResponse(request, "login.html", {})


@app.get("/overview", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    active = "overview" if request.url.path == "/overview" else "dashboard"
    title = "Overview" if active == "overview" else "Research Dashboard"
    ctx = _page_ctx(request, db, user, title, active)
    model = get_active_model(db)
    exps_q = db.query(Experiment)
    diags_q = db.query(DiagnosisRecord).join(PipelineRun).join(Experiment)
    if user.role != UserRole.ADMIN:
        exps_q = exps_q.filter(Experiment.user_id == user.id)
        diags_q = diags_q.filter(Experiment.user_id == user.id)
    recent_exps = exps_q.order_by(Experiment.id.desc()).limit(6).all()
    recent_diags = diags_q.order_by(DiagnosisRecord.id.desc()).limit(6).all()

    preview_signal = None
    if ctx["dataset"]:
        arrs = load_dataset_arrays(ctx["dataset"])
        if len(arrs["X"]) > 0:
            preview_signal = arrs["X"][0].tolist()

    ctx.update({
        "model": model,
        "exp_count": exps_q.count(),
        "recent_exps": recent_exps,
        "recent_diags": recent_diags,
        "preview_signal": preview_signal,
    })
    return templates.TemplateResponse(request, "dashboard.html", ctx)


@app.get("/datasets", response_class=HTMLResponse)
def datasets_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Dataset Manager", "datasets")
    datasets = db.query(DatasetRecord).order_by(DatasetRecord.id.asc()).all()
    sample_ids = []
    if ctx["dataset"]:
        arrs = load_dataset_arrays(ctx["dataset"])
        sample_ids = [str(s) for s in arrs["sample_ids"][:60]]
    ctx.update({"datasets": datasets, "sample_ids": sample_ids})
    return templates.TemplateResponse(request, "datasets.html", ctx)


@app.get("/fault-lab", response_class=HTMLResponse)
def fault_lab_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    if user.role not in {UserRole.ADMIN, UserRole.RESEARCHER}:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions.")
    ctx = _page_ctx(request, db, user, "Fault Injection Laboratory", "fault_lab")
    sample_ids = []
    if ctx["dataset"]:
        arrs = load_dataset_arrays(ctx["dataset"])
        test_ids = arrs["sample_ids"][arrs["splits"] == "test"]
        pool = test_ids if len(test_ids) else arrs["sample_ids"]
        sample_ids = [str(s) for s in pool[:40]]
    ctx.update({"sample_ids": sample_ids, "fault_catalog": FAULT_CATALOG})
    return templates.TemplateResponse(request, "fault_lab.html", ctx)


@app.get("/pipeline-trace", response_class=HTMLResponse)
def pipeline_trace_page(request: Request, run_id: Optional[int] = None, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Pipeline Trace Explorer", "pipeline_trace")
    q = db.query(PipelineRun).join(Experiment)
    if user.role != UserRole.ADMIN:
        q = q.filter(Experiment.user_id == user.id)
    runs = q.order_by(PipelineRun.id.desc()).limit(40).all()
    ctx.update({"runs": runs, "selected_run_id": run_id or (runs[0].id if runs else None)})
    return templates.TemplateResponse(request, "pipeline_trace.html", ctx)


@app.get("/diagnosis", response_class=HTMLResponse)
def diagnosis_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Diagnosis Engine", "diagnosis")
    q = db.query(PipelineRun).join(Experiment)
    if user.role != UserRole.ADMIN:
        q = q.filter(Experiment.user_id == user.id)
    runs = q.order_by(PipelineRun.id.desc()).limit(40).all()
    ctx.update({"runs": runs})
    return templates.TemplateResponse(request, "diagnosis.html", ctx)


@app.get("/identifiability", response_class=HTMLResponse)
def identifiability_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Identifiability Analysis", "identifiability")
    sample_ids = []
    if ctx["dataset"]:
        arrs = load_dataset_arrays(ctx["dataset"])
        test_ids = arrs["sample_ids"][arrs["splits"] == "test"]
        pool = test_ids if len(test_ids) else arrs["sample_ids"]
        sample_ids = [str(s) for s in pool[:25]]
    ctx.update({"sample_ids": sample_ids})
    return templates.TemplateResponse(request, "identifiability.html", ctx)


@app.get("/replay", response_class=HTMLResponse)
def replay_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    if user.role not in {UserRole.ADMIN, UserRole.RESEARCHER}:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions.")
    ctx = _page_ctx(request, db, user, "Counterfactual Replay", "replay")
    q = db.query(PipelineRun).join(Experiment).filter(PipelineRun.run_type == "FAULTY")
    trials_q = db.query(CounterfactualTrial).join(PipelineRun, CounterfactualTrial.original_run_id == PipelineRun.id).join(Experiment)
    if user.role != UserRole.ADMIN:
        q = q.filter(Experiment.user_id == user.id)
        trials_q = trials_q.filter(Experiment.user_id == user.id)
    runs = q.order_by(PipelineRun.id.desc()).limit(30).all()
    trials = trials_q.order_by(CounterfactualTrial.id.desc()).limit(20).all()
    ctx.update({"runs": runs, "trials": trials})
    return templates.TemplateResponse(request, "replay.html", ctx)


def _load_experiment_rows(db: Session, user: User) -> list[dict]:
    q = db.query(Experiment)
    if user.role != UserRole.ADMIN:
        q = q.filter(Experiment.user_id == user.id)
    rows = []
    for e in q.order_by(Experiment.id.desc()).limit(100).all():
        fr = next((r for r in e.runs if r.run_type == "FAULTY"), None)
        fi = db.query(FaultInjection).filter(FaultInjection.run_id == fr.id).first() if fr else None
        rows.append({
            "id": e.id,
            "experiment_code": e.experiment_code,
            "dataset_name": e.dataset_name,
            "sample_id": e.sample_id,
            "observability_level": e.observability_level,
            "status": e.status,
            "fault_stage": fi.stage if fi else "NONE",
            "fault_type": fi.fault_type if fi else "NONE",
            "faulty_run_id": fr.id if fr else None,
        })
    return rows


@app.get("/experiments", response_class=HTMLResponse)
def experiments_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Experiments", "experiments")
    ctx["experiments"] = _load_experiment_rows(db, user)
    return templates.TemplateResponse(request, "experiments.html", ctx)


@app.get("/reports", response_class=HTMLResponse)
def reports_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Reports", "reports")
    ctx["experiments"] = _load_experiment_rows(db, user)
    return templates.TemplateResponse(request, "reports.html", ctx)


@app.get("/benchmark", response_class=HTMLResponse)
def benchmark_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Benchmark & Evaluation", "benchmark")
    ctx["summary"] = compute_benchmark_summary(db, user=user)
    return templates.TemplateResponse(request, "benchmark.html", ctx)


@app.get("/settings", response_class=HTMLResponse)
def settings_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    ctx = _page_ctx(request, db, user, "Settings", "settings")
    return templates.TemplateResponse(request, "settings.html", ctx)


@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    if user.role != UserRole.ADMIN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
    ctx = _page_ctx(request, db, user, "User Management", "admin")
    ctx["users"] = db.query(User).order_by(User.id.asc()).all()
    return templates.TemplateResponse(request, "admin.html", ctx)


@app.get("/security-audit", response_class=HTMLResponse)
def security_audit_page(request: Request, db: Session = Depends(get_db)):
    user = _require_page_user(request, db)
    if not user:
        return RedirectResponse(url="/login", status_code=302)
    if user.role != UserRole.ADMIN:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required.")
    ctx = _page_ctx(request, db, user, "Security & Audit", "security_audit")
    ctx["audit_events"] = db.query(AuditEvent).order_by(AuditEvent.id.desc()).limit(100).all()
    return templates.TemplateResponse(request, "admin.html", ctx)
