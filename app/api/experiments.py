from __future__ import annotations

import csv
import io
import json
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.service import record_audit_event
from app.core.permissions import require_authenticated_user, require_roles_csrf
from app.database.database import get_db
from app.database.models import (
    DatasetRecord,
    DiagnosisRecord,
    Experiment,
    FaultInjection,
    PipelineRun,
    User,
    UserRole,
)
from app.services.dataset_service import ensure_default_dataset, load_dataset_arrays
from app.services.fault_service import FAULT_CATALOG, create_and_run_experiment
from app.services.trace_service import get_observable_traces
from app.services.training_service import get_active_model, train_activity_cnn

router = APIRouter(tags=["Experiments & Traces"])


class CreateExperimentRequest(BaseModel):
    dataset_id: Optional[int] = None
    sample_id: Optional[str] = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    stage: Literal["NONE", "SENSOR", "PREPROCESSING", "MODEL", "RUNTIME"] = "SENSOR"
    fault_type: str = Field(default="gaussian_noise", max_length=64, pattern=r"^[a-z_]+$")
    severity: float = Field(default=0.35, ge=0.0, le=5.0)
    start_pos: int = Field(default=0, ge=0, le=512)
    duration: int = Field(default=64, ge=1, le=512)
    seed: int = Field(default=42, ge=0, le=999999)
    observability_level: Literal["L0", "L1", "L2", "L3"] = "L3"
    notes: str = Field(default="", max_length=500)


@router.get("/api/fault-catalog")
def fault_catalog(_user: User = Depends(require_authenticated_user)):
    return FAULT_CATALOG


@router.get("/api/experiments")
def list_experiments(
    stage: Optional[str] = None,
    search: Optional[str] = None,
    user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    q = db.query(Experiment)
    if user.role != UserRole.ADMIN:
        q = q.filter(Experiment.user_id == user.id)
    if search:
        like = f"%{search.strip()}%"
        q = q.filter((Experiment.experiment_code.ilike(like)) | (Experiment.sample_id.ilike(like)))
    exps = q.order_by(Experiment.id.desc()).limit(200).all()

    out = []
    for e in exps:
        faulty_run = next((r for r in e.runs if r.run_type == "FAULTY"), None)
        fi = (
            db.query(FaultInjection).filter(FaultInjection.run_id == faulty_run.id).first()
            if faulty_run
            else None
        )
        if stage and fi and fi.stage != stage:
            continue
        latest_diag = (
            db.query(DiagnosisRecord)
            .filter(DiagnosisRecord.run_id == faulty_run.id)
            .order_by(DiagnosisRecord.id.desc())
            .first()
            if faulty_run
            else None
        )
        out.append({
            "id": e.id,
            "experiment_code": e.experiment_code,
            "dataset_name": e.dataset_name,
            "sample_id": e.sample_id,
            "model_version": e.model_version,
            "observability_level": e.observability_level,
            "random_seed": e.random_seed,
            "status": e.status,
            "fault_stage": fi.stage if fi else "NONE",
            "fault_type": fi.fault_type if fi else "NONE",
            "faulty_run_id": faulty_run.id if faulty_run else None,
            "predicted_label": faulty_run.predicted_label if faulty_run else None,
            "diagnosis_status": latest_diag.status if latest_diag else "Not diagnosed",
            "diagnosis_stage": latest_diag.predicted_stage if latest_diag else None,
            "created_at": e.created_at.isoformat(),
        })
    return out


@router.post("/api/experiments", status_code=status.HTTP_201_CREATED)
def create_experiment(
    payload: CreateExperimentRequest,
    request: Request,
    user: User = Depends(require_roles_csrf(UserRole.ADMIN, UserRole.RESEARCHER)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    if payload.dataset_id is not None:
        dataset = db.query(DatasetRecord).filter(DatasetRecord.id == payload.dataset_id).first()
        if not dataset:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    else:
        dataset = ensure_default_dataset(db)

    model_art = get_active_model(db)
    if not model_art:
        model_art = train_activity_cnn(db, dataset, epochs=5)

    sample_id = payload.sample_id
    if not sample_id:
        arrs = load_dataset_arrays(dataset)
        test_ids = arrs["sample_ids"][arrs["splits"] == "test"]
        sample_id = str(test_ids[0] if len(test_ids) else arrs["sample_ids"][0])

    try:
        res = create_and_run_experiment(
            db=db,
            user=user,
            dataset=dataset,
            model_artifact=model_art,
            sample_id=sample_id,
            stage=payload.stage,
            fault_type=payload.fault_type,
            severity=payload.severity,
            start_pos=payload.start_pos,
            duration=payload.duration,
            seed=payload.seed,
            observability_level=payload.observability_level,
            notes=payload.notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    exp = res["experiment"]
    record_audit_event(
        db,
        event_type="FAULT_EXPERIMENT_RUN",
        actor_username=user.username,
        user_id=user.id,
        resource=f"experiments/{exp.id}",
        details={"stage": payload.stage, "fault_type": payload.fault_type, "sample_id": sample_id},
        ip_address=ip,
    )
    db.commit()

    return {
        "experiment_id": exp.id,
        "experiment_code": exp.experiment_code,
        "sample_id": sample_id,
        "clean_run_id": res["clean_run"].id,
        "faulty_run_id": res["faulty_run"].id,
        "clean_prediction": res["clean_run"].predicted_label,
        "faulty_prediction": res["faulty_run"].predicted_label,
        "faulty_confidence": res["faulty_run"].confidence,
        "input_hash": res["faulty_run"].input_hash,
        "output_hash": res["faulty_run"].output_hash,
    }


@router.get("/api/experiments/{exp_id}")
def get_experiment(
    exp_id: int,
    user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    if user.role != UserRole.ADMIN and exp.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied to this experiment.")
    return {
        "id": exp.id,
        "experiment_code": exp.experiment_code,
        "dataset_name": exp.dataset_name,
        "sample_id": exp.sample_id,
        "model_version": exp.model_version,
        "observability_level": exp.observability_level,
        "random_seed": exp.random_seed,
        "status": exp.status,
        "notes": exp.notes,
        "created_at": exp.created_at.isoformat(),
        "runs": [
            {
                "id": r.id,
                "run_type": r.run_type,
                "predicted_label": r.predicted_label,
                "confidence": r.confidence,
                "total_latency_ms": r.total_latency_ms,
                "input_hash": r.input_hash,
                "output_hash": r.output_hash,
            }
            for r in exp.runs
        ],
    }


@router.delete("/api/experiments/{exp_id}")
def delete_experiment(
    exp_id: int,
    request: Request,
    user: User = Depends(require_roles_csrf(UserRole.ADMIN, UserRole.RESEARCHER)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    if user.role != UserRole.ADMIN and exp.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Cannot delete another user's experiment.")
    code = exp.experiment_code
    db.delete(exp)
    record_audit_event(
        db,
        event_type="EXPERIMENT_DELETED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"experiments/{exp_id}",
        details={"experiment_code": code},
        ip_address=ip,
    )
    db.commit()
    return {"deleted": True, "experiment_code": code}


@router.get("/api/runs/{run_id}/trace")
def get_run_trace(
    run_id: int,
    level: Optional[Literal["L0", "L1", "L2", "L3"]] = None,
    user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    run = db.query(PipelineRun).filter(PipelineRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    exp = db.query(Experiment).filter(Experiment.id == run.experiment_id).first()
    if user.role != UserRole.ADMIN and exp and exp.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    obs_level = level or run.observability_level
    return get_observable_traces(db, run, obs_level)


@router.get("/api/experiments/{exp_id}/export")
def export_experiment(
    exp_id: int,
    fmt: Literal["json", "csv"] = "json",
    request: Request = None,  # type: ignore[assignment]
    user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    if user.role != UserRole.ADMIN and exp.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    rows = [
        {
            "experiment_code": exp.experiment_code,
            "dataset": exp.dataset_name,
            "sample_id": exp.sample_id,
            "run_id": r.id,
            "run_type": r.run_type,
            "observability_level": r.observability_level,
            "predicted_label": r.predicted_label,
            "confidence": r.confidence,
            "total_latency_ms": r.total_latency_ms,
            "input_hash": r.input_hash,
            "output_hash": r.output_hash,
        }
        for r in exp.runs
    ]
    ip = request.client.host if request and request.client else "127.0.0.1"
    record_audit_event(
        db,
        event_type="REPORT_EXPORTED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"experiments/{exp_id}/export",
        details={"format": fmt},
        ip_address=ip,
    )
    db.commit()

    if fmt == "csv":
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return Response(
            content=buf.getvalue(),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{exp.experiment_code}.csv"'},
        )

    return Response(
        content=json.dumps({"experiment": exp.experiment_code, "runs": rows}, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{exp.experiment_code}.json"'},
    )
