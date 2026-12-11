from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.service import record_audit_event
from app.core.permissions import require_roles_csrf
from app.database.database import get_db
from app.database.models import DatasetRecord, Experiment, PipelineRun, User, UserRole
from app.services.dataset_service import ensure_default_dataset, load_dataset_arrays
from app.services.diagnosis_service import diagnose_run
from app.services.identifiability_service import run_instrumentation_ablation, run_matched_fault_pair
from app.services.training_service import get_active_model, train_activity_cnn

router = APIRouter(tags=["Diagnosis & Identifiability"])


class DiagnoseRequest(BaseModel):
    method: Literal["RULE_BASED", "RANDOM_FOREST", "INSTRUMENTATION_AWARE"] = "INSTRUMENTATION_AWARE"
    observability_level: Optional[Literal["L0", "L1", "L2", "L3"]] = None


class MatchedPairRequest(BaseModel):
    sample_id: Optional[str] = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    tolerance: float = Field(default=1e-5, gt=0.0, le=1e-1)


class AblationRequest(BaseModel):
    method: Literal["RULE_BASED", "RANDOM_FOREST", "INSTRUMENTATION_AWARE"] = "INSTRUMENTATION_AWARE"
    num_samples: int = Field(default=4, ge=1, le=12)
    seed: int = Field(default=42, ge=0, le=999999)


@router.post("/api/runs/{run_id}/diagnose")
def diagnose_pipeline_run(
    run_id: int,
    payload: DiagnoseRequest,
    request: Request,
    user: User = Depends(require_roles_csrf(UserRole.ADMIN, UserRole.RESEARCHER)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    run = db.query(PipelineRun).filter(PipelineRun.id == run_id).first()
    if not run:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Run not found.")
    exp = db.query(Experiment).filter(Experiment.id == run.experiment_id).first()
    if user.role != UserRole.ADMIN and exp and exp.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")

    res = diagnose_run(db, run, method=payload.method, observability_level=payload.observability_level, persist=True)
    record_audit_event(
        db,
        event_type="RUN_DIAGNOSED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"runs/{run_id}",
        details={"method": payload.method, "level": res["observability_level"], "status": res["status"]},
        ip_address=ip,
    )
    db.commit()
    return res


@router.post("/api/identifiability/matched-pair")
def matched_pair_experiment(
    payload: MatchedPairRequest,
    request: Request,
    user: User = Depends(require_roles_csrf(UserRole.ADMIN, UserRole.RESEARCHER)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    dataset = ensure_default_dataset(db)
    model_art = get_active_model(db) or train_activity_cnn(db, dataset, epochs=5)

    sample_id = payload.sample_id
    if not sample_id:
        arrs = load_dataset_arrays(dataset)
        test_ids = arrs["sample_ids"][arrs["splits"] == "test"]
        sample_id = str(test_ids[0] if len(test_ids) else arrs["sample_ids"][0])

    try:
        res = run_matched_fault_pair(db, dataset, model_art, sample_id=sample_id, tolerance=payload.tolerance)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    record_audit_event(
        db,
        event_type="MATCHED_PAIR_RUN",
        actor_username=user.username,
        user_id=user.id,
        resource=f"identifiability/matched-pair",
        details={"sample_id": sample_id, "equivalent": res["model_inputs_equivalent"]},
        ip_address=ip,
    )
    db.commit()
    return res


@router.post("/api/identifiability/ablation")
def instrumentation_ablation_study(
    payload: AblationRequest,
    request: Request,
    user: User = Depends(require_roles_csrf(UserRole.ADMIN, UserRole.RESEARCHER)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    dataset = ensure_default_dataset(db)
    model_art = get_active_model(db) or train_activity_cnn(db, dataset, epochs=5)

    res = run_instrumentation_ablation(
        db=db,
        user=user,
        dataset=dataset,
        model_artifact=model_art,
        method=payload.method,
        num_samples=payload.num_samples,
        seed=payload.seed,
    )
    record_audit_event(
        db,
        event_type="ABLATION_STUDY_RUN",
        actor_username=user.username,
        user_id=user.id,
        resource="identifiability/ablation",
        details={"method": payload.method, "num_samples": payload.num_samples},
        ip_address=ip,
    )
    db.commit()
    return res
