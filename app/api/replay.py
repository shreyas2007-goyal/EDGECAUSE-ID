from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.auth.service import record_audit_event
from app.core.permissions import require_roles_csrf
from app.database.database import get_db
from app.database.models import DatasetRecord, Experiment, PipelineRun, User, UserRole
from app.services.dataset_service import ensure_default_dataset
from app.services.replay_service import REPAIR_ACTIONS, execute_counterfactual_replay
from app.services.training_service import get_active_model, train_activity_cnn

router = APIRouter(tags=["Counterfactual Replay"])


class ReplayRequest(BaseModel):
    repair_action: Literal[
        "restore_sensor",
        "restore_preprocessing",
        "restore_model",
        "reexecute_runtime",
    ]


@router.get("/api/replay/actions")
def list_repair_actions():
    return REPAIR_ACTIONS


@router.post("/api/runs/{run_id}/replay")
def replay_run(
    run_id: int,
    payload: ReplayRequest,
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

    dataset = (
        db.query(DatasetRecord).filter(DatasetRecord.name == exp.dataset_name).first()
        if exp
        else None
    ) or ensure_default_dataset(db)
    model_art = get_active_model(db) or train_activity_cnn(db, dataset, epochs=5)

    try:
        res = execute_counterfactual_replay(db, run, dataset, model_art, payload.repair_action)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))

    record_audit_event(
        db,
        event_type="COUNTERFACTUAL_REPLAY",
        actor_username=user.username,
        user_id=user.id,
        resource=f"runs/{run_id}/replay",
        details={"action": payload.repair_action, "recovery_status": res["recovery_status"]},
        ip_address=ip,
    )
    db.commit()
    return res
