from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.core.permissions import require_authenticated_user
from app.database.database import get_db
from app.database.models import Experiment, User, UserRole
from app.services.evaluation_service import compute_benchmark_summary

router = APIRouter(tags=["Evaluation & Benchmarks"])


@router.get("/api/evaluation/summary")
def evaluation_summary(
    user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    return compute_benchmark_summary(db, user=user)


@router.get("/api/experiments/{exp_id}/metrics")
def experiment_metrics(
    exp_id: int,
    user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    exp = db.query(Experiment).filter(Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Experiment not found.")
    if user.role != UserRole.ADMIN and exp.user_id != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Access denied.")
    return {
        "experiment_code": exp.experiment_code,
        "runs": [
            {
                "run_id": r.id,
                "run_type": r.run_type,
                "predicted_label": r.predicted_label,
                "confidence": r.confidence,
                "latency_ms": r.total_latency_ms,
            }
            for r in exp.runs
        ],
    }
