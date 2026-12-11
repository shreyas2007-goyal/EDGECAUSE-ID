from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.service import record_audit_event
from app.core.permissions import require_authenticated_user, require_roles_csrf
from app.database.database import get_db
from app.database.models import DatasetRecord, ModelArtifact, User, UserRole
from app.services.dataset_service import ensure_default_dataset
from app.services.training_service import train_activity_cnn

router = APIRouter(prefix="/api/models", tags=["Models"])


class TrainModelRequest(BaseModel):
    dataset_id: int | None = None
    epochs: int = Field(default=6, ge=1, le=50)
    batch_size: int = Field(default=64, ge=8, le=256)
    learning_rate: float = Field(default=0.001, ge=1e-5, le=0.1)
    seed: int = Field(default=42, ge=0, le=999999)


@router.get("")
def list_models(
    _user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    models = db.query(ModelArtifact).order_by(ModelArtifact.id.desc()).all()
    return [
        {
            "id": m.id,
            "name": m.name,
            "version": m.version,
            "architecture": m.architecture,
            "dataset_name": m.dataset_name,
            "sha256_hash": m.sha256_hash,
            "train_accuracy": m.train_accuracy,
            "val_accuracy": m.val_accuracy,
            "test_accuracy": m.test_accuracy,
            "macro_f1": m.macro_f1,
            "is_active": m.is_active,
            "created_at": m.created_at.isoformat(),
        }
        for m in models
    ]


@router.post("/train")
def train_model(
    payload: TrainModelRequest,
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

    art = train_activity_cnn(
        db=db,
        dataset=dataset,
        epochs=payload.epochs,
        batch_size=payload.batch_size,
        learning_rate=payload.learning_rate,
        seed=payload.seed,
    )
    record_audit_event(
        db,
        event_type="MODEL_TRAINED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"models/{art.id}",
        details={"version": art.version, "dataset": dataset.name, "test_accuracy": art.test_accuracy},
        ip_address=ip,
    )
    db.commit()
    return {
        "id": art.id,
        "version": art.version,
        "sha256_hash": art.sha256_hash,
        "train_accuracy": art.train_accuracy,
        "val_accuracy": art.val_accuracy,
        "test_accuracy": art.test_accuracy,
        "macro_f1": art.macro_f1,
    }


@router.get("/{model_id}")
def get_model(
    model_id: int,
    _user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    m = db.query(ModelArtifact).filter(ModelArtifact.id == model_id).first()
    if not m:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Model not found.")
    return {
        "id": m.id,
        "name": m.name,
        "version": m.version,
        "architecture": m.architecture,
        "dataset_name": m.dataset_name,
        "sha256_hash": m.sha256_hash,
        "train_accuracy": m.train_accuracy,
        "val_accuracy": m.val_accuracy,
        "test_accuracy": m.test_accuracy,
        "macro_f1": m.macro_f1,
        "is_active": m.is_active,
        "created_at": m.created_at.isoformat(),
    }
