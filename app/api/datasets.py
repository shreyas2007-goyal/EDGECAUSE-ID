from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.auth.service import record_audit_event
from app.core.config import get_settings
from app.core.permissions import (
    require_authenticated_user,
    require_roles_csrf,
)
from app.core.security import safe_resolve_path, validate_upload_metadata
from app.database.database import get_db
from app.database.models import DatasetRecord, User, UserRole
from app.services.dataset_service import (
    ensure_default_dataset,
    generate_benchmark_imu_dataset,
    get_sample_by_id,
    load_dataset_arrays,
    parse_hapt_zip,
    save_processed_dataset,
)

router = APIRouter(prefix="/api/datasets", tags=["Datasets"])


class DatasetInitRequest(BaseModel):
    dataset_name: str = Field(default="UCI_HAPT_SIM_BENCHMARK", min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    window_size: int = Field(default=128, ge=32, le=512)
    overlap_ratio: float = Field(default=0.5, ge=0.0, le=0.9)


@router.get("")
def list_datasets(
    _user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    rows = db.query(DatasetRecord).order_by(DatasetRecord.id.asc()).all()
    return [
        {
            "id": d.id,
            "name": d.name,
            "num_samples": d.num_samples,
            "num_subjects": d.num_subjects,
            "num_channels": d.num_channels,
            "window_size": d.window_size,
            "overlap_ratio": d.overlap_ratio,
            "sampling_rate_hz": d.sampling_rate_hz,
            "is_synthetic_fallback": d.is_synthetic_fallback,
            "source_url": d.source_url,
            "license_info": d.license_info,
            "created_at": d.created_at.isoformat(),
        }
        for d in rows
    ]


@router.post("/import")
async def import_dataset(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    user: User = Depends(require_roles_csrf(UserRole.ADMIN, UserRole.RESEARCHER)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    if file is None:
        rec = ensure_default_dataset(db)
        record_audit_event(
            db,
            event_type="DATASET_IMPORTED",
            actor_username=user.username,
            user_id=user.id,
            resource=f"datasets/{rec.id}",
            details={"name": rec.name, "synthetic_fallback": rec.is_synthetic_fallback},
            ip_address=ip,
        )
        db.commit()
        return {"id": rec.id, "name": rec.name, "num_samples": rec.num_samples, "is_synthetic_fallback": rec.is_synthetic_fallback}

    content = await file.read()
    validate_upload_metadata(file.filename or "", len(content), allowed_extensions=(".zip",))
    raw_dir = get_settings().data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = safe_resolve_path(raw_dir, Path(file.filename or "upload.zip").name)
    dest.write_bytes(content)

    try:
        bundle = parse_hapt_zip(dest)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Invalid HAPT zip archive: {exc}")

    rec = save_processed_dataset(db, "UCI_HAPT", bundle)
    record_audit_event(
        db,
        event_type="DATASET_UPLOADED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"datasets/{rec.id}",
        details={"filename": dest.name, "num_samples": rec.num_samples},
        ip_address=ip,
    )
    db.commit()
    return {"id": rec.id, "name": rec.name, "num_samples": rec.num_samples, "is_synthetic_fallback": rec.is_synthetic_fallback}


@router.post("/initialize-benchmark")
def initialize_benchmark(
    payload: DatasetInitRequest,
    request: Request,
    user: User = Depends(require_roles_csrf(UserRole.ADMIN, UserRole.RESEARCHER)),
    db: Session = Depends(get_db),
):
    ip = request.client.host if request.client else "127.0.0.1"
    bundle = generate_benchmark_imu_dataset(window_size=payload.window_size, overlap_ratio=payload.overlap_ratio)
    rec = save_processed_dataset(
        db, payload.dataset_name, bundle, window_size=payload.window_size, overlap_ratio=payload.overlap_ratio
    )
    record_audit_event(
        db,
        event_type="DATASET_INITIALIZED",
        actor_username=user.username,
        user_id=user.id,
        resource=f"datasets/{rec.id}",
        details={"name": rec.name, "num_samples": rec.num_samples},
        ip_address=ip,
    )
    db.commit()
    return {"id": rec.id, "name": rec.name, "num_samples": rec.num_samples}


@router.get("/{dataset_id}")
def get_dataset(
    dataset_id: int,
    _user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    d = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not d:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    arrs = load_dataset_arrays(d)
    sample_list = [
        {
            "sample_id": str(arrs["sample_ids"][i]),
            "subject_id": int(arrs["subjects"][i]),
            "split": str(arrs["splits"][i]),
        }
        for i in range(min(len(arrs["sample_ids"]), 100))
    ]
    return {
        "id": d.id,
        "name": d.name,
        "source_url": d.source_url,
        "license_info": d.license_info,
        "num_samples": d.num_samples,
        "num_subjects": d.num_subjects,
        "num_channels": d.num_channels,
        "window_size": d.window_size,
        "overlap_ratio": d.overlap_ratio,
        "sampling_rate_hz": d.sampling_rate_hz,
        "is_synthetic_fallback": d.is_synthetic_fallback,
        "metadata": d.metadata_json,
        "samples": sample_list,
    }


@router.get("/{dataset_id}/sample/{sample_id}")
def get_dataset_sample(
    dataset_id: int,
    sample_id: str,
    _user: User = Depends(require_authenticated_user),
    db: Session = Depends(get_db),
):
    d = db.query(DatasetRecord).filter(DatasetRecord.id == dataset_id).first()
    if not d:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Dataset not found.")
    sample = get_sample_by_id(d, sample_id)
    if not sample:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sample not found.")
    return {
        "sample_id": sample["sample_id"],
        "subject_id": sample["subject_id"],
        "split": sample["split"],
        "label_name": sample["label_name"],
        "signal": sample["signal"].tolist(),
    }
