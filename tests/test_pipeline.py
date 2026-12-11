from __future__ import annotations

from pathlib import Path

import pytest
import torch

from app.database.database import SessionLocal
from app.services.dataset_service import ensure_default_dataset, load_dataset_arrays
from app.services.inference_service import run_four_stage_pipeline
from app.services.training_service import train_activity_cnn
from models.activity_cnn import load_verified_checkpoint


def test_cnn_training_checkpoint_integrity_and_inference():
    with SessionLocal() as db:
        ds = ensure_default_dataset(db)
        art = train_activity_cnn(db, ds, epochs=3, seed=42)
        assert art.sha256_hash
        assert art.test_accuracy is not None

        # Integrity mismatch must fail
        with pytest.raises(ValueError):
            load_verified_checkpoint(Path(art.checkpoint_path), "0" * 64, torch.device("cpu"))

        arrs = load_dataset_arrays(ds)
        res = run_four_stage_pipeline(arrs["X"][0], art)
        assert len(res["traces"]) == 4
        assert len(res["logits"]) == 6
        assert abs(sum(res["probabilities"]) - 1.0) < 1e-3
