from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import (
    DatasetRecord,
    Experiment,
    FaultInjection,
    ModelArtifact,
    PipelineRun,
    StageTrace,
    User,
)
from app.services.dataset_service import get_sample_by_id
from app.services.inference_service import run_four_stage_pipeline

FAULT_CATALOG: dict[str, list[str]] = {
    "SENSOR": [
        "gaussian_noise",
        "drift",
        "bias",
        "stuck_sensor",
        "channel_zero",
        "dropout",
        "spikes",
        "missing_intervals",
    ],
    "PREPROCESSING": [
        "incorrect_normalization",
        "scale_mismatch",
        "channel_permutation",
        "window_shift",
        "transformation_mismatch",
        "channel_zero",
    ],
    "MODEL": [
        "weight_perturbation",
        "activation_perturbation",
        "checkpoint_mismatch",
        "numerical_corruption",
    ],
    "RUNTIME": [
        "artificial_delay",
        "stale_output",
        "skipped_inference",
        "missing_output",
        "sequence_mismatch",
    ],
}


def save_run_signals(run_id: int, res: dict[str, Any]) -> Path:
    out_dir = get_settings().artifacts_dir / "experiment_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"run_{run_id}.npz"
    np.savez_compressed(
        path,
        raw_signal=res["raw_signal"],
        sensor_output=res["sensor_output"],
        preprocessed_output=res["preprocessed_output"],
    )
    return path


def load_run_signals(run_id: int) -> dict[str, np.ndarray]:
    path = get_settings().artifacts_dir / "experiment_results" / f"run_{run_id}.npz"
    if not path.exists():
        return {}
    data = np.load(path, allow_pickle=False)
    return {
        "raw_signal": data["raw_signal"],
        "sensor_output": data["sensor_output"],
        "preprocessed_output": data["preprocessed_output"],
    }


def _persist_run(
    db: Session,
    experiment: Experiment,
    run_type: str,
    observability_level: str,
    res: dict[str, Any],
) -> PipelineRun:
    run = PipelineRun(
        experiment_id=experiment.id,
        run_type=run_type,
        observability_level=observability_level,
        predicted_label=res["predicted_label"],
        confidence=res["confidence"],
        logits_json=res["logits"],
        input_hash=res["input_hash"],
        output_hash=res["output_hash"],
        total_latency_ms=res["total_latency_ms"],
        status="COMPLETED",
    )
    db.add(run)
    db.flush()

    for tr in res["traces"]:
        st = StageTrace(
            run_id=run.id,
            stage_order=tr["stage_order"],
            stage_name=tr["stage_name"],
            input_shape=tr["input_shape"],
            output_shape=tr["output_shape"],
            data_hash=tr["data_hash"],
            duration_ms=tr["duration_ms"],
            status=tr["status"],
            config_json=tr["config"],
            telemetry_json=tr["telemetry"],
        )
        db.add(st)
    db.flush()
    save_run_signals(run.id, res)
    return run


def create_and_run_experiment(
    db: Session,
    user: User,
    dataset: DatasetRecord,
    model_artifact: ModelArtifact,
    sample_id: str,
    stage: str,
    fault_type: str,
    severity: float = 0.3,
    start_pos: int = 0,
    duration: int = 64,
    seed: int = 42,
    observability_level: str = "L3",
    notes: str = "",
) -> dict[str, Any]:
    sample = get_sample_by_id(dataset, sample_id)
    if not sample:
        raise ValueError(f"Sample '{sample_id}' not found in dataset '{dataset.name}'.")

    if stage != "NONE" and fault_type not in FAULT_CATALOG.get(stage, []):
        raise ValueError(f"Unsupported fault '{fault_type}' for stage '{stage}'.")

    exp_code = f"EXP-{uuid.uuid4().hex[:8].upper()}"
    exp = Experiment(
        experiment_code=exp_code,
        user_id=user.id,
        dataset_name=dataset.name,
        sample_id=sample_id,
        model_version=model_artifact.version,
        observability_level=observability_level,
        random_seed=seed,
        status="COMPLETED",
        notes=notes,
    )
    db.add(exp)
    db.flush()

    # 1. Clean baseline run
    clean_res = run_four_stage_pipeline(
        sample["signal"], model_artifact, fault_spec=None, observability_level=observability_level
    )
    clean_run = _persist_run(db, exp, "CLEAN", observability_level, clean_res)

    # 2. Controlled simulated fault run
    fault_spec = {
        "stage": stage,
        "fault_type": fault_type,
        "severity": severity,
        "start_pos": start_pos,
        "duration": duration,
        "seed": seed,
    }
    faulty_res = run_four_stage_pipeline(
        sample["signal"], model_artifact, fault_spec=fault_spec, observability_level=observability_level
    )
    faulty_run = _persist_run(db, exp, "FAULTY", observability_level, faulty_res)

    # Evaluator-only hidden fault manifest (isolated from diagnostic engine)
    fi = FaultInjection(
        run_id=faulty_run.id,
        stage=stage,
        fault_type=fault_type,
        severity=severity,
        start_pos=start_pos,
        duration=duration,
        seed=seed,
        params_json=fault_spec,
        true_ground_truth_label=sample["label_name"],
        is_simulated=True,
    )
    db.add(fi)
    db.commit()

    return {
        "experiment": exp,
        "clean_run": clean_run,
        "faulty_run": faulty_run,
        "sample": sample,
        "clean_result": clean_res,
        "faulty_result": faulty_res,
    }
