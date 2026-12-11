from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.metrics import f1_score
from sqlalchemy.orm import Session

from app.database.models import (
    DatasetRecord,
    EvaluationResult,
    Experiment,
    FaultInjection,
    ModelArtifact,
    User,
)
from app.services.dataset_service import get_sample_by_id, load_dataset_arrays
from app.services.diagnosis_service import diagnose_run
from app.services.fault_service import create_and_run_experiment
from app.services.inference_service import run_four_stage_pipeline


def run_matched_fault_pair(
    db: Session,
    dataset: DatasetRecord,
    model_artifact: ModelArtifact,
    sample_id: str,
    tolerance: float = 1e-5,
) -> dict[str, Any]:
    """
    Central research experiment:
      Scenario A: Sensor-stage channel 0 replaced with zeros.
      Scenario B: Sensor data normal, Preprocessing replaces channel 0 with zeros.
    Verifies downstream model inputs are numerically equivalent within tolerance,
    and demonstrates how L0-L2 cannot distinguish them while L3 (Stage 1 + Stage 2) can.
    """
    sample = get_sample_by_id(dataset, sample_id)
    if not sample:
        raise ValueError(f"Sample '{sample_id}' not found.")

    res_a = run_four_stage_pipeline(
        sample["signal"],
        model_artifact,
        fault_spec={"stage": "SENSOR", "fault_type": "channel_zero", "severity": 1.0, "start_pos": 0, "duration": 128, "seed": 42},
    )
    res_b = run_four_stage_pipeline(
        sample["signal"],
        model_artifact,
        fault_spec={"stage": "PREPROCESSING", "fault_type": "channel_zero", "severity": 1.0, "start_pos": 0, "duration": 128, "seed": 42},
    )

    diff = np.abs(res_a["preprocessed_output"] - res_b["preprocessed_output"])
    max_abs_diff = float(diff.max())
    l2_diff = float(np.linalg.norm(diff))
    equivalent = max_abs_diff <= tolerance

    return {
        "sample_id": sample_id,
        "tolerance": tolerance,
        "max_abs_diff": round(max_abs_diff, 8),
        "l2_diff": round(l2_diff, 8),
        "model_inputs_equivalent": equivalent,
        "scenario_a": {
            "true_stage": "SENSOR",
            "fault_type": "channel_zero",
            "predicted_label": res_a["predicted_label"],
            "confidence": res_a["confidence"],
            "sensor_hash": res_a["traces"][0]["data_hash"][:16],
            "model_input_hash": res_a["model_input_hash"][:16],
            "s1_ch0_zero_fraction": res_a["traces"][0]["telemetry"]["ch0_zero_fraction"],
            "s2_ch0_zero_fraction": res_a["traces"][1]["telemetry"]["ch0_zero_fraction"],
        },
        "scenario_b": {
            "true_stage": "PREPROCESSING",
            "fault_type": "channel_zero",
            "predicted_label": res_b["predicted_label"],
            "confidence": res_b["confidence"],
            "sensor_hash": res_b["traces"][0]["data_hash"][:16],
            "model_input_hash": res_b["model_input_hash"][:16],
            "s1_ch0_zero_fraction": res_b["traces"][0]["telemetry"]["ch0_zero_fraction"],
            "s2_ch0_zero_fraction": res_b["traces"][1]["telemetry"]["ch0_zero_fraction"],
        },
        "identifiability_note": (
            "Downstream model inputs are numerically equivalent within tolerance; "
            "L0/L1/L2 cannot distinguish Scenario A from Scenario B without Stage 1 raw sensor evidence (L3)."
            if equivalent
            else "Model inputs differ beyond tolerance."
        ),
    }


def run_instrumentation_ablation(
    db: Session,
    user: User,
    dataset: DatasetRecord,
    model_artifact: ModelArtifact,
    method: str = "INSTRUMENTATION_AWARE",
    num_samples: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Executes real fault-injection runs across representative cross-stage fault scenarios
    and evaluates blind diagnosis at each observability level (L0, L1, L2, L3).
    """
    arrs = load_dataset_arrays(dataset)
    test_mask = arrs["splits"] == "test"
    candidate_ids = arrs["sample_ids"][test_mask] if test_mask.any() else arrs["sample_ids"]
    chosen_ids = [str(s) for s in candidate_ids[: max(1, min(num_samples, len(candidate_ids)))]]

    scenarios = [
        ("SENSOR", "channel_zero", 1.0),
        ("SENSOR", "gaussian_noise", 0.7),
        ("PREPROCESSING", "channel_zero", 1.0),
        ("PREPROCESSING", "scale_mismatch", 0.6),
        ("MODEL", "weight_perturbation", 0.5),
        ("RUNTIME", "stale_output", 0.5),
    ]

    runs_with_truth: list[tuple[Any, str]] = []
    for idx, (stage, ftype, sev) in enumerate(scenarios):
        sid = chosen_ids[idx % len(chosen_ids)]
        res = create_and_run_experiment(
            db=db,
            user=user,
            dataset=dataset,
            model_artifact=model_artifact,
            sample_id=sid,
            stage=stage,
            fault_type=ftype,
            severity=sev,
            seed=seed + idx,
            observability_level="L3",
            notes=f"Ablation study scenario {stage}/{ftype}",
        )
        runs_with_truth.append((res["faulty_run"], stage))

    levels = ["L0", "L1", "L2", "L3"]
    level_metrics: list[dict[str, Any]] = []

    for lvl in levels:
        t_start = time.perf_counter()
        y_true, y_pred = [], []
        answered_true, answered_pred = [], []
        false_certain = 0
        total = len(runs_with_truth)

        for run_obj, true_stage in runs_with_truth:
            diag = diagnose_run(db, run_obj, method=method, observability_level=lvl, persist=True)
            y_true.append(true_stage)
            y_pred.append(diag["predicted_stage"])
            if not diag["abstained"]:
                answered_true.append(true_stage)
                answered_pred.append(diag["predicted_stage"])
                if diag["predicted_stage"] != true_stage:
                    false_certain += 1

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        coverage = len(answered_true) / max(1, total)
        acc_all = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / max(1, total)
        selective_risk = (false_certain / len(answered_true)) if answered_true else 0.0
        false_certain_rate = false_certain / max(1, total)
        macro_f1 = float(
            f1_score(
                answered_true,
                answered_pred,
                labels=["SENSOR", "PREPROCESSING", "MODEL", "RUNTIME"],
                average="macro",
                zero_division=0,
            )
        ) if answered_true else 0.0

        metrics_row = {
            "level": lvl,
            "method": method,
            "total_scenarios": total,
            "attribution_accuracy": round(acc_all, 4),
            "macro_f1": round(macro_f1, 4),
            "diagnostic_coverage": round(coverage, 4),
            "selective_risk": round(selective_risk, 4),
            "false_certain_rate": round(false_certain_rate, 4),
            "diag_overhead_ms": round(elapsed_ms / max(1, total), 3),
        }
        level_metrics.append(metrics_row)

        ev = EvaluationResult(
            experiment_id=runs_with_truth[0][0].experiment_id,
            scope="ABLATION",
            method=method,
            observability_level=lvl,
            metrics_json=metrics_row,
        )
        db.add(ev)

    db.commit()
    return {"method": method, "levels": level_metrics}
