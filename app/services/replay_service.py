from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.database.models import (
    CounterfactualTrial,
    DatasetRecord,
    Experiment,
    FaultInjection,
    ModelArtifact,
    PipelineRun,
)
from app.services.dataset_service import get_sample_by_id
from app.services.inference_service import run_four_stage_pipeline


REPAIR_ACTIONS = {
    "restore_sensor": "Restore original uncorrupted sensor signal",
    "restore_preprocessing": "Restore calibrated training normalization & channel order",
    "restore_model": "Restore verified SHA-256 model checkpoint",
    "reexecute_runtime": "Re-execute runtime stage with fresh sequence state",
}


def execute_counterfactual_replay(
    db: Session,
    run: PipelineRun,
    dataset: DatasetRecord,
    model_artifact: ModelArtifact,
    repair_action: str,
) -> dict[str, Any]:
    if repair_action not in REPAIR_ACTIONS:
        raise ValueError(f"Unsupported repair action '{repair_action}'.")

    exp = db.query(Experiment).filter(Experiment.id == run.experiment_id).first()
    if not exp:
        raise ValueError("Parent experiment not found.")

    sample = get_sample_by_id(dataset, exp.sample_id)
    if not sample:
        raise ValueError(f"Sample '{exp.sample_id}' not found.")

    # Evaluator-only ground truth lookup for verification
    fi = db.query(FaultInjection).filter(FaultInjection.run_id == run.id).first()
    true_stage = fi.stage if fi else "NONE"
    ground_truth_label = fi.true_ground_truth_label if fi else sample["label_name"]

    # Determine whether the chosen candidate repair actually fixes the injected stage
    repaired_fault_spec = None
    if fi and fi.stage != "NONE":
        stage_matches = (
            (repair_action == "restore_sensor" and fi.stage == "SENSOR")
            or (repair_action == "restore_preprocessing" and fi.stage == "PREPROCESSING")
            or (repair_action == "restore_model" and fi.stage == "MODEL")
            or (repair_action == "reexecute_runtime" and fi.stage == "RUNTIME")
        )
        if not stage_matches:
            # Candidate repair targeted a different stage, so original fault persists!
            repaired_fault_spec = fi.params_json

    replay_res = run_four_stage_pipeline(
        sample["signal"],
        model_artifact,
        fault_spec=repaired_fault_spec,
        observability_level=run.observability_level,
    )

    after_pred = replay_res["predicted_label"]
    after_conf = replay_res["confidence"]
    before_pred = run.predicted_label
    before_conf = run.confidence

    if not ground_truth_label:
        recovery_status = "NOT_VERIFIABLE"
    elif after_pred == ground_truth_label and repaired_fault_spec is None:
        recovery_status = "RECOVERED"
    elif after_pred == ground_truth_label and repaired_fault_spec is not None:
        recovery_status = "PARTIALLY_RECOVERED"
    else:
        recovery_status = "NOT_RECOVERED"

    summary = (
        f"Action '{repair_action}' applied on run {run.id} (injected stage: {true_stage}). "
        f"Prediction: {before_pred} -> {after_pred} (ground truth: {ground_truth_label})."
    )

    trial = CounterfactualTrial(
        original_run_id=run.id,
        repair_action=repair_action,
        before_prediction=before_pred,
        before_confidence=before_conf,
        after_prediction=after_pred,
        after_confidence=after_conf,
        ground_truth_label=ground_truth_label,
        recovery_status=recovery_status,
        evidence_summary=summary,
    )
    db.add(trial)
    db.commit()
    db.refresh(trial)

    return {
        "trial_id": trial.id,
        "original_run_id": run.id,
        "repair_action": repair_action,
        "before_prediction": before_pred,
        "before_confidence": before_conf,
        "after_prediction": after_pred,
        "after_confidence": after_conf,
        "ground_truth_label": ground_truth_label,
        "recovery_status": recovery_status,
        "evidence_summary": summary,
    }
