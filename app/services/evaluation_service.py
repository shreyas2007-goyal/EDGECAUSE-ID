from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score
from sqlalchemy.orm import Session

from app.database.models import (
    CounterfactualTrial,
    DiagnosisRecord,
    EvaluationResult,
    Experiment,
    FaultInjection,
    ModelArtifact,
    PipelineRun,
    User,
    UserRole,
)

METHODS = ["RULE_BASED", "RANDOM_FOREST", "INSTRUMENTATION_AWARE"]
STAGES = ["SENSOR", "PREPROCESSING", "MODEL", "RUNTIME"]


def compute_benchmark_summary(db: Session, user: User | None = None) -> dict[str, Any]:
    """
    Computes real benchmark metrics strictly from persisted database records,
    scoped to the current user (unless ADMIN).
    """
    active_model = db.query(ModelArtifact).filter(ModelArtifact.is_active.is_(True)).order_by(ModelArtifact.id.desc()).first()
    is_admin = user is None or user.role == UserRole.ADMIN

    clean_q = db.query(PipelineRun).join(Experiment).filter(PipelineRun.run_type == "CLEAN")
    faulty_q = db.query(PipelineRun).join(Experiment).filter(PipelineRun.run_type == "FAULTY")
    trials_q = db.query(CounterfactualTrial).join(PipelineRun, CounterfactualTrial.original_run_id == PipelineRun.id).join(Experiment)
    if not is_admin and user is not None:
        clean_q = clean_q.filter(Experiment.user_id == user.id)
        faulty_q = faulty_q.filter(Experiment.user_id == user.id)
        trials_q = trials_q.filter(Experiment.user_id == user.id)

    clean_runs = clean_q.all()
    faulty_runs = faulty_q.all()
    trials = trials_q.all()

    if not faulty_runs:
        return {
            "evaluated": False,
            "message": "Not evaluated — run fault experiments or an instrumentation ablation study first.",
            "clean_model_accuracy": active_model.test_accuracy if active_model else None,
            "clean_macro_f1": active_model.macro_f1 if active_model else None,
            "methods": [],
            "ablation": [],
            "recovery_summary": {"total_trials": 0, "recovered": 0, "recovery_rate": None},
        }

    latencies = [r.total_latency_ms for r in faulty_runs]
    p50_lat = round(float(np.percentile(latencies, 50)), 3) if latencies else None
    p95_lat = round(float(np.percentile(latencies, 95)), 3) if latencies else None

    truth_by_run = {
        fi.run_id: fi.stage
        for fi in db.query(FaultInjection).all()
    }

    method_rows = []
    for m in METHODS:
        diags_q = db.query(DiagnosisRecord).join(PipelineRun).join(Experiment).filter(DiagnosisRecord.method == m)
        if not is_admin and user is not None:
            diags_q = diags_q.filter(Experiment.user_id == user.id)
        diags = diags_q.all()
        if not diags:
            method_rows.append({
                "method": m,
                "evaluated": False,
                "count": 0,
                "attribution_accuracy": None,
                "macro_f1": None,
                "false_certain_rate": None,
                "diagnostic_coverage": None,
                "selective_risk": None,
            })
            continue

        y_true, y_pred = [], []
        ans_true, ans_pred = [], []
        false_certain = 0
        for d in diags:
            ts = truth_by_run.get(d.run_id)
            if not ts or ts == "NONE":
                continue
            y_true.append(ts)
            y_pred.append(d.predicted_stage)
            if not d.abstained:
                ans_true.append(ts)
                ans_pred.append(d.predicted_stage)
                if d.predicted_stage != ts:
                    false_certain += 1

        total = len(y_true)
        acc = round(sum(1 for a, b in zip(y_true, y_pred) if a == b) / max(1, total), 4) if total else None
        cov = round(len(ans_true) / max(1, total), 4) if total else None
        fcr = round(false_certain / max(1, total), 4) if total else None
        srisk = round(false_certain / len(ans_true), 4) if ans_true else 0.0
        mf1 = round(
            float(f1_score(ans_true, ans_pred, labels=STAGES, average="macro", zero_division=0)),
            4,
        ) if ans_true else 0.0

        method_rows.append({
            "method": m,
            "evaluated": total > 0,
            "count": total,
            "attribution_accuracy": acc,
            "macro_f1": mf1,
            "false_certain_rate": fcr,
            "diagnostic_coverage": cov,
            "selective_risk": srisk,
        })

    ablation_rows = [
        e.metrics_json
        for e in db.query(EvaluationResult)
        .filter(EvaluationResult.scope == "ABLATION")
        .order_by(EvaluationResult.id.desc())
        .limit(12)
        .all()
    ]

    recovered_cnt = sum(1 for t in trials if t.recovery_status == "RECOVERED")
    rec_rate = round(recovered_cnt / len(trials), 4) if trials else None

    return {
        "evaluated": True,
        "clean_runs_count": len(clean_runs),
        "faulty_runs_count": len(faulty_runs),
        "clean_model_accuracy": active_model.test_accuracy if active_model else None,
        "clean_macro_f1": active_model.macro_f1 if active_model else None,
        "p50_latency_ms": p50_lat,
        "p95_latency_ms": p95_lat,
        "methods": method_rows,
        "ablation": list(reversed(ablation_rows)),
        "recovery_summary": {
            "total_trials": len(trials),
            "recovered": recovered_cnt,
            "recovery_rate": rec_rate,
        },
    }
