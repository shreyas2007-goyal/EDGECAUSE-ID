from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.database.models import PipelineRun, StageTrace
from app.services.fault_service import load_run_signals

LEVEL_ALLOWED_STAGES = {
    "L0": {4},
    "L1": {3, 4},
    "L2": {2, 3, 4},
    "L3": {1, 2, 3, 4},
}


def get_observable_traces(
    db: Session,
    run: PipelineRun,
    observability_level: str,
) -> dict[str, Any]:
    """
    Returns ONLY stage observations permitted by the given observability level (L0-L3).
    Never accesses FaultInjection (evaluator-only).
    """
    allowed = LEVEL_ALLOWED_STAGES.get(observability_level, {1, 2, 3, 4})
    traces = (
        db.query(StageTrace)
        .filter(StageTrace.run_id == run.id)
        .order_by(StageTrace.stage_order.asc())
        .all()
    )

    visible_traces = []
    missing_stages = []
    for t in traces:
        if t.stage_order in allowed:
            # Strip internal "status=FAULT_INJECTED" marker so diagnosis remains genuinely blind
            visible_traces.append({
                "stage_order": t.stage_order,
                "stage_name": t.stage_name,
                "input_shape": t.input_shape,
                "output_shape": t.output_shape,
                "data_hash": t.data_hash,
                "duration_ms": t.duration_ms,
                "config": t.config_json,
                "telemetry": t.telemetry_json,
            })
        else:
            missing_stages.append(t.stage_name)

    signals = load_run_signals(run.id)
    signal_views: dict[str, Any] = {}
    if signals:
        if 1 in allowed and "sensor_output" in signals:
            signal_views["raw_sensor"] = signals["raw_signal"].tolist()
            signal_views["sensor_output"] = signals["sensor_output"].tolist()
        if 2 in allowed and "preprocessed_output" in signals:
            signal_views["preprocessed_output"] = signals["preprocessed_output"].tolist()

    return {
        "run_id": run.id,
        "run_type": run.run_type,
        "observability_level": observability_level,
        "predicted_label": run.predicted_label,
        "confidence": run.confidence,
        "total_latency_ms": run.total_latency_ms,
        "traces": visible_traces,
        "missing_stages": missing_stages,
        "signals": signal_views,
    }
