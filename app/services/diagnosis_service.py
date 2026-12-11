from __future__ import annotations

from typing import Any

from sqlalchemy.orm import Session

from app.database.models import DiagnosisRecord, PipelineRun
from app.services.trace_service import get_observable_traces
from models.fault_ranker import STAGES, extract_trace_features, get_baseline_rf_model


def _rule_based_diagnose(obs: dict[str, Any]) -> dict[str, Any]:
    by_order = {t["stage_order"]: t for t in obs.get("traces", [])}
    evidence: list[str] = []
    scores = {s: 0.1 for s in STAGES}

    if 4 in by_order:
        tel4 = by_order[4].get("telemetry", {})
        if not tel4.get("fresh", True) or tel4.get("skipped", False) or tel4.get("sequence_id", 1) < 0:
            scores["RUNTIME"] += 0.75
            evidence.append("Runtime anomaly: stale/skipped output or sequence mismatch.")
        elif float(tel4.get("latency_ms", 0.0)) > 45.0:
            scores["RUNTIME"] += 0.65
            evidence.append(f"Elevated runtime latency ({tel4.get('latency_ms')} ms).")

    if 2 in by_order:
        cfg2 = by_order[2].get("config", {})
        tel2 = by_order[2].get("telemetry", {})
        if cfg2.get("norm_mode") != "train_zscore" or cfg2.get("scale_factor", 1.0) != 1.0 or cfg2.get("window_shift", 0) != 0 or cfg2.get("channel_order") != [0, 1, 2, 3, 4, 5]:
            scores["PREPROCESSING"] += 0.75
            evidence.append("Preprocessing config/transform deviation detected.")
        elif float(tel2.get("ch0_zero_fraction", 0.0)) > 0.9:
            scores["PREPROCESSING"] += 0.45
            scores["SENSOR"] += 0.45
            evidence.append("Channel 0 is zeroed in preprocessed tensor.")

    if 1 in by_order:
        tel1 = by_order[1].get("telemetry", {})
        if float(tel1.get("ch0_zero_fraction", 0.0)) > 0.9:
            scores["SENSOR"] += 0.6
            evidence.append("Channel 0 is zeroed at raw sensor output.")
        elif float(tel1.get("zero_fraction", 0.0)) > 0.1 or max(tel1.get("std", [0.0])) > 1.8:
            scores["SENSOR"] += 0.65
            evidence.append("Raw sensor signal variance/dropout outside normal bounds.")

    if 3 in by_order:
        tel3 = by_order[3].get("telemetry", {})
        if float(tel3.get("entropy", 0.0)) > 1.2:
            scores["MODEL"] += 0.45
            evidence.append(f"High model output entropy ({tel3.get('entropy')}).")

    total = sum(scores.values())
    ranked = sorted(
        [{"stage": k, "probability": round(v / total, 4)} for k, v in scores.items()],
        key=lambda x: x["probability"],
        reverse=True,
    )
    top = ranked[0]
    abstained = len(evidence) == 0 or top["probability"] < 0.42
    status = "INSUFFICIENT_EVIDENCE" if len(evidence) == 0 else ("AMBIGUOUS" if abstained else "IDENTIFIED")
    return {
        "method": "RULE_BASED",
        "predicted_stage": "ABSTAINED" if abstained else top["stage"],
        "predicted_fault_type": "abstained" if abstained else "stage_anomaly",
        "status": status,
        "abstained": abstained,
        "confidence": top["probability"],
        "ranked_causes": ranked,
        "supporting_evidence": evidence,
        "missing_observations": obs.get("missing_stages", []),
    }


def _random_forest_diagnose(obs: dict[str, Any]) -> dict[str, Any]:
    clf = get_baseline_rf_model()
    feats = extract_trace_features(obs).reshape(1, -1)
    probs = clf.predict_proba(feats)[0]
    ranked = sorted(
        [{"stage": STAGES[i], "probability": round(float(probs[i]), 4)} for i in range(len(STAGES))],
        key=lambda x: x["probability"],
        reverse=True,
    )
    top = ranked[0]
    abstained = top["probability"] < 0.45 or len(obs.get("traces", [])) <= 1
    status = "INSUFFICIENT_EVIDENCE" if len(obs.get("traces", [])) <= 1 else ("AMBIGUOUS" if abstained else "IDENTIFIED")
    return {
        "method": "RANDOM_FOREST",
        "predicted_stage": "ABSTAINED" if abstained else top["stage"],
        "predicted_fault_type": "abstained" if abstained else "rf_classified",
        "status": status,
        "abstained": abstained,
        "confidence": top["probability"],
        "ranked_causes": ranked,
        "supporting_evidence": [f"Random Forest stage posterior={top['probability']} at {obs['observability_level']}."],
        "missing_observations": obs.get("missing_stages", []),
    }


def _instrumentation_aware_diagnose(obs: dict[str, Any]) -> dict[str, Any]:
    """
    Proposed instrumentation-aware diagnostic engine.
    Explicitly checks stage boundaries and abstains when evidence is missing or equivalent.
    """
    level = obs["observability_level"]
    by_order = {t["stage_order"]: t for t in obs.get("traces", [])}
    missing = obs.get("missing_stages", [])
    evidence: list[str] = []
    scores = {s: 0.05 for s in STAGES}

    # Check Stage 4 (Runtime)
    if 4 in by_order:
        tel4 = by_order[4].get("telemetry", {})
        if not tel4.get("fresh", True):
            scores["RUNTIME"] += 0.85
            evidence.append("Runtime trace shows stale output flag (fresh=False).")
        if tel4.get("skipped", False) or tel4.get("final_label") in {"SKIPPED_NO_OUTPUT", "MISSING_OUTPUT"}:
            scores["RUNTIME"] += 0.90
            evidence.append("Runtime trace indicates skipped or missing inference output.")
        if int(tel4.get("sequence_id", 1)) < 0:
            scores["RUNTIME"] += 0.85
            evidence.append("Runtime sequence ID mismatch detected.")
        if float(tel4.get("latency_ms", 0.0)) > 45.0:
            scores["RUNTIME"] += 0.80
            evidence.append(f"Runtime execution latency spike ({tel4.get('latency_ms')} ms > 45 ms).")

    # Check Stage 1 vs Stage 2 boundary
    s1_ch0_zero = float(by_order[1]["telemetry"].get("ch0_zero_fraction", 0.0)) if 1 in by_order else None
    s2_ch0_zero = float(by_order[2]["telemetry"].get("ch0_zero_fraction", 0.0)) if 2 in by_order else None

    if 2 in by_order:
        cfg2 = by_order[2].get("config", {})
        tel2 = by_order[2].get("telemetry", {})
        if cfg2.get("norm_mode") != "train_zscore":
            scores["PREPROCESSING"] += 0.85
            evidence.append(f"Preprocessing norm_mode='{cfg2.get('norm_mode')}' differs from 'train_zscore'.")
        if float(cfg2.get("scale_factor", 1.0)) != 1.0:
            scores["PREPROCESSING"] += 0.85
            evidence.append(f"Preprocessing scale_factor={cfg2.get('scale_factor')} != 1.0.")
        if int(cfg2.get("window_shift", 0)) != 0:
            scores["PREPROCESSING"] += 0.85
            evidence.append(f"Preprocessing window_shift={cfg2.get('window_shift')} != 0.")
        if cfg2.get("channel_order", [0, 1, 2, 3, 4, 5]) != [0, 1, 2, 3, 4, 5]:
            scores["PREPROCESSING"] += 0.85
            evidence.append("Preprocessing channel permutation detected in config.")

        # Channel-zero boundary check
        if s2_ch0_zero is not None and s2_ch0_zero > 0.9:
            if s1_ch0_zero is None:
                # L2 cannot see Stage 1 -> genuinely ambiguous between SENSOR and PREPROCESSING!
                scores["SENSOR"] += 0.45
                scores["PREPROCESSING"] += 0.45
                evidence.append("Channel 0 is zeroed at Stage 2, but Stage 1 raw sensor trace is unavailable (ambiguous).")
            elif s1_ch0_zero > 0.9:
                scores["SENSOR"] += 0.85
                evidence.append("Channel 0 was already zeroed at Stage 1 (Sensor Acquisition).")
            else:
                scores["PREPROCESSING"] += 0.85
                evidence.append("Channel 0 was non-zero at Stage 1 and became zeroed at Stage 2 (Preprocessing).")

    if 1 in by_order:
        tel1 = by_order[1].get("telemetry", {})
        if float(tel1.get("zero_fraction", 0.0)) > 0.08 and (s1_ch0_zero or 0.0) < 0.9:
            scores["SENSOR"] += 0.80
            evidence.append(f"Raw sensor dropout/missing interval (zero_fraction={tel1.get('zero_fraction')}).")
        stds = tel1.get("std", [0.0])
        if max(stds) > 1.75 or min(stds) < 1e-4:
            scores["SENSOR"] += 0.78
            evidence.append("Raw sensor channel variance outside calibrated operating envelope.")

    if 3 in by_order:
        tel3 = by_order[3].get("telemetry", {})
        ent = float(tel3.get("entropy", 0.0))
        if ent > 1.05 and scores["SENSOR"] < 0.5 and scores["PREPROCESSING"] < 0.5 and scores["RUNTIME"] < 0.5:
            scores["MODEL"] += 0.75
            evidence.append(f"Elevated model logit entropy ({ent}) with clean upstream & runtime traces.")

    total = sum(scores.values())
    ranked = sorted(
        [{"stage": k, "probability": round(v / total, 4)} for k, v in scores.items()],
        key=lambda x: x["probability"],
        reverse=True,
    )
    top, second = ranked[0], ranked[1]

    # Validation-calibrated abstention rules
    if level == "L0" and scores["RUNTIME"] < 0.5:
        abstained = True
        status = "INSUFFICIENT_EVIDENCE"
        evidence.append("L0 provides final prediction only; upstream stage origin cannot be identified.")
    elif abs(top["probability"] - second["probability"]) < 0.12 or top["probability"] < 0.48:
        abstained = True
        status = "AMBIGUOUS"
        evidence.append("Competing stage hypotheses have close posterior support; abstaining rather than guessing.")
    else:
        abstained = False
        status = "IDENTIFIED"

    return {
        "method": "INSTRUMENTATION_AWARE",
        "predicted_stage": "ABSTAINED" if abstained else top["stage"],
        "predicted_fault_type": "abstained" if abstained else f"{top['stage'].lower()}_fault",
        "status": status,
        "abstained": abstained,
        "confidence": top["probability"],
        "ranked_causes": ranked,
        "supporting_evidence": evidence,
        "missing_observations": missing,
    }


def diagnose_run(
    db: Session,
    run: PipelineRun,
    method: str = "INSTRUMENTATION_AWARE",
    observability_level: str | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    level = observability_level or run.observability_level
    obs = get_observable_traces(db, run, level)

    if method == "RULE_BASED":
        res = _rule_based_diagnose(obs)
    elif method == "RANDOM_FOREST":
        res = _random_forest_diagnose(obs)
    else:
        res = _instrumentation_aware_diagnose(obs)

    if persist:
        rec = DiagnosisRecord(
            run_id=run.id,
            method=res["method"],
            observability_level=level,
            predicted_stage=res["predicted_stage"],
            predicted_fault_type=res["predicted_fault_type"],
            status=res["status"],
            abstained=res["abstained"],
            confidence=res["confidence"],
            ranked_causes_json=res["ranked_causes"],
            supporting_evidence_json=res["supporting_evidence"],
            missing_observations_json=res["missing_observations"],
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        res["diagnosis_id"] = rec.id

    res["observability_level"] = level
    return res
