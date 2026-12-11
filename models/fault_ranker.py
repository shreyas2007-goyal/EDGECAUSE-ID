from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier

STAGES = ["SENSOR", "PREPROCESSING", "MODEL", "RUNTIME"]


def extract_trace_features(obs: dict[str, Any]) -> np.ndarray:
    """
    Extracts fixed-length numeric feature vector purely from observable traces (L0-L3).
    Missing stage observations are encoded as sentinel -1.0.
    """
    by_order = {t["stage_order"]: t for t in obs.get("traces", [])}

    # Stage 4 (always visible L0+)
    t4 = by_order.get(4, {})
    tel4 = t4.get("telemetry", {})
    conf = float(obs.get("confidence", 0.0))
    lat4 = float(tel4.get("latency_ms", obs.get("total_latency_ms", 0.0)))
    fresh = 1.0 if tel4.get("fresh", True) else 0.0
    skipped = 1.0 if tel4.get("skipped", False) else 0.0
    seq_ok = 1.0 if tel4.get("sequence_id", 1) >= 0 else 0.0

    # Stage 3 (L1+)
    if 3 in by_order:
        tel3 = by_order[3].get("telemetry", {})
        entropy = float(tel3.get("entropy", 0.0))
        logits = tel3.get("logits", [0.0])
        max_logit = float(max(logits)) if logits else 0.0
        min_logit = float(min(logits)) if logits else 0.0
    else:
        entropy, max_logit, min_logit = -1.0, -1.0, -1.0

    # Stage 2 (L2+)
    if 2 in by_order:
        tel2 = by_order[2].get("telemetry", {})
        cfg2 = by_order[2].get("config", {})
        s2_l2 = float(tel2.get("l2_norm", 0.0))
        s2_ch0_zero = float(tel2.get("ch0_zero_fraction", 0.0))
        s2_scale = float(cfg2.get("scale_factor", 1.0))
        s2_shift = float(cfg2.get("window_shift", 0))
        s2_norm_err = 1.0 if cfg2.get("norm_mode", "train_zscore") != "train_zscore" else 0.0
        s2_perm = 1.0 if cfg2.get("channel_order", [0, 1, 2, 3, 4, 5]) != [0, 1, 2, 3, 4, 5] else 0.0
    else:
        s2_l2, s2_ch0_zero, s2_scale, s2_shift, s2_norm_err, s2_perm = -1.0, -1.0, -1.0, -1.0, -1.0, -1.0

    # Stage 1 (L3)
    if 1 in by_order:
        tel1 = by_order[1].get("telemetry", {})
        s1_zero = float(tel1.get("zero_fraction", 0.0))
        s1_ch0_zero = float(tel1.get("ch0_zero_fraction", 0.0))
        stds = tel1.get("std", [0.5])
        s1_max_std = float(max(stds)) if stds else 0.0
        s1_min_std = float(min(stds)) if stds else 0.0
    else:
        s1_zero, s1_ch0_zero, s1_max_std, s1_min_std = -1.0, -1.0, -1.0, -1.0

    return np.array([
        conf, lat4, fresh, skipped, seq_ok,
        entropy, max_logit, min_logit,
        s2_l2, s2_ch0_zero, s2_scale, s2_shift, s2_norm_err, s2_perm,
        s1_zero, s1_ch0_zero, s1_max_std, s1_min_std,
    ], dtype=np.float32)


@lru_cache(maxsize=1)
def get_baseline_rf_model() -> RandomForestClassifier:
    """
    Trains a compact Random Forest baseline on synthetic stage-telemetry signatures
    (completely independent of any test run's FaultInjection records).
    """
    rng = np.random.default_rng(123)
    X, y = [], []
    for stage_idx, stage in enumerate(STAGES):
        for _ in range(80):
            base = np.array([
                0.85, 4.0, 1.0, 0.0, 1.0,
                0.35, 3.5, -2.0,
                25.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.6, 0.2,
            ], dtype=np.float32)
            if stage == "SENSOR":
                base[0] = rng.uniform(0.3, 0.75)
                base[14] = rng.uniform(0.15, 0.8)
                base[15] = rng.choice([0.0, 1.0])
                base[16] = rng.uniform(0.9, 3.5)
                base[9] = base[15]
            elif stage == "PREPROCESSING":
                base[0] = rng.uniform(0.25, 0.7)
                base[8] = rng.uniform(40.0, 140.0)
                base[9] = rng.choice([0.0, 1.0])
                base[10] = rng.choice([1.0, 2.5, 4.0])
                base[11] = rng.choice([0.0, 8.0, 16.0])
                base[12] = rng.choice([0.0, 1.0])
                base[13] = rng.choice([0.0, 1.0])
            elif stage == "MODEL":
                base[0] = rng.uniform(0.2, 0.55)
                base[5] = rng.uniform(1.1, 1.75)
                base[6] = rng.uniform(0.5, 2.0)
            elif stage == "RUNTIME":
                base[1] = rng.uniform(80.0, 300.0)
                base[2] = rng.choice([0.0, 1.0])
                base[3] = rng.choice([0.0, 1.0])
                base[4] = rng.choice([0.0, 1.0])
            X.append(base + rng.normal(0, 0.02, size=base.shape).astype(np.float32))
            y.append(stage_idx)

    clf = RandomForestClassifier(n_estimators=60, random_state=42)
    clf.fit(np.stack(X), np.array(y))
    return clf
