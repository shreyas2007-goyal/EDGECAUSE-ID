from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from app.core.security import sha256_bytes
from app.database.models import ModelArtifact
from app.services.dataset_service import ACTIVITY_LABELS
from app.services.training_service import get_device
from models.activity_cnn import load_verified_checkpoint


def array_hash(arr: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(arr, dtype=np.float32).tobytes())


def run_four_stage_pipeline(
    raw_signal: np.ndarray,
    model_artifact: ModelArtifact,
    fault_spec: Optional[dict[str, Any]] = None,
    observability_level: str = "L3",
) -> dict[str, Any]:
    """
    Executes the 4-stage Edge-AI inference pipeline:
      1. Sensor Acquisition
      2. Data Preprocessing
      3. AI Model Inference
      4. Runtime Execution & Output
    Optionally injects a controlled, reproducible software fault at the specified stage.
    """
    device = get_device()
    model, _ = load_verified_checkpoint(
        Path(model_artifact.checkpoint_path),
        model_artifact.sha256_hash,
        device=device,
    )
    mean = np.array(model_artifact.norm_stats_json["mean"], dtype=np.float32).reshape(6, 1)
    std = np.array(model_artifact.norm_stats_json["std"], dtype=np.float32).reshape(6, 1)

    traces: list[dict[str, Any]] = []
    fault = fault_spec or {}
    f_stage = fault.get("stage", "NONE")
    f_type = fault.get("fault_type", "NONE")
    f_sev = float(fault.get("severity", 0.0))
    f_start = int(fault.get("start_pos", 0))
    f_dur = int(fault.get("duration", 64))
    f_seed = int(fault.get("seed", 42))
    rng = np.random.default_rng(f_seed)

    # ------------------------------------------------------------------
    # STAGE 1: Sensor Acquisition
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    s1_in = np.array(raw_signal, dtype=np.float32, copy=True)
    s1_out = np.array(s1_in, dtype=np.float32, copy=True)
    s1_status = "OK"

    if f_stage == "SENSOR":
        end = min(s1_out.shape[1], f_start + max(1, f_dur))
        s_pos = max(0, min(f_start, s1_out.shape[1] - 1))
        if f_type == "gaussian_noise":
            s1_out[:, s_pos:end] += rng.normal(0.0, max(0.05, f_sev * 2.5), size=(6, end - s_pos)).astype(np.float32)
        elif f_type == "drift":
            ramp = np.linspace(0.0, f_sev * 4.0, end - s_pos, dtype=np.float32)
            s1_out[:, s_pos:end] += ramp
        elif f_type == "bias":
            s1_out[:, s_pos:end] += f_sev * 3.0
        elif f_type == "stuck_sensor":
            s1_out[0, s_pos:end] = s1_out[0, s_pos]
        elif f_type == "channel_zero":
            s1_out[0, :] = 0.0
        elif f_type == "dropout":
            s1_out[:, s_pos:end] = 0.0
        elif f_type == "spikes":
            spike_idx = rng.choice(np.arange(s_pos, end), size=max(1, (end - s_pos) // 8), replace=False)
            s1_out[:, spike_idx] += rng.choice([-1.0, 1.0], size=(6, len(spike_idx))).astype(np.float32) * (f_sev * 8.0)
        elif f_type == "missing_intervals":
            s1_out[:, s_pos:end] = 0.0
        s1_status = "FAULT_INJECTED"

    s1_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    traces.append({
        "stage_order": 1,
        "stage_name": "SENSOR_ACQUISITION",
        "input_shape": str(list(s1_in.shape)),
        "output_shape": str(list(s1_out.shape)),
        "data_hash": array_hash(s1_out),
        "duration_ms": s1_ms,
        "status": s1_status,
        "config": {"sampling_rate_hz": 50, "channels": 6},
        "telemetry": {
            "mean": np.round(s1_out.mean(axis=1), 4).tolist(),
            "std": np.round(s1_out.std(axis=1), 4).tolist(),
            "zero_fraction": round(float((np.abs(s1_out) < 1e-7).mean()), 4),
            "ch0_zero_fraction": round(float((np.abs(s1_out[0]) < 1e-7).mean()), 4),
        },
    })

    # ------------------------------------------------------------------
    # STAGE 2: Data Preprocessing
    # ------------------------------------------------------------------
    t1 = time.perf_counter()
    used_mean = mean.copy()
    used_std = std.copy()
    s2_status = "OK"
    s2_config: dict[str, Any] = {"norm_mode": "train_zscore", "scale_factor": 1.0, "channel_order": [0, 1, 2, 3, 4, 5], "window_shift": 0}

    s2_work = s1_out.copy()
    if f_stage == "PREPROCESSING":
        if f_type == "incorrect_normalization":
            used_mean = used_mean + f_sev * 2.5
            used_std = used_std * (1.0 + f_sev * 3.0)
            s2_config["norm_mode"] = "corrupted_stats"
        elif f_type == "scale_mismatch":
            factor = 1.0 + f_sev * 5.0
            s2_work = s2_work * factor
            s2_config["scale_factor"] = round(factor, 3)
        elif f_type == "channel_permutation":
            perm = [3, 4, 5, 0, 1, 2]
            s2_work = s2_work[perm, :]
            s2_config["channel_order"] = perm
        elif f_type == "window_shift":
            shift = max(4, int(f_sev * 32))
            s2_work = np.roll(s2_work, shift=shift, axis=1)
            s2_config["window_shift"] = shift
        elif f_type == "transformation_mismatch":
            s2_work = np.abs(s2_work)
            s2_config["norm_mode"] = "abs_rectified"
        elif f_type == "channel_zero":
            # Matched-fault Scenario B: zero channel 0 during preprocessing (post-sensor)
            s2_work[0, :] = 0.0
            s2_config["channel_mask"] = [0, 1, 1, 1, 1, 1]
        s2_status = "FAULT_INJECTED"

    # Apply normalization (if channel_zero matched fault, ensure exact equivalence with sensor channel_zero)
    if f_type == "channel_zero" and f_stage in {"SENSOR", "PREPROCESSING"}:
        s2_out = (s2_work - used_mean) / used_std
        s2_out[0, :] = 0.0
    else:
        s2_out = (s2_work - used_mean) / used_std

    s2_ms = round((time.perf_counter() - t1) * 1000.0, 3)
    traces.append({
        "stage_order": 2,
        "stage_name": "DATA_PREPROCESSING",
        "input_shape": str(list(s1_out.shape)),
        "output_shape": str(list(s2_out.shape)),
        "data_hash": array_hash(s2_out),
        "duration_ms": s2_ms,
        "status": s2_status,
        "config": s2_config,
        "telemetry": {
            "mean": np.round(s2_out.mean(axis=1), 4).tolist(),
            "std": np.round(s2_out.std(axis=1), 4).tolist(),
            "ch0_zero_fraction": round(float((np.abs(s2_out[0]) < 1e-7).mean()), 4),
            "l2_norm": round(float(np.linalg.norm(s2_out)), 4),
        },
    })

    # ------------------------------------------------------------------
    # STAGE 3: AI Model Inference
    # ------------------------------------------------------------------
    t2 = time.perf_counter()
    s3_status = "OK"
    s3_config = {"architecture": model_artifact.architecture, "version": model_artifact.version, "checkpoint_sha256": model_artifact.sha256_hash[:12]}
    infer_model = model

    if f_stage == "MODEL":
        infer_model = copy.deepcopy(model)
        with torch.no_grad():
            if f_type in {"weight_perturbation", "checkpoint_mismatch"}:
                for p in infer_model.parameters():
                    p.add_(torch.randn_like(p) * max(0.05, f_sev * 0.8))
        s3_status = "FAULT_INJECTED"

    tensor_in = torch.from_numpy(s2_out[np.newaxis, :, :]).to(device)
    with torch.no_grad():
        logits_t = infer_model(tensor_in)
        if f_stage == "MODEL" and f_type == "activation_perturbation":
            logits_t = logits_t + torch.randn_like(logits_t) * max(0.5, f_sev * 5.0)
        elif f_stage == "MODEL" and f_type == "numerical_corruption":
            logits_t = -logits_t
        probs_t = torch.softmax(logits_t, dim=1)

    logits = logits_t.squeeze(0).cpu().numpy().tolist()
    probs = probs_t.squeeze(0).cpu().numpy().tolist()
    pred_idx = int(np.argmax(probs))
    pred_label = ACTIVITY_LABELS[pred_idx + 1]
    confidence = float(probs[pred_idx])
    s3_ms = round((time.perf_counter() - t2) * 1000.0, 3)

    traces.append({
        "stage_order": 3,
        "stage_name": "AI_MODEL_INFERENCE",
        "input_shape": str(list(tensor_in.shape)),
        "output_shape": "[1, 6]",
        "data_hash": array_hash(np.array(logits, dtype=np.float32)),
        "duration_ms": s3_ms,
        "status": s3_status,
        "config": s3_config,
        "telemetry": {
            "logits": [round(x, 4) for x in logits],
            "probabilities": [round(x, 4) for x in probs],
            "entropy": round(float(-sum(p * np.log(max(p, 1e-12)) for p in probs)), 4),
            "predicted_label": pred_label,
            "confidence": round(confidence, 4),
        },
    })

    # ------------------------------------------------------------------
    # STAGE 4: Runtime Execution & Output
    # ------------------------------------------------------------------
    t3 = time.perf_counter()
    s4_status = "OK"
    s4_config = {"sequence_id": int(f_seed * 10 + 1), "fresh": True, "skipped": False}
    final_label = pred_label
    final_conf = confidence
    extra_delay_ms = 0.0

    if f_stage == "RUNTIME":
        if f_type == "artificial_delay":
            extra_delay_ms = round(50.0 + f_sev * 250.0, 2)
        elif f_type == "stale_output":
            s4_config["fresh"] = False
            final_label = ACTIVITY_LABELS[((pred_idx + 2) % 6) + 1]
        elif f_type == "skipped_inference":
            s4_config["skipped"] = True
            final_label = "SKIPPED_NO_OUTPUT"
            final_conf = 0.0
        elif f_type == "missing_output":
            final_label = "MISSING_OUTPUT"
            final_conf = 0.0
        elif f_type == "sequence_mismatch":
            s4_config["sequence_id"] = -1
        s4_status = "FAULT_INJECTED"

    s4_ms = round((time.perf_counter() - t3) * 1000.0 + extra_delay_ms, 3)
    traces.append({
        "stage_order": 4,
        "stage_name": "RUNTIME_OUTPUT",
        "input_shape": "[1, 6]",
        "output_shape": "[1]",
        "data_hash": sha256_bytes(f"{final_label}:{final_conf:.4f}:{s4_config['sequence_id']}".encode()),
        "duration_ms": s4_ms,
        "status": s4_status,
        "config": s4_config,
        "telemetry": {
            "final_label": final_label,
            "confidence": round(final_conf, 4),
            "latency_ms": s4_ms,
            "fresh": s4_config["fresh"],
            "skipped": s4_config["skipped"],
            "sequence_id": s4_config["sequence_id"],
        },
    })

    return {
        "predicted_label": final_label,
        "confidence": round(final_conf, 4),
        "logits": [round(x, 4) for x in logits],
        "probabilities": [round(x, 4) for x in probs],
        "input_hash": array_hash(s1_in),
        "model_input_hash": array_hash(s2_out),
        "output_hash": traces[-1]["data_hash"],
        "total_latency_ms": round(s1_ms + s2_ms + s3_ms + s4_ms, 3),
        "raw_signal": s1_in,
        "sensor_output": s1_out,
        "preprocessed_output": s2_out,
        "traces": traces,
        "observability_level": observability_level,
    }
