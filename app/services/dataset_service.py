from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import safe_resolve_path
from app.database.models import DatasetRecord

HAPT_SOURCE_URL = (
    "https://archive.ics.uci.edu/dataset/341/"
    "smartphone+based+recognition+of+human+activities+and+postural+transitions"
)
HAPT_LICENSE = "UCI Machine Learning Repository / Reyes-Ortiz et al. (2016) — Academic & Research Use"

ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING",
}

CHANNEL_NAMES = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]


def _partition_subject(subject_id: int, all_subjects: list[int]) -> str:
    idx = all_subjects.index(subject_id)
    n = len(all_subjects)
    if n < 3:
        return "train"
    train_cut = max(1, int(round(n * 0.65)))
    val_cut = max(train_cut + 1, int(round(n * 0.80)))
    if idx < train_cut:
        return "train"
    if idx < val_cut:
        return "val"
    return "test"


def generate_benchmark_imu_dataset(
    window_size: int = 128,
    overlap_ratio: float = 0.5,
    sampling_rate_hz: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Deterministic 6-axis IMU dataset when the external UCI HAPT archive is not yet downloaded.
    Clearly flagged as is_synthetic_fallback=True in dataset metadata.
    """
    rng = np.random.default_rng(seed)
    subjects = list(range(1, 13))
    t = np.linspace(0, window_size / sampling_rate_hz, window_size, dtype=np.float32)

    X_list, y_list, subj_list, split_list, sample_ids = [], [], [], [], []
    counter = 1
    for sid in subjects:
        split = _partition_subject(sid, subjects)
        subj_bias = rng.normal(0, 0.03, size=(6, 1)).astype(np.float32)
        for act_id in range(1, 7):
            for _ in range(4):
                sig = np.zeros((6, window_size), dtype=np.float32)
                if act_id == 1:  # WALKING
                    sig[0] = 0.8 * np.sin(2 * np.pi * 1.9 * t) + 0.2 * np.cos(2 * np.pi * 3.8 * t)
                    sig[1] = 0.5 * np.cos(2 * np.pi * 1.9 * t)
                    sig[2] = 1.0 + 0.3 * np.sin(2 * np.pi * 3.8 * t)
                    sig[3] = 0.6 * np.sin(2 * np.pi * 1.9 * t + 0.4)
                    sig[4] = 0.4 * np.cos(2 * np.pi * 1.9 * t)
                    sig[5] = 0.3 * np.sin(2 * np.pi * 1.9 * t)
                elif act_id == 2:  # WALKING_UPSTAIRS
                    sig[0] = 1.0 * np.sin(2 * np.pi * 2.2 * t) + 0.25
                    sig[1] = 0.7 * np.sin(2 * np.pi * 2.2 * t + 0.8)
                    sig[2] = 1.1 + 0.45 * np.cos(2 * np.pi * 4.4 * t)
                    sig[3] = 0.85 * np.sin(2 * np.pi * 2.2 * t)
                    sig[4] = 0.55 * np.cos(2 * np.pi * 2.2 * t)
                    sig[5] = 0.4 * np.sin(2 * np.pi * 4.4 * t)
                elif act_id == 3:  # WALKING_DOWNSTAIRS
                    sig[0] = 1.2 * np.sin(2 * np.pi * 2.6 * t) - 0.2
                    sig[1] = 0.8 * np.cos(2 * np.pi * 2.6 * t)
                    sig[2] = 0.9 + 0.6 * np.sin(2 * np.pi * 5.2 * t)
                    sig[3] = 1.0 * np.cos(2 * np.pi * 2.6 * t)
                    sig[4] = 0.7 * np.sin(2 * np.pi * 2.6 * t)
                    sig[5] = 0.5 * np.cos(2 * np.pi * 5.2 * t)
                elif act_id == 4:  # SITTING
                    sig[0] = 0.15 + 0.04 * np.sin(2 * np.pi * 0.4 * t)
                    sig[1] = -0.25 + 0.03 * np.cos(2 * np.pi * 0.4 * t)
                    sig[2] = 0.94 + 0.03 * np.sin(2 * np.pi * 0.3 * t)
                    sig[3:6] = 0.03 * rng.normal(size=(3, window_size))
                elif act_id == 5:  # STANDING
                    sig[0] = -0.05 + 0.03 * np.sin(2 * np.pi * 0.5 * t)
                    sig[1] = 0.08 + 0.03 * np.cos(2 * np.pi * 0.5 * t)
                    sig[2] = 0.99 + 0.02 * np.sin(2 * np.pi * 0.5 * t)
                    sig[3:6] = 0.02 * rng.normal(size=(3, window_size))
                else:  # LAYING
                    sig[0] = 0.92 + 0.03 * np.sin(2 * np.pi * 0.25 * t)
                    sig[1] = 0.12 + 0.02 * np.cos(2 * np.pi * 0.25 * t)
                    sig[2] = 0.15 + 0.03 * np.sin(2 * np.pi * 0.25 * t)
                    sig[3:6] = 0.02 * rng.normal(size=(3, window_size))

                sig = sig + subj_bias + rng.normal(0, 0.05, size=sig.shape).astype(np.float32)
                X_list.append(sig)
                y_list.append(act_id - 1)
                subj_list.append(sid)
                split_list.append(split)
                sample_ids.append(f"SIM_S{sid:02d}_{counter:04d}")
                counter += 1

    return {
        "X": np.stack(X_list, axis=0),
        "y": np.array(y_list, dtype=np.int64),
        "subjects": np.array(subj_list, dtype=np.int64),
        "splits": np.array(split_list),
        "sample_ids": np.array(sample_ids),
        "is_synthetic_fallback": True,
    }


def parse_hapt_zip(
    zip_path: Path,
    window_size: int = 128,
    overlap_ratio: float = 0.5,
    max_windows_per_file: int = 40,
) -> dict[str, Any]:
    """Parse real UCI HAPT RawData/acc_expXX_userYY.txt + gyro_expXX_userYY.txt + labels.txt."""
    step = max(1, int(round(window_size * (1.0 - overlap_ratio))))
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        labels_member = next((n for n in names if n.endswith("RawData/labels.txt") or n == "labels.txt"), None)
        if not labels_member:
            raise ValueError("Invalid HAPT archive: RawData/labels.txt not found.")

        labels_raw = np.loadtxt(zf.open(labels_member), dtype=np.int64)
        if labels_raw.ndim == 1:
            labels_raw = labels_raw.reshape(1, -1)

        acc_files = {}
        gyro_files = {}
        for n in names:
            m_acc = re.search(r"acc_exp(\d+)_user(\d+)\.txt$", n)
            if m_acc:
                acc_files[(int(m_acc.group(1)), int(m_acc.group(2)))] = n
            m_gyr = re.search(r"gyro_exp(\d+)_user(\d+)\.txt$", n)
            if m_gyr:
                gyro_files[(int(m_gyr.group(1)), int(m_gyr.group(2)))] = n

        all_subjects = sorted({int(row[1]) for row in labels_raw})
        X_list, y_list, subj_list, split_list, sample_ids = [], [], [], [], []
        counter = 1

        by_pair: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
        for row in labels_raw:
            exp_id, user_id, act_id, start_i, end_i = map(int, row[:5])
            if act_id not in ACTIVITY_LABELS:
                continue
            by_pair.setdefault((exp_id, user_id), []).append((act_id, start_i, end_i))

        for (exp_id, user_id), segs in sorted(by_pair.items()):
            if (exp_id, user_id) not in acc_files or (exp_id, user_id) not in gyro_files:
                continue
            acc = np.loadtxt(zf.open(acc_files[(exp_id, user_id)]), dtype=np.float32)
            gyr = np.loadtxt(zf.open(gyro_files[(exp_id, user_id)]), dtype=np.float32)
            n_rows = min(len(acc), len(gyr))
            six_axis = np.concatenate([acc[:n_rows], gyr[:n_rows]], axis=1)  # (N, 6)
            split = _partition_subject(user_id, all_subjects)
            added_here = 0

            for act_id, start_i, end_i in segs:
                s_idx = max(0, start_i - 1)
                e_idx = min(n_rows, end_i)
                pos = s_idx
                while pos + window_size <= e_idx and added_here < max_windows_per_file:
                    win = six_axis[pos : pos + window_size].T  # (6, window_size)
                    if not np.isnan(win).any():
                        X_list.append(win)
                        y_list.append(act_id - 1)
                        subj_list.append(user_id)
                        split_list.append(split)
                        sample_ids.append(f"HAPT_E{exp_id:02d}_S{user_id:02d}_{counter:05d}")
                        counter += 1
                        added_here += 1
                    pos += step

        if not X_list:
            raise ValueError("No valid 6-axis activity windows extracted from HAPT archive.")

    return {
        "X": np.stack(X_list, axis=0),
        "y": np.array(y_list, dtype=np.int64),
        "subjects": np.array(subj_list, dtype=np.int64),
        "splits": np.array(split_list),
        "sample_ids": np.array(sample_ids),
        "is_synthetic_fallback": False,
    }


def save_processed_dataset(
    db: Session,
    name: str,
    bundle: dict[str, Any],
    window_size: int = 128,
    overlap_ratio: float = 0.5,
    sampling_rate_hz: int = 50,
) -> DatasetRecord:
    settings = get_settings()
    processed_dir = settings.data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = safe_resolve_path(processed_dir, f"{name}.npz")

    X = bundle["X"]
    y = bundle["y"]
    subjects = bundle["subjects"]
    splits = bundle["splits"]
    sample_ids = bundle["sample_ids"]

    np.savez_compressed(
        out_path,
        X=X,
        y=y,
        subjects=subjects,
        splits=splits,
        sample_ids=sample_ids,
    )

    missing_count = int(np.isnan(X).sum())
    split_counts = {sp: int((splits == sp).sum()) for sp in ("train", "val", "test")}
    class_counts = {ACTIVITY_LABELS[i + 1]: int((y == i).sum()) for i in range(6)}
    channel_stats = {
        CHANNEL_NAMES[c]: {
            "mean": round(float(X[:, c, :].mean()), 4),
            "std": round(float(X[:, c, :].std()), 4),
            "min": round(float(X[:, c, :].min()), 4),
            "max": round(float(X[:, c, :].max()), 4),
        }
        for c in range(6)
    }

    meta = {
        "split_counts": split_counts,
        "class_counts": class_counts,
        "missing_values": missing_count,
        "channel_names": CHANNEL_NAMES,
        "channel_stats": channel_stats,
        "activity_labels": ACTIVITY_LABELS,
    }

    rec = db.query(DatasetRecord).filter(DatasetRecord.name == name).first()
    if not rec:
        rec = DatasetRecord(
            name=name,
            source_url=HAPT_SOURCE_URL,
            license_info=HAPT_LICENSE,
            storage_path=str(out_path),
            num_samples=int(len(X)),
            num_subjects=int(len(np.unique(subjects))),
            num_channels=6,
            window_size=window_size,
            overlap_ratio=overlap_ratio,
            sampling_rate_hz=sampling_rate_hz,
            is_synthetic_fallback=bool(bundle.get("is_synthetic_fallback", False)),
            metadata_json=meta,
        )
        db.add(rec)
    else:
        rec.storage_path = str(out_path)
        rec.num_samples = int(len(X))
        rec.num_subjects = int(len(np.unique(subjects)))
        rec.window_size = window_size
        rec.overlap_ratio = overlap_ratio
        rec.is_synthetic_fallback = bool(bundle.get("is_synthetic_fallback", False))
        rec.metadata_json = meta

    db.commit()
    db.refresh(rec)
    return rec


def load_dataset_arrays(dataset: DatasetRecord) -> dict[str, np.ndarray]:
    data = np.load(dataset.storage_path, allow_pickle=False)
    return {
        "X": data["X"],
        "y": data["y"],
        "subjects": data["subjects"],
        "splits": data["splits"],
        "sample_ids": data["sample_ids"],
    }


def get_sample_by_id(dataset: DatasetRecord, sample_id: str) -> Optional[dict[str, Any]]:
    arrs = load_dataset_arrays(dataset)
    matches = np.where(arrs["sample_ids"] == sample_id)[0]
    if len(matches) == 0:
        return None
    idx = int(matches[0])
    label_idx = int(arrs["y"][idx])
    return {
        "sample_id": str(arrs["sample_ids"][idx]),
        "subject_id": int(arrs["subjects"][idx]),
        "split": str(arrs["splits"][idx]),
        "label_idx": label_idx,
        "label_name": ACTIVITY_LABELS[label_idx + 1],
        "signal": arrs["X"][idx],  # (6, W)
    }


def ensure_default_dataset(db: Session) -> DatasetRecord:
    rec = db.query(DatasetRecord).order_by(DatasetRecord.id.asc()).first()
    if rec:
        return rec
    raw_zip = get_settings().data_dir / "raw" / "HAPT Data Set.zip"
    if raw_zip.exists():
        bundle = parse_hapt_zip(raw_zip)
        return save_processed_dataset(db, "UCI_HAPT", bundle)
    bundle = generate_benchmark_imu_dataset()
    return save_processed_dataset(db, "UCI_HAPT_SIM_BENCHMARK", bundle)
