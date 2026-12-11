from __future__ import annotations

import numpy as np

from app.services.dataset_service import generate_benchmark_imu_dataset


def test_dataset_subject_split_has_no_leakage():
    bundle = generate_benchmark_imu_dataset(window_size=128, seed=42)
    X, y, subjects, splits, sample_ids = (
        bundle["X"],
        bundle["y"],
        bundle["subjects"],
        bundle["splits"],
        bundle["sample_ids"],
    )
    assert X.ndim == 3 and X.shape[1] == 6 and X.shape[2] == 128
    assert not np.isnan(X).any()
    assert len(np.unique(sample_ids)) == len(sample_ids)

    train_subj = set(subjects[splits == "train"].tolist())
    val_subj = set(subjects[splits == "val"].tolist())
    test_subj = set(subjects[splits == "test"].tolist())
    assert train_subj.isdisjoint(val_subj)
    assert train_subj.isdisjoint(test_subj)
    assert val_subj.isdisjoint(test_subj)
    assert len(np.unique(y)) == 6
