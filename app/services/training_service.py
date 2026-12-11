from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.database.models import DatasetRecord, ModelArtifact
from app.services.dataset_service import load_dataset_arrays
from models.activity_cnn import ActivityCNN1D, save_verified_checkpoint


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_activity_cnn(
    db: Session,
    dataset: DatasetRecord,
    epochs: int = 8,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> ModelArtifact:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()

    arrs = load_dataset_arrays(dataset)
    X, y, splits = arrs["X"], arrs["y"], arrs["splits"]

    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"

    X_train, y_train = X[train_mask], y[train_mask]
    X_val = X[val_mask] if val_mask.any() else X_train
    y_val = y[val_mask] if val_mask.any() else y_train
    X_test = X[test_mask] if test_mask.any() else X_val
    y_test = y[test_mask] if test_mask.any() else y_val

    # Compute normalization parameters strictly from training partition
    mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)

    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std
    X_test_n = (X_test - mean) / std

    model = ActivityCNN1D(in_channels=6, num_classes=6).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    train_ds = TensorDataset(torch.from_numpy(X_train_n), torch.from_numpy(y_train))
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(max(1, epochs)):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        tr_pred = model(torch.from_numpy(X_train_n).to(device)).argmax(dim=1).cpu().numpy()
        va_pred = model(torch.from_numpy(X_val_n).to(device)).argmax(dim=1).cpu().numpy()
        te_pred = model(torch.from_numpy(X_test_n).to(device)).argmax(dim=1).cpu().numpy()

    train_acc = float((tr_pred == y_train).mean())
    val_acc = float((va_pred == y_val).mean())
    test_acc = float((te_pred == y_test).mean())
    macro_f1 = float(f1_score(y_test, te_pred, average="macro", zero_division=0))

    version = f"v{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    ckpt_path = get_settings().checkpoints_dir / f"activity_cnn_{version}.pt"
    norm_stats = {
        "mean": mean.reshape(-1).tolist(),
        "std": std.reshape(-1).tolist(),
    }
    sha256 = save_verified_checkpoint(
        model,
        ckpt_path,
        metadata={"dataset": dataset.name, "version": version, "seed": seed},
    )

    db.query(ModelArtifact).update({"is_active": False})
    art = ModelArtifact(
        name="ActivityCNN1D",
        version=version,
        architecture="ActivityCNN1D",
        dataset_name=dataset.name,
        checkpoint_path=str(ckpt_path),
        sha256_hash=sha256,
        num_classes=6,
        train_accuracy=round(train_acc, 4),
        val_accuracy=round(val_acc, 4),
        test_accuracy=round(test_acc, 4),
        macro_f1=round(macro_f1, 4),
        norm_stats_json=norm_stats,
        is_active=True,
    )
    db.add(art)
    db.commit()
    db.refresh(art)
    return art


def get_active_model(db: Session) -> Optional[ModelArtifact]:
    return (
        db.query(ModelArtifact)
        .filter(ModelArtifact.is_active.is_(True))
        .order_by(ModelArtifact.id.desc())
        .first()
    )
