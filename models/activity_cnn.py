from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class ActivityCNN1D(nn.Module):
    """Compact 1D CNN for 6-axis IMU activity classification."""

    def __init__(self, in_channels: int = 6, num_classes: int = 6) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        return self.classifier(z)


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_verified_checkpoint(
    model: nn.Module,
    path: Path,
    metadata: dict[str, Any],
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "metadata": metadata,
    }
    torch.save(payload, path)
    return compute_file_sha256(path)


def load_verified_checkpoint(
    path: Path,
    expected_sha256: str,
    device: torch.device,
    in_channels: int = 6,
    num_classes: int = 6,
) -> tuple[ActivityCNN1D, dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    actual = compute_file_sha256(path)
    if actual != expected_sha256:
        raise ValueError("Checkpoint integrity verification failed (SHA-256 mismatch).")
    payload = torch.load(path, map_location=device, weights_only=True)
    model = ActivityCNN1D(in_channels=in_channels, num_classes=num_classes).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("metadata", {})
