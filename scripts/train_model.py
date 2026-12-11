from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database.database import SessionLocal
from app.database.migrations.init_db import init_db
from app.services.dataset_service import ensure_default_dataset
from app.services.training_service import train_activity_cnn


def main() -> None:
    init_db()
    with SessionLocal() as db:
        ds = ensure_default_dataset(db)
        art = train_activity_cnn(db, ds, epochs=8)
        print(
            f"Trained {art.name} {art.version} on {ds.name} | "
            f"train_acc={art.train_accuracy}, val_acc={art.val_accuracy}, "
            f"test_acc={art.test_accuracy}, macro_f1={art.macro_f1}, sha256={art.sha256_hash[:12]}"
        )


if __name__ == "__main__":
    main()
