from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.database.database import SessionLocal
from app.database.migrations.init_db import init_db
from app.database.models import User
from app.services.dataset_service import ensure_default_dataset
from app.services.identifiability_service import run_instrumentation_ablation
from app.services.training_service import get_active_model, train_activity_cnn


def main() -> None:
    init_db()
    with SessionLocal() as db:
        user = db.query(User).order_by(User.id.asc()).first()
        if not user:
            print("No user found. Run scripts/bootstrap_admin.py first.")
            return
        ds = ensure_default_dataset(db)
        model = get_active_model(db) or train_activity_cnn(db, ds, epochs=6)
        for method in ("RULE_BASED", "RANDOM_FOREST", "INSTRUMENTATION_AWARE"):
            res = run_instrumentation_ablation(db, user, ds, model, method=method, num_samples=4)
            print(f"\n=== {method} ===")
            for lvl in res["levels"]:
                print(lvl)


if __name__ == "__main__":
    main()
