from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.database.database import SessionLocal
from app.database.migrations.init_db import init_db
from app.services.dataset_service import (
    generate_benchmark_imu_dataset,
    parse_hapt_zip,
    save_processed_dataset,
)

UCI_HAPT_ZIP_URL = "https://archive.ics.uci.edu/static/public/341/smartphone+based+recognition+of+human+activities+and+postural+transitions.zip"


def main() -> None:
    init_db()
    settings = get_settings()
    raw_dir = settings.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "HAPT Data Set.zip"

    if not zip_path.exists():
        print(f"Downloading UCI HAPT archive from {UCI_HAPT_ZIP_URL} ...")
        try:
            urllib.request.urlretrieve(UCI_HAPT_ZIP_URL, zip_path)
            print(f"Downloaded to {zip_path}")
        except Exception as exc:
            print(f"Download unavailable ({exc}). Generating offline benchmark dataset instead.")

    with SessionLocal() as db:
        if zip_path.exists():
            bundle = parse_hapt_zip(zip_path)
            rec = save_processed_dataset(db, "UCI_HAPT", bundle)
            print(f"Imported UCI_HAPT: {rec.num_samples} windows, {rec.num_subjects} subjects.")
        else:
            bundle = generate_benchmark_imu_dataset()
            rec = save_processed_dataset(db, "UCI_HAPT_SIM_BENCHMARK", bundle)
            print(f"Saved offline benchmark dataset '{rec.name}': {rec.num_samples} windows.")


if __name__ == "__main__":
    main()
