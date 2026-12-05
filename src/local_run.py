import csv
import os
import re
from datetime import datetime
from pathlib import Path


class LocalRun:
    def __init__(self):
        self.log_dir = Path(
            os.environ.get(
                "MEDICINEAI_LOG_DIR",
                "classification_results/local_tracking"
            )
        )
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "training_logs.csv"

    def _write(self, event_type, name, value):
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(),
                event_type,
                name,
                repr(value)
            ])

    def tag(self, name, value):
        self._write("tag", name, value)

    def log(self, name, value):
        self._write("metric", name, value)

    def log_image(self, name, plot):
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        image_path = self.log_dir / f"{safe_name}.png"
        plot.savefig(image_path, bbox_inches="tight")
        plot.close()
        self._write("image", name, str(image_path))
