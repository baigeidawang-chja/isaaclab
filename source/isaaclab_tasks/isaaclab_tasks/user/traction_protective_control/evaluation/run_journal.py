"""Persist complete short chunks before simulator shutdown or native failures."""

import csv
import json
import os
from pathlib import Path


class RunJournal:
    def __init__(self, root: Path, chunk_steps: int = 20):
        self.root = root
        self.chunk_steps = chunk_steps
        self.rows = []
        self.predictions = []
        self.count = 0
        self.chunks = 0
        (root / "chunks").mkdir()

    def append(self, row, prediction):
        self.rows.append(dict(row))
        self.predictions.append(prediction)
        if len(self.rows) >= self.chunk_steps:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        stem = self.root / "chunks" / f"{self.chunks:05d}"
        with stem.with_suffix(".csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
            file.flush()
            os.fsync(file.fileno())
        with stem.with_suffix(".jsonl").open("w") as file:
            for row in self.predictions:
                file.write(json.dumps(row) + "\n")
            file.flush()
            os.fsync(file.fileno())
        self.count += len(self.rows)
        self.chunks += 1
        (self.root / "progress.json").write_text(json.dumps({"persisted_steps": self.count, "chunks": self.chunks}))
        print(f"[JOURNAL] {self.root.name}: {self.count} steps persisted", flush=True)
        self.rows.clear()
        self.predictions.clear()
