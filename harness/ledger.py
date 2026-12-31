"""Transactional trial records. Completed trials can be replayed after an interruption."""

import json
import os
import time
from pathlib import Path

import numpy as np

from .common import append, digest
from .metrics import summary


class Registry:
    def __init__(self, folder, manifest):
        self.folder = Path(folder)
        self.path = self.folder / "experiments.jsonl"
        (self.folder / "returns").mkdir(exist_ok=True)
        self.manifest = manifest
        self.done = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                record = json.loads(line)
                if record["status"] == "succeeded":
                    self.done[record["id"]] = record

    def evaluate(self, metadata, calculate):
        item = dict(
            run_id=self.folder.name,
            seed=self.manifest["seed"],
            release=self.manifest["release"],
            data=self.manifest["data"],
            **metadata,
        )
        key = digest(item)[:24]
        item["id"] = key
        dest = self.folder / "returns" / (key + ".npz")
        if key in self.done and dest.exists():
            with np.load(dest) as cached:
                return self.done[key], cached["returns"]
        append(self.path, dict(item, status="started", at=time.time()))
        try:
            path = calculate()
            stats = summary(path)
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, returns=path.returns, positions=path.positions)
            os.replace(tmp, dest)
            record = dict(item, **stats, status="succeeded", trace=digest(path.positions.tobytes()))
            append(self.path, record)
            self.done[key] = record
            return record, path.returns
        except Exception as e:
            append(self.path, dict(item, status="failed", reason=type(e).__name__))
            raise


def trial_count(root):
    """Repeated evaluations of an identical configuration count once across runs."""
    attempts = set()
    for path in root.glob("runs/*/experiments.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["status"] == "started":
                attempts.add(digest([row["release"], row["rule"], row["params"]]))
    return len(attempts)
