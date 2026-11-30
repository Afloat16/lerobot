"""Compare both source revisions in the same process to resolve timing variability."""
import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "lerobot-multi-batch/src"))
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.multi_dataset import MultiLeRobotDataset

spec = importlib.util.spec_from_file_location(
    "lerobot.datasets._baseline_multi",
    root / "lerobot-projection-base/src/lerobot/datasets/multi_dataset.py",
)
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
os.sched_setaffinity(0, {6})
torch.set_num_threads(1)
results = []
for window in (None, 9):
    deltas = {"action": [i / 30 for i in range(-4, 5)]} if window else None
    datasets = {
        name: cls(
            ["benchmark/first", "benchmark/second"],
            root=root / "lerobot-multi-benchmark-data",
            delta_timestamps=deltas,
            download_videos=False,
        )
        for name, cls in [("base", baseline.MultiLeRobotDataset), ("after", MultiLeRobotDataset)]
    }
    for pattern in ("alternating", "contiguous"):
        indices = [i + d * 1024 for i in range(1024) for d in (0, 1)] if pattern == "alternating" else list(range(2048))
        loaders = {name: DataLoader(ds, batch_size=64, sampler=indices, num_workers=0) for name, ds in datasets.items()}
        for _ in range(3):
            for loader in loaders.values():
                list(loader)
        measured = {"base": [], "after": []}
        for mode in ["base", "after", "after", "base"] * 4:
            start = time.process_time()
            list(loaders[mode])
            measured[mode].append(time.process_time() - start)
        row = {"action_window": window, "pattern": pattern, "runs_cpu_seconds": measured,
               "medians": {m: statistics.median(v) for m, v in measured.items()}}
        results.append(row)
        print(json.dumps(row), flush=True)
Path(sys.argv[1]).write_text(json.dumps(results, indent=2))
