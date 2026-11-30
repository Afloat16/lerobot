# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Measure public image-dataset reads, excluding dataset creation and loading.

Create a reproducible, local two-camera dataset once:
    uv run python benchmarks/benchmark_image_window_decoding.py /tmp/image-window-data --create

Then use the same data and environment on each source revision:
    uv run python benchmarks/benchmark_image_window_decoding.py /tmp/image-window-data --cpu 0

The benchmark includes the actual PNG decode, tensor conversion, window assembly
and DataLoader collation. Hashes cover every returned field. No network is used.
"""

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lerobot.datasets import LeRobotDataset

CAMERAS = ("observation.images.front", "observation.images.wrist")


def create_dataset(root: Path) -> None:
    """Record two episodes with seeded RGB images and 8-dimensional actions."""
    features = {
        key: {"dtype": "image", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
        for key in CAMERAS
    }
    for key in ("observation.state", "action"):
        features[key] = {"dtype": "float32", "shape": (8,), "names": None}
    dataset = LeRobotDataset.create(
        "benchmark/image-window-decoding", root=root, fps=30, features=features, use_videos=False
    )
    rng = np.random.default_rng(20261130)
    for _ in range(2):
        for _ in range(32):
            frame = {key: rng.integers(0, 256, (480, 640, 3), dtype=np.uint8) for key in CAMERAS}
            frame.update(
                {key: rng.standard_normal(8).astype(np.float32) for key in ("observation.state", "action")}
            )
            frame["task"] = "pick and place"
            dataset.add_frame(frame)
        dataset.save_episode()
    dataset.finalize()


def output_digest(value) -> str:
    """Hash complete public outputs, including tensor shape, dtype, and bytes."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            digest.update(str((str(item.dtype), tuple(item.shape))).encode())
            digest.update(item.contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                digest.update(key.encode())
                visit(item[key])
        elif isinstance(item, list | tuple):
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def main() -> None:
    """Print all per-workload CPU and wall timings as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("repeats must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    torch.set_num_threads(1)
    if args.create:
        create_dataset(args.root)
        return

    results = []
    for window in (None, [0.0], [-1 / 30, 0.0, 1 / 30]):
        deltas = dict.fromkeys(CAMERAS, window) if window is not None else None
        dataset = LeRobotDataset("benchmark/image-window-decoding", root=args.root, delta_timestamps=deltas)
        for batch_size in (1, 8):
            indices = [0, 31, 32, 63, 1, 33, 0, 48][:batch_size]
            loader = DataLoader(dataset, batch_size=batch_size, sampler=indices, num_workers=0)
            for _ in range(2):
                batch = next(iter(loader))
            runs = []
            hashes = set()
            for _ in range(args.repeats):
                gc.collect()
                wall_start, cpu_start = time.perf_counter(), time.process_time()
                batch = next(iter(loader))
                runs.append(
                    {
                        "wall_seconds": time.perf_counter() - wall_start,
                        "cpu_seconds": time.process_time() - cpu_start,
                    }
                )
                hashes.add(output_digest(batch))
            if len(hashes) != 1:
                raise RuntimeError("Repeated public reads produced different results")
            results.append(
                {"window": window, "batch_size": batch_size, "runs": runs, "output_sha256": hashes.pop()}
            )
    print(json.dumps({"shape": [480, 640, 3], "cameras": list(CAMERAS), "threads": 1, "results": results}))


if __name__ == "__main__":
    main()
