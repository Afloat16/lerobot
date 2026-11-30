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

"""Benchmark public MultiLeRobotDataset DataLoader reads without network or recording time.

Create local numeric datasets once with --create, then run the same fixture on each
revision. Every workload includes DataLoader collation; output hashes cover all batches.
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
from lerobot.datasets.multi_dataset import MultiLeRobotDataset

REPO_IDS = ["benchmark/first", "benchmark/second"]


def create_dataset(root):
    rng = np.random.default_rng(20261130)
    for repo_id in REPO_IDS:
        features = {
            key: {"dtype": "float32", "shape": (14,), "names": None}
            for key in ("observation.state", "action")
        }
        dataset = LeRobotDataset.create(
            repo_id, root=root / repo_id, fps=30, features=features, use_videos=False
        )
        for _ in range(2):
            for _ in range(512):
                frame = {key: rng.standard_normal(14).astype(np.float32) for key in features}
                frame["task"] = "pick and place"
                dataset.add_frame(frame)
            dataset.save_episode()
        dataset.finalize()


def output_digest(batches):
    digest = hashlib.sha256()
    for batch in batches:
        for key, value in batch.items():
            digest.update(key.encode())
            if isinstance(value, torch.Tensor):
                digest.update(str((value.dtype, tuple(value.shape))).encode())
                digest.update(value.contiguous().numpy().tobytes())
            else:
                digest.update(repr(value).encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--create", action="store_true")
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    torch.set_num_threads(1)
    if args.create:
        create_dataset(args.root)
        return
    patterns = {
        "contiguous": list(range(2048)),
        "runs_of_eight": [
            i + d * 1024 for start in range(0, 1024, 8) for d in (0, 1) for i in range(start, start + 8)
        ],
        "alternating": [i + d * 1024 for i in range(1024) for d in (0, 1)],
    }
    results = []
    for deltas in (None, {"action": [i / 30 for i in range(-4, 5)]}):
        dataset = MultiLeRobotDataset(
            REPO_IDS, root=args.root, delta_timestamps=deltas, download_videos=False
        )
        for pattern, indices in patterns.items():
            loader = DataLoader(dataset, batch_size=64, sampler=indices, num_workers=0)
            for _ in range(2):
                list(loader)
            runs, hashes = [], set()
            for _ in range(args.repeats):
                gc.collect()
                start_wall, start_cpu = time.perf_counter(), time.process_time()
                batches = list(loader)
                runs.append(
                    {
                        "wall_seconds": time.perf_counter() - start_wall,
                        "cpu_seconds": time.process_time() - start_cpu,
                    }
                )
                hashes.add(output_digest(batches))
            if len(hashes) != 1:
                raise RuntimeError("Repeated reads returned different outputs")
            results.append(
                {
                    "pattern": pattern,
                    "action_window": 9 if deltas else None,
                    "runs": runs,
                    "output_sha256": hashes.pop(),
                }
            )
    print(json.dumps({"batch_size": 64, "frames": 2048, "threads": 1, "results": results}))


if __name__ == "__main__":
    main()
