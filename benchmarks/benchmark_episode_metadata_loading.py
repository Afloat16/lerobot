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

"""Measure a cold episode-metadata cache, excluding imports and fixture creation.

Run with the same dependency environment on each revision being compared:
    uv run python benchmarks/benchmark_episode_metadata_loading.py --episodes 4000 --repeats 5

Each repetition uses a fresh Arrow cache; the input parquet may remain in the OS
page cache. Optional --cpu pins the process on platforms supporting CPU affinity.
The JSON result includes every timing, cache size and a digest of the loaded data.
"""

import argparse
import gc
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import datasets
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.io_utils import load_episodes
from lerobot.datasets.utils import EPISODES_DIR


def write_metadata(root: Path, episodes: int) -> Path:
    """Write episode references and per-feature statistics in one parquet shard."""
    rng = np.random.default_rng(20261130)
    indices = np.arange(episodes, dtype=np.int64)
    columns = {
        "episode_index": pa.array(indices),
        "tasks": pa.array([["pick and place"]] * episodes),
        "length": pa.array(np.full(episodes, 50)),
        "dataset_from_index": pa.array(indices * 50),
        "dataset_to_index": pa.array((indices + 1) * 50),
        "data/chunk_index": pa.array(np.zeros(episodes, dtype=np.int64)),
        "data/file_index": pa.array(indices // 100),
    }
    for feature, width in {"action": 32, "observation.state": 48, "front": 3, "wrist": 3}.items():
        mean = rng.random((episodes, width), dtype=np.float32)
        std = rng.random((episodes, width), dtype=np.float32) * 0.1
        stats = {
            "mean": mean,
            "std": std,
            "min": mean - 3 * std,
            "max": mean + 3 * std,
            "q01": mean - 2.3 * std,
            "q10": mean - 1.3 * std,
            "q50": mean,
            "q90": mean + 1.3 * std,
            "q99": mean + 2.3 * std,
        }
        for name, values in stats.items():
            columns[f"stats/{feature}/{name}"] = pa.FixedSizeListArray.from_arrays(
                pa.array(values.reshape(-1)), width
            )
        columns[f"stats/{feature}/count"] = pa.array([[50]] * episodes)
    for camera in ("front", "wrist"):
        columns[f"videos/{camera}/chunk_index"] = pa.array(np.zeros(episodes, dtype=np.int64))
        columns[f"videos/{camera}/file_index"] = pa.array(indices // 100)
        columns[f"videos/{camera}/from_timestamp"] = pa.array((indices % 100) * 2.5)
        columns[f"videos/{camera}/to_timestamp"] = pa.array(((indices % 100) + 1) * 2.5)
    path = root / EPISODES_DIR / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table(columns), path, compression="snappy")
    return path


def main() -> None:
    """Print timings and physical Arrow-cache sizes for the selected revision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=4000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.episodes <= 0 or args.repeats <= 0:
        parser.error("episodes and repeats must be positive")
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})

    original_cache = datasets.config.HF_DATASETS_CACHE
    try:
        with tempfile.TemporaryDirectory(prefix="episode-metadata-benchmark-") as directory:
            root = Path(directory)
            parquet = write_metadata(root, args.episodes)
            results = []
            for repeat in range(args.repeats):
                datasets.config.HF_DATASETS_CACHE = root / f"cache-{repeat}"
                gc.collect()
                wall_start, cpu_start = time.perf_counter(), time.process_time()
                loaded = load_episodes(root)
                cpu_seconds, wall_seconds = time.process_time() - cpu_start, time.perf_counter() - wall_start
                assert len(loaded) == args.episodes
                digest = hashlib.sha256(json.dumps(loaded.to_dict(), sort_keys=True).encode()).hexdigest()
                results.append(
                    {
                        "cpu_seconds": cpu_seconds,
                        "wall_seconds": wall_seconds,
                        "cache_bytes": sum(
                            Path(file["filename"]).stat().st_size for file in loaded.cache_files
                        ),
                        "output_sha256": digest,
                    }
                )
                del loaded
            print(
                json.dumps(
                    {"episodes": args.episodes, "parquet_bytes": parquet.stat().st_size, "runs": results}
                )
            )
    finally:
        datasets.config.HF_DATASETS_CACHE = original_cache


if __name__ == "__main__":
    main()
