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

from pathlib import Path

import datasets
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot.datasets.io_utils import load_episodes, load_nested_dataset
from lerobot.datasets.utils import EPISODES_DIR

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("hf_metadata", [False, True])
def test_load_episodes_projects_stats_before_writing_arrow_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hf_metadata: bool
) -> None:
    """The on-disk Arrow cache holds only the metadata the caller actually needs."""
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    root = tmp_path / "dataset"
    table = pa.table(
        {
            "episode_index": pa.array([0, 1, 2], type=pa.int64()),
            "stats/action/mean": pa.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], type=pa.list_(pa.float32())),
            "tasks": [["pick", "place"], ["pick"], ["place"]],
            "dataset_from_index": [0, 10, 30],
            "dataset_to_index": [10, 30, 60],
            "data/chunk_index": [0, 0, 0],
            "data/file_index": [0, 0, 1],
            "videos/front/from_timestamp": [0.0, 0.5, 1.5],
            "stats/action/count": [[10], [20], [30]],
            "stats_label": ["first", "second", "third"],
        }
    )
    # Creation order differs from the chunk/file order that defines episode ordering.
    for chunk, start, length in [(1, 2, 1), (0, 0, 2)]:
        path = root / EPISODES_DIR / f"chunk-{chunk:03d}" / "file-000.parquet"
        path.parent.mkdir(parents=True)
        shard = table.slice(start, length)
        if hf_metadata:
            datasets.Dataset(shard).to_parquet(path)
        else:
            pq.write_table(shard, path)

    expected = table.select([name for name in table.column_names if not name.startswith("stats/")])
    episodes = load_episodes(root)

    assert episodes.to_dict() == expected.to_pydict()
    assert episodes.features == datasets.Features.from_arrow_schema(expected.schema)
    assert episodes.column_names == expected.column_names
    assert episodes.cache_files
    for cache_file in episodes.cache_files:
        with pa.memory_map(cache_file["filename"], "r") as mapped:
            cached = pa.ipc.open_stream(mapped).read_all()
        assert cached.column_names == expected.column_names
        assert cached.to_pydict() == expected.to_pydict()

    # Callers that explicitly load the complete parquet dataset still receive its stats.
    complete = load_nested_dataset(root / EPISODES_DIR)
    assert complete.to_dict() == table.to_pydict()


def test_load_episodes_without_stats_keeps_every_column(tmp_path: Path) -> None:
    path = tmp_path / EPISODES_DIR / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    table = pa.table({"episode_index": [0, 1], "tasks": [["a"], ["b"]], "length": [5, 8]})
    pq.write_table(table, path)

    episodes = load_episodes(tmp_path)

    assert episodes.to_dict() == table.to_pydict()
    assert episodes.column_names == table.column_names


@pytest.mark.parametrize("create_directory", [False, True])
def test_load_episodes_missing_parquet_keeps_actionable_error(tmp_path: Path, create_directory: bool) -> None:
    directory = tmp_path / EPISODES_DIR
    if create_directory:
        (directory / "chunk-000").mkdir(parents=True)

    with pytest.raises(
        FileNotFoundError, match="Provided directory does not contain any parquet file"
    ) as exc:
        load_episodes(tmp_path)

    assert str(directory) in str(exc.value)
