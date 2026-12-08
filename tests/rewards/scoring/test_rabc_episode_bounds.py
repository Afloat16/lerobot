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

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets import LeRobotDataset, add_scores
from lerobot.rewards.sarm.rabc import RABCWeights

pytestmark = pytest.mark.dataset


@pytest.fixture
def dataset(tmp_path: Path) -> LeRobotDataset:
    dataset = LeRobotDataset.create(
        "test/rabc",
        fps=10,
        features={"state": {"dtype": "float32", "shape": (1,), "names": None}},
        root=tmp_path / "dataset",
    )
    for length in (4, 6):
        for index in range(length):
            dataset.add_frame({"state": np.asarray([index], dtype=np.float32), "task": "test task"})
        dataset.save_episode()
    dataset.finalize()
    return dataset


def make_weighter(
    dataset: LeRobotDataset,
    frames: list[int],
    progress: list[float],
    chunk_size: int,
    episodes: list[int] | None,
) -> RABCWeights:
    add_scores(
        dataset,
        "sparse",
        lambda _: (np.asarray(frames, dtype=np.int64), {"progress": np.asarray(progress)}),
        info={
            "signals": {
                "progress": {"description": "Task progress", "greater_is_better": True, "allow_nan": True}
            }
        },
        episodes=[1],
    )
    view = LeRobotDataset(dataset.repo_id, root=dataset.root, episodes=episodes)
    return RABCWeights(
        view,
        "sparse",
        "progress",
        chunk_size=chunk_size,
        fallback_weight=0.75,
        device=torch.device("cpu"),
    )


@pytest.mark.parametrize("episodes", [None, [1]])
@pytest.mark.parametrize("chunk_size", [2, 5])
@pytest.mark.parametrize("terminal_nan", [False, True])
def test_rabc_missing_terminal_scores_use_fallback(
    dataset: LeRobotDataset, episodes: list[int] | None, chunk_size: int, terminal_nan: bool
) -> None:
    frames = [0, 2, 5] if terminal_nan else [0, 2]
    progress = [0.0, 1.0, np.nan] if terminal_nan else [0.0, 1.0]
    weighter = make_weighter(dataset, frames, progress, chunk_size, episodes)

    weights, _ = weighter.compute_batch_weights({"index": torch.tensor([4, 6, 8, 9])})
    raw_weights = torch.tensor([1.0, 0.75, 0.75, 0.75]) if chunk_size == 2 else torch.full((4,), 0.75)
    expected = raw_weights * 4 / (raw_weights.sum() + weighter.epsilon)
    torch.testing.assert_close(weights, expected)
    assert weighter.delta_mean == (1.0 if chunk_size == 2 else 0.0)
    assert weighter.delta_std == weighter.epsilon
    assert weighter.episode_boundaries == {1: {"start": 4, "end": 10}}


@pytest.mark.parametrize("episodes", [None, [1]])
@pytest.mark.parametrize("chunk_size", [5, 10])
def test_rabc_clamps_to_the_real_scored_terminal_frame(
    dataset: LeRobotDataset, episodes: list[int] | None, chunk_size: int
) -> None:
    weighter = make_weighter(dataset, [0, 2, 5], [0.0, 1.0, 0.5], chunk_size, episodes)

    weights, _ = weighter.compute_batch_weights({"index": torch.tensor([4, 6, 8, 9])})
    std = np.std([0.5, -0.5, 0.0])
    terminal_weight = 2 * std / (4 * std + weighter.epsilon)
    raw_weights = torch.tensor([1.0, 0.0, 0.75, terminal_weight], dtype=torch.float32)
    expected = raw_weights * 4 / (raw_weights.sum() + weighter.epsilon)
    torch.testing.assert_close(weights, expected)
    assert weighter.delta_mean == 0.0
    assert weighter.delta_std == pytest.approx(std)
