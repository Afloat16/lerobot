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

import datasets
import pytest
import torch

from lerobot.datasets.io_utils import hf_transform_to_torch
from tests.fixtures.constants import DEFAULT_FPS

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("episodes", [None, [1]])
def test_image_window_decodes_only_returned_frames(tmp_path, lerobot_dataset_factory, monkeypatch, episodes):
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=2,
        total_frames=20,
        camera_features={
            "wrist": {"shape": (24, 32, 3), "names": ["height", "width", "channels"]},
            "front": {"shape": (24, 32, 3), "names": ["height", "width", "channels"]},
        },
        use_videos=False,
        episodes=episodes,
        delta_timestamps={"wrist": [-1 / DEFAULT_FPS, 0.0, 1 / DEFAULT_FPS]},
    )
    reader = dataset.reader
    last = len(dataset) - 1
    indices = [0, 1, 0, last]
    windows = [[0, 0, 1], [0, 1, 2], [0, 0, 1], [last - 1, last, last]]
    raw = reader.hf_dataset[sorted({i for window in windows for i in window})]
    positions = {index: i for i, index in enumerate(sorted({i for window in windows for i in window}))}
    original_decode = datasets.Image.decode_example
    decoded = 0

    def count_decode(self, value, **kwargs):
        nonlocal decoded
        decoded += 1
        return original_decode(self, value, **kwargs)

    monkeypatch.setattr(datasets.Image, "decode_example", count_decode)
    result = dataset.__getitems__(indices)

    # Five unique wrist frames plus the four current front-camera frames.
    assert decoded == 9
    for item, index, window in zip(result, indices, windows, strict=True):
        assert list(item) == [*reader.hf_dataset.column_names, "wrist_is_pad", "task"]
        torch.testing.assert_close(item["front"], raw["front"][positions[index]], rtol=0, atol=0)
        expected = torch.stack([raw["wrist"][positions[i]] for i in window])
        torch.testing.assert_close(item["wrist"], expected, rtol=0, atol=0)
        assert torch.equal(item["index"], raw["index"][positions[index]])
        if episodes:
            assert item["episode_index"].item() == 1
    assert result[0]["wrist_is_pad"].tolist() == [True, False, False]
    assert result[-1]["wrist_is_pad"].tolist() == [False, False, True]


def test_image_window_keeps_custom_dataset_transforms(tmp_path, lerobot_dataset_factory):
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=1,
        total_frames=5,
        use_videos=False,
        delta_timestamps={"laptop": [0.0]},
    )
    reader = dataset.reader
    seen = []

    def transform(batch):
        seen.append(set(batch))
        return hf_transform_to_torch(batch)

    reader.hf_dataset.set_transform(transform)
    result = dataset[2]

    assert "laptop" in seen[0]
    assert result["laptop"].shape[0] == 1
    assert result["index"].item() == 2


def test_image_window_keeps_restricted_format_columns(tmp_path, lerobot_dataset_factory):
    dataset = lerobot_dataset_factory(
        root=tmp_path / "ds",
        total_episodes=1,
        total_frames=5,
        use_videos=False,
        delta_timestamps={"laptop": [0.0]},
    )
    reader = dataset.reader
    columns = [key for key in reader.hf_dataset.column_names if key != "action"]
    reader.hf_dataset.set_transform(hf_transform_to_torch, columns=columns)
    expected_keys = [*reader.hf_dataset[[2]], "laptop_is_pad", "task"]

    result = dataset[2]

    assert list(result) == expected_keys
    assert "action" not in result
    assert result["laptop"].shape[0] == 1
