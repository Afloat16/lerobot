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

"""Exercise multi-dataset batching through the real DataLoader and Arrow readers."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from lerobot.datasets import LeRobotDataset
from lerobot.datasets.io_utils import hf_transform_to_torch
from lerobot.datasets.multi_dataset import MultiLeRobotDataset

pytestmark = pytest.mark.dataset


class ScalarReads(Dataset):
    """Expose only the single-item protocol for the behavioral reference."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


@pytest.fixture
def multi_dataset(tmp_path):
    repo_ids = ["test/first", "test/second"]
    for dataset_idx, repo_id in enumerate(repo_ids):
        features = {
            "action": {"dtype": "float32", "shape": (2,), "names": None},
            "image": {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channels"]},
        }
        if dataset_idx == 0:
            features["first_only"] = {"dtype": "float32", "shape": (1,), "names": None}
        dataset = LeRobotDataset.create(
            repo_id, root=tmp_path / repo_id, fps=10, features=features, use_videos=False
        )
        for frame_idx in range(6):
            frame = {
                "action": np.array([dataset_idx, frame_idx], dtype=np.float32),
                "image": np.full((8, 8, 3), dataset_idx * 100 + frame_idx, dtype=np.uint8),
                "task": "move",
            }
            if dataset_idx == 0:
                frame["first_only"] = np.array([frame_idx], dtype=np.float32)
            dataset.add_frame(frame)
        dataset.save_episode()
        dataset.finalize()
    return MultiLeRobotDataset(
        repo_ids, root=tmp_path, delta_timestamps={"action": [-0.1, 0, 0.1]}, download_videos=False
    )


def load_batch(dataset, indices):
    return next(
        iter(
            DataLoader(
                dataset,
                batch_size=len(indices),
                sampler=indices,
                generator=torch.Generator().manual_seed(7),
            )
        )
    )


def assert_same_batch(actual, expected):
    assert list(actual) == list(expected)
    for key in actual:
        if isinstance(actual[key], torch.Tensor):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        else:
            assert actual[key] == expected[key]


def test_multi_dataset_batches_arrow_reads(multi_dataset, monkeypatch):
    """The wrapper must retain the child's reduction of Arrow reads per batch."""
    indices = [0, 5, 0, 6, 11, 6]
    calls = []
    for child in multi_dataset._datasets:
        native_getitem = child.hf_dataset._getitem

        def record_getitem(key, _native=native_getitem, **kwargs):
            calls.append(key)
            return _native(key, **kwargs)

        monkeypatch.setattr(child.hf_dataset, "_getitem", record_getitem)
    expected = load_batch(ScalarReads(multi_dataset), indices)
    scalar_reads = len(calls)
    calls.clear()
    actual = load_batch(multi_dataset, indices)
    assert_same_batch(actual, expected)
    assert len(calls) < scalar_reads
    assert "first_only" not in actual
    assert actual["dataset_index"].tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize("indices", [[0, 1, 6, 7, 0, 5], [0, 6, 1, 7, 0, 6], [-1, 0, 6, 11]])
def test_multi_dataset_preserves_random_transform_order(multi_dataset, indices):
    multi_dataset.set_image_transforms(lambda image: image + torch.rand(()))
    torch.manual_seed(91)
    expected = load_batch(ScalarReads(multi_dataset), indices)
    expected_rng_state = torch.random.get_rng_state()
    torch.manual_seed(91)
    actual = load_batch(multi_dataset, indices)
    assert_same_batch(actual, expected)
    assert torch.equal(torch.random.get_rng_state(), expected_rng_state)


def test_multi_dataset_empty_batch_and_bounds(multi_dataset):
    assert multi_dataset.__getitems__([]) == []
    with pytest.raises(IndexError, match="out of bounds"):
        multi_dataset.__getitems__([len(multi_dataset)])


def test_multi_dataset_preserves_subclass_getitem(multi_dataset):
    class AdditionalFeature(MultiLeRobotDataset):
        def __getitem__(self, idx):
            item = super().__getitem__(idx)
            item["custom_feature"] = torch.tensor(idx)
            return item

    multi_dataset.__class__ = AdditionalFeature
    indices = [0, 1, 6, 7]
    assert_same_batch(load_batch(multi_dataset, indices), load_batch(ScalarReads(multi_dataset), indices))
    assert load_batch(multi_dataset, indices)["custom_feature"].tolist() == indices


@pytest.mark.parametrize("random_hf_transform", [False, True])
def test_multi_dataset_preserves_custom_hf_transform(multi_dataset, random_hf_transform):
    def custom_transform(batch):
        transformed = hf_transform_to_torch(batch)
        transformed["action"] = [
            action + (torch.rand(()) if random_hf_transform else len(batch["action"]))
            for action in transformed["action"]
        ]
        return transformed

    for child in multi_dataset._datasets:
        child.hf_dataset.set_transform(custom_transform)
    multi_dataset.set_image_transforms(lambda image: image + torch.rand(()))
    indices = [0, 1, 6, 7, 0, 5]
    torch.manual_seed(91)
    expected = load_batch(ScalarReads(multi_dataset), indices)
    torch.manual_seed(91)
    actual = load_batch(multi_dataset, indices)
    assert_same_batch(actual, expected)
