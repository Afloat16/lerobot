#!/usr/bin/env python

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

from itertools import islice

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.data import DataLoader

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.lance_backend import _EpisodeSubsetIndexMapping  # noqa: E402
from lerobot.datasets.sampler import EpisodeAwareSampler  # noqa: E402

pytestmark = pytest.mark.dataset


class ScalarConversionCounter(TorchDispatchMode):
    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func == torch.ops.aten._local_scalar_dense.default:
            self.count += 1
        return func(*args, **(kwargs or {}))


def test_shuffled_sampling_does_not_extract_a_torch_scalar_per_frame() -> None:
    sampler = EpisodeAwareSampler([0, 5000], [4096, 9096], shuffle=True, seed=11)
    with ScalarConversionCounter() as counter:
        frames = list(sampler)

    assert sorted(frames) == list(range(4096)) + list(range(5000, 9096))
    assert counter.count < 16


@pytest.mark.parametrize("shuffle", [False, True])
def test_frame_mapping_uses_bounded_batches(monkeypatch: pytest.MonkeyPatch, shuffle: bool) -> None:
    sampler = EpisodeAwareSampler([0], [8192], shuffle=shuffle)
    search = np.searchsorted
    sizes = []

    def record_search(a, v, *args, **kwargs):
        sizes.append(np.size(v))
        return search(a, v, *args, **kwargs)

    monkeypatch.setattr(np, "searchsorted", record_search)
    frames = list(sampler)

    assert sorted(frames) == list(range(8192))
    assert len(sizes) < 16
    assert max(sizes) <= 4096


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("start", [0, 1, 1023, 1024, 1025, 2739])
def test_resume_and_subset_mapping_preserve_exact_order(shuffle: bool, start: int) -> None:
    starts, ends = [100, 1000, 3000, 5000], [901, 2201, 3800, 5800]
    selected = [0, 2, 3]
    mapping = _EpisodeSubsetIndexMapping(np.array(starts)[selected], np.array(ends)[selected])
    kwargs = {
        "dataset_from_indices": starts,
        "dataset_to_indices": ends,
        "episode_indices_to_use": selected,
        "drop_n_first_frames": 2,
        "drop_n_last_frames": 3,
        "shuffle": shuffle,
        "seed": 19,
        "absolute_to_relative_idx": mapping,
    }
    reference = EpisodeAwareSampler(**kwargs)
    ordered = reference.indices
    reference.set_epoch(3)
    if shuffle:
        permutation = torch.randperm(len(reference), generator=reference._epoch_generator(3)).tolist()
        expected = [ordered[index] for index in permutation]
    else:
        expected = ordered
    resumed = EpisodeAwareSampler(**kwargs)
    resumed.load_state_dict({"epoch": 3, "start_index": start})
    iterator = iter(resumed)

    assert resumed.state_dict() == {"epoch": 4, "start_index": 0}
    assert list(iterator) == expected[start:]
    assert len(resumed) == len(ordered)


def test_relative_mapping_is_still_looked_up_only_as_frames_are_consumed() -> None:
    class RecordingMapping(dict):
        def __init__(self) -> None:
            super().__init__({index: index - 100 for index in range(100, 2300)})
            self.lookups = []

        def __getitem__(self, key):
            self.lookups.append(key)
            return super().__getitem__(key)

    mapping = RecordingMapping()
    sampler = EpisodeAwareSampler([100], [2300], absolute_to_relative_idx=mapping)
    iterator = iter(sampler)
    assert mapping.lookups == []
    assert list(islice(iterator, 5)) == [0, 1, 2, 3, 4]
    assert mapping.lookups == [100, 101, 102, 103, 104]


def test_native_dataset_loader_respects_episode_trimming_and_shuffle(
    lerobot_dataset_factory, tmp_path
) -> None:
    dataset = lerobot_dataset_factory(
        root=tmp_path / "data", total_episodes=5, total_frames=6150, use_videos=False, camera_features={}
    )
    sampler = EpisodeAwareSampler(
        dataset.meta.episodes["dataset_from_index"],
        dataset.meta.episodes["dataset_to_index"],
        episode_indices_to_use=[0, 2, 4],
        drop_n_first_frames=2,
        drop_n_last_frames=3,
        shuffle=True,
        seed=23,
    )
    ordered = sampler.indices
    permutation = torch.randperm(len(sampler), generator=sampler._epoch_generator(0)).tolist()
    expected = [ordered[index] for index in permutation]

    loader = DataLoader(dataset, sampler=sampler, batch_size=64, num_workers=0)
    actual = torch.cat([batch["index"] for batch in loader]).flatten().tolist()

    assert actual == expected
