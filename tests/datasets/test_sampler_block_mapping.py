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

import numpy as np
import pytest
import torch

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.sampler import EpisodeAwareSampler

pytestmark = pytest.mark.dataset

STARTS = [10, 3000, 5000, 9000]
ENDS = [2250, 3002, 7210, 11033]
SELECTED = [0, 1, 3]
ELIGIBLE = [frame for episode in SELECTED for frame in range(STARTS[episode] + 3, ENDS[episode] - 2)]


def reference_order(epoch: int, shuffle: bool) -> list[int]:
    if not shuffle:
        return ELIGIBLE
    seed = int(np.random.SeedSequence([19, epoch]).generate_state(1, dtype=np.uint64)[0])
    permutation = torch.randperm(len(ELIGIBLE), generator=torch.Generator().manual_seed(seed))
    return [ELIGIBLE[index] for index in permutation.tolist()]


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("remap", [False, True])
@pytest.mark.parametrize("start", [0, 1023, 1024, 1025, len(ELIGIBLE) - 1, len(ELIGIBLE)])
def test_sampler_preserves_filtered_order_and_resume(shuffle: bool, remap: bool, start: int) -> None:
    visible = [frame for episode in SELECTED for frame in range(STARTS[episode], ENDS[episode])]
    mapping = {frame: relative for relative, frame in enumerate(visible)} if remap else None
    sampler = EpisodeAwareSampler(
        STARTS,
        ENDS,
        episode_indices_to_use=SELECTED,
        drop_n_first_frames=3,
        drop_n_last_frames=2,
        shuffle=shuffle,
        seed=19,
        absolute_to_relative_idx=mapping,
    )
    sampler.load_state_dict({"epoch": 4, "start_index": start})

    iterator = iter(sampler)
    assert sampler.state_dict() == {"epoch": 5, "start_index": 0}
    expected = reference_order(4, shuffle)[start:]
    if mapping is not None:
        expected = [mapping[index] for index in expected]
    actual = list(iterator)
    assert actual == expected
    assert all(type(index) is int for index in actual)

    next_epoch = reference_order(5, shuffle)
    if mapping is not None:
        next_epoch = [mapping[index] for index in next_epoch]
    assert list(sampler) == next_epoch
    assert len(sampler) == len(ELIGIBLE)
