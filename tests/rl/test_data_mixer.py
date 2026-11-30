# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for RL data mixing (DataMixer, OnlineOfflineMixer)."""

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import torch  # noqa: E402

from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from lerobot.rl.data_sources import OnlineOfflineMixer  # noqa: E402
from lerobot.utils.constants import OBS_STATE  # noqa: E402

pytestmark = pytest.mark.dataset


def _make_buffer(capacity: int = 100, state_dim: int = 4) -> ReplayBuffer:
    buf = ReplayBuffer(
        capacity=capacity,
        device="cpu",
        state_keys=[OBS_STATE],
        storage_device="cpu",
        use_drq=False,
    )
    for i in range(capacity):
        buf.add(
            state={OBS_STATE: torch.randn(state_dim)},
            action=torch.randn(2),
            reward=1.0,
            next_state={OBS_STATE: torch.randn(state_dim)},
            done=bool(i % 10 == 9),
            truncated=False,
        )
    return buf


def test_online_only_mixer_sample():
    """OnlineOfflineMixer with no offline buffer returns online-only batches."""
    buf = _make_buffer(capacity=50)
    mixer = OnlineOfflineMixer(online_buffer=buf, offline_buffer=None, online_ratio=0.5)
    batch = mixer.sample(batch_size=8)
    assert batch["state"][OBS_STATE].shape[0] == 8
    assert batch["action"].shape[0] == 8
    assert batch["reward"].shape[0] == 8


def test_online_only_mixer_ratio_one():
    """OnlineOfflineMixer with online_ratio=1.0 and no offline is equivalent to online-only."""
    buf = _make_buffer(capacity=50)
    mixer = OnlineOfflineMixer(online_buffer=buf, offline_buffer=None, online_ratio=1.0)
    batch = mixer.sample(batch_size=10)
    assert batch["state"][OBS_STATE].shape[0] == 10


def test_online_offline_mixer_sample():
    """OnlineOfflineMixer with two buffers returns concatenated batches."""
    online = _make_buffer(capacity=50)
    offline = _make_buffer(capacity=50)
    mixer = OnlineOfflineMixer(
        online_buffer=online,
        offline_buffer=offline,
        online_ratio=0.5,
    )
    batch = mixer.sample(batch_size=10)
    assert batch["state"][OBS_STATE].shape[0] == 10
    assert batch["action"].shape[0] == 10
    # 5 from online, 5 from offline (approx)
    assert batch["reward"].shape[0] == 10


def test_online_offline_mixer_iterator():
    """get_iterator yields batches of the requested size."""
    buf = _make_buffer(capacity=50)
    mixer = OnlineOfflineMixer(online_buffer=buf, offline_buffer=None)
    it = mixer.get_iterator(batch_size=4, async_prefetch=False)
    batch1 = next(it)
    batch2 = next(it)
    assert batch1["state"][OBS_STATE].shape[0] == 4
    assert batch2["state"][OBS_STATE].shape[0] == 4


def _make_buffer_with_info(info: dict[str, torch.Tensor] | None) -> ReplayBuffer:
    buffer = ReplayBuffer(capacity=8, device="cpu", storage_device="cpu", use_drq=False)
    for _ in range(8):
        buffer.add(
            state={OBS_STATE: torch.zeros(1, 4)},
            action=torch.zeros(1, 2),
            reward=1.0,
            next_state={OBS_STATE: torch.ones(1, 4)},
            done=False,
            truncated=False,
            complementary_info=info,
        )
    return buffer


@pytest.mark.parametrize("online_has_penalty", [False, True])
@pytest.mark.parametrize("batch_size", [2, 6])
@pytest.mark.parametrize("use_iterator", [False, True])
def test_mixer_aligns_optional_penalties(
    online_has_penalty: bool, batch_size: int, use_iterator: bool
) -> None:
    """Missing source penalties must be zero, not missing rows or broadcast penalties."""
    penalty = {"discrete_penalty": torch.tensor([-2.0])}
    online = _make_buffer_with_info(penalty if online_has_penalty else None)
    offline = _make_buffer_with_info(None if online_has_penalty else penalty)
    mixer = OnlineOfflineMixer(online, offline, online_ratio=0.5)
    if use_iterator:
        iterator = mixer.get_iterator(batch_size, async_prefetch=False)
        try:
            batch = next(iterator)
        finally:
            iterator.close()
    else:
        batch = mixer.sample(batch_size)

    half = batch_size // 2
    expected = torch.zeros(batch_size)
    expected[:half] = -2.0 if online_has_penalty else 0.0
    expected[half:] = 0.0 if online_has_penalty else -2.0
    torch.testing.assert_close(batch["complementary_info"]["discrete_penalty"], expected)
    # This is the reward shaping used by the SAC discrete critic.
    torch.testing.assert_close(
        batch["reward"] + batch["complementary_info"]["discrete_penalty"], 1 + expected
    )


def test_mixer_aligns_disjoint_and_shared_complementary_fields() -> None:
    online = _make_buffer_with_info(
        {"online_only": torch.tensor([[1.0, 2.0]]), "shared": torch.tensor([3.0])}
    )
    offline = _make_buffer_with_info({"offline_only": torch.tensor([4.0]), "shared": torch.tensor([5.0])})
    batch = OnlineOfflineMixer(online, offline, online_ratio=0.25).sample(8)
    info = batch["complementary_info"]
    torch.testing.assert_close(info["online_only"], torch.tensor([[1.0, 2.0]] * 2 + [[0.0, 0.0]] * 6))
    torch.testing.assert_close(info["offline_only"], torch.tensor([0.0] * 2 + [4.0] * 6))
    torch.testing.assert_close(info["shared"], torch.tensor([3.0] * 2 + [5.0] * 6))


def test_mixer_without_complementary_fields() -> None:
    mixer = OnlineOfflineMixer(_make_buffer_with_info(None), _make_buffer_with_info(None), online_ratio=0.5)
    assert mixer.sample(6)["complementary_info"] is None
