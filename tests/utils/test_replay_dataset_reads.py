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

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.rl.buffer import ReplayBuffer  # noqa: E402
from lerobot.utils.constants import ACTION, DONE, OBS_IMAGES, OBS_STATE, REWARD  # noqa: E402
from tests.fixtures.constants import DUMMY_REPO_ID  # noqa: E402

pytestmark = pytest.mark.dataset
CAMERA = f"{OBS_IMAGES}.front"
STATE_KEYS = [OBS_STATE, CAMERA]


class CountingDataset(LeRobotDataset):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reads = []

    def __getitem__(self, index):
        self.reads.append(index)
        return super().__getitem__(index)


def create_dataset(root, with_done):
    features = {
        OBS_STATE: {"dtype": "float32", "shape": (2,), "names": None},
        ACTION: {"dtype": "float32", "shape": (2,), "names": None},
        REWARD: {"dtype": "float32", "shape": (1,), "names": None},
        CAMERA: {"dtype": "video", "shape": (32, 32, 3), "names": ["height", "width", "channels"]},
        "complementary_info.penalty": {"dtype": "float32", "shape": (1,), "names": None},
    }
    if with_done:
        features[DONE] = {"dtype": "bool", "shape": (1,), "names": None}
    dataset = LeRobotDataset.create(DUMMY_REPO_ID, 10, features, root=root, video_backend="pyav")
    index = 0
    for episode_length in (2, 1, 3):
        for _ in range(episode_length):
            frame = {
                OBS_STATE: np.array([index, -index], dtype=np.float32),
                ACTION: np.array([index / 10, index / 20], dtype=np.float32),
                REWARD: np.array([index / 4], dtype=np.float32),
                CAMERA: np.full((32, 32, 3), index * 32, dtype=np.uint8),
                "complementary_info.penalty": np.array([-index / 8], dtype=np.float32),
                "task": "move",
            }
            if with_done:
                # Cover early termination, false flags at episode boundaries, and a false final flag.
                frame[DONE] = np.array([index in (0, 4)])
            dataset.add_frame(frame)
            index += 1
        dataset.save_episode()
    dataset.finalize()
    return CountingDataset(DUMMY_REPO_ID, root=root, video_backend="pyav")


@pytest.mark.parametrize("with_done", [False, True])
@pytest.mark.parametrize("optimize_memory", [False, True])
def test_replay_conversion_reads_each_video_frame_once(tmp_path, with_done, optimize_memory):
    dataset = create_dataset(tmp_path / "source", with_done)
    expected = [dataset[i] for i in range(len(dataset))]
    dataset.reads.clear()

    buffer = ReplayBuffer.from_lerobot_dataset(
        dataset, device="cpu", state_keys=STATE_KEYS, use_drq=False, optimize_memory=optimize_memory
    )

    assert len(buffer) == len(expected)
    for i, sample in enumerate(expected):
        same_episode = i + 1 < len(expected) and torch.equal(
            sample["episode_index"], expected[i + 1]["episode_index"]
        )
        done = bool(sample[DONE].item()) if with_done else not same_episode
        next_index = i + 1 if not done and same_episode else i
        for key in STATE_KEYS:
            torch.testing.assert_close(buffer.states[key][i], sample[key], rtol=0, atol=0)
            if not optimize_memory:
                torch.testing.assert_close(
                    buffer.next_states[key][i], expected[next_index][key], rtol=0, atol=0
                )
        torch.testing.assert_close(buffer.actions[i], sample[ACTION], rtol=0, atol=0)
        torch.testing.assert_close(buffer.rewards[i], sample[REWARD].squeeze(), rtol=0, atol=0)
        torch.testing.assert_close(
            buffer.complementary_info["penalty"][i], sample["complementary_info.penalty"], rtol=0, atol=0
        )
        assert buffer.dones[i].item() == done
    assert dataset.reads == list(range(len(dataset)))


def test_reused_samples_keep_transition_tensors_independent(tmp_path):
    dataset = create_dataset(tmp_path / "source", with_done=True)
    transitions = ReplayBuffer._lerobotdataset_to_transitions(dataset, STATE_KEYS)

    for key in STATE_KEYS:
        expected = transitions[4]["state"][key].clone()
        transitions[3]["next_state"][key].zero_()
        torch.testing.assert_close(transitions[4]["state"][key], expected, rtol=0, atol=0)


def test_replay_conversion_preserves_separate_image_transforms(tmp_path):
    dataset = create_dataset(tmp_path / "source", with_done=True)
    expected_images = [dataset[i][CAMERA] for i in range(len(dataset))]

    class CountingTransform:
        calls = 0

        def __call__(self, image):
            self.calls += 1
            return image + self.calls / 100

    transform = CountingTransform()
    dataset.set_image_transforms(transform)
    dataset.reads.clear()
    buffer = ReplayBuffer.from_lerobot_dataset(dataset, device="cpu", state_keys=STATE_KEYS, use_drq=False)

    # Stateful/stochastic transforms still get the original independent reads for state and next_state.
    assert dataset.reads == [0, 0, 1, 2, 2, 3, 3, 4, 4, 5]
    for i, call in enumerate((2, 3, 5, 7, 9, 10)):
        torch.testing.assert_close(buffer.states[CAMERA][i], expected_images[i] + call / 100)
    torch.testing.assert_close(buffer.next_states[CAMERA][3], expected_images[4] + 0.08)
