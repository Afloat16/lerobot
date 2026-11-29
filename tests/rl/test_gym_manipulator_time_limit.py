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

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from lerobot.processor import (  # noqa: E402
    DataProcessorPipeline,
    TimeLimitProcessorStep,
    Torch2NumpyActionProcessorStep,
    TransitionKey,
    identity_transition,
)
from lerobot.rl.gym_manipulator import (  # noqa: E402
    reset_and_build_transition,
    step_env_and_process_transition,
)

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_gym_manipulator_runs_the_configured_number_of_environment_steps(limit):
    env = gym.make("CartPole-v1")
    env.reset(seed=7)
    env_processor = DataProcessorPipeline(
        steps=[TimeLimitProcessorStep(max_episode_steps=limit)],
        to_transition=identity_transition,
        to_output=identity_transition,
    )
    action_processor = DataProcessorPipeline(
        steps=[Torch2NumpyActionProcessorStep()],
        to_transition=identity_transition,
        to_output=identity_transition,
    )
    try:
        for _ in range(2):
            transition = reset_and_build_transition(env, env_processor, action_processor)
            assert transition[TransitionKey.TRUNCATED] is False
            for step in range(1, limit + 1):
                transition = step_env_and_process_transition(
                    env, transition, torch.tensor(0), env_processor, action_processor
                )
                assert transition[TransitionKey.DONE] is False
                assert transition[TransitionKey.TRUNCATED] is (step == limit)
    finally:
        env.close()
