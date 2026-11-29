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
import torch

from lerobot.processor import DataProcessorPipeline, TimeLimitProcessorStep, TransitionKey, create_transition


@pytest.mark.parametrize("limit", [1, 2, 5])
def test_reset_observation_does_not_consume_an_episode_step(limit):
    timer = TimeLimitProcessorStep(max_episode_steps=limit)
    for _ in range(2):
        timer.reset()
        initial = create_transition(observation={"state": torch.zeros(2)})
        result = timer(initial)
        assert result is not initial
        assert result[TransitionKey.TRUNCATED] is False
        for step in range(1, limit + 1):
            transition = create_transition(observation={"state": torch.zeros(2)}, action=torch.zeros(2))
            result = timer(transition)
            assert result[TransitionKey.TRUNCATED] is (step == limit)
        assert initial[TransitionKey.TRUNCATED] is False


@pytest.mark.parametrize("initial_observation", [False, True])
def test_time_limit_preserves_existing_truncation(initial_observation):
    timer = TimeLimitProcessorStep(max_episode_steps=5)
    transition = create_transition(
        observation={"state": torch.zeros(2)},
        action=None if initial_observation else torch.zeros(2),
        truncated=True,
    )
    assert timer(transition)[TransitionKey.TRUNCATED] is True


def test_time_limit_retains_flag_only_and_direct_calls():
    timer = TimeLimitProcessorStep(max_episode_steps=2)
    pipeline = DataProcessorPipeline(steps=[timer])
    assert pipeline.process_truncated(False) is False
    assert pipeline.process_truncated(False) is True
    timer.reset()
    timer(create_transition(observation={"state": torch.zeros(2)}))
    assert timer.truncated(False) is False
    assert timer.truncated(False) is True


def test_time_limit_rejects_a_missing_truncation_flag():
    timer = TimeLimitProcessorStep(max_episode_steps=2)
    transition = create_transition(observation={"state": torch.zeros(2)})
    transition[TransitionKey.TRUNCATED] = None
    with pytest.raises(ValueError, match="requires a truncated flag"):
        timer(transition)
