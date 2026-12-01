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

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.factory import get_policy_class, make_policy_config
from lerobot.utils.constants import ACTION, OBS_STATE


@pytest.mark.parametrize(("n_action_steps", "n_action_repeats"), [(1, 1), (1, 2), (2, 1), (4, 1)])
def test_tdmpc_warm_start_discards_executed_actions(
    n_action_steps: int, n_action_repeats: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(42)
    config = make_policy_config(
        "tdmpc",
        device="cpu",
        horizon=4,
        n_action_steps=n_action_steps,
        n_action_repeats=n_action_repeats,
        latent_dim=8,
        state_encoder_hidden_dim=16,
        mlp_dim=16,
        n_gaussian_samples=8,
        n_pi_samples=0,
        n_elites=4,
        cem_iterations=1,
        max_std=0.2,
        min_std=0.01,
        q_ensemble_size=2,
    )
    config.input_features = {OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,))}
    config.output_features = {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))}
    policy = get_policy_class("tdmpc")(config).eval()
    observations = {OBS_STATE: torch.randn(2, 4)}

    candidates: list[torch.Tensor] = []
    estimate_value = policy.estimate_value

    def record_candidates(z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        candidates.append(actions.clone())
        return estimate_value(z, actions)

    monkeypatch.setattr(policy, "estimate_value", record_candidates)
    action = policy.select_action(observations)
    assert action.shape == (2, 2)
    assert torch.isfinite(action).all()
    previous_mean = policy._prev_mean.clone()

    # Exhaust the actual action queue before the policy plans again. Repeating one
    # action still consumes only one planned action, rather than a longer chunk.
    for _ in range(max(n_action_steps, n_action_repeats) - 1):
        action = policy.select_action(observations)
        assert torch.isfinite(action).all()
    assert len(candidates) == 1

    expected_mean = torch.zeros_like(previous_mean)
    expected_mean[:-n_action_steps] = previous_mean[n_action_steps:]
    noise = torch.randn(4, 8, 2, 2, generator=torch.Generator().manual_seed(123))
    expected_candidates = (expected_mean.unsqueeze(1) + config.max_std * noise).clamp(-1, 1)

    torch.manual_seed(123)
    action = policy.select_action(observations)
    assert action.shape == (2, 2)
    assert torch.isfinite(action).all()
    assert len(candidates) == 2
    torch.testing.assert_close(candidates[-1], expected_candidates, rtol=0, atol=0)

    # Reset starts a fresh plan instead of carrying a previous chunk across episodes.
    policy.reset()
    torch.manual_seed(123)
    action = policy.select_action(observations)
    assert torch.isfinite(action).all()
    torch.testing.assert_close(candidates[-1], (config.max_std * noise).clamp(-1, 1), rtol=0, atol=0)
