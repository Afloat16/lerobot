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

import copy

import pytest
import torch

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


def make_policy(ensemble_size: int, coefficient: float = 1.0) -> TDMPCPolicy:
    torch.manual_seed(17)
    config = TDMPCConfig(
        input_features={
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(3,)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        device="cpu",
        q_ensemble_size=ensemble_size,
        uncertainty_regularizer_coeff=coefficient,
        horizon=3,
        latent_dim=4,
        mlp_dim=8,
        state_encoder_hidden_dim=8,
        n_gaussian_samples=16,
        n_pi_samples=2,
        n_elites=4,
        cem_iterations=2,
        n_action_repeats=1,
    )
    policy = TDMPCPolicy(config)
    # Native reward/Q heads start at zero. Give them nonzero weights so value-based selection matters.
    with torch.no_grad():
        policy.model._reward[-1].weight.copy_(torch.linspace(-0.8, 0.8, 8).unsqueeze(0))
        policy.model._reward[-1].bias.fill_(0.2)
        for index, critic in enumerate(policy.model._Qs):
            critic[-1].weight.copy_(torch.linspace(0.3, -0.3, 8).unsqueeze(0) * (index + 1))
            critic[-1].bias.fill_(0.2 * (index + 1))
    return policy.eval()


@pytest.mark.parametrize("coefficient", [0.5, 1.0])
@pytest.mark.parametrize("batch_shape", [(5,), (4, 2)])
def test_single_critic_values_have_zero_ensemble_uncertainty(
    coefficient: float, batch_shape: tuple[int, ...]
) -> None:
    policy = make_policy(1, coefficient)
    unregularized = copy.deepcopy(policy)
    unregularized.config.uncertainty_regularizer_coeff = 0.0
    z = torch.randn(*batch_shape, policy.config.latent_dim)
    actions = torch.randn(policy.config.horizon, *batch_shape, 2).clamp(-1, 1)

    torch.manual_seed(29)
    expected = unregularized.estimate_value(z.clone(), actions)
    torch.manual_seed(29)
    actual = policy.estimate_value(z.clone(), actions)

    assert expected.abs().max() > 0
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_single_critic_select_action_uses_values_instead_of_nan_fallback(batch_size: int) -> None:
    policy = make_policy(1)
    unregularized = copy.deepcopy(policy)
    unregularized.config.uncertainty_regularizer_coeff = 0.0
    observation = {OBS_ENV_STATE: torch.randn(batch_size, 3), OBS_STATE: torch.randn(batch_size, 2)}

    for seed in [31, 41]:
        torch.manual_seed(seed)
        expected = unregularized.select_action(dict(observation))
        torch.manual_seed(seed)
        actual = policy.select_action(dict(observation))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(policy._prev_mean, unregularized._prev_mean, rtol=0, atol=0)


@pytest.mark.parametrize("ensemble_size", [2, 5])
@pytest.mark.parametrize("coefficient", [0.0, 1.0])
def test_multiple_critic_values_preserve_sample_standard_deviation(
    ensemble_size: int, coefficient: float
) -> None:
    policy = make_policy(ensemble_size, coefficient)
    initial_z = torch.randn(4, policy.config.latent_dim)
    actions = torch.randn(policy.config.horizon, 4, 2).clamp(-1, 1)

    torch.manual_seed(53)
    with torch.no_grad():
        z = initial_z
        returns = []
        for step, action in enumerate(actions):
            uncertainty = policy.model.Qs(z, action).std(dim=0)
            z, reward = policy.model.latent_dynamics_and_reward(z, action)
            returns.append(policy.config.discount**step * (reward - coefficient * uncertainty))
        terminal = policy.model.Qs(z, policy.model.pi(z, policy.config.min_std))
        selected = terminal[torch.randint(0, ensemble_size, size=(2,))] if ensemble_size > 2 else terminal
        returns.append(
            policy.config.discount ** len(actions)
            * (selected.min(dim=0).values - coefficient * terminal.std(dim=0))
        )
        expected = torch.stack(returns).sum(dim=0)

    torch.manual_seed(53)
    actual = policy.estimate_value(initial_z, actions)

    torch.testing.assert_close(actual, expected)
