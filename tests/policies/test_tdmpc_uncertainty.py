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

import math

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
from lerobot.utils.constants import ACTION, OBS_STATE


def _policy(q_ensemble_size: int) -> TDMPCPolicy:
    return TDMPCPolicy(
        TDMPCConfig(
            device="cpu",
            horizon=3,
            latent_dim=8,
            mlp_dim=16,
            state_encoder_hidden_dim=16,
            q_ensemble_size=q_ensemble_size,
            n_gaussian_samples=16,
            n_pi_samples=0,
            n_elites=4,
            cem_iterations=2,
            input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,))},
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        )
    )


@pytest.mark.parametrize("q_ensemble_size", [1, 2])
@pytest.mark.parametrize("horizon", [1, 3])
def test_tdmpc_uncertainty_matches_ensemble_dispersion(q_ensemble_size, horizon):
    policy = _policy(q_ensemble_size)
    with torch.no_grad():
        policy.model._reward[-1].bias.fill_(1.0)
        for index, q in enumerate(policy.model._Qs):
            q[-1].bias.fill_(2.0 + 2.0 * index)

    values = policy.estimate_value(torch.zeros(2, 8), torch.zeros(horizon, 2, 2))

    # The singleton has no disagreement. Two values [2, 4] retain the existing sample std.
    dispersion = 0.0 if q_ensemble_size == 1 else math.sqrt(2.0)
    gamma = policy.config.discount
    expected = sum(gamma**step * (1.0 - dispersion) for step in range(horizon))
    expected += gamma**horizon * (2.0 - dispersion)
    torch.testing.assert_close(values, torch.full((2,), expected))


def test_tdmpc_single_q_planning_preserves_learned_values():
    with torch.random.fork_rng():
        torch.manual_seed(0)
        policy = _policy(1)
        # Give the real learned heads nonconstant outputs, as they have after training.
        with torch.no_grad():
            policy.model._reward[-1].weight.normal_()
            policy.model._Qs[0][-1].weight.normal_()
        latent = torch.randn(2, policy.config.latent_dim)

        torch.manual_seed(1)
        actions = policy.plan(latent)
        mean = policy._prev_mean.clone()

        policy.reset()
        policy.config.uncertainty_regularizer_coeff = 0.0
        torch.manual_seed(1)
        expected_actions = policy.plan(latent)

    # A singleton regularizer must not turn every trajectory value into NaN, then zero.
    torch.testing.assert_close(actions, expected_actions, rtol=0, atol=0)
    torch.testing.assert_close(mean, policy._prev_mean, rtol=0, atol=0)
