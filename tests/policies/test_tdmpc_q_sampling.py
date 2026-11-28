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

import numpy as np
import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
from lerobot.utils.constants import ACTION, OBS_STATE


def _policy(q_ensemble_size: int) -> TDMPCPolicy:
    policy = TDMPCPolicy(
        TDMPCConfig(
            device="cpu",
            horizon=1,
            latent_dim=8,
            mlp_dim=16,
            state_encoder_hidden_dim=16,
            q_ensemble_size=q_ensemble_size,
            min_std=0.0,
            uncertainty_regularizer_coeff=0.0,
            input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,))},
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        )
    )
    with torch.no_grad():
        policy.model._reward[-1].bias.fill_(1.0)
        for index, q in enumerate(policy.model._Qs):
            q[-1].bias.fill_(2.0 + index)
    return policy


@pytest.mark.parametrize(("q_ensemble_size", "seed"), [(3, 4), (5, 22)])
def test_tdmpc_training_minimum_uses_distinct_critics(q_ensemble_size, seed):
    policy = _policy(q_ensemble_size)
    evaluated = []
    handles = [
        q.register_forward_hook(lambda _module, _inputs, _output, index=index: evaluated.append(index))
        for index, q in enumerate(policy.model._Qs)
    ]
    rng_state = np.random.get_state()
    try:
        np.random.seed(seed)
        values = policy.model.Qs(torch.zeros(2, 8), torch.zeros(2, 2), return_min=True)
    finally:
        np.random.set_state(rng_state)
        for handle in handles:
            handle.remove()

    assert len(evaluated) == 2
    assert len(set(evaluated)) == 2
    torch.testing.assert_close(values, torch.full((2,), 2.0 + min(evaluated)))


@pytest.mark.parametrize(("q_ensemble_size", "seed"), [(3, 24), (5, 0)])
def test_tdmpc_terminal_minimum_cannot_select_the_largest_critic_twice(q_ensemble_size, seed):
    policy = _policy(q_ensemble_size)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        values = policy.estimate_value(torch.zeros(2, 8), torch.zeros(1, 2, 2))

    # The minimum of two distinct critics cannot be the largest value in the ensemble.
    maximum_conservative_return = 1.0 + policy.config.discount * q_ensemble_size
    assert torch.all(values <= maximum_conservative_return)
    assert torch.all(values >= 1.0 + policy.config.discount * 2.0)


@pytest.mark.parametrize("q_ensemble_size", [1, 2])
def test_tdmpc_small_ensembles_use_all_available_critics(q_ensemble_size):
    policy = _policy(q_ensemble_size)
    latent = torch.zeros(2, 8)
    actions = torch.zeros(2, 2)

    all_values = policy.model.Qs(latent, actions)
    expected = torch.arange(2.0, 2.0 + q_ensemble_size)[:, None].expand(-1, 2)
    torch.testing.assert_close(all_values, expected)
    torch.testing.assert_close(policy.model.Qs(latent, actions, return_min=True), expected.min(0).values)
    torch.testing.assert_close(
        policy.estimate_value(latent, actions.unsqueeze(0)),
        torch.full((2,), 1.0 + policy.config.discount * 2.0),
    )
