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

from functools import partial

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.tdmpc.configuration_tdmpc import TDMPCConfig
from lerobot.policies.tdmpc.modeling_tdmpc import TDMPCPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE, REWARD
from lerobot.utils.random_utils import seeded_context


def _make_policy(n_critics: int, uncertainty: float = 0.0) -> TDMPCPolicy:
    config = TDMPCConfig(
        device="cpu",
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        horizon=2,
        n_action_repeats=1,
        latent_dim=8,
        state_encoder_hidden_dim=16,
        mlp_dim=16,
        q_ensemble_size=n_critics,
        n_gaussian_samples=8,
        n_pi_samples=0,
        n_elites=4,
        cem_iterations=1,
        min_std=0.0,
        uncertainty_regularizer_coeff=uncertainty,
    )
    policy = TDMPCPolicy(config)
    with torch.no_grad():
        for model in (policy.model, policy.model_target):
            # Real critic/reward networks with known outputs make the bootstrap observable.
            for index, critic in enumerate(model._Qs):
                critic[-1].bias.fill_(0.1 * (index + 1))
            model._reward[-1].bias.fill_(0.5)
            model._V[-1].weight.zero_()
            model._V[-1].bias.zero_()
    return policy


def _record_critic(
    calls: list[int], index: int, module: torch.nn.Module, inputs: tuple, output: torch.Tensor
) -> None:
    calls.append(index)


@pytest.mark.parametrize("n_critics", [1, 2, 5])
def test_tdmpc_training_uses_distinct_target_critics(n_critics: int) -> None:
    with seeded_context(42):
        policy = _make_policy(n_critics).train()
        batch = {
            OBS_STATE: torch.randn(2, 3, 4),
            OBS_ENV_STATE: torch.randn(2, 3, 4),
            ACTION: torch.randn(2, 2, 2).clamp(-1, 1),
            REWARD: torch.randn(2, 2),
            "index": torch.arange(2),
            "observation.state_is_pad": torch.zeros(2, 3, dtype=torch.bool),
            "action_is_pad": torch.zeros(2, 2, dtype=torch.bool),
            "next.reward_is_pad": torch.zeros(2, 2, dtype=torch.bool),
        }
        optimizer = policy.config.get_optimizer_preset().build(policy.get_optim_params())
        target_calls: list[int] = []
        online_calls: list[int] = []
        handles = [
            critic.register_forward_hook(partial(_record_critic, calls, index))
            for model, calls in ((policy.model, online_calls), (policy.model_target, target_calls))
            for index, critic in enumerate(model._Qs)
        ]
        try:
            # With replacement, this seed selects target critic 0 twice for the V target.
            with seeded_context(2):
                loss, metrics = policy(batch)
        finally:
            for handle in handles:
                handle.remove()

        selected_count = min(n_critics, 2)
        assert online_calls == list(range(n_critics))  # The full-ensemble prediction is unchanged.
        assert len(target_calls) == 2 * selected_count  # V targets, then advantage weights.
        for selected in (target_calls[:selected_count], target_calls[selected_count:]):
            assert len(set(selected)) == selected_count

        v_target = 0.1 * (min(target_calls[:selected_count]) + 1)
        expected_v_loss = (
            policy.config.expectile_weight * v_target**2 * (1 + policy.config.temporal_decay_coeff)
        )
        assert metrics["V_value_loss"] == pytest.approx(expected_v_loss)
        torch.testing.assert_close(
            metrics["advantage"],
            torch.full((2,), 0.1 * (min(target_calls[selected_count:]) + 1)),
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
        optimizer.step()
        policy.update()
        assert policy.model._V[-1].bias.item() > 0


@pytest.mark.parametrize(("n_critics", "uncertainty"), [(1, 0.0), (2, 0.0), (5, 0.0), (2, 0.25), (5, 0.25)])
def test_tdmpc_plan_uses_distinct_terminal_critics(
    n_critics: int, uncertainty: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    with seeded_context(42):
        policy = _make_policy(n_critics, uncertainty).eval()
        observation = {OBS_STATE: torch.randn(2, 4), OBS_ENV_STATE: torch.randn(2, 4)}
        values: list[torch.Tensor] = []
        estimate_value = policy.estimate_value

        def record_values(z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
            value = estimate_value(z, actions)
            values.append(value.clone())
            return value

        monkeypatch.setattr(policy, "estimate_value", record_values)
        # After the CEM Gaussian candidates, this seed samples the largest critic twice
        # when terminal indices are drawn with replacement.
        with seeded_context(10):
            action = policy.select_action(observation)
        assert action.shape == (2, 2)
        assert torch.isfinite(action).all()
        assert len(values) == 1

        discount = policy.config.discount
        rewards = 0.5 * (1 + discount)
        penalty = 0.0
        if uncertainty:
            critic_std = (torch.arange(1, n_critics + 1, dtype=torch.float32) * 0.1).std()
            penalty = uncertainty * critic_std * (1 + discount + discount**2)
        bootstrap = (values[0] - rewards + penalty) / discount**2
        if n_critics <= 2:
            torch.testing.assert_close(bootstrap, torch.full_like(bootstrap, 0.1))
        else:
            # A minimum of two distinct critics cannot equal the largest critic's 0.5.
            assert torch.all(bootstrap >= 0.1 - 1e-6)
            assert torch.all(bootstrap <= 0.4 + 1e-6)
