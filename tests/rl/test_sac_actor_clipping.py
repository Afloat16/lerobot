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

from itertools import repeat

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import torch  # noqa: E402

from lerobot.configs import FeatureType, PolicyFeature  # noqa: E402
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import (  # noqa: E402
    ActorNetworkConfig,
    CriticNetworkConfig,
    GaussianActorConfig,
)
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy  # noqa: E402
from lerobot.rl.algorithms.sac import SACAlgorithm, SACAlgorithmConfig  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from lerobot.utils.random_utils import seeded_context  # noqa: E402

pytestmark = pytest.mark.dataset


@pytest.mark.parametrize(
    ("shared_encoder", "utd_ratio", "policy_update_freq", "num_discrete_actions"),
    [(shared, utd, frequency, None) for shared in (True, False) for utd in (1, 3) for frequency in (1, 2)]
    + [(True, 3, 2, 3), (False, 3, 2, 3)],
)
def test_sac_actor_clips_only_optimizer_owned_gradients(
    shared_encoder: bool, utd_ratio: int, policy_update_freq: int, num_discrete_actions: int | None
) -> None:
    with seeded_context(42):
        policy_config = GaussianActorConfig(
            device="cpu",
            input_features={OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,))},
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
            shared_encoder=shared_encoder,
            num_discrete_actions=num_discrete_actions,
            latent_dim=8,
            state_encoder_hidden_dim=8,
            actor_network_kwargs=ActorNetworkConfig(hidden_dims=[8, 8]),
            discrete_critic_network_kwargs=CriticNetworkConfig(hidden_dims=[8, 8]),
        )
        policy = GaussianActorPolicy(policy_config).train()
        config = SACAlgorithmConfig.from_policy_config(policy_config)
        config.critic_network_kwargs = CriticNetworkConfig(hidden_dims=[8, 8])
        config.grad_clip_norm = 0.1
        config.utd_ratio = utd_ratio
        config.policy_update_freq = policy_update_freq
        algorithm = SACAlgorithm(policy, config)
        algorithm.make_optimizers_and_scheduler()

        actions = torch.randn(4, 2)
        if num_discrete_actions is not None:
            actions = torch.cat([actions, torch.randint(num_discrete_actions, (4, 1)).float()], dim=-1)
        batch = {
            ACTION: actions,
            "reward": torch.randn(4) * 100,
            "state": {OBS_STATE: torch.randn(4, 4)},
            "next_state": {OBS_STATE: torch.randn(4, 4)},
            "done": torch.zeros(4),
            "complementary_info": {},
        }

        optimizer = algorithm.optimizers["actor"]
        parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
        reference_parameters = [parameter.detach().clone().requires_grad_() for parameter in parameters]
        reference_optimizer = torch.optim.Adam(reference_parameters, **optimizer.defaults)
        raw_gradients: dict[int, torch.Tensor] = {}
        norms: list[torch.Tensor] = []

        def record_gradient(index: int, gradient: torch.Tensor) -> None:
            raw_gradients[index] = gradient.clone()

        handles = [
            parameter.register_hook(lambda gradient, index=index: record_gradient(index, gradient))
            for index, parameter in enumerate(parameters)
        ]

        def check_actor_step(optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
            # Observe the genuine actor backward, then independently clip just the tensors
            # that this optimizer will update. Shared encoder gradients are critic-owned.
            norm = torch.linalg.vector_norm(
                torch.stack([gradient.norm() for gradient in raw_gradients.values()])
            )
            norms.append(norm)
            coefficient = (config.grad_clip_norm / (norm + 1e-6)).clamp(max=1.0)
            for index, (parameter, reference) in enumerate(
                zip(parameters, reference_parameters, strict=True)
            ):
                expected = raw_gradients[index] * coefficient
                torch.testing.assert_close(parameter.grad, expected)
                reference.grad = expected
            reference_optimizer.step()
            raw_gradients.clear()

        handles.append(optimizer.register_step_pre_hook(check_actor_step))
        try:
            for _ in range(2):
                stats = algorithm.update(repeat(batch))
                if "actor" in stats.grad_norms:
                    assert stats.grad_norms["actor"] == pytest.approx(norms[-1].item())
                assert all(torch.isfinite(torch.tensor(loss)) for loss in stats.losses.values())
        finally:
            for handle in handles:
                handle.remove()

        assert len(norms) == 2
        torch.testing.assert_close(parameters, reference_parameters)
        torch.testing.assert_close(optimizer.state_dict(), reference_optimizer.state_dict())
