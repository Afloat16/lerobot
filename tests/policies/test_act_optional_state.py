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

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


@pytest.fixture(params=["environment", "image"])
def act_without_robot_state(request):
    if request.param == "environment":
        key = OBS_ENV_STATE
        feature = PolicyFeature(type=FeatureType.ENV, shape=(4,))
    else:
        key = "observation.images.camera"
        feature = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32))
    config = ACTConfig(
        input_features={key: feature},
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        chunk_size=3,
        n_action_steps=3,
        dim_model=32,
        n_heads=2,
        dim_feedforward=64,
        n_encoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        pretrained_backbone_weights=None,
        device="cpu",
    )
    return config, {key: torch.randn(2, *feature.shape)}


@pytest.mark.parametrize("use_vae", [False, True])
def test_act_training_without_robot_state(act_without_robot_state, use_vae: bool):
    config, observation = act_without_robot_state
    config.use_vae = use_vae
    policy = ACTPolicy(config).train()
    batch = {
        **observation,
        ACTION: torch.randn(2, config.chunk_size, 2),
        "action_is_pad": torch.zeros(2, config.chunk_size, dtype=torch.bool),
    }

    # The robot state is optional in ACTConfig; an unused dummy state must not be required.
    torch.manual_seed(0)
    expected, _ = policy({**batch, OBS_STATE: torch.zeros(2, 1)})
    torch.manual_seed(0)
    loss, _ = policy(batch)
    torch.testing.assert_close(loss, expected)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [parameter.grad for parameter in policy.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert policy.model.action_head.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("use_vae", [False, True])
def test_act_inference_without_robot_state(act_without_robot_state, use_vae: bool):
    config, observation = act_without_robot_state
    config.use_vae = use_vae
    policy = ACTPolicy(config).eval()

    expected = policy.predict_action_chunk({**observation, OBS_STATE: torch.zeros(2, 1)})
    actions = policy.predict_action_chunk(observation)
    assert actions.shape == (2, config.chunk_size, 2)
    assert torch.isfinite(actions).all()
    torch.testing.assert_close(actions, expected)
    torch.testing.assert_close(policy.select_action(observation), actions[:, 0])
