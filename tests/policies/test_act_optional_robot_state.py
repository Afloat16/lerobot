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
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE


@pytest.mark.parametrize("modality", ["environment", "image", "both"])
@pytest.mark.parametrize("with_robot_state", [False, True])
@pytest.mark.parametrize("use_vae", [False, True])
def test_act_optional_robot_state_training_and_deployment(modality, with_robot_state, use_vae):
    features = {}
    observation = {}
    if modality in ("environment", "both"):
        features[OBS_ENV_STATE] = PolicyFeature(type=FeatureType.ENV, shape=(4,))
        observation[OBS_ENV_STATE] = torch.linspace(-0.5, 0.5, 8).reshape(2, 4)
    if modality in ("image", "both"):
        camera = f"{OBS_IMAGES}.camera"
        features[camera] = PolicyFeature(type=FeatureType.VISUAL, shape=(3, 32, 32))
        observation[camera] = torch.linspace(0, 1, 2 * 3 * 32 * 32).reshape(2, 3, 32, 32)
    if with_robot_state:
        features[OBS_STATE] = PolicyFeature(type=FeatureType.STATE, shape=(3,))
        observation[OBS_STATE] = torch.zeros(2, 3)
    original = {key: value.clone() for key, value in observation.items()}
    config = ACTConfig(
        input_features=features,
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        chunk_size=3,
        n_action_steps=2,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        dropout=0.0,
        use_vae=use_vae,
        pretrained_backbone_weights=None,
        device="cpu",
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        policy = ACTPolicy(config)
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.01)
        old_weight = policy.model.action_head.weight.detach().clone()
        batch = {
            **observation,
            ACTION: torch.linspace(-0.5, 0.5, 12).reshape(2, 3, 2),
            "action_is_pad": torch.tensor([[False, False, True], [False, False, False]]),
        }
        loss, details = policy(batch)
        assert torch.isfinite(loss)
        assert ("kld_loss" in details) == use_vae
        loss.backward()
        gradients = [parameter.grad for parameter in policy.parameters() if parameter.grad is not None]
        assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
        assert any(torch.count_nonzero(gradient) for gradient in gradients)
        optimizer.step()
        assert not torch.equal(policy.model.action_head.weight, old_weight)

    policy.eval()
    chunk = policy.predict_action_chunk(observation)
    assert chunk.shape == (2, 3, 2)
    assert torch.isfinite(chunk).all()
    for step in range(5):
        torch.testing.assert_close(policy.select_action(observation), chunk[:, step % 2])
    policy.reset()
    torch.testing.assert_close(policy.select_action(observation), chunk[:, 0])
    assert observation.keys() == original.keys()
    for key in original:
        torch.testing.assert_close(observation[key], original[key], rtol=0, atol=0)
