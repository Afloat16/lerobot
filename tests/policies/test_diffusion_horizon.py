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

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


@pytest.mark.parametrize(
    "down_dims,horizon", [((16,), 3), ((16, 32), 6), ((16, 32, 64), 12), ((16, 32, 64), 16)]
)
def test_diffusion_compatible_horizons_train_and_predict(down_dims, horizon, tmp_path):
    pytest.importorskip("diffusers")
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

    torch.manual_seed(17)
    config = DiffusionConfig(
        device="cpu",
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(3,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        n_obs_steps=2,
        n_action_steps=horizon - 1,
        horizon=horizon,
        down_dims=down_dims,
        diffusion_step_embed_dim=16,
        noise_scheduler_type="DDIM",
        num_train_timesteps=4,
        num_inference_steps=2,
        pretrained_backbone_weights=None,
    )
    policy = DiffusionPolicy(config)
    batch = {
        OBS_STATE: torch.randn(2, 2, 2),
        OBS_ENV_STATE: torch.randn(2, 2, 3),
        ACTION: torch.randn(2, horizon, 2),
        "action_is_pad": torch.zeros(2, horizon, dtype=torch.bool),
    }
    optimizer = config.get_optimizer_preset().build(policy.get_optim_params())
    weight = policy.diffusion.unet.final_conv[-1].weight
    original = weight.detach().clone()
    for _ in range(2):
        optimizer.zero_grad()
        loss, _ = policy(batch)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    assert weight.grad is not None
    assert torch.count_nonzero(weight.grad) > 0
    assert not torch.equal(weight, original)

    policy.eval()
    observations = {key: batch[key] for key in (OBS_STATE, OBS_ENV_STATE)}
    noise = torch.randn(2, horizon, 2)
    actions = policy.predict_action_chunk(observations, noise=noise.clone())
    assert actions.shape == (2, horizon - 1, 2)
    assert torch.isfinite(actions).all()

    policy.save_pretrained(tmp_path)
    restored = DiffusionPolicy.from_pretrained(tmp_path)
    restored.eval()
    assert restored.config.horizon == horizon
    restored_actions = restored.predict_action_chunk(observations, noise=noise.clone())
    torch.testing.assert_close(restored_actions, actions, rtol=0, atol=0)

    # Online action selection consumes the same predicted action chunk.
    online_observation = {key: value[:, -1] for key, value in observations.items()}
    for _ in range(horizon - 1):
        action = policy.select_action(online_observation, noise=noise.clone())
        assert action.shape == (2, 2)
        assert torch.isfinite(action).all()


@pytest.mark.parametrize("down_dims,horizon", [((16, 32), 5), ((16, 32, 64), 10)])
def test_diffusion_incompatible_horizons_still_rejected(down_dims, horizon):
    with pytest.raises(ValueError, match="integer multiple of the downsampling factor"):
        DiffusionConfig(down_dims=down_dims, horizon=horizon)
