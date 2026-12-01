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
from torch import nn

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.utils import get_output_shape
from lerobot.utils.constants import ACTION, OBS_STATE

IMAGE_KEY = "observation.images.camera"


def _make_policy(kind: str, image_size: int):
    common = {
        "device": "cpu",
        "input_features": {
            IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, image_size, image_size)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        "output_features": {ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        "n_obs_steps": 2,
        "pretrained_backbone_weights": None,
        "crop_shape": None,
        "spatial_softmax_num_keypoints": 4,
    }
    if kind == "diffusion":
        pytest.importorskip("diffusers")
        from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        return DiffusionPolicy(
            DiffusionConfig(
                **common,
                horizon=8,
                n_action_steps=4,
                down_dims=(16, 32),
                diffusion_step_embed_dim=16,
                num_train_timesteps=4,
                num_inference_steps=2,
            )
        )

    from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
    from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy

    return VQBeTPolicy(
        VQBeTConfig(
            **common,
            n_action_pred_token=1,
            action_chunk_size=2,
            n_vqvae_training_steps=1,
            vqvae_n_embed=4,
            vqvae_embedding_dim=8,
            vqvae_enc_hidden_dim=16,
            gpt_input_dim=16,
            gpt_output_dim=16,
            gpt_hidden_dim=16,
            gpt_n_head=2,
            gpt_n_layer=1,
            gpt_block_size=16,
            dropout=0.0,
            offset_loss_weight=1.0,
        )
    )


@pytest.mark.parametrize("kind", ["diffusion", "vqbet"])
@pytest.mark.parametrize("image_size", [32, 96])
def test_rgb_policy_shape_inference_preserves_batch_norm(kind: str, image_size: int):
    torch.manual_seed(17)
    policy = _make_policy(kind, image_size)
    batch_norms = [module for module in policy.modules() if isinstance(module, nn.BatchNorm2d)]
    assert batch_norms
    for module in batch_norms:
        # Construction has not consumed a training batch, including the RGB shape probe.
        assert module.training
        assert module.num_batches_tracked.item() == 0
        torch.testing.assert_close(module.running_mean, torch.zeros_like(module.running_mean))
        torch.testing.assert_close(module.running_var, torch.ones_like(module.running_var))

    batch = {
        IMAGE_KEY: torch.rand(2, 2, 3, image_size, image_size),
        OBS_STATE: torch.randn(2, 2, 2),
        ACTION: torch.randn(2, 8 if kind == "diffusion" else 3, 2),
    }
    if kind == "diffusion":
        batch["action_is_pad"] = torch.zeros(2, 8, dtype=torch.bool)
        trained_weight = policy.diffusion.unet.final_conv[-1].weight
    else:
        trained_weight = policy.vqbet.policy.transformer.h[0].attn.c_attn.weight
    initial_weight = trained_weight.detach().clone()
    optimizer = policy.config.get_optimizer_preset().build(policy.get_optim_params())
    # VQ-BeT first learns its action codebook, then executes two RGB/BeT training steps.
    for _ in range(2 if kind == "diffusion" else 3):
        optimizer.zero_grad()
        loss, _ = policy(batch)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
    assert trained_weight.grad is not None
    assert torch.count_nonzero(trained_weight.grad) > 0
    assert not torch.equal(trained_weight, initial_weight)
    assert all(module.num_batches_tracked.item() == 2 for module in batch_norms)

    policy.eval()
    observation = {key: batch[key][:, -1] for key in (IMAGE_KEY, OBS_STATE)}
    action = policy.select_action(observation)
    assert action.shape == (2, 2)
    assert torch.isfinite(action).all()
    assert all(module.num_batches_tracked.item() == 2 for module in batch_norms)


@pytest.mark.parametrize("training", [True, False])
def test_shape_inference_restores_mixed_modes_without_changing_state(training: bool):
    module = nn.Sequential(nn.Conv2d(3, 4, 1), nn.BatchNorm2d(4), nn.Dropout2d(0.5))
    module.train(training)
    module[1].train(not training)
    module[1].running_mean.fill_(2)
    module[1].running_var.fill_(3)
    module[1].num_batches_tracked.fill_(7)
    modes = [child.training for child in module.modules()]
    state = {key: value.clone() for key, value in module.state_dict().items()}
    rng_state = torch.get_rng_state()

    assert get_output_shape(module, (2, 3, 4, 4)) == (2, 4, 4, 4)

    assert [child.training for child in module.modules()] == modes
    torch.testing.assert_close(module.state_dict(), state, rtol=0, atol=0)
    assert torch.equal(torch.get_rng_state(), rng_state)


def test_shape_inference_restores_modes_after_forward_failure():
    module = nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(10, 2))
    module[2].eval()
    modes = [child.training for child in module.modules()]
    state = {key: value.clone() for key, value in module.state_dict().items()}

    with pytest.raises(RuntimeError, match="mat1 and mat2 shapes"):
        get_output_shape(module, (2, 3, 2, 2))

    assert [child.training for child in module.modules()] == modes
    torch.testing.assert_close(module.state_dict(), state, rtol=0, atol=0)


def test_shape_inference_without_training_dependent_layers():
    module = nn.Sequential(nn.Conv2d(3, 4, 3), nn.ReLU(), nn.Flatten())
    assert get_output_shape(module, (1, 3, 8, 8)) == (1, 144)
    assert all(child.training for child in module.modules())
