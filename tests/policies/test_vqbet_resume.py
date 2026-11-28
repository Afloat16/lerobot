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

from copy import deepcopy

import pytest
import torch

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
from lerobot.policies.vqbet.modeling_vqbet import VQBeTHead, VQBeTPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE


def _config():
    return VQBeTConfig(
        device="cpu",
        n_obs_steps=2,
        n_action_pred_token=1,
        action_chunk_size=2,
        n_vqvae_training_steps=3,
        vqvae_n_embed=4,
        vqvae_embedding_dim=8,
        vqvae_enc_hidden_dim=16,
        gpt_block_size=16,
        gpt_input_dim=16,
        gpt_output_dim=16,
        gpt_hidden_dim=16,
        gpt_n_layer=1,
        gpt_n_head=2,
        pretrained_backbone_weights=None,
        crop_shape=None,
        spatial_softmax_num_keypoints=4,
        input_features={
            f"{OBS_IMAGES}.front": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
    )


@pytest.mark.parametrize("sharded", [False, True])
def test_vqbet_checkpoint_resumes_discretization_before_switching_training_phase(tmp_path, sharded):
    config = _config()
    policy = VQBeTPolicy(config)
    if sharded:
        policy._max_shard_size = "30MB"
    optimizer = torch.optim.Adam(policy.vqbet.action_head.parameters(), lr=1e-3)
    batch = {
        f"{OBS_IMAGES}.front": torch.zeros(2, 2, 3, 64, 64),
        OBS_STATE: torch.zeros(2, 2, 4),
        ACTION: torch.randn(2, 3, 2),
    }

    for _ in range(2):
        optimizer.zero_grad()
        loss, _ = policy(batch)
        loss.backward()
        optimizer.step()
    optimizer_state = deepcopy(optimizer.state_dict())
    policy.save_pretrained(tmp_path)
    assert (tmp_path / "model.safetensors.index.json").exists() is sharded

    restored = VQBeTPolicy.from_pretrained(tmp_path, local_files_only=True, strict=True)
    restored.train()
    restored_optimizer = torch.optim.Adam(restored.vqbet.action_head.parameters(), lr=1e-3)
    restored_optimizer.load_state_dict(optimizer_state)
    assert int(restored.vqbet.action_head.vqvae_model.optimized_steps) == 2

    # The next real update must finish phase 1 at the same step as uninterrupted training.
    losses = []
    for current, current_optimizer in [(policy, optimizer), (restored, restored_optimizer)]:
        current_optimizer.zero_grad()
        loss, metrics = current(batch)
        assert "n_different_codes" in metrics
        losses.append(loss.detach())
        loss.backward()
        current_optimizer.step()
        vqvae = current.vqbet.action_head.vqvae_model
        assert int(vqvae.optimized_steps) == config.n_vqvae_training_steps
        assert vqvae.discretized.item()
        assert vqvae.vq_layer.freeze_codebook.item()
    torch.testing.assert_close(losses[0], losses[1], rtol=0, atol=0)
    for name, value in policy.vqbet.action_head.state_dict().items():
        torch.testing.assert_close(value, restored.vqbet.action_head.state_dict()[name], rtol=0, atol=0)

    # The restored policy now runs the real GPT/action-head training path.
    next_loss, metrics = restored(batch)
    assert torch.isfinite(next_loss)
    assert "classification_loss" in metrics
    assert "n_different_codes" not in metrics


def test_legacy_vqbet_checkpoint_without_step_counter_still_loads_strictly():
    head = VQBeTHead(_config())
    state = head.state_dict()
    state.pop("vqvae_model.optimized_steps", None)
    restored = VQBeTHead(_config())
    restored.load_state_dict(state, strict=True)
    assert int(restored.vqvae_model.optimized_steps) == 0

    # Accepting the new optional counter must not hide unrelated missing weights.
    del state["vqvae_model.encoder.0.weight"]
    with pytest.raises(RuntimeError, match="vqvae_model.encoder.0.weight"):
        restored.load_state_dict(state, strict=True)
