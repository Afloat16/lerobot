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

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from safetensors.torch import load_file, save_file

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
from lerobot.utils.constants import ACTION, OBS_STATE

IMAGE_KEY = "observation.images.camera"


def make_policy() -> VQBeTPolicy:
    return VQBeTPolicy(
        VQBeTConfig(
            device="cpu",
            input_features={
                IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 84, 84)),
                OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(6,)),
            },
            output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(6,))},
            n_obs_steps=1,
            n_action_pred_token=1,
            action_chunk_size=2,
            crop_shape=None,
            pretrained_backbone_weights=None,
            spatial_softmax_num_keypoints=4,
            n_vqvae_training_steps=4,
            vqvae_n_embed=8,
            vqvae_embedding_dim=16,
            vqvae_enc_hidden_dim=16,
            gpt_input_dim=32,
            gpt_output_dim=32,
            gpt_hidden_dim=32,
            gpt_n_head=4,
            gpt_n_layer=1,
            gpt_block_size=16,
            dropout=0,
        )
    )


def make_batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(51)
    return {
        IMAGE_KEY: torch.rand(2, 1, 3, 84, 84, generator=generator),
        OBS_STATE: torch.randn(2, 1, 6, generator=generator),
        ACTION: torch.randn(2, 2, 6, generator=generator),
    }


def train_step(
    policy: VQBeTPolicy, optimizer: torch.optim.Optimizer, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, dict]:
    policy.train()
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = policy(batch)
    loss.backward()
    optimizer.step()
    return loss.detach(), metrics


@pytest.mark.parametrize("sharded", [False, True])
def test_save_pretrained_resumes_the_discretization_boundary(tmp_path: Path, sharded: bool) -> None:
    torch.manual_seed(18)
    uninterrupted = make_policy()
    optimizer = torch.optim.SGD(uninterrupted.parameters(), lr=0.001)
    batch = make_batch()
    for _ in range(2):
        train_step(uninterrupted, optimizer, batch)

    if sharded:
        uninterrupted._max_shard_size = "5MB"
    with TemporaryDirectory(dir=tmp_path) as checkpoint:
        uninterrupted.save_pretrained(checkpoint)
        assert (Path(checkpoint) / "model.safetensors.index.json").is_file() == sharded
        resumed = VQBeTPolicy.from_pretrained(checkpoint, local_files_only=True, strict=True)
    resumed_optimizer = torch.optim.SGD(resumed.parameters(), lr=0.001)
    original_vqvae = uninterrupted.vqbet.action_head.vqvae_model
    resumed_vqvae = resumed.vqbet.action_head.vqvae_model
    assert resumed_vqvae.optimized_steps == original_vqvae.optimized_steps == 2

    for expected_step in (3, 4):
        original_loss, _ = train_step(uninterrupted, optimizer, batch)
        resumed_loss, _ = train_step(resumed, resumed_optimizer, batch)
        torch.testing.assert_close(resumed_loss, original_loss, rtol=0, atol=0)
        assert resumed_vqvae.optimized_steps == original_vqvae.optimized_steps == expected_step
        assert bool(resumed_vqvae.discretized) == bool(original_vqvae.discretized) == (expected_step == 4)
        assert bool(resumed_vqvae.vq_layer.freeze_codebook) == (expected_step == 4)

    torch.manual_seed(93)
    original_loss, original_metrics = train_step(uninterrupted, optimizer, batch)
    torch.manual_seed(93)
    resumed_loss, resumed_metrics = train_step(resumed, resumed_optimizer, batch)
    assert "classification_loss" in resumed_metrics and "classification_loss" in original_metrics
    torch.testing.assert_close(resumed_loss, original_loss, rtol=0, atol=0)
    for key, tensor in uninterrupted.state_dict().items():
        torch.testing.assert_close(resumed.state_dict()[key], tensor, rtol=0, atol=0)


def test_validation_does_not_advance_discretization() -> None:
    torch.manual_seed(18)
    policy = make_policy()
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.001)
    batch = make_batch()
    for _ in range(2):
        train_step(policy, optimizer, batch)
    before = {key: value.clone() for key, value in policy.state_dict().items()}
    policy.eval()
    with torch.no_grad():
        for _ in range(2):
            loss, _ = policy(batch)
            assert torch.isfinite(loss)
    vqvae = policy.vqbet.action_head.vqvae_model
    assert vqvae.optimized_steps == 2
    assert not bool(vqvae.discretized)
    assert not bool(vqvae.vq_layer.freeze_codebook)
    for key, tensor in policy.state_dict().items():
        torch.testing.assert_close(tensor, before[key], rtol=0, atol=0)


@pytest.mark.parametrize("completed", [False, True])
def test_legacy_safetensors_without_progress_load_strictly(tmp_path: Path, completed: bool) -> None:
    policy = make_policy()
    policy.vqbet.action_head.vqvae_model.discretized.fill_(completed)
    policy.vqbet.action_head.vqvae_model.vq_layer.freeze_codebook.fill_(completed)
    with TemporaryDirectory(dir=tmp_path) as checkpoint:
        policy.save_pretrained(checkpoint)
        weights = Path(checkpoint) / "model.safetensors"
        state = {key: value.clone() for key, value in load_file(weights).items()}
        state = {key: value for key, value in state.items() if not key.endswith("._optimized_steps")}
        save_file(state, weights)
        restored = VQBeTPolicy.from_pretrained(checkpoint, local_files_only=True, strict=True)
    restored_vqvae = restored.vqbet.action_head.vqvae_model
    assert restored_vqvae.optimized_steps == 0
    assert bool(restored_vqvae.discretized) == completed
    assert bool(restored_vqvae.vq_layer.freeze_codebook) == completed
