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

from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from safetensors.torch import save_file
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from lerobot.configs import FeatureType, PolicyFeature
from lerobot.optim.optimizers import load_optimizer_state, save_optimizer_state
from lerobot.optim.schedulers import load_scheduler_state, save_scheduler_state
from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

IMAGE_KEY = f"{OBS_IMAGES}.camera"
COUNTER_KEY = "vqbet.action_head.vqvae_model.optimized_steps"


def _make_policy() -> VQBeTPolicy:
    config = VQBeTConfig(
        device="cpu",
        input_features={
            IMAGE_KEY: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        n_obs_steps=2,
        n_action_pred_token=1,
        action_chunk_size=2,
        n_vqvae_training_steps=3,
        vqvae_n_embed=4,
        vqvae_embedding_dim=8,
        vqvae_enc_hidden_dim=16,
        gpt_input_dim=16,
        gpt_output_dim=16,
        gpt_hidden_dim=16,
        gpt_n_head=2,
        gpt_n_layer=1,
        gpt_block_size=16,
        spatial_softmax_num_keypoints=4,
        dropout=0.0,
        offset_loss_weight=1.0,
        pretrained_backbone_weights=None,
        crop_shape=None,
        scheduler_warmup_steps=2,
    )
    return VQBeTPolicy(config).train()


def _optimization(policy: VQBeTPolicy) -> tuple[Optimizer, LRScheduler]:
    optimizer = policy.config.get_optimizer_preset().build(policy.get_optim_params())
    scheduler = policy.config.get_scheduler_preset().build(optimizer, num_training_steps=8)
    return optimizer, scheduler


def _batch() -> dict[str, torch.Tensor]:
    return {
        IMAGE_KEY: torch.rand(2, 2, 3, 96, 96),
        OBS_STATE: torch.randn(2, 2, 2),
        ACTION: torch.randn(2, 3, 2),
    }


def _step(
    policy: VQBeTPolicy, optimizer: Optimizer, scheduler: LRScheduler, batch: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, dict]:
    policy.train()
    optimizer.zero_grad()
    loss, metrics = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=10.0)
    optimizer.step()
    scheduler.step()
    return loss.detach(), metrics


@pytest.mark.parametrize("resume_after", [1, 2, 3])
@pytest.mark.parametrize("sharded", [False, True])
def test_vqbet_resume_preserves_pretraining_phase(resume_after: int, sharded: bool, tmp_path: Path) -> None:
    torch.manual_seed(17)
    policy = _make_policy()
    optimizer, scheduler = _optimization(policy)
    batch = _batch()
    for _ in range(resume_after):
        _step(policy, optimizer, scheduler, batch)

    # Keep only one full ResNet checkpoint on disk at a time.
    with TemporaryDirectory(dir=tmp_path) as directory:
        directory = Path(directory)
        model_dir, training_dir = directory / "model", directory / "training"
        training_dir.mkdir()
        if sharded:
            policy._max_shard_size = 4_000_000
        policy.save_pretrained(model_dir)
        save_optimizer_state(optimizer, training_dir)
        save_scheduler_state(scheduler, training_dir)

        resumed = VQBeTPolicy.from_pretrained(model_dir, strict=True)
        resumed_optimizer, resumed_scheduler = _optimization(resumed)
        load_optimizer_state(resumed_optimizer, training_dir)
        load_scheduler_state(resumed_scheduler, training_dir)

    for step in range(resume_after + 1, 5):
        rng_state = torch.get_rng_state()
        expected_loss, expected_metrics = _step(policy, optimizer, scheduler, batch)
        torch.set_rng_state(rng_state)
        actual_loss, actual_metrics = _step(resumed, resumed_optimizer, resumed_scheduler, batch)

        # Both runs must freeze RVQ after the same number of pretraining calls, then train BeT.
        assert bool(resumed.vqbet.action_head.vqvae_model.discretized) == (step >= 3)
        assert actual_metrics.keys() == expected_metrics.keys()
        torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
        torch.testing.assert_close(resumed.state_dict(), policy.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(resumed_optimizer.state_dict(), optimizer.state_dict(), rtol=0, atol=0)
        assert resumed_scheduler.state_dict() == scheduler.state_dict()

    assert "classification_loss" in actual_metrics
    observation = {key: batch[key][:, -1] for key in (IMAGE_KEY, OBS_STATE)}
    policy.eval()
    resumed.eval()
    rng_state = torch.get_rng_state()
    expected_action = policy.select_action(dict(observation))
    torch.set_rng_state(rng_state)
    torch.testing.assert_close(resumed.select_action(dict(observation)), expected_action, rtol=0, atol=0)


def test_vqbet_legacy_checkpoint_remains_strictly_loadable(tmp_path: Path) -> None:
    torch.manual_seed(17)
    policy = _make_policy()
    optimizer, scheduler = _optimization(policy)
    batch = _batch()
    for _ in range(3):
        _step(policy, optimizer, scheduler, batch)

    with TemporaryDirectory(dir=tmp_path) as directory:
        directory = Path(directory)
        policy.save_pretrained(directory)
        legacy_state = {key: value for key, value in policy.state_dict().items() if key != COUNTER_KEY}
        save_file(legacy_state, directory / "model.safetensors")

        legacy = VQBeTPolicy.from_pretrained(directory, strict=True)
        assert legacy.vqbet.action_head.vqvae_model.discretized
        assert int(legacy.vqbet.action_head.vqvae_model.optimized_steps) == 0
        observation = {key: batch[key][:, -1] for key in (IMAGE_KEY, OBS_STATE)}
        policy.eval()
        rng_state = torch.get_rng_state()
        expected_action = policy.select_action(dict(observation))
        torch.set_rng_state(rng_state)
        torch.testing.assert_close(legacy.select_action(dict(observation)), expected_action, rtol=0, atol=0)

        # Only the newly persisted counter is optional; unrelated missing weights must still fail.
        del legacy_state["vqbet.action_token"]
        save_file(legacy_state, directory / "model.safetensors")
        with pytest.raises(RuntimeError, match="action_token"):
            VQBeTPolicy.from_pretrained(directory, strict=True)
