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
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_STATE


@pytest.mark.parametrize("coefficient", [-1.0, -0.01, 0.0, 0.01, 1.0])
@pytest.mark.parametrize("chunk_size", [1, 100])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_temporal_ensemble_matches_stable_offline_average(coefficient, chunk_size, dtype):
    generator = torch.Generator().manual_seed(0)
    chunks = 2 * torch.rand(2, 103, chunk_size, 3, generator=generator, dtype=dtype) - 1
    original = chunks.clone()
    ensembler = ACTTemporalEnsembler(coefficient, chunk_size)

    for step in range(chunks.shape[1]):
        count = min(step + 1, chunk_size)
        offsets = torch.arange(count - 1, -1, -1)
        prediction_steps = torch.arange(step - count + 1, step + 1)
        predictions = chunks[:, prediction_steps, offsets]
        weights = torch.softmax(-coefficient * torch.arange(count, dtype=torch.float64), dim=0)
        expected = (predictions.double() * weights[None, :, None]).sum(dim=1)

        actual = ensembler.update(chunks[:, step])

        assert actual.dtype == dtype
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.double(), expected, rtol=2e-5, atol=2e-5)

    torch.testing.assert_close(chunks, original, rtol=0, atol=0)
    ensembler.reset()
    torch.testing.assert_close(ensembler.update(chunks[:, 0]), chunks[:, 0, 0], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_negative_coefficient_preserves_bounded_constant_actions(dtype):
    ensembler = ACTTemporalEnsembler(-1.0, 100)
    actions = torch.full((2, 100, 3), 0.25, dtype=dtype)
    for _ in range(103):
        actual = ensembler.update(actions)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, actions[:, 0], rtol=0.01, atol=0.001)


def test_act_policy_select_action_with_negative_temporal_coefficient():
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(4,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        chunk_size=100,
        n_action_steps=1,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        latent_dim=4,
        temporal_ensemble_coeff=-1.0,
        use_vae=False,
        pretrained_backbone_weights=None,
        device="cpu",
    )
    with torch.random.fork_rng():
        torch.manual_seed(0)
        policy = ACTPolicy(config).eval()
    observation = {OBS_STATE: torch.zeros(2, 4), OBS_ENV_STATE: torch.zeros(2, 4)}
    chunk = policy.predict_action_chunk(observation)
    assert torch.isfinite(chunk).all()

    for step in range(103):
        count = min(step + 1, config.chunk_size)
        weights = torch.softmax(torch.arange(count, dtype=torch.float64), dim=0)
        expected = (chunk[:, :count].flip(1).double() * weights[None, :, None]).sum(dim=1)
        actual = policy.select_action(observation)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual.double(), expected, rtol=2e-5, atol=2e-5)

    policy.reset()
    torch.testing.assert_close(policy.select_action(observation), chunk[:, 0])
