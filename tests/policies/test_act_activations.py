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


@pytest.mark.parametrize("activation", ["relu", "gelu", "glu"])
@pytest.mark.parametrize("pre_norm", [False, True])
def test_act_activation_training_and_reload(activation, pre_norm, tmp_path):
    torch.manual_seed(42)
    config = ACTConfig(
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(3,)),
            OBS_ENV_STATE: PolicyFeature(type=FeatureType.ENV, shape=(4,)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        chunk_size=4,
        n_action_steps=4,
        dim_model=16,
        n_heads=2,
        dim_feedforward=32,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        latent_dim=4,
        feedforward_activation=activation,
        pre_norm=pre_norm,
        dropout=0.0,
        pretrained_backbone_weights=None,
        device="cpu",
    )
    policy = ACTPolicy(config).train()
    observations = {OBS_STATE: torch.randn(2, 3), OBS_ENV_STATE: torch.randn(2, 4)}
    batch = {
        **observations,
        ACTION: torch.randn(2, config.chunk_size, 2),
        "action_is_pad": torch.zeros(2, config.chunk_size, dtype=torch.bool),
    }

    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-3)
    loss, _ = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()
    for stack in (policy.model.vae_encoder, policy.model.encoder, policy.model.decoder):
        gradient = stack.layers[0].linear1.weight.grad
        assert gradient is not None and torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
    optimizer.step()

    policy.eval()
    actions = policy.predict_action_chunk(observations)
    assert actions.shape == (2, config.chunk_size, 2)
    assert torch.isfinite(actions).all()

    policy.save_pretrained(tmp_path)
    restored = ACTPolicy.from_pretrained(tmp_path)
    assert restored.config.feedforward_activation == activation
    torch.testing.assert_close(restored.predict_action_chunk(observations), actions)
