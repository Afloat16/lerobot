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

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.vqbet.configuration_vqbet import VQBeTConfig
from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
from lerobot.policies.vqbet.vqbet_utils import CausalSelfAttention
from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_STATE


def _reference_attention(module, x):
    """Explicit masked attention used by existing VQ-BeT checkpoints."""
    batch, length, width = x.shape
    heads = module.gpt_n_head
    q, k, v = (
        value.reshape(batch, length, heads, width // heads).transpose(1, 2)
        for value in module.c_attn(x).split(width, dim=-1)
    )
    scores = (q @ k.transpose(-1, -2)) / (width // heads) ** 0.5
    scores = scores.masked_fill(module.bias[:, :, :length, :length] == 0, -torch.inf)
    values = (scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, width)
    return module.c_proj(values)


@pytest.mark.parametrize("length", [1, 17, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_attention_outputs_and_gradients_match_reference(length, dtype):
    torch.manual_seed(7)
    config = VQBeTConfig(gpt_hidden_dim=32, gpt_n_head=4, gpt_block_size=128, dropout=0.0)
    attention = CausalSelfAttention(config).to(dtype=dtype)
    reference = deepcopy(attention)
    # Existing checkpoint mask buffers remain loadable with strict=True.
    assert "bias" in reference.state_dict()
    attention.load_state_dict(reference.state_dict(), strict=True)
    inputs = torch.randn(2, length, 32, dtype=dtype, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    output = attention(inputs)
    expected = _reference_attention(reference, reference_inputs)
    torch.testing.assert_close(output, expected)
    gradient = torch.randn_like(output)
    output.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(inputs.grad, reference_inputs.grad)
    for parameter, reference_parameter in zip(attention.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, reference_parameter.grad)


def test_attention_is_causal_in_forward_and_backward():
    torch.manual_seed(8)
    attention = CausalSelfAttention(
        VQBeTConfig(gpt_hidden_dim=32, gpt_n_head=4, gpt_block_size=32, dropout=0.2)
    ).eval()
    inputs = torch.randn(2, 12, 32, requires_grad=True)
    changed = inputs.detach().clone()
    changed[:, 5:] += 100
    output = attention(inputs)
    torch.testing.assert_close(output[:, :5], attention(changed)[:, :5])
    output[:, :5].square().sum().backward()
    assert torch.count_nonzero(inputs.grad[:, 5:]) == 0


def test_attention_dropout_is_disabled_in_eval():
    torch.manual_seed(9)
    attention = CausalSelfAttention(
        VQBeTConfig(gpt_hidden_dim=32, gpt_n_head=4, gpt_block_size=32, dropout=1.0)
    )
    # Isolate attention dropout from the independent residual dropout.
    attention.resid_dropout.p = 0.0
    inputs = torch.randn(2, 7, 32)
    attention.train()
    torch.testing.assert_close(attention(inputs), attention.c_proj.bias.expand_as(inputs))
    attention.eval()
    expected = _reference_attention(attention, inputs)
    torch.testing.assert_close(attention(inputs), expected)
    torch.testing.assert_close(attention(inputs), attention(inputs))


def test_policy_trains_and_selects_actions_with_native_attention(tmp_path):
    torch.manual_seed(10)
    config = VQBeTConfig(
        device="cpu",
        input_features={
            OBS_STATE: PolicyFeature(type=FeatureType.STATE, shape=(2,)),
            OBS_IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 64, 64)),
        },
        output_features={ACTION: PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        pretrained_backbone_weights=None,
        crop_shape=None,
        n_obs_steps=2,
        n_action_pred_token=2,
        action_chunk_size=2,
        n_vqvae_training_steps=1,
        vqvae_n_embed=4,
        vqvae_embedding_dim=8,
        vqvae_enc_hidden_dim=16,
        gpt_block_size=32,
        gpt_input_dim=16,
        gpt_output_dim=16,
        gpt_hidden_dim=32,
        gpt_n_layer=2,
        gpt_n_head=4,
        dropout=0.1,
    )
    policy = VQBeTPolicy(config).train()
    batch = {
        OBS_STATE: torch.randn(2, config.n_obs_steps, 2),
        OBS_IMAGE: torch.rand(2, config.n_obs_steps, 3, 64, 64),
        ACTION: torch.randn(2, len(config.action_delta_indices), 2),
    }
    # Initialize the real action quantizer before the behavior-transformer phase.
    quantizer_loss, _ = policy(batch)
    assert torch.isfinite(quantizer_loss)
    assert policy.vqbet.action_head.vqvae_model.discretized.item()
    optimizer = torch.optim.Adam(policy.get_optim_params(), lr=1e-3)
    weight = policy.vqbet.policy.transformer.h[0].attn.c_attn.weight
    original = weight.detach().clone()
    loss, _ = policy(batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert weight.grad is not None and torch.isfinite(weight.grad).all()
    assert torch.count_nonzero(weight.grad) > 0
    optimizer.step()
    assert not torch.equal(weight, original)

    checkpoint = tmp_path / "policy"
    policy.save_pretrained(checkpoint)
    restored = VQBeTPolicy.from_pretrained(checkpoint, config=config)
    for name, value in policy.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
    policy = restored.eval()
    for _ in range(config.action_chunk_size + 1):
        action = policy.select_action({key: value[:, -1] for key, value in batch.items() if key != ACTION})
        assert action.shape == (2, 2)
        assert torch.isfinite(action).all()
