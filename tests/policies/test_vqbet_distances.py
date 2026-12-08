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

from lerobot.policies.vqbet.vqbet_utils import VectorQuantize, cdist


@pytest.mark.parametrize("codebook_size", [16, 64])
@pytest.mark.parametrize("seed", [0, 1, 3])
def test_quantizer_selects_exact_match_among_nearby_codes(codebook_size: int, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randn(1, 1, 256, generator=generator)
    codes = inputs[0].expand(codebook_size, -1).clone()
    codes += torch.randn(codebook_size, 256, generator=generator) * 0.0001
    codes[-1] = inputs[0, 0]
    quantizer = VectorQuantize(dim=256, codebook_size=codebook_size, ema_update=False).eval()
    with torch.no_grad():
        quantizer.codebook = codes

    expected_distances = torch.linalg.vector_norm(inputs.double().unsqueeze(2) - codes.double(), dim=-1)
    expected_indices = expected_distances.argmin(dim=-1)
    quantized, indices, _ = quantizer(inputs)

    assert expected_indices.item() == codebook_size - 1
    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(quantized, inputs, rtol=0, atol=0)
    assert torch.isfinite(cdist(inputs, codes.unsqueeze(0))).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("strided", [False, True])
def test_distances_and_gradients_match_coordinate_differences(dtype: torch.dtype, strided: bool) -> None:
    generator = torch.Generator().manual_seed(12)
    inputs = torch.randn(2, 3, 7, generator=generator, dtype=dtype)
    codes = torch.randn(2, 4, 7, generator=generator, dtype=dtype)
    codes[:, 0] = inputs[:, 0]
    if strided:
        inputs = inputs.transpose(1, 2).contiguous().transpose(1, 2)
        codes = codes.transpose(1, 2).contiguous().transpose(1, 2)
    inputs.requires_grad_()
    codes.requires_grad_()
    reference_inputs = inputs.detach().double().requires_grad_()
    reference_codes = codes.detach().double().requires_grad_()

    expected = torch.linalg.vector_norm(
        reference_inputs.unsqueeze(2) - reference_codes.unsqueeze(1), dim=-1
    ).to(dtype)
    actual = cdist(inputs, codes)
    direction = torch.randn(actual.shape, generator=generator, dtype=dtype)
    actual_gradients = torch.autograd.grad(actual, (inputs, codes), direction)
    expected_gradients = torch.autograd.grad(expected, (reference_inputs, reference_codes), direction)

    tolerance = {torch.float16: 0.003, torch.bfloat16: 0.02, torch.float32: 1e-5, torch.float64: 1e-12}[dtype]
    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        assert torch.isfinite(actual_gradient).all()
        torch.testing.assert_close(
            actual_gradient, expected_gradient.to(dtype), rtol=tolerance, atol=tolerance
        )


@pytest.mark.parametrize("learnable_codebook", [False, True])
def test_quantizer_cross_entropy_has_finite_matching_gradients(learnable_codebook: bool) -> None:
    generator = torch.Generator().manual_seed(0)
    inputs = (torch.randn(1, 16, 256, generator=generator) * 0.1).requires_grad_()
    quantizer = VectorQuantize(
        dim=256,
        codebook_size=16,
        ema_update=False,
        commitment_use_cross_entropy_loss=True,
        learnable_codebook=learnable_codebook,
    ).train()
    with torch.no_grad():
        quantizer.codebook = inputs[0].detach().clone()
    reference_inputs = inputs.detach().double().requires_grad_()
    reference_codes = quantizer.codebook.detach().double().requires_grad_()
    scores = -torch.linalg.vector_norm(
        reference_inputs.unsqueeze(2) - reference_codes.unsqueeze(0).unsqueeze(0), dim=-1
    )
    expected = (scores.logsumexp(dim=-1) - scores[0].diagonal()).mean()

    _, indices, loss = quantizer(inputs)
    torch.testing.assert_close(indices, torch.arange(16).unsqueeze(0))
    assert torch.isfinite(loss).all()
    torch.testing.assert_close(loss.sum().double(), expected, rtol=1e-6, atol=1e-6)
    loss.sum().backward()
    expected.backward()

    assert torch.isfinite(inputs.grad).all()
    torch.testing.assert_close(inputs.grad.double(), reference_inputs.grad, rtol=2e-5, atol=1e-7)
    if learnable_codebook:
        assert torch.isfinite(quantizer._codebook.embed.grad).all()
        torch.testing.assert_close(
            quantizer._codebook.embed.grad[0].double(), reference_codes.grad, rtol=2e-5, atol=1e-7
        )
