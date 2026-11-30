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

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

import torch  # noqa: E402

from lerobot.policies.gaussian_actor.modeling_gaussian_actor import (  # noqa: E402
    SpatialLearnedEmbeddings as ActorSpatialEmbeddings,
)
from lerobot.rewards.classifier.modeling_classifier import (  # noqa: E402
    SpatialLearnedEmbeddings as ClassifierSpatialEmbeddings,
)

pytestmark = pytest.mark.dataset


@pytest.fixture(params=[ActorSpatialEmbeddings, ClassifierSpatialEmbeddings], ids=["actor", "classifier"])
def embedding_class(request):
    return request.param


def _forward(module, features):
    if isinstance(module, ClassifierSpatialEmbeddings):
        features = SimpleNamespace(last_hidden_state=features)
    return module(features)


def _broadcast_reference(features, kernel):
    return (features.unsqueeze(-1) * kernel).sum(dim=(2, 3)).flatten(1)


def _assert_forward_and_gradients(module, features, autocast=False):
    reference_features = features.detach().clone().requires_grad_()
    reference_kernel = module.kernel.detach().clone().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16) if autocast else nullcontext():
        expected = _broadcast_reference(reference_features, reference_kernel)
        actual = _forward(module, features)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape

    weight = torch.randn_like(expected)
    actual_gradients = torch.autograd.grad(actual, (features, module.kernel), weight)
    expected_gradients = torch.autograd.grad(expected, (reference_features, reference_kernel), weight)
    for observed, reference in zip((actual, *actual_gradients), (expected, *expected_gradients), strict=True):
        # Matrix multiplication and pointwise products can round at different stages.
        if observed.dtype == torch.bfloat16:
            tolerance = {"rtol": 2e-2, "atol": 2e-2}
        elif observed.dtype == torch.float16:
            tolerance = {"rtol": 3e-3, "atol": 3e-3}
        elif observed.dtype == torch.float64:
            tolerance = {"rtol": 1e-12, "atol": 1e-12}
        else:
            tolerance = {"rtol": 2e-5, "atol": 2e-6}
        torch.testing.assert_close(observed, reference, **tolerance)


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("layout", ["contiguous", "channels_last", "strided"])
@pytest.mark.parametrize(
    "feature_dtype,kernel_dtype",
    [(torch.float64, torch.float64), (torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
)
def test_spatial_embeddings_forward_and_gradients(
    embedding_class, batch_size, layout, feature_dtype, kernel_dtype
):
    torch.manual_seed(4)
    features = torch.randn(batch_size, 5, 3, 4, dtype=feature_dtype)
    if layout == "channels_last":
        features = features.contiguous(memory_format=torch.channels_last)
    elif layout == "strided":
        features = torch.randn(batch_size, 5, 6, 8, dtype=feature_dtype)[:, :, ::2, ::2]
    features.requires_grad_()
    module = embedding_class(height=3, width=4, channel=5, num_features=3).to(kernel_dtype)

    _assert_forward_and_gradients(module, features)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_spatial_embeddings_low_precision_parameters(embedding_class, dtype):
    torch.manual_seed(4)
    features = torch.randn(4, 5, 3, 4, dtype=dtype, requires_grad=True)
    module = embedding_class(height=3, width=4, channel=5, num_features=3).to(dtype)

    _assert_forward_and_gradients(module, features)


def test_spatial_embeddings_preserve_autocast_promotion(embedding_class):
    torch.manual_seed(4)
    encoder = torch.nn.Conv2d(3, 5, kernel_size=1)
    module = embedding_class(height=3, width=4, channel=5, num_features=3)
    images = torch.randn(4, 3, 3, 4)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        features = encoder(images)
        assert features.dtype == torch.bfloat16
        assert _forward(module, features).dtype == torch.float32
    _assert_forward_and_gradients(module, features, autocast=True)


def test_classifier_spatial_embeddings_without_batch():
    torch.manual_seed(4)
    features = torch.randn(5, 3, 4, requires_grad=True)
    module = ClassifierSpatialEmbeddings(height=3, width=4, channel=5, num_features=3)

    expected = _broadcast_reference(features.unsqueeze(0), module.kernel).squeeze(0)
    actual = _forward(module, features)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.shape == (15,)


def test_spatial_embeddings_compile_preserves_reduction(embedding_class):
    torch.manual_seed(4)
    module = embedding_class(height=3, width=4, channel=5, num_features=3)
    features = torch.randn(4, 5, 3, 4)
    compiled = torch.compile(module, backend="eager", fullgraph=True)
    inputs = (
        SimpleNamespace(last_hidden_state=features)
        if embedding_class is ClassifierSpatialEmbeddings
        else features
    )

    actual = compiled(inputs)
    expected = _broadcast_reference(features, module.kernel)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_spatial_embeddings_avoid_broadcast_sized_allocation(embedding_class):
    features = torch.randn(16, 8, 5, 5)
    module = embedding_class(height=5, width=5, channel=8, num_features=4)
    broadcast_bytes = features.numel() * module.num_features * features.element_size()

    with torch.no_grad(), torch.profiler.profile(profile_memory=True) as profiler:
        output = _forward(module, features)

    assert output.shape == (16, 32)
    largest_allocation = max(event.self_cpu_memory_usage for event in profiler.events())
    assert largest_allocation < broadcast_bytes // 2
