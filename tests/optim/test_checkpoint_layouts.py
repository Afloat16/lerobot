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

from lerobot.optim.ema import EMA, ConstantEMAConfig, load_ema_state, save_ema_state
from lerobot.optim.optimizers import load_optimizer_state, save_optimizer_state


def make_model(layout, dtype=torch.float32):
    if layout == "transpose":
        weight = torch.arange(24, dtype=dtype).reshape(4, 6).t()
    elif layout == "channels_last":
        weight = torch.arange(72, dtype=dtype).reshape(2, 3, 3, 4).to(memory_format=torch.channels_last)
    elif layout == "channels_last_3d":
        weight = (
            torch.arange(144, dtype=dtype).reshape(2, 3, 2, 3, 4).to(memory_format=torch.channels_last_3d)
        )
    else:
        weight = torch.arange(24, dtype=dtype).reshape(4, 6)
    weight.div_(100)
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(weight))
    return model


def make_optimizer(model, name):
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=0.01)
    return torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)


def step(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    model.weight.square().sum().backward()
    optimizer.step()


@pytest.mark.parametrize("layout", ["contiguous", "transpose", "channels_last", "channels_last_3d"])
@pytest.mark.parametrize("optimizer_name", ["adamw", "sgd"])
def test_optimizer_checkpoint_restores_the_next_update_without_changing_live_layout(
    tmp_path, layout, optimizer_name
):
    model = make_model(layout)
    optimizer = make_optimizer(model, optimizer_name)
    step(model, optimizer)
    tensors = {
        key: value for key, value in optimizer.state[model.weight].items() if isinstance(value, torch.Tensor)
    }
    originals = {key: (value.clone(), value.stride(), value.data_ptr()) for key, value in tensors.items()}

    save_optimizer_state(optimizer, tmp_path)

    for key, tensor in tensors.items():
        value, stride, pointer = originals[key]
        assert torch.equal(tensor, value)
        assert tensor.stride() == stride
        assert tensor.data_ptr() == pointer

    resumed = deepcopy(model)
    resumed_optimizer = make_optimizer(resumed, optimizer_name)
    load_optimizer_state(resumed_optimizer, tmp_path)
    step(model, optimizer)
    step(resumed, resumed_optimizer)
    assert torch.equal(model.weight, resumed.weight)
    for key, value in optimizer.state[model.weight].items():
        assert torch.equal(value, resumed_optimizer.state[resumed.weight][key])


@pytest.mark.parametrize("layout", ["contiguous", "transpose", "channels_last", "channels_last_3d"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ema_checkpoint_preserves_values_updates_and_live_layout(tmp_path, layout, dtype):
    model = make_model(layout, dtype)
    ema = EMA(model, ConstantEMAConfig(decay=0.9))
    ema.step(model)
    with torch.no_grad():
        model.weight.add_(0.125)
    ema.step(model)
    average = ema.averages["weight"]
    original = average.clone()
    stride, pointer = average.stride(), average.data_ptr()

    save_ema_state(ema, tmp_path)

    assert torch.equal(average, original)
    assert average.stride() == stride
    assert average.data_ptr() == pointer
    resumed = EMA(model, ConstantEMAConfig(decay=0.9))
    load_ema_state(resumed, tmp_path)
    assert resumed.num_updates == ema.num_updates
    assert torch.equal(resumed.averages["weight"], original)
    assert resumed.averages["weight"].stride() == stride
    with torch.no_grad():
        model.weight.add_(0.25)
    ema.step(model)
    resumed.step(model)
    assert torch.equal(ema.averages["weight"], resumed.averages["weight"])


def test_named_optimizer_checkpoint_handles_mixed_layouts(tmp_path):
    models = {
        name: make_model(layout) for name, layout in [("vision", "channels_last"), ("head", "transpose")]
    }
    optimizers = {name: make_optimizer(model, "adamw") for name, model in models.items()}
    for name, model in models.items():
        step(model, optimizers[name])
    save_optimizer_state(optimizers, tmp_path)
    resumed_models = deepcopy(models)
    resumed_optimizers = {name: make_optimizer(model, "adamw") for name, model in resumed_models.items()}
    load_optimizer_state(resumed_optimizers, tmp_path)
    for name, model in models.items():
        step(model, optimizers[name])
        step(resumed_models[name], resumed_optimizers[name])
        assert torch.equal(model.weight, resumed_models[name].weight)
