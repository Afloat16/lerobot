from collections import deque

import numpy as np
import pytest
import torch

from lerobot.processor import (
    AbsoluteActionsProcessorStep,
    RelativeActionsProcessorStep,
    make_policy_processor_pipelines,
)
from lerobot.utils.constants import OBS_STATE


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize("numpy_buffer", [False, True])
def test_queued_relative_actions_keep_a_snapshot_of_reused_observation_storage(stacked, numpy_buffer):
    relative = RelativeActionsProcessorStep(
        enabled=True, exclude_joints=["gripper"], action_names=["arm", "gripper"]
    )
    preprocessor, postprocessor = make_policy_processor_pipelines(
        [relative], [AbsoluteActionsProcessorStep(enabled=True, relative_step=relative)]
    )
    queue = deque()
    relative.bind_action_queue(lambda: len(queue))
    shape = (1, 2, 2) if stacked else (1, 2)
    buffer = np.zeros(shape, dtype=np.float32) if numpy_buffer else torch.zeros(shape)
    state = torch.from_numpy(buffer) if numpy_buffer else buffer
    deltas = torch.tensor([[1.0, 20.0], [2.0, 50.0], [3.0, 80.0]])

    actions = []
    for position in [10.0, 11.0, 12.0, 30.0, 31.0, 32.0]:
        # A vector environment or downstream processor can update the same storage.
        buffer[..., 0] = position
        buffer[..., 1] = 5.0
        preprocessor({OBS_STATE: state})
        if not queue:
            queue.extend(deltas.unbind(0))
        actions.append(postprocessor(queue.popleft().unsqueeze(0)))

    expected = torch.tensor(
        [[11.0, 20.0], [12.0, 50.0], [13.0, 80.0], [31.0, 20.0], [32.0, 50.0], [33.0, 80.0]]
    )
    torch.testing.assert_close(torch.cat(actions), expected, atol=0, rtol=0)
    torch.testing.assert_close(state[..., 0], torch.full(state.shape[:-1], 32.0))


def test_reset_discards_the_anchor_snapshot():
    relative = RelativeActionsProcessorStep(enabled=True)
    preprocessor, postprocessor = make_policy_processor_pipelines(
        [relative], [AbsoluteActionsProcessorStep(enabled=True, relative_step=relative)]
    )
    preprocessor({OBS_STATE: torch.tensor([[10.0]])})
    preprocessor.reset()
    assert relative.get_cached_state() is None
    preprocessor({OBS_STATE: torch.tensor([[30.0]])})
    torch.testing.assert_close(postprocessor(torch.tensor([[2.0]])), torch.tensor([[32.0]]))
