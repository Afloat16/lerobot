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

import weakref

import numpy as np
import pytest
import torch

av = pytest.importorskip("av", reason="av is required (install lerobot[dataset])")
pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.video_utils import FrameTimestampError, decode_video_frames_pyav  # noqa: E402

pytestmark = pytest.mark.dataset


@pytest.fixture(params=[False, True], ids=["rgb", "depth"])
def video(request, tmp_path):
    is_depth = request.param
    path = tmp_path / ("frames.mkv" if is_depth else "frames.mp4")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1" if is_depth else "libx264", rate=12)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "gray16le" if is_depth else "yuv444p"
        if not is_depth:
            stream.options = {"crf": "0", "g": "24", "bf": "0"}
        for i in range(24):
            if is_depth:
                pixels = np.full((48, 64), 1000 * i, dtype=np.uint16)
                frame = av.VideoFrame.from_ndarray(pixels, format="gray16le")
            else:
                pixels = np.full((48, 64, 3), 10 * i, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path, is_depth


def reference_frames(path, is_depth, timestamps):
    with av.open(str(path)) as container:
        frames = list(container.decode(video=0))
    chosen = [min(frames, key=lambda frame: abs(frame.time - ts)) for ts in timestamps]
    tensors = []
    for frame in chosen:
        if is_depth:
            tensors.append(torch.from_numpy(frame.to_ndarray(format="gray12le")).unsqueeze(0))
        else:
            tensors.append(torch.from_numpy(frame.to_ndarray(format="rgb24")).permute(2, 0, 1))
    return torch.stack(tensors)


@pytest.mark.parametrize("timestamps", [[23 / 12, 0, 1], [5.4 / 12, 8.6 / 12, 11.5 / 12, 5.4 / 12]])
@pytest.mark.parametrize("return_uint8", [False, True])
def test_pyav_nearest_frames_keep_order_ties_duplicates_and_dtype(video, timestamps, return_uint8):
    path, is_depth = video
    expected = reference_frames(path, is_depth, timestamps)
    if not is_depth and not return_uint8:
        expected = expected.to(torch.float32) / 255
    result = decode_video_frames_pyav(path, timestamps, 0.05, return_uint8=return_uint8, is_depth=is_depth)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_pyav_frame_retention_is_bounded_by_requested_frames(video, monkeypatch):
    path, is_depth = video
    timestamps = [0, 1, 23 / 12]
    contiguous = torch.Tensor.contiguous
    live = set()
    refs = []
    peak = 0

    def track_contiguous(tensor, *args, **kwargs):
        nonlocal peak
        result = contiguous(tensor, *args, **kwargs)
        if result.ndim == 3 and result.shape[-2:] == (48, 64):
            key = id(result)
            live.add(key)
            refs.append(weakref.ref(result, lambda _ref, key=key: live.discard(key)))
            peak = max(peak, len(live))
        return result

    monkeypatch.setattr(torch.Tensor, "contiguous", track_contiguous)
    result = decode_video_frames_pyav(path, timestamps, 0.05, return_uint8=True, is_depth=is_depth)
    torch.testing.assert_close(result, reference_frames(path, is_depth, timestamps), rtol=0, atol=0)
    assert peak <= len(timestamps) + 2, f"Retained {peak} converted frames for {len(timestamps)} requests"


def test_pyav_last_frame_and_tolerance_errors(video):
    path, is_depth = video
    result = decode_video_frames_pyav(path, [23 / 12 + 0.01], 0.02, return_uint8=True, is_depth=is_depth)
    torch.testing.assert_close(result, reference_frames(path, is_depth, [23 / 12]), rtol=0, atol=0)
    with pytest.raises(FrameTimestampError, match="violate the tolerance"):
        decode_video_frames_pyav(path, [23 / 12 + 0.01], 0.001, is_depth=is_depth)
