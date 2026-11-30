"""Compare the image-window patch against an exact baseline get_items method.

Run with the checkout's dataset dependencies installed:
    python review_lerobot_image_pruning.py /path/to/lerobot --baseline 712d75a

The generated PNG/TIFF data and real H.264 video use local CPU codecs. Only the
get_items method comes from the baseline; its unmodified helpers use the checked
out source. The comparison covers every returned tensor, scalar and key order.
"""
import argparse
import ast
import io
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('checkout', type=Path)
parser.add_argument('--baseline', default='712d75a')
parser.add_argument('--video-path', type=Path, default=Path(__file__).with_name('review-lerobot-video.mp4'))
args = parser.parse_args()
ROOT = args.checkout.resolve()
sys.path.insert(0, str(ROOT / 'src'))

import av
import datasets
import numpy as np
import pandas as pd
import torch
from PIL import Image

from lerobot.datasets import dataset_reader as module
from lerobot.datasets.io_utils import hf_transform_to_torch

base_source = subprocess.check_output(
    ['git', 'show', f'{args.baseline}:src/lerobot/datasets/dataset_reader.py'], cwd=ROOT, text=True
)
tree = ast.parse(base_source)
reader_cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'DatasetReader')
method = next(node for node in reader_cls.body if isinstance(node, ast.FunctionDef) and node.name == 'get_items')
namespace = dict(vars(module))
exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), '<exact-base-get_items>', 'exec'), namespace)
base_get_items = namespace['get_items']

video = args.video_path.resolve()
fps = 10
with av.open(str(video), 'w') as container:
    stream = container.add_stream('libx264', rate=fps)
    stream.width, stream.height, stream.pix_fmt = 16, 12, 'yuv420p'
    for index in range(4):
        frame = av.VideoFrame.from_ndarray(np.full((12, 16, 3), index * 40, dtype=np.uint8), format='rgb24')
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


def encoded(array, extension):
    out = io.BytesIO()
    Image.fromarray(array).save(out, format=extension)
    return {'bytes': out.getvalue(), 'path': None}


def build(*, depth=None, mixed=False, deltas=True, custom=False, columns=None, mismatch=False, uint8=False):
    rows = {
        'action': [[float(i), float(i + 1)] for i in range(4)],
        'rgb': [encoded(np.full((12, 16, 3), i * 40, dtype=np.uint8), 'PNG') for i in range(4)],
        'front': [encoded(np.full((12, 16, 3), i * 30 + 5, dtype=np.uint8), 'PNG') for i in range(4)],
    }
    features = {'action': datasets.Sequence(datasets.Value('float32')), 'rgb': datasets.Image(), 'front': datasets.Image()}
    meta_features = {'action': {'dtype': 'float32'}, 'rgb': {'dtype': 'image'}, 'front': {'dtype': 'image'}}
    image_keys = ['rgb', 'front']
    depth_keys = []
    camera_keys = image_keys.copy()
    delta = {'rgb': [-1 / fps, 0, 1 / fps]} if deltas else {'action': [-1 / fps, 0, 1 / fps]}
    if depth:
        dtype, unit, value, output = depth
        rows['depth'] = [encoded(np.full((12, 16), value + i, dtype=dtype), 'TIFF') for i in range(4)]
        features['depth'] = datasets.Image()
        meta_features['depth'] = {'dtype': 'image', 'info': {'is_depth_map': True, 'depth_unit': unit}}
        image_keys.append('depth')
        depth_keys.append('depth')
        camera_keys.append('depth')
        delta['depth'] = [-1 / fps, 0, 1 / fps]
    if mismatch:
        if mismatch == 'metadata_image_is_tabular':
            rows['rgb'] = [[float(i), float(i + 1)] for i in range(4)]
            features['rgb'] = datasets.Sequence(datasets.Value('float32'))
        else:
            image_keys.remove('rgb')
            meta_features['rgb'] = {'dtype': 'float32'}
    rows.update({'episode_index': [0] * 4, 'index': list(range(4)), 'timestamp': [i / fps for i in range(4)], 'task_index': [0] * 4})
    features.update({'episode_index': datasets.Value('int64'), 'index': datasets.Value('int64'), 'timestamp': datasets.Value('float32'), 'task_index': datasets.Value('int64')})
    meta = SimpleNamespace(
        total_episodes=1, total_frames=4, fps=fps, image_keys=image_keys,
        video_keys=['video'] if mixed else [], depth_keys=depth_keys, camera_keys=camera_keys + (['video'] if mixed else []),
        features=meta_features, tasks=pd.DataFrame({'task_index': [0]}, index=['test task']),
        episodes=[{'dataset_from_index': 0, 'dataset_to_index': 4, 'videos/video/from_timestamp': 0.0}],
        get_video_file_path=lambda _episode, _key: video,
    )
    if mixed:
        delta['video'] = [-1 / fps, 0, 1 / fps]
    reader = module.DatasetReader(meta=meta, root=ROOT, episodes=None, tolerance_s=1e-4,
        video_backend='pyav', delta_timestamps=delta, image_transforms=None if uint8 else lambda tensor: tensor + 0.125,
        return_uint8=uint8, depth_output_unit=depth[3] if depth else 'mm')
    reader.hf_dataset = datasets.Dataset.from_dict(rows, features=datasets.Features(features))
    def transform(batch):
        result = hf_transform_to_torch(batch)
        if 'rgb' in result and 'action' in result:
            result['action'] = [a + image.mean() for a, image in zip(result['action'], result['rgb'], strict=True)]
        return result
    reader.hf_dataset.set_transform(transform if custom else hf_transform_to_torch, columns=columns)
    return reader


cases = [
    ('rgb_window', {}),
    ('low_dimensional_window', {'deltas': False}),
    ('uint16_depth_mm_to_m', {'depth': (np.uint16, 'mm', 2000, 'm')}),
    ('float32_depth_m_to_mm', {'depth': (np.float32, 'm', 2, 'mm')}),
    ('mixed_real_video', {'mixed': True}),
    ('mixed_real_video_uint8', {'mixed': True, 'uint8': True}),
    ('custom_cross_column_transform', {'custom': True}),
    ('metadata_omits_hf_image', {'mismatch': True}),
    ('metadata_image_is_tabular', {'mismatch': 'metadata_image_is_tabular'}),
    ('reordered_formatted_columns', {'columns': ['index', 'episode_index', 'task_index', 'timestamp', 'front', 'action', 'rgb']}),
    ('restricted_formatted_columns', {'columns': ['index', 'episode_index', 'task_index', 'timestamp', 'front', 'action']}),
    ('restricted_nonwindow_column', {'columns': ['index', 'episode_index', 'task_index', 'timestamp', 'front', 'rgb']}),
]
report = []
for name, kwargs in cases:
    outcome = {'case': name}
    try:
        old_reader, new_reader = build(**kwargs), build(**kwargs)
        errors = {}
        try:
            before = base_get_items(old_reader, [0, 1, 0, 3])
        except Exception as exc:
            errors['baseline'] = {'type': type(exc).__name__, 'message': str(exc)}
        try:
            after = new_reader.get_items([0, 1, 0, 3])
        except Exception as exc:
            errors['changed'] = {'type': type(exc).__name__, 'message': str(exc)}
        if errors:
            outcome.update(errors=errors)
            report.append(outcome)
            continue
        for old, new in zip(before, after, strict=True):
            assert set(old) == set(new), (set(old), set(new))
            for key in old:
                if isinstance(old[key], torch.Tensor):
                    torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)
                else:
                    assert old[key] == new[key], key
        outcome.update(values_equal=True, key_order_equal=all(list(a) == list(b) for a, b in zip(before, after, strict=True)),
            old_keys=list(before[0]), new_keys=list(after[0]), shapes={k: list(v.shape) for k, v in after[0].items() if isinstance(v, torch.Tensor)})
    except Exception as exc:
        outcome.update(error_type=type(exc).__name__, error=str(exc)[:600])
    report.append(outcome)
print(json.dumps(report, indent=2))
assert all(
    row.get('values_equal') and row.get('key_order_equal')
    or (
        row['case'] == 'restricted_formatted_columns'
        and row.get('errors', {}).get('baseline') == row.get('errors', {}).get('changed')
        == {'type': 'KeyError', 'message': "'rgb'"}
    )
    for row in report
), 'Changed output or an unexpected exception; see the JSON report above'
