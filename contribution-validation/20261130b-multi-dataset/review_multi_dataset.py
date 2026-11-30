"""Compare native DataLoader batching with the prior scalar MultiDataset path."""

import importlib.util
import hashlib
import json
from pathlib import Path
import sys
import tempfile

checkout = Path(sys.argv[1]).resolve()
workspace = Path(sys.argv[2]).resolve()
workspace.mkdir(parents=True, exist_ok=True)
workspace = Path(tempfile.mkdtemp(prefix="review-", dir=workspace))
sys.path.insert(0, str(checkout / "src"))

import torch

from lerobot.datasets.io_utils import hf_transform_to_torch
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.dataset_reader import DatasetReader
from lerobot.datasets.multi_dataset import MultiLeRobotDataset

spec = importlib.util.spec_from_file_location(
    "batch_tests", checkout / "tests/datasets/test_multi_dataset_batch.py"
)
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
template = tests.multi_dataset.__wrapped__(workspace)


class ExtraFeatureDataset(MultiLeRobotDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["custom_feature"] = torch.tensor(index + 100)
        return item


def construct(cls=MultiLeRobotDataset):
    return cls(template.repo_ids, root=workspace, download_videos=False)


def compare(name, dataset, indices):
    torch.manual_seed(91)
    expected = tests.load_batch(tests.ScalarReads(dataset), indices)
    expected_state = torch.random.get_rng_state()
    torch.manual_seed(91)
    actual = tests.load_batch(dataset, indices)
    try:
        tests.assert_same_batch(actual, expected)
        assert torch.equal(torch.random.get_rng_state(), expected_state)
        same, detail = True, ""
    except AssertionError as exc:
        same, detail = False, str(exc)
    return {
        "name": name,
        "same": same,
        "detail": detail,
        "expected_keys": list(expected),
        "actual_keys": list(actual),
        "expected_action": expected["action"].tolist(),
        "actual_action": actual["action"].tolist(),
    }


results = [compare("subclass_overrides_getitem", construct(ExtraFeatureDataset), [0, 1, 6, 7])]


def batch_sensitive_transform(batch):
    batch = hf_transform_to_torch(batch)
    batch["action"] = [action + len(batch["index"]) for action in batch["action"]]
    return batch


custom = construct()
for child in custom._datasets:
    child.hf_dataset.set_transform(batch_sensitive_transform)
results.append(compare("custom_hf_batch_transform", custom, [0, 1, 6, 7]))


def random_transform(batch):
    batch = hf_transform_to_torch(batch)
    batch["action"] = [action + torch.rand(()) for action in batch["action"]]
    return batch


custom_random = construct()
for child in custom_random._datasets:
    child.hf_dataset.set_transform(random_transform)
custom_random.set_image_transforms(lambda image: image + torch.rand(()))
results.append(compare("custom_hf_plus_image_random_transform", custom_random, [0, 1, 6, 7]))
results.append(compare("default_with_duplicates_negatives", construct(), [-1, 0, 0, 6, 11, 6]))


class CustomChild(LeRobotDataset):
    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["action"] = item["action"] + 100
        return item


custom_children = construct()
custom_children._datasets = [
    CustomChild(repo_id, root=workspace / repo_id, download_videos=False)
    for repo_id in template.repo_ids
]
results.append(compare("custom_child_getitem", custom_children, [0, 1, 6, 7]))


class CustomReader(DatasetReader):
    def get_item(self, index):
        item = super().get_item(index)
        item["action"] = item["action"] + 200
        return item


custom_readers = construct()
for child in custom_readers._datasets:
    child.reader = CustomReader(
        meta=child.meta,
        root=child.root,
        episodes=child.episodes,
        tolerance_s=child.tolerance_s,
        video_backend=child._video_backend,
        delta_timestamps=child.delta_timestamps,
        image_transforms=child.image_transforms,
    )
results.append(compare("custom_reader_get_item", custom_readers, [0, 1, 6, 7]))

print(json.dumps({
    "source_sha256": hashlib.sha256((checkout / "src/lerobot/datasets/multi_dataset.py").read_bytes()).hexdigest(),
    "cases": results,
}, indent=2))
sys.exit(0 if all(result["same"] for result in results) else 1)
