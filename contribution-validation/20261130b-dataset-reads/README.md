# Dataset read performance evidence

Two independent proposed changes, both based on upstream
`712d75a8ae62b1ddb9219992ad10c118241eb13a`:

| Change | Tested source commit |
| --- | --- |
| Project episode statistics out before Parquet loading | `70693ceb16bc20f94ecc00e9ae5031dc79a3941a` |
| Avoid base-row image decoding when a temporal window replaces the image | `cb75007d35dc23d965dfb7eb04bb9afa316bc1c4` |

The source changes are independent; this verification branch does not combine them.
It adds evidence to the second source commit. The two benchmark scripts are available
in the respective source commits under `benchmarks/`.

## Episode metadata

`episode-metadata-results.json` contains eight fresh processes in ABBAABBA order.
Each process reads 4,000 episodes with a new Arrow cache, on CPU 6 and one Arrow thread.
Input files may remain in the operating system's cache. Complete returned-data SHA-256
is identical across all eight processes. Median elapsed time is 135.258 ms on the base
and 21.253 ms on the change. New cache size is 13,139,488 versus 541,776 bytes.
Existing caches are not removed by the source change.

The final change passes 32 metadata tests, 43 reader/utility consumer tests, and every
repository pre-commit hook. The two new projection-specific cases fail on the base.
The full hardware/GPU suite was not run.

## Image temporal windows

`image-window-results.json` contains the final eight-process ABBAABBA measurement,
with two warmups and seven measured reads per workload. Every candidate process used
source blob `76284d5ab26b4e0d985a71bd8115a745b0d3ef61` for `dataset_reader.py`.
The fixture is recorded through `LeRobotDataset.create/add_frame/save_episode/finalize`:
two episodes, 64 frames, and two 480 x 640 PNG cameras. Timing includes actual decoding,
conversion, window assembly and DataLoader collation, on CPU 6 with one Torch/BLAS thread.
All six workload output hashes match between every base and candidate process.

`image-window-summary.json` reports per-process medians and their median. For batch 8,
the single-frame window falls from 388.255 to 183.771 ms of CPU time; the three-frame
window falls from 771.637 to 640.455 ms. One three-frame candidate process was slower;
it remains included. No-window timing variation is not claimed as an improvement.

The final source passes 47 related tests and all pre-commit hooks. The independent
`review_image_windows.py` and its result JSON files cover 11 valid real image/video
and metadata cases. PNG, TIFF depth, H.264, unit conversion, mixed visual storage,
custom transforms, restricted/reordered formats, output key order, tensor values,
dtypes and shapes agree exactly with the base. A deliberately invalid format missing
its queried RGB column raises the same KeyError in both versions.

Two findings from intermediate review were fixed before the source commit: output
key ordering and a restricted-format placeholder leak. The optimization applies only
to the default HF transform with the complete original column order. Other formats
retain the existing reader behavior. No GPU or all-dataset performance claim is made.

## Reproduction

Use each source commit's benchmark script with `--create` once, then use the same fixture,
Python environment and script on the base and changed revisions. Keep PYTHONPATH pointed
at the revision under test; avoid an editable installation resolving the other checkout.
See the scripts' `--help` and the complete PR descriptions for commands and dependencies.
The recorded environment is Python 3.12.14, Torch 2.15.0+cpu, datasets 5.2.0,
PyArrow 26.0.1 and NumPy 2.2.6 on Linux x86-64.
