## Title

perf(datasets): preserve batched reads across multi-dataset runs

## Summary / Motivation

`LeRobotDataset` supports batched Arrow reads through `__getitems__`, but wrapping it in `MultiLeRobotDataset` makes DataLoader read every row separately. Forward consecutive runs from the same child to its existing batched reader. This reduces repeated Arrow queries and temporal-window gathering during sequential evaluation and sampling that keeps several neighboring samples from one dataset together.

Runs remain in input order, preserving random image-transform order. Subclass `__getitem__` overrides, custom child readers, custom HF transforms, and singleton runs retain scalar reads. No sampling order, dataset-index field, disabled-feature behavior or public constructor changes are introduced.

## Related issues

Related: #3038 improves child lookup with cumulative sizes; this change does not implement that lookup optimization. #3558/#4549 add or use batched reads inside a single dataset; the multi-dataset wrapper currently loses that path. The two other proposed metadata/image-reader optimizations are independent of this wrapper change.

## What changed

- Forward only consecutive same-child runs to the native default reader's batch protocol.
- Share the existing index resolution and returned-item preparation between scalar and batched calls.
- Preserve custom scalar behavior and interleaved random-transform calls through conservative fallbacks.
- Add real recorded-dataset/DataLoader regressions and a reproducible public API benchmark.

## How was this tested (or how to run locally)

Final source: **51 tests passed** across `test_multi_dataset_batch.py`, `test_dataset_reader.py` and `test_dataset_utils.py`. All repository pre-commit hooks passed, including MyPy, Ruff, Bandit, Gitleaks and Zizmor. On the original source, the Arrow-read-reduction regression fails and the direct empty-batch protocol is absent; the original behavior controls pass.

An independent six-scenario comparison uses real Parquet/PNG datasets and DataLoader. Tensor values, shapes, dtypes, dictionary key order and RNG state match scalar reads for the default reader, duplicate/negative indices, a Multi subclass override, a child subclass override, a custom reader, batch-dependent HF transforms, and combined random HF/image transforms. The latter cases use the scalar fallback.

```sh
uv run pytest -q tests/datasets/test_multi_dataset_batch.py tests/datasets/test_dataset_reader.py tests/datasets/test_dataset_utils.py
uv run python benchmarks/benchmark_multi_dataset_batch.py /tmp/multi-data --create
uv run python benchmarks/benchmark_multi_dataset_batch.py /tmp/multi-data --cpu 0
```

The benchmark records two real datasets with 2,048 total frames, 14-dimensional state/actions and two episodes per child. It times complete DataLoader iteration and collation, batch 64, no worker processes; recording, loading and hashing are excluded. Eight fresh processes ran ABBAABBA on CPU 6 with one Torch/OMP/MKL/OpenBLAS thread, two warmups and three measured iterations. Every returned-field hash matches across all eight processes for all six workloads.

| Sampling pattern | Action window | Base median CPU | Change | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Contiguous | None | 292.183 ms | 118.654 ms | 59.4% |
| Eight samples per child run | None | 286.675 ms | 153.985 ms | 46.3% |
| Contiguous | 9 | 949.000 ms | 326.830 ms | 65.6% |
| Eight samples per child run | 9 | 952.783 ms | 424.479 ms | 55.4% |

The shared host produced substantial variation: fully alternating-child controls appeared 23.5% faster without a window and 27.6% slower with a window despite using scalar reads. Those observations are retained and not claimed as benefits. A follow-up loads both source revisions in one process, warms each three times and measures ABBA four times: alternating controls instead cost **4.2% more** without a window and **0.8% more** with a nine-frame window; contiguous reads remain about **60.1% / 65.8% faster**. Fully interleaved sampling has no batching benefit. These CPU numeric-data results do not establish image/video, GPU, training-quality or universal speedups.

## Checklist (required before merge)

- [x] Linting/formatting run (`pre-commit run -a`)
- [ ] All tests pass locally (`pytest`)
- [ ] Documentation updated
- [ ] CI is green
- [x] Community Review: https://github.com/huggingface/lerobot/pull/4741#pullrequestreview-5390197119

## Reviewer notes

The focused suites passed; the full hardware/GPU repository suite was not run. The benchmark and method documentation are included. No end-to-end robot or training run is claimed.

Base: `712d75a8ae62b1ddb9219992ad10c118241eb13a`.
Source: `dd966a72fa3c48adab0c8ab059ad30c2dfe0f342`.

Contribution owner: @Afloat16. ChatGPT assisted with implementation and test preparation, as disclosed under the repository's AI policy.
