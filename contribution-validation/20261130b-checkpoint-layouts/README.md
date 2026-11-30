# Checkpoint tensor-layout verification

Tested source: `49b410c976aac678935bbda232eafdb016aa6034`, tree `0956e2b2049df96d4f05e164840677d6d0520fbf`.
Baseline: `712d75a8ae62b1ddb9219992ad10c118241eb13a`.

The source branch contains two serialization-boundary changes and their regression tests. This separate branch contains verification only and is not part of the proposed upstream diff.

## Results

- Original source: 13 new cases fail because safetensors refuses noncontiguous optimizer or EMA tensors; 4 contiguous controls pass.
- Final source: 51 relevant tests pass. Two optional accelerate-dependent coverage entries are skipped and are not counted as passes.
- All repository pre-commit hooks pass.
- Native ACT/ResNet18, 11,206,178 parameters, channels-last, generated image/state/action observations, AdamW, EMA: public save_checkpoint fails on the baseline and writes all 11 files on the final source. This uses real policy/optimizer computation; no pretrained checkpoint or real robot dataset is claimed.
- After save/load, the next training loss, complete model state, optimizer state and EMA averages are bitwise identical to uninterrupted training on CPU. Live parameter and EMA values/layouts are unchanged by saving. Focused regression tests also verify live storage pointers.

## Reproduce the native model check

With the repository dependencies installed, run:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 python verify_checkpoint_layouts_act.py /path/to/checkout result.json
```

Run once against the baseline and once against the source commit. The script creates a temporary checkpoint under its directory and removes the generated model files after recording results. Both raw results and console logs are included. The source hashes inside the JSON identify the production files actually imported, independent of a worktree's HEAD.

The regression and pre-commit commands are in the PR description. The baseline log is intentionally failing; its exact error messages are part of the evidence.

## Novelty and scope

All 282 previously existing fork refs were checked. There are 13 optimizer source variants and one EMA source variant (EMA absent on 240 older refs); none packs these tensors before saving. Relevant upstream EMA introduction, optional EMA prototype, interrupted-save recovery, fp16 training and prior policy optimization patches were checked. Related noncontiguous/optimizer/checkpoint searches showed no duplicate solution.

This does not change sharded DCP serialization. CUDA/FSDP, complete repository tests and robot hardware were not run. Noncontiguous tensors require temporary packed copies during checkpoint writing; no performance or peak-memory reduction is claimed. Saved optimizer tensor strides are not part of the safetensors contract; the in-memory training layout is preserved and the tested resumed numerical update is exact.
