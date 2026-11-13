# UCF101 accuracy push (2026-11-05): the scripts that produced the numbers

Run once, from the `video/embed-layers` worktree, on this machine (paths are hard-coded to `D:\DeepTuneBenchmarks`).
They are kept as the record behind the 92.3 % (split 1) and 92.8 % (3-split mean) results, not as app entry points.

| Script | What it did |
|---|---|
| `run-extract.ps1`, `siglip-after-vjepa.ps1` | `extract_features.py --precision bf16` over all 13,320 videos (V-JEPA 2 ViT-L, then SigLIP) |
| `run-probes.ps1` | four heads (V-JEPA 2 / SigLIP x linear / attentive) on the grouper study's seed-0 grouped split of split 1 |
| `make_splits_23.py`, `run-splits23.ps1` | the same grouped recipe and linear heads on splits 2 and 3 |
| `score_accuracy.py` | selection on validation only, then the winner's test metrics; McNemar and the matched baseline added 2026-11-13 (review V-066) |
| `smoke-lora.ps1`, `pipeline-finetune.ps1` | V-JEPA 2 LoRA smoke test and the full fine-tune (stopped at 37 % of epoch 1) |

Results: `D:\DeepTuneBenchmarks\results\ucf101-accuracy01`, `ucf101-accuracy-split2`, `ucf101-accuracy-split3`
(`final_report.json`; the pre-McNemar versions are kept as `final_report.before-mcnemar.json`, identical otherwise).
