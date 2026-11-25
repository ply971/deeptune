# PROGRESS — DeepTune Video Analysis

Claude Code: update this file at the end of **every** session. Newest entry on top.
Keep entries short and factual. This is the handoff between sessions.

## Status board
| Phase | Status | Tests (passed/total) | Commit |
|---|---|---|---|
| 0 Foundation & GPU setup | done (1 known GPU smoke timeout → Phase 1) | 173/173 CPU and GPU | `video-analysis` |
| 1 Data layer + MVs + feature cache | merged (A2, B1); B1 GPU and real-video gate open | full suite 1191 passed, 5 skipped (CPU) | `966a5c1`, `05b401b` |
| 2 Motion / untrimmed / scene-bias benchmarks | merged (A3); fine-tuned single_frame and lossless checks done on the GPU (one seed) | full suite 506 passed, 3 skipped (CPU) | `5bf2588` |
| + Param budget (A1), error estimate (A4), zero-shot detect+track (S1a) | merged with review fixes | see session log | `1e2e0ff`, `158ecdb`, `71dce3d` |
| + Training basics (T1), Analyse Video (V1a) | merged with review fixes; GPU and real-video gate open | full suite 1191 passed, 5 skipped (CPU) | `8314d32`, `94c5ecd` |
| + Analyse Video Segment (V1c) and Ask (V1d) | merged (via `video/merge-ME-SA`, review V-068/V-069); GPU gates pass (SAM 2.1 IoU 1.000 flat memory; Qwen3.5-2B and 0.8B fallback) | full suite 2644 passed, 5 skipped (CPU) | `6a38afd`, `2753411` |
| + Embedding layer on every video learner, grouper study (supervisor) | merged; df-analyze export done, df-analyze on train/test files running 2026-11-15 | full suite 2644 passed, 5 skipped (CPU) | `9201c1c` |
| + Useful features F1-F4, E1 (search, labelling, explain, batch export, chapters) + decoder fixes | merged into `video-analysis` 2026-11-24 (fast-forward from `video/merge-useful`) | full suite 2869 passed, 5 skipped + seed_study 6 passed (CPU); pip check clean | `8d45532` |
| 3 Temporal models | merged (B2); target reworded by the user; GPU and real-video gate open | full suite 1656 passed, 5 skipped (CPU) | `569790b` |
| 4 Timeline + CtxPL localisation + unsupervised | A + C merged (review V-061); timeline measured on the GPU (r3d_18 mAP@0.5 0.600, synthetic untrimmed task); B (CtxPL) not started, optional (user, 2026-11-13) | full suite 2361 passed, 5 skipped at merge (CPU) | `3552eca`, `8c12c9c` |
| 5 Evaluation | merged (B3); 5-fold assurance report, `check.ps1`, GPU and real-video gate open | full suite 1656 passed, 5 skipped (CPU) | `cb5d761` |
| 6 Explainability & background reliance | built on `video/P6-background-reliance` (reliance score + scene-bias validation, review fixes in); full suite and merge pending | branch suite pending | `ed19da4` (branch) |
| 7 GUI | mostly done through G1/G2: every CLI flag reachable from the app (coverage test), Evaluate & Benchmarks page, Analyse Video page | in the full suite | `1eff3ff`, `52d0325` |
| 8 GPU experiments, CtxPL reproduction, report | not started | | |

## Session log

### 2026-11-25 (afternoon) - Results recorded, final deck redesigned, live demo rehearsed (Claude Code)
- Full CPU suite on `video-analysis` `c8b9793` (CUDA hidden): **2881 passed, 5 skipped, 105 warnings in 2699.80s (0:44:59)**.
- **LoRA splits 2 and 3** (split-1 recipe: V-JEPA 2 ViT-L, LoRA rank 16, 2.66 M trainable = 0.87 %, 5 epochs, seed 0,
  best epoch on grouped val, test scored once): split 2 **96.92 %** (3,619/3,734; group bootstrap over 707 groups,
  2,000 draws: 95 % CI 95.8-97.9), split 3 **97.35 %** (3,598/3,696; CI 96.3-98.3). With split 1 (97.94 %):
  **3-split mean 97.4 % (SD 0.5)**, against 92.8 % for the frozen ensemble on the same splits. One seed per split.
  Outputs `D:/DeepTuneBenchmarks/results/ucf101-vjepa2-lora-split2-resume/` and `.../ucf101-vjepa2-lora-split3/`.
- **df-analyze rerun 3** (`results/ucf101-dfanalyze01/dfa-traintest3`, 05:55-11:57, main results complete): holdout
  (split-1 test actors) accuracy lr 93.0 %, kNN 91.6 %, LightGBM 89.6 %, dummy 0.8 % (no selection; assoc/pred within
  0.5 points). Our linear head on the same frozen pair: 92.3 %.
- **Scene-bias check of the background-reliance score** (P6 branch; `D:/DeepTuneBenchmarks/results/p6-scene-bias-reliance/`):
  synthetic left/right clips, background matches the class in 90 % of dev clips and 50 % of the 400 test clips;
  Grad-CAM on 200 test clips per model. Heat on the object vs an even spread (geometric mean, 95 % CI): mean pooling
  0.54 (0.48-0.61, test 50 %), CNN+RNN 0.48 (0.41-0.56, test 50 %), TSM 2.36 (2.28-2.44, test 100 %); TSM is
  2.64x the centre prior, 3.75x the other-mask baseline and 2.86x random weights.
- Explain sanity check rerun on the three Nov 24 clips with the current code: same verdicts (Archery passed 0.24;
  BalanceBeam 0.56 and BaseballPitch 0.60 failed). With six more unseen clips (all passed): 7 of 9 real clips pass.
- **Final deck redesigned** (v23, 19 slides) and notes page v9. It has the three-split result, a "shortcut" slide
  (strips of `scene_bias_test_00059` with the object mask outlined) and a live-demo slide. The user had the "What did
  not work" slide removed. The notes page ends with 32 likely questions and spoken answers (source
  `.artifacts/deck-final/qa.md`, copy `deeptune-demo/FINAL_QA.md`). Sources in `.artifacts/deck-final/` (not committed).
- **Live demo rehearsed in the real app** (CPU, GPU hidden) by `deeptune-demo/presentation/final/rehearse_gui.py`:
  - Find chapters on `five_scenes.mp4`: 1.2 s, 5 chapters at the true joins.
  - Search "a baby crawling on the floor": 15.7 s, top five all BabyCrawling, #1 `g22_c02` at 87 %.
  - Show in Analyse Video, then predict and explain with the R3D-18 run: 17.5 s, BabyCrawling 78.9 %, sanity passed.
    The clip's group was not in that run's training data.
- Demo kit: presenter sheet `deeptune-demo/FINAL_DEMO.md` and launcher `deeptune-demo/start_final_demo.ps1`
  (CPU, HF offline, opens on the five-scene video). The rehearsal saved the app's settings (video modality, runs folder).
  The R3D-18 run folder's date was updated so it is first in the run list.
- Board: reviews V-078 and V-079 (H1 hardening) committed with this entry.
- Open:
  - H1 (`video/H1-hardening` `6a74b50`, V-079 fixes in) needs a green full suite, then merge.
  - P6 (`video/P6-background-reliance` `ed19da4`) needs a green full suite, then merge.
  - Ask the user before each long suite run.

### 2026-11-25 - LoRA splits 2/3 and df-analyze restarted after last night's stop
- 01:09 the user stopped everything (`overnight-1124/paused-pids.txt`), then the laptop restarted (01:11, 02:55).
  Split 2 was 76-77 % into epoch 5; split 3 never started; the suite watcher died too.
- df-analyze `dfa-traintest2` **main results are complete** (written 00:53: tuning + holdout + 5-fold for dummy, knn,
  lgbm, lr x none/assoc/pred, `results/test00/final_performances_00.csv`); only the adaptive-error step on lr was cut.
  df-analyze has no resume, so it reruns in full: `overnight-1124/run-dfanalyze-uncapped3.ps1`, out `dfa-traintest3`,
  status `dfanalyze-traintest3.status` (same args, 4 workers, below-normal priority; about 4 h).
- LoRA: `overnight-1124/run-lora-splits23-resume.ps1`, code 38ff76d. Split 2 resumed from its epoch-4 checkpoint
  ("4 epochs done, 4316 updates"; same split 8629/957/3734; val so far 94.0/94.7/97.0/98.1 %), out
  `ucf101-vjepa2-lora-split2-resume`; then split 3 from scratch, out `ucf101-vjepa2-lora-split3`. About 1.5 h + 5 h.
- Suite watcher `overnight-1124/run-suite-after-jobs2.ps1` runs the full CPU suite after both finish (log in `overnight-1124/suite`).
- All three run in their own minimized PowerShell windows (started 05:55 by git-bash clock). Next: record split 2/3 test
  results with the group bootstrap, the df-analyze summary, and the suite line.

### 2026-11-24 - Final integration, real-feature runs, final talk deck
- Full CPU suite on `video/merge-useful` (CUDA hidden): **2869 passed, 5 skipped, 6 deselected, 105 warnings in 1553.06s**;
  seed studies: **6 passed, 2874 deselected in 417.12s**; `pip check`: No broken requirements found.
  Logs/JUnit in `.claude/wt/MU/.artifacts/final-suite/`.
- Fast-forwarded `video-analysis` to `video/merge-useful` (`8d45532`): F1 text search, F2 labelling, F3 explain,
  F4 batch export, E1 chapters, decoder fixes `bdb708d`/`78fc043` are now on the main branch.
- Real GPU runs for the deck (outputs in `deeptune-demo/presentation/final/`): text search over 75 unseen UCF101 clips,
  4 queries, top-5 all from the right class (20/20); SigLIP zero-shot 67/75 (all 8 misses Basketball -> BasketballDunk);
  SAM 2.1 segment "person" on a baseball clip (10 objects, 74 frames); Qwen3.5-2B Ask on the stitched six-action video
  listed all six activities in order (4.3 GB, 45 s); timeline, chapters and explain (sanity check fails on 2 of 3 clips, shown as is).
- Final talk deck (19 slides, private): https://claude.ai/artifact/5zFVifDcRazmLtqvE37W8m ;
  notes page https://claude.ai/artifact/QECyzVPDJqYLYagCdyrt1S . Sources in `.artifacts/deck-final/` (not committed).
- Started the V-JEPA 2 LoRA resume (`D:/DeepTuneBenchmarks/overnight-1124/run-lora-resume.ps1`, out `ucf101-vjepa2-lora04`);
  it resumed from epoch 1 (1072 updates). About 50 min per epoch.
- **LoRA result (finished 11:44):** V-JEPA 2 ViT-L, LoRA rank 16 (2.66 M trainable, 0.87 %), 5 epochs, bf16, batch 2,
  16 frames, seed 0, best epoch chosen on grouped val (99.4 %). **Official split-1 test: 97.94 % (3,705/3,783),
  macro F1 0.979, AUROC 0.9996**; group bootstrap over 707 groups, 10,000 draws: 95 % CI 97.1-98.7. Test scored once.
  +5.6 points over the frozen ensemble (92.3 %). Caveats: split 1 only, one seed; possible UCF101 overlap with
  V-JEPA 2 pretraining not checked. Output `D:/DeepTuneBenchmarks/results/ucf101-vjepa2-lora04/deeptune-20261124-exp1/`.
- Deck results / limits / next slides and the notes page updated with this number (deck Version 13, notes Version 3).
- Bug (not fixed, for later): after test + embeddings, `deeptune.py` crashed in `helpers.print_training_log_table`
  printing an emoji to a cp1252 console (`UnicodeEncodeError '\U0001f4cd'`). All outputs were already saved;
  redirecting stdout to a file on Windows triggers it. Fix: reconfigure stdout to UTF-8 or drop the emoji.
- Evening: CLI stdout fix + `scripts/make_submission.py` + `HOW_TO_RUN.md` (473d577). Suite (CPU): 1 failed, 2871 passed,
  5 skipped, 6 deselected in 1951 s. The failure (`test_desktop_label::test_export_writes_both_files_and_warns_about_thin_labels`)
  is a test weakness: with a pytest temp dir containing a space the app quotes the path, the test expects it unquoted;
  12/12 pass with a space-free `--basetemp`. Test not changed: needs the user's OK. Submission zip: 434 files, 2.4 MB.
- User asked to drop the deck's "What did not work" slide unless every item could be done; only the fine-tune could,
  so the slide is out of the order (deck v15, 18 slides; file kept). LoRA splits 2 and 3, same recipe, started 20:24
  in its own window: `D:/DeepTuneBenchmarks/overnight-1124/run-lora-splits23.ps1`, logs `results/ucf101-vjepa2-lora-split{2,3}.log`.
- Open: LoRA splits 2/3 results (about 10 h); Phase 6/8 items as on the board; CtxPL still optional.

### 2026-11-16 - Codex continuation of merge-useful: decoder reviewed and corrected; full suite waits for RAM
- Resumed Claude's first open item in `.claude/wt/MU`, `video/merge-useful`.
  Found the later `bdb708d` gap fallback already merged at `222fded`, after the written handoff.
  Saved the reviewed correction as **78fc043**; F1-F4/E1 remain unmerged into `video-analysis`.
- ML Critic **V-075** reproduced packet/display indexing returning frames backward in time.
  Ported displayed-frame indexing and clean sequential fallback from `9da38fa`; kept the strict/tolerant API.
  **V-076** then found sparse past-end requests stopping at the last sampled frame. Fixed the reseek guard
  and all-past-end requests. **V-077** approves the decoder changes, subject to the full-suite gate.
  Existing tests were not edited, skipped, weakened or removed. Added non-display, stale-fallback and five tail cases.
- Independent CPU pixel checks: GolfSwing 275 displayed frames (348 packets), Basketball 482 (528 packets);
  all 16 ordinary samples per clip match sequential decoding, and old packet-index requests now clamp to the
  actual last displayed frame. The fallback-map-clearing mutant is caught. Evidence: `.artifacts/critic-v076/`.
  Metadata now decodes without RGB conversion; earlier demux-only timing claims do not cover that cost.
- CPU pytest: **44 passed, 3 skipped in 2.23s** (decoder; optional TorchCodec absent);
  **81 passed, 1 warning in 10.46s** (chapters/export/search/label GUI; warning is pytest cache access).
  Logs/XML: `.claude/wt/MU/.artifacts/codex-resume-20261116/`.
  First lightweight run in a workspace temporary path: **1 failed, 80 passed in 16.81s**; the existing label-page
  assertion expects an unquoted path, while the app correctly quotes the spaces in `Ahmed Magdy`.
  Re-ran unchanged tests with the documented D: basetemp; all passed. `pip check`: no broken requirements.
- Full suite **not started**: idle available RAM repeatedly 0.78-1.21 GiB (preflight with torch: 0.38 GiB).
  Device preflight `cpu 0`; CPU tests used `CUDA_VISIBLE_DEVICES=-1`, two OMP/MKL threads, offline hub flags.
  No training/test job was active at the process check. Disk: C: 5.81 GiB, D: 117.42 GiB free.
  LoRA linear-head run actually exited 1 at 05:13 after the Basketball decode error; not a finished result.
- **Exact next step:** when RAM permits (aim for at least 3 GiB idle), run the full CPU suite on
  `video/merge-useful`, using a fresh `D:/DeepTuneBenchmarks/pytest-tmp` basetemp. Preserve logs and real summary;
  then fast-forward `video-analysis` only if green. Keep seed-study coverage explicit if using chunks.
  Do not restart LoRA, df-analyze, or campaign03 ahead of this gate. No GPU jobs, downloads, installs or pushes
  were performed in this continuation. The user authorized continuation without discretionary permission questions.

### 2026-11-16 - useful features F1-F4 + E1 chapters, reviews and fix rounds (Claude Code, user asleep)
- User asked for features "people will actually need", then "build all of them ... do everything". One branch each,
  worktrees under `.claude/wt/`, each through plan -> tests -> ML Critic -> fixes. Not merged into `video-analysis` yet:
  waiting on the full CPU suite per branch, which needs RAM (the overnight GPU chain runs alongside).
  - **F1 text search + zero-shot labels** (`video/F1-text-search`, e4f01e3): V-070 merge after fixes, all done. The
    SigLIP feature-cache import was removed rather than kept wrong (it cached the patch-token mean).
  - **F2 in-app labelling** (`video/F2-labelling`, 28be712): V-071 merge after fixes, (1)-(8) and N1 done; N2-N5 open.
  - **F4 batch export of events and clips** (`video/F4-batch-export`, a0ae3b3): V-072 re-check confirms all 5 fixes
    (frame-exact cuts on variable-frame-rate video, used folder refused unless `--overwrite`, every video in the
    summary, safe label folders).
  - **F3 explain a prediction** (`video/F3-explain`, 990206a, includes F4): Grad-CAM / gradient x input, temporal
    occlusion, randomised-weights sanity check; `infer.py --explain`, Test page, Analyse Video checkbox. V-073: 7
    must-fix items, all fixed in 990206a (layer chosen by a dry run, never LoRA/attention/grouped; backbone calls
    mapped to the frames they saw; frozen V-JEPA/VideoMAE explained; explained class = predicted class; log-odds
    occlusion with "no frame stands out"; 3-seed two-sided sanity check with "inconclusive"; explain failures keep
    predictions.csv). New test on a target + distractor task rejects time-reversed, frame-shuffled and intensity maps
    (checked by running them). Tests: explain + analyse + GUI coverage + hub e2e **286 passed**.
  - **E1 auto chapters** (`video/E1-chapters`, 107b7b6 = 726a485 + F3 merge): scene changes from colour histograms,
    placed on the exact frame, robust automatic threshold, thumbnails, summary sheet, optional labels from a timeline
    run; `chapters.py` CLI and an Analyse Video card. No model. After the F3 merge: chapters + analyse + explain +
    coverage **299 passed**. Review **V-074** (merge after fixes, 5 must-fix + 2 should-fix), all done in f2fd8fa:
    automatic threshold from the quieter half of the changes (1 s shots: all 14 cuts found, was 9), near misses
    reported, `distances.csv`; far-apart samples halved before the exact-frame scan; nan refused; timeline matched by
    file name with a warning; honest wording (colour-differing shots, synthetic tests only). New tests catch the old
    threshold, no-halving and share-of-labelled-time mutants. Chapters + analyse + coverage **276 passed**.
- **Integration branch `video/merge-useful`** (worktree `.claude/wt/MU`, 4d130ca) = video-analysis + F1 + F2 + E1 (which
  contains F3 and F4), no conflicts. All feature test files (search, labelling, export, explain, chapters, GUI
  coverage, analyse): **442 passed**. Full suite held until the LoRA run ends (about 2.5 GB free RAM; a parallel
  suite risks the run); then fast-forward `video-analysis`.
- Works on any video file, not only UCF101 (user's point): search, labelling, export and chapters need no trained
  classes; a classifier still only knows the classes it was trained on.
- **df-analyze on train/test files stopped at its 4 h cap (03:29).** LightGBM tuning finished for all selections;
  it was tuning logistic regression when stopped. Plan: rerun without `lr` after the LoRA run.
- LoRA (V-JEPA 2, linear head) is next in the evening chain (`overnight-1115/run-evening.ps1`), waiting for 3 GB free
  RAM (2.6 GB: the user's own apps are open; the chain starts anyway after 30 min).
- **Next:** full CPU suite on `video/merge-useful` (basetemp on D:), then fast-forward `video-analysis`; P-124
  (score chapters against PySceneDetect) if wanted; `scripts/smoke_search.py` and the UCF101 zero-shot eval on the GPU when it is free; df-analyze
  without lr; LoRA result into the accuracy record with the group bootstrap.
- Notes for later: pooled-SigLIP cache mode for search (P-123 `--min_match_prob` too); F2 N2-N5; F4 codec choice,
  max_clips sampling, per-clip provenance; F3 Captum methods, deletion/insertion curves, other occlusion fills, and
  speed (about 7.6 s per video on CPU).

### 2026-11-15 - merge-ME-SA review and overnight queue (Claude Code, user asleep)
- Branch `video/merge-ME-SA` (worktree `.claude/wt/MI`) = embed-layers merge (with the V-066 fix round) + V1c/V1d. ML Critic **V-069** on the fix round: merge after fixes, wording only. Done in a92376b:
  - reliability README: the error estimate understates because val chose the epoch and fitted it (not "new actors");
  - the "not sure" check now reports the **group-weighted** error the rule guarantees, plus all 35 ways to calibrate on 3 of the 7 test actors (`D:\DeepTuneBenchmarks\results\ucf101-abstention-actors02`): no fitted rule exceeded its target on the check actors (worst: r3d 5 % -> 1.5 %, r3d 10 % -> 5.0 %, ensemble 5 % -> 2.6 %; 17, 0 and 5 of 35 fits refused); answer rate varies a lot by partition (ensemble at 5 %: 32-81 %);
  - accuracy record: "strongest single head on test", the baseline matches the split only, val/test gap partly actor shift, 3-split mean caveats; R1.md command gets `--added_layers 1`.
- **Full suite at aabfe6b (rerun 2026-11-15 evening, after the user said "continue"): 2644 passed, 5 skipped, 0 failed** (sum of the ten JUnit files `.artifacts/mi-suite/chunk-*-r3.xml`; `CUDA_VISIBLE_DEVICES=-1`, `-m "not seed_study"`, foreground chunks, chunk 1 split in two to stay under 10 min; every `tests/` entry is in a chunk). `pip check`: no broken requirements. First try of chunks 4-5 died with `OSError: [Errno 28] No space left on device` (C: at 0.14 GB: a 3.9 GB pytest temp folder plus a stale 1.8 GB one); stale folders removed, and the rerun put pytest's `--basetemp` on `D:\DeepTuneBenchmarks\pytest-tmp`. Then fast-forwarded `video-analysis` to `video/merge-ME-SA` and committed the board (V-066..V-069).
- Earlier, unattended (superseded by the line above): chunked CPU run (`.artifacts/mi-suite/*-r2`): chunk 0 161 passed (earlier run), chunk 2 335 passed / 3 skipped, chunk 3 226 passed. Chunk 1: 614 passed, 2 skipped, 211 errors, all `FileNotFoundError` on the pytest temp folder `pytest-100`, which I deleted by mistake while freeing C: (2 GB free) - not code failures, but it must be rerun. Chunks 4-7 not run: Claude Code's low-memory guard stopped the run, and its notice says not to restart it unattended. Earlier attempt (00:58) crashed with an access violation in `test_vit` at 1.5 GB free RAM.
- To finish: rerun chunks 1 and 4-7 (`.artifacts/mi-suite/list.N`, `-m "not seed_study"`, GPU hidden), then fast-forward `video-analysis` to `video/merge-ME-SA` and commit the board (V-066..V-069 entries are uncommitted in the main checkout's `.claude/board/REVIEWS.md`).
- Overnight GPU queue `D:\DeepTuneBenchmarks\overnight-1115\run-night.ps1`, code pinned at a92376b (`.claude/wt/night`, detached), status in `night.log`. It runs the 11-13 approved queue (it never ran then) without its suite stage, plus the V1c/V1d smoke gate and the V-069 matched r3d_18 linear-probe baseline; LoRA capped at 7 h. Results: see the next entry.
- **Overnight results so far:**
  - **V1c Segment GPU gate PASS** (real SAM 2.1 hiera-small, synthetic clip): IoU 1.000 on the prompt frame and at frames 30/90/150, present on 180/180 frames, peak GPU 386 MB after frame 30 and after frame 150 (flat), session state the same size at both. Log `results\v1cd-smoke01\smoke_segment.log`.
  - Two bugs found by the gate and fixed: smoke scripts did not create `--out` (d3dd82b); Ask's GPU pre-check passed a bare `cuda` to `set_per_process_memory_fraction`, which needs an index (e0552c9, new CPU test; `tests/test_ask.py` 69 passed).
  - The D: Qwen3.5-2B folder had no weight files (the 11-13 download stopped early), so the first Ask run started downloading 4.5 GB into the C: hub cache (2 GB free); stopped, partial file removed, weights downloaded into the D: folder, Ask reruns with `HF_HUB_OFFLINE=1`.
  - **V1d Ask GPU gate PASS** (real Qwen3.5-2B, local D: folder, red-then-blue clip): end -> 'blue', start -> 'red'; `<t seconds>` 0.6 ... 9.3 for 8 pairs (no resampling), grid [8, 16, 20], 640 video tokens, peak GPU 4.29 GB, ended on EOS. **Forced fallback PASS:** 2B refused by the pre-check, 0.8B answered 'red' at 1.75 GB peak. Note: `loaded commit` is None for a local folder (the snapshot comes from the folder's download record). Logs `results\v1cd-smoke01\smoke_ask*.log`.
  - **V-069 #4 matched baseline:** r3d_18 *linear* probe, 20 epochs, same seed-0 grouped split: **test 86.1 %** (val 89.6 %), vs 80.7 % for the attentive 10-epoch probe. So the 92.3 % ensemble is about +6 points over a matched r3d_18 head, not +12. `results\ucf101-accuracy01\r3d18-linear`.
  - **Phase 4 Part A, first real number:** trained r3d_18 timeline on the synthetic untrimmed task (6 epochs, 10 held-out videos, 20 actions): mAP@0.5 0.600, avg mAP 0.1-0.7 0.603, boundary error 0.27 s; random control 0.005, pixel oracle 0.142; `--skip_static` same mAP with 23 % fewer windows. One task, one seed. Report C1 updated; `results\c1-timeline-untrimmed02`.
  - V-069 nice-to-haves done: group-level paired bootstrap for the accuracy record (see the 11-13 accuracy entry); grouper report says the +1.7 random-arm test gain is not significant (t-interval -1.5 to +4.9) and is a cost in group coverage.
  - df-analyze export done (128 features = 64-d embedding layer of each probe). Note: with `--added_layers 2 --embed_size 64` the V-JEPA 2 probe scores 79.0 % test (89.0 % as a linear head) and SigLIP 88.5 % (88.1 % linear), so the narrow layer costs V-JEPA 2 about 10 points.
  - **df-analyze (first try) refused the data:** "Target 'target' has undersampled levels". The export is the 3,783 test clips (28-49 per class); its default grouped 60/40 holdout left some classes with 12-24 training rows (< 20). A retry with `--test-val-size 0.2` (grouper kept) was queued to start after LoRA (`overnight-1115/run-dfanalyze-retry.ps1`), but Claude Code's low-memory guard stopped the waiting script and said not to restart it unattended: **not run**. Run it by hand: `powershell -File D:/DeepTuneBenchmarks/overnight-1115/run-dfanalyze-retry.ps1` (it waits for the LoRA stage to end). If it also fails, the choice is the user's: drop the grouper (actor leakage inside df-analyze's own estimate), or export train rows too (their embeddings were fitted on their labels).
  - **df-analyze retry (evening, `--test-val-size 0.2`, grouper kept) also refused, same error** (`dfanalyze-retry.err.log`, 42 s). The cause is clearer now: df-analyze's `PreparedData.validate` needs >= 20 rows per class on **both** sides of its holdout (`N_TARG_LEVEL_MIN = 20`), and the 20 % holdout had 4-14 per class. With 28-49 test clips per class, a test-only export cannot pass at any holdout size. Two failed attempts, so stopped (rule 5). Choice for the user: (a) export the training clips too and pass `--df-train <train rows> --df-tests <test rows>` (df-analyze fits on the train actors and scores the held-out test actors; the train embeddings were shaped by those same labels, so df-analyze's train-side numbers are optimistic, the test numbers are not); (b) merge classes or keep only classes with >= 40 clips (changes the task); (c) drop df-analyze for UCF101 and keep the export for smaller tabular use. **User chose (a)** (and a LoRA rerun with the linear head). The train/val embeddings were already saved by the probes and written by the export (`dfanalyze_train.csv`, 8,576 rows, about 85 per class), so no GPU re-export. Started 23:29 in its own window (outside Claude Code's memory guard): `D:\DeepTuneBenchmarks\overnight-1115\run-evening.ps1`, code 66bc86e (`night` worktree moved there), log `night.log`: df-analyze `--df-train dfanalyze_train.csv --df-tests dfanalyze_test.csv --grouper group` (4 h cap, out `dfa-traintest`), then V-JEPA 2 LoRA with `--added_layers 1` (7 h cap, out `ucf101-vjepa2-lora03`).
  - **V-JEPA 2 LoRA fine-tune stopped, not finished:** Claude Code's low-memory guard stopped the queue shell at about 15:04 and the training process died with it, at 26 % of epoch 1 (loss 3.94, about 52 min per epoch), before the first checkpoint. Not restarted (the guard says not to unattended). Settings: split 1, rank 16, bf16, 5 epochs, `--added_layers` default = MLP head; `results\ucf101-vjepa2-lora02`.
- Housekeeping: closed Chrome, Discord, the Xbox app and Copilot (user asked: close unnecessary apps); cleared old pytest temp folders and the pip cache (C: 2.1 -> 3.9 GB free).
- Code pin: the queue started on a92376b; the `night` worktree moved to d3dd82b, then e0552c9, for the smoke fixes (diff vs a92376b: the two smoke scripts, `spatial/ask.py`, `tests/test_ask.py`, PROGRESS), so the probes/export/timeline ran on code identical to a92376b for everything they import.
- **Next (needs the user):** (1) done: suite green, merged (see above); (2) the long GPU jobs (LoRA, df-analyze retry) need a run outside Claude Code's idle low-memory guard: start Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`, or run `D:\DeepTuneBenchmarks\overnight-1115\run-night.ps1 -Only lora` and `run-dfanalyze-retry.ps1` in their own window; (3) decide whether the LoRA run should use `--added_layers 1` (linear head, comparable with R1) instead of today's MLP default.

### 2026-11-13 - V1c/V1d: ML Critic review V-068 fixes (Claude Code, builder)
- V-068: merge after fixes, no blocker. All 11 items fixed on `video/V1cd-segment-ask` (74a1f91, 1d70fb4, 815a85a, e19b37d, 5888163):
  1. Ask fallback releases a model that ran out of memory only after leaving the except block (inside it the traceback keeps the model alive); a failed pre-check releases its answerer too. Test: weakref to a model held by the raising frame is dead at release and before the fallback's pre-check (the old order kept it alive, checked).
  2. QwenAnswerer loads with `device_map=<device>` + dtype (no RAM staging); the CPU pre-check needs RAM for float32 weights + 1 GB (psutil; without it the check is skipped and the answer says so).
  3. Segment card: clicks and "Use the frame shown" are refused while an overlay plays (overlay frame k is video frame prompt_frame + k*step), asking for "Show my video" first.
  4. smoke_segment: IoU > 0.5 vs `square_at(f)` at frames 30/90/150 and presence >= 95%; loaded config commit == snapshot when recorded.
  5. smoke_ask: red-then-blue clip (switch at 5 s), asks end (blue) and start (red); `--force_fallback` runs the release-then-0.8B path once on the GPU.
  6. CPU tests of QwenAnswerer.answer/precheck with a stub processor and model (argument routing, prompt slicing, EOS vs the token limit, `<think>` removal, CUDA pre-check with patched `mem_get_info`).
  7. answer.json records tokens per pair asked for and used (video_tokens / temporal patches), with a warning when the processor's floor raised it.
  8. A video shorter than its header is a clean argument error; frames are shrunk while reading to about twice the processor's target side.
  9. Segment frame times come from the decoder (`spatial.io.iter_frames_timed` / `decoded_time_s`, shared with Ask).
  10. Words that find nothing: summary records the segmenter as "not run" and the model as "not run (no objects found)"; the page says SAM 2.1 was not run.
  11. README: flat SAM 2 memory is the aim, checked on CPU only so far; args files label `model_snapshot` with its source (hub refs/main at run time / local download record) and add the loaded config's commit.
- Tests (targeted, one file at a time, GPU hidden): test_ask 68 passed, test_segment 42 passed, test_desktop_analyse 202 passed. One test-side edit beyond additions: the VFR test's `read_frames` stub in test_ask.py (a file new on this branch) now passes `max_side` through (`**kw`); its assertions are unchanged.
- Open: full suite not run (memory; the coordinator runs it); smoke scripts not run (GPU, weights).

### 2026-11-13 - V1c Segment and V1d Ask on the Analyse Video page (Claude Code, builder)
- Branch `video/V1cd-segment-ask` (from 3691be8), built to `docs/video-plan/V1cd-plan.md` with the V-067 changes. Commits: dede514 (Segment CLI), bf7ded9 (Segment card), 4540c68 (Ask CLI), d91e98e (Ask card), a00e540 (smoke scripts), then docs.
- **Segment** (`segment.py`, `spatial/segment.py`): SAM 2.1 (`facebook/sam2.1-hiera-small`, Apache-2.0) through the `transformers` streaming session; points / box / words (detector boxes, NMS, cap) on one prompt frame, propagated forward; per-frame session state pruned (flat memory); masks upscaled with `post_process_masks`; outputs masks.npz (RLE), mask_stats.csv, summary.json, segment_args.json (transformers version, model snapshot), overlay.mp4. Card: click-to-add points (+/- toggle, frame snapped to the step), points/box/words fields, prompt frame, detector, frames step, max frames, long-run warning, overlay in the preview, object table.
- **Ask** (`ask.py`, `spatial/ask.py`): Qwen3.5-2B on a GPU / 0.8B on the CPU (2B on the CPU refused unless `--allow_large_on_cpu`); local D: folder when complete, else the hub. K frame pairs at segment midpoints; processor called with `do_sample_frames=False` + absolute indices, so it writes the `<t seconds>` itself (no times in the prompt text); greedy, thinking off, `<think>` stripped; no EOS = "no final answer". Memory pre-check + `set_per_process_memory_fraction`; fallback to 0.8B only on OOM or a failed pre-check; over-budget peak kept with a warning. answer.json (`kind: model_output`, label, frames with decoded POS_MSEC times and processor times, VFR warning, density, grid, tokens, peak, fallback), frames/ + contact_sheet.jpg, ask_args.json. Card: question, frames, window, model (auto/2B/0.8B), density note before the run, "how many" pointer to Find, track and count, labelled answer with model/licence, contact sheet as one texture.
- Tests (CPU, fakes or tiny random configs, no downloads): `tests/test_segment.py` 38 (includes a tiny real `Sam2VideoModel`: pruned vs unpruned parity, flat state, through the CLI); `tests/test_ask.py` 55 (includes the default `Qwen3VLVideoProcessor()`: grid T = N/2, our indices kept; timestamps equal `Qwen3VLProcessor._calculate_timestamps`; frame-index-coded clip evidence <-> time <-> index); `tests/test_desktop_analyse.py` +39 test functions (200 tests in the file); `tests/test_gui_coverage.py` covers segment.py and ask.py (every flag reaches the argv). The no-torch test now imports segment, ask, spatial.segment, spatial.ask. Targeted runs: test_ask + test_segment 93 passed; test_desktop_analyse + test_gui_coverage 224 passed.
- **Existing test changed with the user's approval (2026-11-13):** `test_reserved_actions_say_coming_later_and_cannot_be_used` keeps its name; segment/ask now assert they are not in RESERVED_ACTIONS and their buttons are enabled with a callback, plus a generic loop that any remaining placeholder says "coming later", is disabled and has no callback. RESERVED_ACTIONS is now empty, so a new test builds the page with a placeholder to keep that rule exercised. No other existing test changed (other edits are additive entries).
- Deviations: the CLI default model is resolved by device (2B GPU, 0.8B CPU) rather than always the D: 2B folder; the Ask frames are pairs (V-067 item 9), so `--num_frames` must be even; `--max_side` dropped for both (V-067); the GUI model choice has no Browse (cut list) but `--model` accepts a folder from the CLI.
- **Open:** the full chunked suite was started (`.artifacts/sa-suite/run_chunks.py`) and was killed by Claude Code for low system memory during chunk 0; not restarted (per instructions). No SUITE line yet; `pip check` clean. Smoke runs not done (no weights or GPU in this session) - coordinator to run on the GPU: `.venv\Scripts\python.exe scripts\smoke_segment.py` and `.venv\Scripts\python.exe scripts\smoke_ask.py` (optionally `--model Qwen3.5-0.8B`). The real QwenAnswerer/Sam2Segmenter GPU paths (bf16, memory cap, generate) are unverified until then.

### 2026-11-13 - G2: everything in the app - Evaluate & Benchmarks page (Claude Code)
- User asked for "everything we did so far" in the app to test it. Branch `video/G2-app-everything` (from `video-analysis` @ ed50e14) merges S5 and S4 (so the OSNet and colour Re-ID choices are in the app's tracking options and the MOT17 benchmark) and adds page **11 Evaluate & Benchmarks**.
- The page: `evaluators/video/localization_report.py`, `report.py` (+ **Compare two**: `compare` sent first, result in the log) and `abstention_fit.py`, run as `python -m` from the repository root (the frozen app runs them through `--tool-worker` by module name); `scripts/run_motion_benchmark.py`, `timeline_untrimmed.py`, `benchmark_mot17_botsort.py`, `benchmark_mot17_e2e.py`, `train_cat_detector.py` from a checkout only (the packaged app refuses them with a message). Every flag has a control; checks mirror the CLIs (e.g. hflip on direction, fit rows named test, abstention name validation/test/train); a results view reads each tool's JSON/CSV/Markdown (benchmark `experiments` as one row per experiment).
- Code: `desktop/cli_options.py` (8 spec lists; `Opt.repeat` for argparse `append` flags), `desktop/tools.py` (`Tool.module` / `checkout_only` / `out_key` / `results`, validators, `file_sections`), `desktop/runner.py` (module launch, cwd = root, `leading` words), `desktop/tool_pages.py` (the page), `desktop/app.py` (nav 11, `_TOOL_WORKERS`), `packaging/deeptune.spec` (hidden imports). The five scripts gained `build_parser()` / `main(argv)` so the coverage test can read their flags; this exposed and fixed a dangling `p.error` in `train_cat_detector.py` introduced by that refactor.
- Tests: `tests/test_gui_coverage.py` now covers the 8 new entry points (all flags reach the argv and parse back). Two test-side changes, both additive: `gui_value` handles a list flag whose default is every choice (`--variants`), and the select-model-only prerequisites became a per-(entry, flag) table (adds report.py `--fit_dir` needs `--fit_split`). `tests/test_gui_pages.py`: the fake `start_tool_run` takes the new `leading` argument (same assertions). New `tests/test_gui_evaluate.py` (33 tests, one real end-to-end localisation report through the runner).
- Full suite (CPU, `-m "not seed_study"`, chunked): 2406 passed, 5 skipped, 6 deselected, 0 failed (8 chunks, JUnit in `.artifacts/g2-suite/`); `pip check` clean. Merged into `video-analysis` (fast-forward) with builder review V-065, after restoring the line endings S5's commit had changed in 386 untouched files (2b55800, content identical). On `video-analysis`: GUI/Re-ID tests 206 passed; the real app window ran 25 s without errors.
- Not run from the app yet on real data (GPU jobs need the user's OK). Timeline experiment still unrun: on this page, set "More deeptune.py flags" to `--num_workers` / `0`.

### 2026-11-13 - S4/S5: person Re-ID (OSNet) and appearance thresholds - no change to defaults (Claude Code)
- User approved the OSNet download and the reruns ("OK for all", "ok"). Reports: `docs/video-plan/reports/S5-appearance-sweep.md` (this branch), `S4-osnet.md` (branch `video/S4-osnet-reid`, not merged).
- S4: OSNet-AIN x1.0 ported (strict load, SHA-pinned weights, research-use training data so never `auto`). MOT17 dev, full botsort HOTA vs ResNet-18: FRCNN +0.03, SDP +0.18, DPM -0.57. No gain, held-out not run, branch left unmerged.
- S5: dev sweep of the tracker gate (0.05-0.5) and the link gate (0.1-0.5): noise-level, no consistent direction, defaults stay. Colour histograms vs ResNet-18: dev +0.04 to +0.58; held-out +0.0 / +0.8 / -1.2 (FRCNN/SDP/DPM): about equal, so the fresh-install fallback is not a regression (answers V-062).
- Takeaway: appearance moves MOT17 HOTA by about +-1; the detector moved it 4.5. Further tracking gains are in detection.
- Timeline experiment (r3d_18, GPU) stopped twice by Claude Code's low-memory guard (second time in epoch 1 validation, training loss 0.436); not rerun. Suggested: the user runs it with `--num_workers 0`.
- Only a benchmark script changed on S5 (no library code); not merged yet.

### 2026-11-12 (overnight) - S3: better tracking (BoT-SORT parts, offline repair, D-FINE) (Claude Code)
- **User asked (asleep, autonomous):** "finish the project ... the tracking ... is not using everything and the models aren't good enough".
- **Branch `video/S3-botsort`** (worktree `.claude/wt/S3`), commits 91d9585, 762ae64, 7181c51. Report: `docs/video-plan/reports/S3-botsort.md`.
- Built: camera-motion compensation (`spatial/cmc.py`), appearance Re-ID with ResNet-18 or colour histograms (`spatial/reid.py`, fused cost in `spatial/track.py`), offline repair (`spatial/postprocess.py`: drop short tracks, unambiguous linking, interpolation, first box), D-FINE-L detector for the 80 COCO classes and `--detector auto` (`spatial/detect.py`), `--tracker botsort` default with every part switchable (`track.py`), GUI options + D-FINE choice + tip (`desktop/`). Without vectors/CMC the tracker is the old ByteTrack (old tests unchanged).
- **MOT17 held-out (09,10,11,13), public detections, TrackEval:** HOTA FRCNN 46.2 -> 48.6, SDP 50.1 -> 54.1, DPM 30.3 -> 34.7; IDF1 +2.5 to +4.9; ID switches -36% to -52%. Decisions on dev (02,04,05), except that one early run scored all 7 videos with the permissive linking before it was replaced (disclosed in the report). Permissive linking hurt dev IDF1 (56.6 -> 49.6), so linking is unambiguous-only. 4 held-out videos, no CI; 11 of 12 video/detection pairs improve.
- **End to end (own detectors, raw frames, held-out):** old default Grounding DINO + ByteTrack HOTA 42.0 / IDF1 49.9 / MOTA 41.3 at 3.3 fps -> new default D-FINE + BoT-SORT 46.5 / 56.2 / 46.5 at 20.8 fps. BoT-SORT does not raise MOTA end to end (OWLv2 37.2 -> 31.8: gap filling extends false tracks) - documented in README.
- Cat videos (no labels): old setup 3 IDs each; `auto` + botsort 1 ID on every frame of both.
- **Full CPU suite at 7181c51** (`CUDA_VISIBLE_DEVICES=-1`, `-m "not seed_study"`, nine foreground chunks because background jobs were being stopped for low memory): **2261 passed, 5 skipped, 0 failed** (sum of `.artifacts/s3-suite/chunk-*.xml`). `pip check` clean. Seed-study tests not run.
- **Merged into `video-analysis`** after ML Critic review (V-062: merge after fixes; fixes done, see V-063) via `video/merge-S3-C1`. Full CPU suite on the merge (fb8bffd, `-m "not seed_study"`, nine chunks): **2361 passed, 5 skipped, 0 failed**; `pip check` clean. One chunk's first run had 1 failure in `test_snippet_features.py::test_rotated_motion_is_backend_independent[farneback]` (code untouched by S3/C1); it passed alone 3/3 and in the chunk rerun (339 passed): flaky under load, worth a look.

### 2026-11-12 (overnight) - C1: Phase 4 Part A timeline + Part C unsupervised, with GUI (Claude Code)
- **User asked (asleep, autonomous):** "finish the project". Wave 3 C1 done except the real-model timeline experiment; CtxPL (C2) and explainability (C3) not started.
- **Branch `video/C1-timeline-analysis`** (worktree `.claude/wt/C1`), 363123d..d947cab. Report: `docs/video-plan/reports/C1-timeline-unsupervised.md`.
- Built: `analysis/timeline.py` + `infer.py --timeline` (windows through the run's own `predict_video`; median smoothing; owned intervals; min segment; background labels; min confidence; `--skip_static`; `--ground_truth` -> mAP/boundary error via `localization_report`); `analysis/unsupervised.py` + `analyse_embeddings.py` (PCA/LDA, K-Means sweep with elbow + silhouette, agglomerative + linkage, ARI/NMI, autoencoder anomaly with FPR threshold); manifests may now cut several time ranges from one video if they share a `group` (Part A item 4); Test page timeline section and Features & probes card 3; GUI coverage extended (timeline flags tried with the timeline on, like deeptune prerequisites).
- Measured: UCF101 split-1 r3d_18 test embeddings (3,783 clips, 101 classes; the 256-d features come from a head trained on UCF101 labels, so this is not label-free discovery): K-Means ARI 0.54 / NMI 0.82, Ward ARI 0.58 / NMI 0.85, chance NMI 0.26 / ARI 0.00; k swept 90-110 with a flat silhouette, so the suggested k means nothing. Anomaly false alarms on clips of unseen UCF101 groups 5.5% (43/775, 95% CI 4.0-7.4%) at a 5% target.
- **ML Critic review V-061: merge after fixes**, all four must-fixes done: (1) blank time ranges no longer pass the repeated-video check; (2) every split path refuses repeated video files split across grouper values, and the group check asserts no file is in two splits (without a grouper the existing warning stays: refusing broke `test_parquet_manifest_with_repeated_sources_warns_on_stdout_and_in_the_report`, which pins that design); (3) autoencoder roles drawn by whole groups (`--group_column`, default `group`), with a Clopper-Pearson interval; UCF101 rerun; (4) report/README wording (trained features, chance level, flat silhouette, interval). Not done (nice-to-have): timeline script checks a reused run's settings; `--ground_truth` checked before scoring; smoothing per run of scored windows with skip-static; `_unique_ids` vs ground-truth ids.
- **Not measured:** the trained r3d_18 timeline on the synthetic untrimmed task. Claude Code stopped it for low system memory at the start of training; not restarted. Command in the report. Only a CPU pipeline check exists (tiny model, 1 epoch).
- **Full CPU suite at 1bdf491** (`-m "not seed_study"`, nine chunks): **2246 passed, 5 skipped, 0 failed**. `pip check` clean.
- Decisions: `--background_label` and `--outlier_label` take several words (`nargs='+'`) so the GUI's word lists map to them.
- Open / notes for later: timeline window embeddings (anomaly per window); automatic skip-static threshold; Part B CtxPL will reuse `segments.csv`.
- **Merged into `video-analysis`** after ML Critic review (V-061: merge after fixes; fixes done, see V-063) via `video/merge-S3-C1`. Full CPU suite on the merge (fb8bffd, `-m "not seed_study"`, nine chunks): **2361 passed, 5 skipped, 0 failed**; `pip check` clean. One chunk's first run had 1 failure in `test_snippet_features.py::test_rotated_motion_is_backend_independent[farneback]` (code untouched by S3/C1); it passed alone 3/3 and in the chunk rerun (339 passed): flaky under load, worth a look.

### 2026-11-05 — UCF101 accuracy push: frozen V-JEPA 2 + SigLIP probes, 92.3 % test (branch `video/embed-layers`)
- **Asked by the user:** best UCF101 accuracy with new image and video models. The user chose V-JEPA 2 ViT-L as the only new download (SigLIP so400m was already on disk).
- **Built (ba7feca):** `extract_features.py --precision {fp32,bf16}` runs the frozen backbone under bf16 autocast. It is recorded in the stream config, so fp32 and bf16 features never mix in one folder. It is exposed in the GUI options. 6 new tests in `tests/test_extract_precision.py`; with the related GUI and snippet suites, 347 passed. Speed-up per batch: V-JEPA 2 2.6×, SigLIP 3×.
- **Features (all 13,320 videos, 0 failures):**
  - `cache/ucf101-split1-vjepa2_vitl-bf16`: 16 frames, stride 32, token grid T=8; 3.1 h.
  - `cache/ucf101-split1-siglip-bf16`: 8 frames, stride 64; 3.5 h.
  - `downloaded_models` in the worktree is a junction to `D:\DeepTuneBenchmarks\models\downloaded_models`, because C: ran out of space.
- **Protocol:**
  - Split: train and val come from the grouper study's seed-0 grouped split (group-disjoint inside the official split-1 train list). Test is the official split-1 test list (3,783 clips).
  - Heads: `train_feature_head.py`, 20 epochs, fixed seed.
  - Selection on val only, over 38 candidates: 4 single heads plus ensembles of the best V-JEPA 2 and best SigLIP head (arithmetic or geometric mean, weight 0.10 to 0.90 in steps of 0.05).
  - Scripts (committed 2026-11-13 after review V-066): `docs/video-plan/experiments/ucf101-accuracy/`. Results: `results/ucf101-accuracy01/final_report.json`.
- **Results (test):**

  | Model | Val | Test |
  |---|---|---|
  | V-JEPA 2 attentive | 86.1 | 85.2 |
  | V-JEPA 2 linear | 91.3 | 89.0 |
  | SigLIP attentive | 91.2 | 87.7 |
  | SigLIP linear | 93.7 | 88.1 |
  | **Selected: geometric mean, 0.3 V-JEPA 2 + 0.7 SigLIP (linear heads)** | **96.3** | **92.3** |

  - Selected model, test: group-bootstrap 95 % CI 90.6–93.9; top-5 98.8; macro-F1 92.0; ECE 0.039 (0.031 after a temperature of 1.16 fitted on val); Brier 0.117; NLL 0.32.
  - Mean confidence is 0.98 when right and 0.74 when wrong; 93 of the 291 errors were made with more than 0.9 confidence.
  - Baseline on the same seed-0 grouped split: the r3d_18 probe scores 80.7 %. It matches the split only: it is an attentive probe trained for 10 epochs, while the winner uses linear heads trained for 20, and attentive heads lose 1-4 points to linear here (V-069). **Matched run (2026-11-15): r3d_18 linear probe, 20 epochs, same split: 86.1 % test**, so the gain over a matched r3d_18 head is about 6 points. (83.6 % is the full r3d_18 pipeline, a different setup.)
  - Exact McNemar against the strongest single head on test, V-JEPA 2 linear (89.0 %; the conservative comparison: on val the best single head is SigLIP linear, 93.7 val / 88.1 test, and the winner beats it 184 vs 23 discordant clips, +4.3 points), on the same 3,783 clips: 233 vs 106 discordant clips, +3.4 points, p ≈ 4e-12 (optimistic: clips of one source video are not independent). Group-level paired bootstrap (2026-11-15, 707 class x actor groups, 10,000 draws, `experiments/ucf101-accuracy/paired_group_bootstrap.py`): +3.4 points (95 % CI 1.7-5.1) over V-JEPA 2 linear, +4.3 (3.0-5.6) over SigLIP linear; it does not cover the selection over 38 candidates.
  - Scope: split 1, one training seed, bf16 features. The interval covers test sampling, not the selection over 38 candidates. Possible overlap of UCF101 with the V-JEPA 2 or SigLIP pretraining data was not checked.
- **Notes:**
  - Val overstates test by about 4 points. Part is selection over 38 candidates on one val split, but the single heads also overstate test by up to 5.6 points (SigLIP linear 93.7 -> 88.1), so a val/test actor shift explains part of it.
  - Linear heads beat attentive heads; the attentive probes look overfit at 20 epochs.
  - Weakest classes are CricketShot (47 %, mostly taken for CricketBowling), YoYo, LongJump and BalanceBeam.
- **Splits 2 and 3 (same evening, same recipe: linear heads, ensemble chosen on each split's own grouped val, 36 candidates):** test 92.7 % (split 2) and 93.3 % (split 3), each beating both single heads (McNemar p < 1e-14). **3-split mean 92.8 %.** Recorded 2026-11-13 from `results/ucf101-accuracy-split{2,3}/final_report.json`. Caveats: split 1 chosen among 38 candidates, splits 2 and 3 among 36; training lists are about 10 % smaller because of the grouped val; frozen bf16 features, one seed, no interval on the mean; not comparable with published full-train 3-split numbers.
- **V-JEPA 2 LoRA fine-tune** (`pipeline-finetune.ps1`): stopped at 37 % of epoch 1, no checkpoint.
- **Next:** LoRA or full fine-tuning of V-JEPA 2 is the path to 95 % or more.

### 2026-11-05 — Embedding layer on every video learner; UCF101 `--grouper` study (branch `video/embed-layers`)
- **Asked by Dr. Jacob:**
  1. DeepTune's embedding extraction on the video learners, with a user-sized layer before the output, as in DenseNet.
  2. A thorough UCF101 evaluation as a real test of `--grouper`.
- **Built (7fdc2f4):**
  - `--added_layers 2 --embed_size N` gives every video learner fc1(N) → ReLU → head, and `extract_embed` returns fc1. That covers 2D pooling, the temporal models, the 3D CNNs, the hub probes and the feature-head probes.
  - `--added_layers 1`, the default of `train_feature_head.py`, keeps the old head. Old probe checkpoints load through `_load_from_state_dict`.
  - **Correction (2026-11-13, review V-066):** deeptune.py's default is `--added_layers 2`, so V-JEPA 2 / VideoMAE runs without the flag now train an MLP probe. The user kept that default ("two layers everywhere"); the run prints the head layout, and `--added_layers 1` reproduces earlier runs.
  - `train_feature_head.py --save_embeddings` writes `embeddings_<split>.parquet`.
  - `infer.py` now rebuilds `added_layers` and `embed_size`.
  - The options are on the GUI Features & Probes page.
  - Tests: `tests/models/test_embedding_layers.py`, 56 tests. Restoring each original file makes them fail.
- **Test changed, needs the user's OK (CLAUDE.md rule 3):** `test_hub_backbones.py::test_linear_probe_is_b1s_too` now builds with `added_layers=1`. Not merged until the user agrees.
- **`--grouper` study (7b5015c):** `benchmarks/grouper_leakage.py` and `scripts/study_grouper_leakage.py`. Run on UCF101 split 1, frozen r3d_18 features (13,320 videos, 0 failures), 5 seeds, test n=3783:
  - Random validation shares a source group with training for 100 % of its clips, grouped for 0 %.
  - Optimism (validation − test): random +14.2 pts (95 % CI 13.2–15.2), grouped +1.5 (−2.0 to 5.1).
  - Paired difference: **+12.7 pts (8.3–17.0)**, positive on all 5 seeds.
  - Details: `docs/video-plan/reports/embedding-layers-and-grouper.md`. Raw results: `D:\DeepTuneBenchmarks\results\ucf101-grouper-leakage01\`.
- **First full UCF101 accuracy (campaign03, r3d18_frozen, split 1, seed 42):** 0.836 (95 % CI 0.815–0.857). The campaign was paused by the user after job 1. It needs a controller change to resume from job 2.
- **Full suite, GPU visible:** `4 failed, 2249 passed, 4 skipped, 107 warnings in 2572.34s (0:42:52)`.
  - Two of the four are the known GPU test assumptions from 2026-10-31: `test_features_equal_a_direct_backbone_forward` and `test_validation_loss_is_computed_in_float32`.
  - The other two are new, same kind:
    - `test_ensemble.py::test_members_of_different_kinds_average_to_the_hand_computed_value` misses by 1.09e-5 against a 1e-5 tolerance.
    - `test_model_selection_strategies.py::test_mixup_and_cutmix_touch_training_batches_only` compares CPU and CUDA tensors.
  - All four on CPU: `4 passed in 41.91s`.
  - A CPU-only full run was stopped twice by Claude Code's low-memory safeguard. 19 % had passed each time, with no failures.
- **Next:** accuracy push on UCF101, approved by the user: SigLIP so400m (on disk) and V-JEPA 2 ViT-L (download approved) features, probes chosen on grouped validation, then an ensemble, with the test scored once. The 333-job campaign stays paused.

### 2026-10-31 — B2 and B3 reviews; Phase 3 target changed
- **Merged, later the same day:** B2 (569790b), B3 (cb5d761), and the pretrained + `two_stream` fix (b42c308: pretrained embeddings use RGB, and the new test fails without the fix). B2's last fix round (464d71b..c564763) and b42c308 were checked by the coordinator, with no fresh ml-critic.
- **Full suite (CPU, `CUDA_VISIBLE_DEVICES=-1`, at 12493ed):** `1656 passed, 5 skipped, 92 warnings in 1225.02s (0:20:25)`. An earlier run was stopped by Claude Code for low system memory, with no results. `check.ps1` on the GPU is still due.
- **B3:** ready at `793d59d` after reviews V-048, V-049, V-050. Targeted CPU tests: `474 passed, 51 warnings` at `f68175c`, then `64 passed` for `tests/test_localization_report.py` on the last wording fix (coordinator's, no fresh review).
- **B2:** review V-051 says merge after small fixes and found no training bug. The last fix round is done: `tests/models/test_temporal_oracle.py` gave `19 passed, 3 deselected in 308.90s` with `-m "not seed_study"` and `3 passed, 19 deselected in 310.70s` with `-m seed_study`. The marker, the check-script change and the `CLAUDE.md` command are all in.
- **Measured, CPU, tiny backbone, direction task:** `cnn_rnn` 800 clips 9/10, 240 clips 2/10; `temporal_transformer` 1500 clips 5/10; `late_fusion` half speed 7/10, default speed 0/10. The two-frame limit at default speed is 0.66347; V-046's 0.548 was an error.
- **Decision (user):** Phase 3's done-when is reworded in PLAN.md to what the evidence supports.
- **Not run:** none of B2 or B3 has run on the GPU, real video, pretrained weights or df-analyze.
- **Open for later:**
  - P-105: pre-cut clips such as UCF101's get no shared-source warning.
  - Phase 4: a group-aware check before any per-segment uncertainty claim.
- **R1 and R2 stopped at the user's request, so the GPU checks come first.** Their uncommitted files stay in `.claude/wt/R1` and `.claude/wt/R2`.
- **`check.ps1` on the GPU (at cbd57bb): `CHECK FAIL`.** `pytest: 4 failed, 1650 passed, 4 skipped, 3 deselected, 96 warnings in 941.91s`; pip check and all three smoke runs ok. It ran in its own window, because Claude Code's memory safeguard stopped it from the session.
  - **Fixed, real bug:** `run_motion_benchmark.py` didn't set cuDNN determinism, so one seed gave 0.991, 0.942, 0.989 on the GPU. With it set, all three runs matched exactly.
  - **Fixed, real bug:** non-video loaders spawned 8 workers on Windows, and each loads torch's CUDA DLLs. That ran out of page file (WinError 1455) in 2 of 7 runs of one test. `options.NUM_WORKERS` now follows the Windows cap of 4: 4 of 4 passes, so this is improved, not proven gone. `CLAUDE.md`'s `NUM_WORKERS = min(8, cpu/2)` is now out of date.
  - **Open, test assumptions, pass on CPU:** `test_features_equal_a_direct_backbone_forward` compares a GPU result with a CPU one and differs by up to 6e-5. `test_validation_loss_is_computed_in_float32` feeds CPU tensors to a model on the GPU. Waiting on the user, per CLAUDE.md rule 3.
- **The user chose to skip the two test fixes and move on, so `check.ps1` stays `CHECK FAIL`.** It has not been re-run since `5bae1be`. GPU jobs run in their own windows with logs in `.artifacts/gate/` (not committed). Claude Code's memory safeguard stopped only one watcher during these.
- **B1 gate, GPU (generated clips, not real video; timing only):** `bench_video_io.py --clips 200 --feature_clips 100 --feature_model r3d_18 --feature_pretrained --feature_gpu`, 1.8 min. One epoch of a frozen r3d_18 + head at 112 px, batch 4: from pixels 2.67 s; `--frame_cache` 2nd epoch 2.79 s (1st 2.83 s, no gain); cached features 0.78 s (`linear_probe`), 1.08-1.18 s (`attentive_probe`). Extraction 80-82 ms/video.
- **T1 gate, GPU, real video (UCF101 10-class subset, `group` column, 66 grouped test clips, r3d_18, 16 frames, seed 42, one seed):** all 11 runs exit 0, 15.7 min in total. Single-frame-separable classes, so this shows transfer, not motion. No published baseline is comparable.

  | Run | Test accuracy (95% group CI) | Peak GPU reserved |
  |---|---|---|
  | frozen, float32 | 0.955 (0.881-1.000) | 932 MB |
  | frozen, bf16 | 0.955 (0.881-1.000) | 650 MB |
  | frozen, bf16, cosine, accum 2, select_best, 6 epochs | 0.970 (0.903-1.000) | 650 MB |
  | fine-tune, batch 4, `--freeze_bn off` | 1.000 (zero-width) | 1,076 MB |
  | fine-tune, batch 4, `--freeze_bn auto` | 0.939 (0.869-1.000) | 1,066 MB |
  | LoRA rank 8 / 16 / 32, batch 4 | 0.970 / 1.000 / 0.955 | 1,032 / 1,054 / 1,136 MB |

  - Frozen 5 epochs took about 1.5 min, against 11 min on CPU (2026-10-21, a different code version).
  - Resume is exact on the GPU: stopping at epoch 2 and resuming to 5 gave identical weights (max diff 0.0) and identical logs. Two bf16 runs with one seed also gave the same metrics.
  - `--freeze_bn` and the LoRA rank stay undecided: one seed and 66 clips can't separate them.
  - Not covered here: fp16, resume with DataLoader workers (all runs used `--num_workers 0`), and early stopping actually stopping (`c` ran all 6 epochs).
- **B2 gate, GPU, in progress** (`run_motion_benchmark.py --task direction`, 64 px, 700 train, 400 test, 5 epochs, batch 8, pretrained, single dataset, chance 0.5). Test accuracy:

  | Model | Seed 0 | Seed 1 | Seed 2 |
  |---|---|---|---|
  | `single_frame` | 0.498 | 0.500 | 0.498 |
  | `mean` | 0.508 | 0.500 | 0.493 |
  | `attention` | 0.510 | 0.500 | 0.500 |
  | `late_fusion` (limit about 0.663) | 0.500 | 0.493 | 0.500 |
  | `early_fusion` | 1.000 | 1.000 | 0.985 |
  | `tsm` | 1.000 | 1.000 | 1.000 |
  | `slow_fusion:r2plus1d_18` | 1.000 | 1.000 | 1.000 |
  | `cnn_rnn` | 0.648 | 1.000 | 0.503 |
  | `temporal_transformer` | 0.500 | 0.500 | 0.505 |
  | `two_stream` farneback | 0.963 | 1.000 | 0.993 |
  | `two_stream` mv | 1.000 | 0.998 | 0.990 |
  | `flow_probe` | 0.993 | 0.993 | 0.993 |

  84 min in total. Single dataset, so the seeds vary only the model and training order. `temporal_transformer` stayed near 50% on training as well as validation on all three seeds, so it did not memorise, unlike its tiny-backbone failures. This run is 5 epochs with the runner's default settings, not B2's `tt_dim=64`, lr 3e-4 oracle settings, and the cause is not investigated: possibly a settings problem or a bug. Phase 3's reworded target says each architecture can learn direction, and on real ResNets `temporal_transformer` has not shown that here. `late_fusion` has not either, as expected at this speed. Results: `.artifacts/gate/b2/direction/`. `scene_bias` and `periodic` are running.
- **User decision at 21:09:** stop the GPU checks. P-105 to P-109 and R3 move to a later extension (PLAN.md 4b). B2's `scene_bias` seed 0 finished in 24.6 min and seed 1 was stopped. Still open: `scene_bias` seeds 1 and 2, `periodic`, UCF101 through the pipeline and `infer.py`, B3's 5-fold report, and the `temporal_transformer` investigation.
- **B2 `scene_bias`, seed 0, GPU (biased validation / unbiased test):** `single_frame` 0.935 / 0.505; `mean` 0.910 / 0.493; `attention` 0.940 / 0.500; `late_fusion` 0.815 / 0.483; `cnn_rnn` 0.940 / 0.500; `temporal_transformer` 0.940 / 0.495; `early_fusion`, `tsm`, `slow_fusion:r2plus1d_18` 1.000 / 1.000; `two_stream` farneback 0.990 / 0.985; `two_stream` mv 0.830 / 0.905; `flow_probe` 0.995 / 0.995.
- **V1a gate, `smoke_track.py` on real UCF101 clips (320x240), GPU:**
  - **Bug fixed (0879567):** written track boxes ran up to 2.3 px past the frame edge, from the Kalman state. Re-run on the baby clip: `SMOKE TRACK PASS`.
  - **"baby" on `v_BabyCrawling_g03_c01`, one baby in the clip:** every frame: Grounding DINO 2 tracks (one lasts a single frame, so it is a false extra), OWLv2 1. Every 5th frame: 1 and 1. The main track covers the whole clip. 215 frames in about 55 s with each detector when run at every frame.
  - **"person" on `v_BandMarching_g05_c02`, a crowd of small people:** 0 tracks from both detectors at both steps, though the frame is full of people. It is a real miss, not a crash: Grounding DINO's top score on frame 40 was 0.178 for "person.", under its 0.2 box threshold, while "people." gave 0.738 and "a person." 0.344. So a count of 0 does not mean none are there, results depend heavily on the wording, and small objects at this resolution are a weak spot.
- **V1a gate, page 07's own code on a real run and real clips, GPU (no clicks; screen control is not available here):** the same functions its Predict, Track and Stop buttons call, in a torch-free process. 6.4 min in total.
  - **Predict:** `h_finetune_bn_off` gave BabyCrawling 98.6% and BandMarching 94.9%, both correct, with "3 of 33 validation clips were wrong, an estimate of 11.4% after smoothing", stated as the run-wide rate. The October demo run has no `error_model.json`: "not available", no number.
  - **Track "baby":** step 1: Grounding DINO 2 (the false one-frame extra), OWLv2 1. Step 5: 1 and 1. The overlay frame checked by eye boxes the baby correctly.
  - **Track on the band clip, Grounding DINO:** "person" gave 0 with a message giving the best score (0.31), the 0.45 needed to start a track, and what to try. "people" gave 1 track, the whole crowd as one object, which is a wrong count for a crowd.
  - **Stop:** cancelled in 0.9 s, and GPU memory fell back from 7,501 MB to 1,456 MB.
  - **Memory:** tracking with Grounding DINO peaked at 7,501 of 8,151 MB in use on the GPU, including about 1,500 MB already in use. This is a total from `nvidia-smi`, and may include cached memory. It leaves little room for another GPU job.
  - **Still not checked:** the buttons by hand, and how the page displays these results. Not a pass of the V1a step until someone clicks through it.
- **Next:** R1 and R2 reviews (running), then Wave 3.

### 2026-10-31 — Wave 2: B1, T1, V1a merged
- **Merged into `video-analysis`:**
  - B1, feature cache and snippet features (05b401b). Reviews V-039, V-042, V-043, V-047.
  - T1, training basics and LoRA coverage (8314d32). Reviews V-040, V-044.
  - V1a, Analyse Video workspace (94c5ecd). Reviews V-041, V-045.
- **Full suite (CPU, `CUDA_VISIBLE_DEVICES=-1`, at 94c5ecd):** `1191 passed, 5 skipped, 69 warnings in 368.29s`. `check.ps1` on the GPU has not been re-run.
- **Review limits, stated plainly:**
  - B1's last round (f333f25..555a38a) was checked by the coordinator with the critic's repro scripts, not by a fresh ml-critic.
  - V1a's last fix (6a6d41e, the V-045 count wording) was made and tested by the coordinator, with no fresh review.
- **Not done:** none of B1, T1 or V1a has run on the GPU or on real video. Per the PLAN 4b rule, they don't count as done until the real-data GPU gate passes. Commands are in `docs/video-plan/reports/`.
- **Still open from the reviews:**
  - B1: `--motion_gain` default undecided until real val clips; same size and mtime on a rewritten file goes undetected; `load_snippet_features` accepts an array with no sidecar.
  - T1: a budget overrides an explicit `--lora_rank`, so don't combine them at the r = 8/16/32 gate; changing the selection metric on resume keeps the old best metric.
  - V1a: zero-shot false-box counts with `fuse_score=False` need checking on real video.
- **Running:** B2 fix round (V-046), B3 builder.
- **Decision for the user:** `late_fusion` provably can't meet PLAN's direction done-when at default speed (Bayes limit 0.548 from two frames). See V-046.
- **Next:** merge B2 and B3 after review, then R1, R2, R3, then the Wave 2 GPU gates with the user present.

### 2026-10-30 — Wave 2 start: GPU checks
- **`scripts\check.ps1` on the GPU: `CHECK FAIL`.**
  - pip check ok. All three smoke runs ok. Total 353 s. The old r3d_18 smoke timeout (G15) is gone.
  - pytest: `1 failed, 505 passed, 3 skipped, 30 warnings in 295.66s`.
  - The failure is `tests/test_video_followups.py::test_trainer_fits_the_error_model_on_multi_clip_probabilities`. After `Trainer` moves the model to `cuda:0`, the test's hand refit passes CPU tensors. It fails with the GPU visible and passes on CPU.
  - The user approved the one-line fix, `model.cpu().eval()`. `tests/test_video_followups.py`: `9 passed` with the GPU visible and `9 passed` on CPU. `check.ps1` has not been re-run since; it is due at the end of the wave.
- **`scripts\bench_video_io.py --clips 200 --nvdec`** (generated clips: H.264, 112 px, 64 frames):
  - 8 frames, uniform: PyAV 60.9 clips/s, OpenCV 54.0. Real 1080p files: PyAV 1.8 clips/s, OpenCV 1.0.
  - PyAV + NVDEC, all 64 frames: 10.4 clips/s. There is no software all-frames row, so this says nothing about an NVDEC speed-up. TorchCodec is not installed.
  - Dataset `__getitem__`: old 42.3 clips/s, new bytes 77.5, new paths 75.3. Worker pickle: 2.92 MB falls to 4.6 kB.
  - Motion field, 8 frames: codec 12.8 ms/clip vs Farneback 21.7 (H.264); 11.1 vs 17.8 (MPEG-4).
  - DataLoader epoch, 200 clips: workers 0 / 1 / 2 = 2.68 / 4.69 / 4.28 s. On clips this cheap, worker start-up costs more than it saves.
- **`scripts\smoke_track.py --save_video` on the GPU: PASS.** Grounding DINO and OWLv2 each gave `red square=1, blue circle=1`, each track covering all 48 frames, in 28.5 s and 9.6 s excluding model loading and download. This is a two-shape synthetic clip, so it proves plumbing, not real-video accuracy.
- **Fine-tuned single-frame adversary (V-022, V-038): at chance on all three tasks**, with and without codec artefacts. The table, the controls and the limits are in `docs/video-plan/benchmark.md`, and `scripts/check_single_frame_adversary.py` reproduces them.
- **Bugs found, assigned to B2:**
  - OpenCV silently writes H.264 for FourCCs it can't encode (seen with FFV1, ffv1, `png `, HFYU, I420, RGBA), while `dataset.json` records the requested codec.
  - The runner's `flow_probe` uses mean flow on classification tasks, so it can't separate periodic (0.5175), although the flow summary reaches 1.000 in the honesty table.
- **Decisions:**
  - `trackers` is not installed: the user's go-ahead covered the GPU checks and Wave 2, and this was a separate OK.
  - New user request: an Analyse Video workspace (PLAN.md 4b, steps V1a–V1e). V1a joins Wave 2.
- **Next:** builders T1, B1, B2, then V1a, B3, R1, R2, P-105, P-106, P-108 as slots free; the Scout also picks V1d's model.

### 2026-10-30 — Wave 1 CLOSED
- **Merged:**
  - A3, Phase 2 benchmarks (5bf2588). Review chain V-020..V-024 → V-036 → **V-038 merge** (ml-critic).
  - A seeded val split for every task; the runner never validates on test.
  - A speed regression task in the runner.
  - The flip guard is wired into `deeptune.py --video_flip`.
  - The single-frame claim is scoped to linear pixel probes plus a frozen resnet18, on direction only.
- **Full suite (CPU, `CUDA_VISIBLE_DEVICES=-1`, cpu 0):** `506 passed, 3 skipped, 26 warnings in 281.41s`. The 3 skips are TorchCodec (not installed).
- **Codex note (while Claude was rate-limited):**
  - It merged video-analysis 5cb6293 into A3 (3be531b, default merge message, kept as is).
  - It made no code edits and ran no tests.
  - It flagged two stale doc notes, which A3 then fixed.
  - It worked without creating `.claude/board/LOCK`. Next time, create it first.
- **Reviewer:**
  - The Critic is now the `ml-critic` agent type (`.claude/agents/ml-critic.md`, ad1836c), an ML/data-analysis methodologist.
  - It loads in new sessions. In this session it ran as a general-purpose agent reading that file.
- **Pending the user's OK:**
  - GPU: `check.ps1`; `bench_video_io.py --clips 200 --nvdec`; `smoke_track.py` (~1.3 GB); the fine-tuned `single_frame:resnet18` on direction/speed/periodic at 700/400, plus a lossless-codec variant (V-022/V-038).
  - `pip install trackers`.
  - Wave 2.
- **Nice-to-haves left:**
  - `benchmarks/guards.py:38` should read `utf-8-sig`.
  - `benchmark.md:121` "val.csv for scene_bias" is stale.
  - The untrimmed benchmark was not re-audited in the last pass.
  - GUI pooling radio lacks `single_frame` (Phase 7).
  - `infer.py allow_abbrev`.
- **Next:** Wave 2 in a FRESH session, with a fresh ml-critic and Scout: T1, B1, B2, B3 (+P-105, P-106, P-108), R1, R2. Start with the GPU checks above, with the user present.

### 2026-10-30 — Wave 1 with parallel agents (coordinator session; HANDOFF)
- **How the work runs:**
  - Approved plan: Phases 1–8 via parallel agents in waves, coordinator-merged. PLAN.md §4b holds the scope extension, licences, the 13 accepted board proposals and the professional-quality rules.
  - Agents work in manual git worktrees `.claude/wt/<task>`; the Agent tool's worktree isolation is broken here.
  - They communicate through the board `.claude/board/` (README rules, FINDINGS, PROPOSALS, REVIEWS, INTERFACES, **QUEUE.md = exact next steps**).
  - A read-only Critic reviews every branch before merge; a Research Scout researches and proposes.
- **Merged into `video-analysis`:**
  - A1, trainable-parameter budget + fixes (1e2e0ff)
  - A4, per-prediction `expected_error` + fixes + multi-clip test (d517c15, 158ecdb); the A2×A4 trainer conflict was resolved per Critic V-033
  - S1a, zero-shot detect + ByteTrack + fixes (71dce3d); the ID-swap bug V-001 is fixed
  - A2, Phase 1 data layer (966a5c1)
  - desktop visual upgrade from a parallel session, committed as-is at the user's request (680db84)
- **Tests:** targeted CPU run after the A2+A4 merges: `414 passed, 3 skipped, 36 deselected, 24 warnings in 95.55s`. The **full suite has not been run since these merges**; it is due after A3.
- **Open:**
  - A3's merge-in + fix round is running in `.claude/wt/A3`: V-021 runner validated on test, V-022 single-frame claim scope, V-023 GUI single_frame, plus the flip guard.
  - After A3: Critic re-check → merge → full suite → close Wave 1.
- **Decisions:**
  - The plan's licences were corrected: V-JEPA 2 is MIT; VideoMAE/TimeSformer are CC-BY-NC.
  - The user accepted all 13 proposals.
  - Wave 2 starts in a FRESH session with a fresh Critic and Scout.
- **Needs the user's OK:**
  - GPU runs: `check.ps1`, `bench_video_io.py --clips 200 --nvdec`, `smoke_track.py` (~1.3 GB download), and the fine-tuned single_frame check (V-022)
  - `pip install trackers` (P-110)
  - starting Wave 2
- **Handoff to another tool (e.g. Codex):**
  - Read AGENTS.md and create `.claude/board/LOCK` while working, so Claude's hourly check-ins only report.
  - Continue the first open item in QUEUE.md.
- **Known nits for later:**
  - CLAUDE.md's "mimic CI" tip should say `'-1'`, not `''`.
  - LoRA coverage on 3D models (T1).
  - `infer.py allow_abbrev` (V-033 nit).
  - Re-tune the S1a tracker thresholds with S4.

### 2026-10-30 ? Desktop visual upgrade (UI only)
- Verified checkout: `video-analysis`, one commit ahead of origin; tracked tree was clean.
  Left Claude's untracked board and worktrees untouched; no branch switch.
- Added an ink/mint/violet studio visual system, overview artwork and workflow links,
  larger typography, refined cards/controls, breadcrumb navigation, striped metric
  tables, and distinct training/validation curves. Backend/analysis code unchanged.
- Added compact form layouts, enabled native keyboard navigation/focus, fit video
  display to its panel without stretching, and replaced activity spinners with static
  text. No decorative motion; existing playback controls remain available.
- Verification: full CPU suite `258 passed, 13 warnings in 168.36s`; final desktop
  UI rerun after visual refinements `14 passed in 1.64s`; pip check clean.
  Two new regression tests cover responsive navigation/config preservation and
  portrait/landscape preview fitting without changing texture pixels.
- Visually inspected native framebuffer captures at 1320x920 and 900x720, all six
  pages, a repository MP4 preview, and fixture-populated metrics/curves. Review
  captures and harness are local ignored artifacts in `.artifacts/`.
- Limitations: computer-use helper failed (`CreateProcessWithLogonW failed: 2`),
  so inspection used native framebuffer export rather than automated mouse/keyboard
  interaction. Screen-reader support remains limited by Dear PyGui. No new GPU
  training experiment was needed for this visual-only change. This does not mark
  the planned Phase 7 analysis features as implemented.
- Next: review the uncommitted UI diff alongside the existing agent work.

<!-- Template:
### YYYY-MM-DD — Phase N, step X
- Done:
- Tests: `NNN passed, N warnings` (full suite), runtime Ns
- Assurance checks: (each one + result)
- Decisions:
- Problems / open questions:
- Next step:
-->

### 2026-10-21 — Project update 1: slides + demo (no phase work, no code changes)
- Done: a 16-slide deck for the first in-class update (GUI-branch video work, ML theory,
  results, roadmap). A class demo kit outside the repo in `C:\Users\Ahmed Magdy\deeptune-demo`:
  the UCF101 10-class subset (HF `sayakpaul/ucf101-subset`, 405 clips), a manifest with
  a `group` column (class + UCF101 gNN), 75 test clips whose class-groups never appear in training,
  and an R3D-18 run trained through `deeptune.py` (frozen backbone, 16 frames, 5 epochs,
  lr 1e-3, `--grouper group`, CPU, 11 min).
- Results (first real-data run): grouped split with 155/21/44 groups and no group shared between splits;
  holdout 66/66; unseen test via the Test-page code path (`desktop.config` + `runner.start_infer_run`)
  74/75 = 98.7 %, the only error ApplyEyeMakeup→ApplyLipstick at 0.57 confidence. These classes
  overlap Kinetics-400 and are mostly single-frame separable, so this shows transfer works,
  not motion understanding (Phase 2's job).
- Problem found: in Windows PowerShell 5.1, `$env:CUDA_VISIBLE_DEVICES=''` removes the
  variable, so the GPU stays visible and 8 workers spawn (G15). Use `'-1'`. CLAUDE.md's
  "mimic CI" tip still shows `''`; it should be corrected.
- Tests: suite not run (no code touched).
- Next step: Phase 1, unchanged.

### 2026-10-10 — Phase 0, foundation & GPU setup
- Done (branch `video-analysis` from `GUI`):
  - CI: triggers on master/GUI/development/video-analysis + manual; checkout,
    setup-python and upload-artifact v7; pip cache; CPU-only torch 2.14.0 /
    torchvision 0.29.0 from the PyTorch CPU index; runs `scripts/check.sh --quick`;
    uploads the JUnit report; wheel build kept. README badge → ply971/deeptune.
    YAML validated with PyYAML; `act` not installed, so the first real run is on push.
  - Hygiene: 424 tracked build files untracked (`docs/_build` 92, `docs/build` 117,
    `docs/source/_build` 118, `docs/source/build` 97) and ignored. Nothing linked
    into them; demo videos stay in `docs/source/_static`.
  - `scripts/check.ps1` / `scripts/check.sh`: pip check → pytest (JUnit in
    `.artifacts/check/`, `--durations=10`) → two video smoke runs (`-Quick` /
    `--quick` skips) → one `CHECK PASS|FAIL | …` line with the device.
  - GPU: `.venv` switched from `torch 2.14.0+cpu` to `torch 2.14.0+cu130`,
    `torchvision 0.29.0+cu130` (index `https://download.pytorch.org/whl/cu130`).
    Verified: RTX 5060 Laptop GPU, capability (12, 0), arch list includes sm_120,
    8.5 GB, cuDNN 92400; 2048² matmul max |GPU−CPU| = 5.0e-4; conv fwd/bwd finite;
    r3d_18 fwd/bwd; bf16 autocast. `pip check` clean.
- Baseline (Python 3.12.10, torch 2.14.0, torchvision 0.29.0):
  - CPU (`+cpu`, unchanged code): **173 passed, 3 warnings in 433.51s**.
    Slowest: test_vit peft init 115.7s, vit init 52.9s, vit peft reg 52.7s,
    vit reg 27.9s, densenet peft 14.8s, vgg peft 12.8s, vgg peft reg 8.8s,
    swin 8.2s, swin peft 7.6s, densenet peft reg 7.2s.
  - CPU `check.ps1` (full): CHECK PASS — pytest 173 passed; smoke resnet18
    --manifest ok; smoke r3d_18 ok. That pytest took 5049s because one test
    (`test_vit_peft_model_regression_mode_initialization`, dummy ViT, no network)
    took 4766s vs ~53s elsewhere — most likely the laptop slept; not reproduced.
  - GPU (`+cu130`) `check.ps1` (full): **CHECK FAIL** — pip check ok; pytest
    **173 passed, 3 warnings in 431.14s**; smoke resnet18 --manifest ok;
    **smoke r3d_18 FAIL: TimeoutError, exceeded 600 s** during the eval/embed
    step. The log shows a new DataLoader worker process starting every 15–40 s
    (G15: `options.py` sets `NUM_WORKERS = min(8, cpu/2)` on CUDA; Windows spawns
    each worker and re-imports torch). Same run passes on CPU (`NUM_WORKERS = 0`).
    Not fixed here (Phase 0 = no behaviour changes) → Phase 1 task.
    Confirmed slow, not broken: re-run with `--timeout 1800` (and
    `PYTHONIOENCODING=utf-8`) → **passed in 811 s with 33 worker-process
    start-ups** (train, eval, embed all ok). Side note: running a smoke script
    with stdout redirected to a file under the default cp1252 encoding crashes on
    tqdm's block characters (`UnicodeEncodeError`) — set `PYTHONIOENCODING=utf-8`
    when capturing output (check.ps1 itself was unaffected).
  - 3 warnings (both platforms): `torch.jit.script` deprecation; pandas
    mixed-type column names in `test_desktop_config` (×2).
- Audit (G1–G15 in PLAN.md): G1–G7, G9–G13 confirmed. G8 corrected: grouped
  holdout splits already exist (`--grouper` → StratifiedGroupKFold, also for
  video). New: G14 fixed `Resize((224,224))` (no augmentation, aspect squashed),
  G15 worker processes on Windows + CUDA. Device is picked automatically
  (`options.get_device()`: cuda → mps → cpu). `desktop.app` imports without torch
  (checked: `'torch' in sys.modules` is False).
- Decisions: CI uses CPU wheels; local dev uses cu130; no library code touched.
- Problems / open: GPU r3d_18 smoke timeout (above). First CI run happens on the
  first push (not pushed yet — needs approval).
- Next step: Phase 1 in a fresh session; include fixing G15 (worker defaults on
  Windows / persistent workers) so `check.ps1` passes on the GPU.

### 2026-10-10 — Planning (before Phase 0)
- Done: plan copied into the repo (commit `docs: add video analysis term plan`),
  then revised: context = background → CtxPL-based weakly-supervised action
  localisation (Phase 4B), untrimmed + scene-bias benchmarks (Phase 2),
  background-reliance score (Phase 6), localisation mAP (Phase 5), CtxPL
  reproduction on THUMOS'14 (Phase 8); speed work: codec motion vectors,
  motion-guided sampling, snippet feature cache (Phase 1), TSM + two-stream
  motion source + ToMe stretch (Phase 3); GPU setup (Phase 0).
- Read in full: `moayadeldin/CtxPL` (main, train, test, model, options,
  edl_loss, base, wsad_dataset, proposal_methods, utils, eval/*).
- Environment found: RTX 5060 Laptop GPU (8 GB, driver CUDA 13.4) present, but
  `.venv` has `torch 2.14.0+cpu` → GPU unused (G11).
- Decisions: re-implement CtxPL in DeepTune rather than vendor it; THUMOS'14
  downloads wait until Phase 8.
- Next step: Phase 0 in a fresh session.

## Notes for later phases
- **CtxPL public-code issues** (from reading, not yet run) — handle in Phase 4B,
  document in `docs/video-plan/ctxpl-port.md`:
  - `self.use_snip_unc` read in `_contextual_video_repr` but never defined →
    AttributeError on the first confident video during training (initial video
    uncertainty ≈ 20/42 ≈ 0.48 < threshold 0.7, so immediately). `test.py`
    doesn't build prototypes, so evaluating the released checkpoint works.
  - Global `torch.set_default_tensor_type('torch.cuda.FloatTensor')` and
    `.cuda()` calls; `curve.repeat(10, 1)` hard-codes batch 10; `Contrastive`
    assumes the first 6 batch items are 3 same-class pairs (from
    `num_similar=3, similar_size=2`).
  - New prototypes use the context-weighted vector; momentum updates and
    replacements use the plain mean.
  - `proposal_methods.py`: undefined `logger`; `eval/detectionMAP.py`
    `AntgetLocMAP` has `pdb.set_trace()`; duplicate `forward` in `CTXPL`.
  - Snippet = 16 frames @ 25 fps (factor 25/16 hard-coded in eval/proposals);
    features = 1024 RGB + 1024 flow (CO2-Net I3D); evaluation filters
    THUMOS "ambiguous" segments; THUMOS split = validation→train, test→test.
  - Prototypes are Python dicts, not in `state_dict`.
- CtxPL's pinned `torch==2.6.0+cu118` probably lacks Blackwell (sm_120)
  kernels → the original `test.py` may need a newer torch in Phase 8.
- Schedule: plan assumes ~15 weeks of work; check against the course deadline
  and cut **(stretch)** items first (ToMe, RAFT, DeepTune-feature THUMOS run).

## Known limitations
-

### 2026-10-31 - Codex custom tracking intake
- User requests training for a specific object, integration into page 07, and separate videos processed one at a time.
- Read-only inspection confirms pretrained Grounding DINO/OWLv2 plus ByteTrack; fine-tuned detector integration is described as S1b in the S1a report.
- Waiting for the object name and training/test data locations. No implementation, training, downloads or GPU jobs performed.
- Pytest: not run (intake only); no pytest summary exists.
- Next: identify target and available labelled data, then scope training and page 07 integration under this user request.


### 2026-10-31 - Codex animal tracking scope
- User has no dataset and delegates target choice, suggesting an animal. Proposed cats, using Oxford-IIIT Pet segmentation masks to derive whole-animal boxes (provided XML boxes cover heads only).
- Proposed compact torchvision Faster R-CNN baseline plus existing ByteTrack, local checkpoint support on page 07, and independently sourced cat clips processed sequentially. Compare pretrained and fine-tuned performance; no accuracy claim yet.
- Dataset/model/video downloads and bounded GPU training require user OK under AGENTS.md. No downloads, training or implementation performed.
- Pytest: not run (research only); no pytest summary exists.
- Next: obtain download/GPU authorization, implement training and local detector loading with CPU tests, then train and evaluate on separate data.


### 2026-10-31 - Codex cat detector implementation; dataset download blocked
- User approved choosing cats, dataset/model/demo downloads, and bounded GPU training. Worked in .claude/wt/cat-tracking on video/cat-tracking; main application code unchanged.
- Added a local torchvision cat detector backend, page 07 checkpoint field, reproducible Oxford Pet training script, four regression tests, and report docs/video-plan/reports/cat-tracking.md. Whole-animal boxes derive from trimaps; dog negatives; disjoint image splits; validation selects epochs; baseline/test AP50 reports; batch 2, workers 0, GPU allocator cap 55%.
- CPU verified cpu 0. Targeted suite: 219 passed in 87.73s (0:01:27). pip check: No broken requirements found. git diff --check clean. Earlier default-temp test run had 59 passed, 160 setup errors (sandbox temp access); an attempted --basetemp lacked its parent (2 passed, 1 error); creating the workspace artifact parent resolved this without changing tests.
- Full CPU suite launched with session 59111, log .claude/wt/cat-tracking/.artifacts/cat-full-pytest.log; still running at handoff, no final summary yet. Do not assume it passed or run another full suite concurrently.
- Oxford original and alternate thor dataset hosts both failed with WinError 10060 after sandbox network escalation. Stopped retries under the two-attempt rule and asked user whether to proceed using a checksum-verified mirror. No dataset, trained checkpoint, GPU training, demo download, or real video tracking produced.
- Next: receive direction on mirror; inspect full-suite log; obtain data with known MD5 verification; train/evaluate; run and inspect two independent cat videos sequentially; review and merge only when checks pass. No pushes.

### 2026-11-01 - Cat tracking cancelled by user
- User said nvm; stopped task-owned train_cat_detector.py processes and removed task lock. Existing code and downloaded artifacts preserved.
- No trained checkpoint or completed video tracking was produced in this session. Main checkout contains prepared detector/page07 code; full prior CPU suite: 1662 passed, 5 skipped, 92 warnings in 2017.52s; follow-ups: 152 passed in 66.91s and 2 passed in 1.08s.
- Next: resume only if requested; inspect data preparation before starting training.

### 2026-11-01 - Cat experiment resumed at user's request (verification running)
- Five bounded GPU epochs completed on 897 training / 239 validation / 300 test photos, seed 42; epoch 4 selected by validation AP50. The original test cohort is unchanged. Four explicit missing/foreground-free annotation exclusions are recorded in .artifacts/cat-tracking/run01/report.json and splits.json.
- Test AP50 baseline 0.991724606 versus trained 0.993064677; precision@0.5 0.865454545 versus 0.963562753; recall@0.5 0.991666667 for both (238/240 cats detected, 37 versus 9 false positives). Single seed and photo subset; no significance or video accuracy claim.
- Two real cat videos processed sequentially with each checkpoint; trained overlays saved in .artifacts/cat-tracking/trained-video01 and trained-video02. Track IDs fragment (3 each), so these are not unique-animal counts. Contact sheets inspected; attribution/hash manifests saved. Main page07 discovers installed saved_models/cat-detector/best.pt without importing torch.
- Code eb18fef on video/cat-tracking; reviews V-054..V-056 accepted code fix, saved splits/checkpoints and experiment report. Preflight/mirror tests: 3 passed in 0.17s; earlier combined targeted run: 9 passed in 11.86s. Pip check clean.
- First full CPU attempt stopped with disk-full write failures and no final pytest summary. Approved cleanup removed only about 10.8 GiB of generated old/failed pytest temp folders, preserving logs, data, checkpoints and videos. Full CPU rerun active in tool session 33964; .claude/wt/cat-tracking/.artifacts/resume-check/full-pytest.log and full-results.xml. Do not claim completion yet or launch a duplicate full suite.
- Next: finish full suite, record actual summary, commit report/handoff and release LOCK. No merge or push performed; main's prepared cat integration edits preserved.


### 2026-11-02 - Cat experiment verification complete (Codex)
- Continued the cat-tracking handoff in .claude/wt/cat-tracking, branch video/cat-tracking. The previous full-suite process was no longer running and its XML was incomplete; ran one fresh full CPU suite with CUDA_VISIBLE_DEVICES=-1, OMP_NUM_THREADS=2 and MKL_NUM_THREADS=2. Device preflight: cpu 0.
- Full pytest summary: 1668 passed, 5 skipped, 92 warnings in 2076.31s (0:34:36). Exit code 0; includes seed_study tests. Log/JUnit: .claude/wt/cat-tracking/.artifacts/final-check-20261102/pytest.log and results.xml. pip check: No broken requirements found. Existing tests were not weakened or newly skipped.
- Finished the reviewed experiment report with the actual verification result. Added six page 07 usage steps to desktop/README.md. Main checkout's prepared integration now includes the reviewed training-data validation/exclusion fixes and their regression tests, plus the same usage guide.
- Rechecked installed saved_models/cat-detector/best.pt against experiment.json (matching SHA256) and existence of all four baseline/trained video overlays. Existing V-054 through V-056 cover implementation, saved cohorts/checkpoints, report and real-video observations. No new training, GPU jobs or downloads in this continuation.
- Explained how to use Trained cat detector with prompt cat, Frames step 1 and Find, track and count. Live GUI demonstration was unavailable because the computer-use native pipe was absent; no new live-GUI verification is claimed.
- Cat experiment verification is complete. No merge or push in this continuation; main's prepared integration and other existing files are preserved. Next project item remains R1's V-052 fix/review round, followed by R2's V-053 fix/review round; broader B2/B3 GPU gates remain open as recorded in PLAN.md. Do not infer tracking accuracy or unique-animal counts from unlabelled demo videos.
- Saved the final report, page 07 guide and task handoff in local commit af441fe (video/cat-tracking).

### 2026-11-02 - Fresh cat-video test sources (Codex)
- User requested videos not used by the cat model or earlier demonstrations. Selected new independent sources: Moomin1 (Tet, recorded 2021-01-31, CC0-1.0, about 19 s) and Cat chasing mouse in a room (Tilman Piesk/Watchduck, recorded 2019, CC-BY-SA-4.0, about 35 s). Sources: https://commons.wikimedia.org/wiki/File:Moomin1.webm and https://commons.wikimedia.org/wiki/File:Cat_chasing_mouse_in_a_room.webm.
- These sources were not used in this project's Oxford photo fine-tuning or previous video runs. No detector inference, GPU job, training or model change was performed. Original backbone pretraining overlap is not fully audited; a newly recorded phone video is the clearest never-before-existing test input.
- Prepared an uncommitted asset-only helper under .artifacts/cat-tracking/fresh-test-videos/prepare.py. Wikimedia API metadata succeeded after sandbox network access, but the 360p transcode and original-file fallback each returned HTTP 429. Stopped after these two download attempts under the repo rule; no new video was saved or decode-verified. Manual source-page download links supplied to user.
- Pytest not rerun: data-source intake/download attempts only, no production code or test edits. Last completed full CPU suite remains 1668 passed, 5 skipped, 92 warnings in 2076.31s (0:34:36), from the earlier verification, not this asset preparation.
- Next for this request: user may download a new source manually or record a phone clip, then load it on page 07 with Trained cat detector and prompt cat. Project queue order otherwise unchanged. No commit, merge or push for this asset-only request.

### 2026-11-02 - New local cat test clip supplied (Codex)
- User requested a usable local path after Wikimedia downloads were rate-limited. Downloaded a different Pexels clip (6864989, cottonbro studio) into .artifacts/cat-tracking/fresh-test-videos/new-white-cat.mp4: 7.8 seconds, 11.92 MiB, 1440x2732. First and last frames decoded successfully with OpenCV. Source/licence/hash and provenance are in adjacent ATTRIBUTION.json; download helper is artifact-only.
- This clip was not used in this project's fine-tuning or earlier model/video runs. No detector inference was performed on it during preparation; user can test it first in page 07. Full original backbone pretraining overlap remains unaudited.
- No production code or test changes, GPU work, training, installs, commits, merges or pushes. Pytest not rerun for this asset-only request; last completed full CPU summary remains 1668 passed, 5 skipped, 92 warnings in 2076.31s (0:34:36), from earlier verification.
- Next: load the supplied path on page 07 with Trained cat detector and prompt cat. Other queued work unchanged.

### 2026-11-02 - R1 and R2 merged (coordinator)
- Resumed after the R1 and R2 fix-round agents died. R1's V-052 round was complete but uncommitted. Targeted: 184 passed, committed as 50fa8d1. The ml-critic re-check found one regression: the GUI always sent `--pooling mean`, which the new refusal blocks on vjepa2/videomae. Fixed in f1b8705, with a test for the untested infer.py refusal. **R1 merged 4e3e1a6.**
- R2: the builder finished V-053 (45283db, f313431). The re-check found two remaining false-guarantee paths (CSV group ids read as ints; ambiguous numeric class names) and one surviving mutant. Second round 2e03a0d..6c4ddb6 fixed them, merged R1 into R2 and resolved item 6: ensembles never abstain, the standalone fit has the licence gate, and there is one mapping hash. **R2 merged 5ac8f79.** PLAN.md now names the default Learn then Test, not conformal.
- Tests (CPU): merged-tree targeted set 432 passed, 3 deselected, 16 warnings in 110.88s; seed_study on the R2 files 3 passed. **Full suite not yet run on the merged tree.** The last full run is 1668 passed, 5 skipped, from before R1 and R2.
- Open problem: 11 page-07 tests in tests/test_desktop_analyse.py fail on this machine whenever `saved_models/cat-detector/best.pt` is installed, because analyse_page.py:741-742 preselects the cat detector. This predates R1 and R2: reproduced on a clean checkout of 5940e5f with the file linked in (11 failed, 136 passed); without the file, 225 passed. The user must choose (a) test isolation plus a test of the preselection, or (b) a zero-shot default with a hint.
- Next: full CPU suite, the page-07 fix, then Wave 3.
- Page 07 (user's choice b, c794f89): the page always starts on the general detector, and an installed cat detector gets a hint. `test_installed_cat_is_selected_in_page07` was replaced by `test_installed_cat_is_offered_not_selected_in_page07` plus a no-hint test. Desktop + spatial tests with the real checkpoint installed: 240 passed (previously 11 failed).
- The full CPU suite was started on c794f89 and stopped by Claude Code for low system memory after about 65 tests (no failures up to that point; no summary). It was not restarted. **The full suite on the merged tree is still outstanding**; rerun it when the user asks, ideally with memory-heavy apps closed or with CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1.

### 2026-11-03 - Full benchmark results and active UCF101 queue (Codex)
- User approved full-dataset/model downloads and sequential GPU experiments, prioritising this over GUI catch-up. Benchmark branch/worktree: video/real-benchmarks / .claude/wt/real-benchmarks. Saved code/protocol/report commit 780ac26; no merge/push. No installs or existing test modifications.
- Full CPU verification: 2090 passed, 5 skipped, 99 warnings in 2215.31s (0:36:55). Final targeted benchmark tests after two added checks: 21 passed in 41.76s; pip check clean. CPU device verified cpu 0; two threads, temporary files on D:. Full log/JUnit: D:/DeepTuneBenchmarks/verification/full-cpu-01.log and full-cpu-01.xml.
- Completed upstream CtxPL checkpoint reference on the exact full author release (200 training / 212 test, 20 classes, original RGB+flow I3D features). Average mAP tIoU 0.1-0.7 47.6124093%; 0.1-0.5 57.7984844%; 66.14 s, about 954 MiB peak reserved GPU. Not DeepTune port/retraining or the 213-video/raw-recognition cohort. Source 9209139, matching annotation hashes, process-local compatibility changes recorded in result.json.
- Completed full MOT17 public-detection ByteTrack evaluation: default plus no_low/no_fuse/zero_buffer on all 7 videos x 3 streams, all 5316 source frames. Default HOTA/MOTA/IDF1: FRCNN 47.36/49.40/55.20, SDP 54.41/64.06/64.91, DPM 31.66/30.31/39.90. Official TrackEval 12c8791, GT preprocessing on; DPM sigmoid transform declared. Saved 2000 whole-video bootstrap CIs and paired ablation differences. Association-only, not detector accuracy or hidden-test results.
- Full UCF101 downloaded (mirror SHA256 verified), extracted and audited: all 13320 videos/101 classes across official splits 1/2/3; train/test counts 9537/3783, 9586/3734, 9624/3696; zero group/path overlap. Complete official cohorts, no tiny subset.
- ACTIVE GPU queue: D:/DeepTuneBenchmarks/results/ucf101-campaign01; 37 configurations x 3 official splits x 3 seeds = 333 jobs, up to 30 epochs with validation-only best selection and early stopping. Started frozen r3d_18/split1/seed42; first epoch training observed progressing, about 2.45 GiB total GPU usage and 3 GiB available RAM. No UCF accuracy result yet. Logs queue.log and r3d18_frozen/split1/seed42/run.log. Runner session 21140. Never launch a duplicate queue or concurrent GPU job. RUNNING.lock is a process lock; code/manifest identity sealed to 780ac26, so do not edit/commit Python code in this worktree during the campaign. Failed/interrupted jobs require inspection and explicit resume; automatic stops on failure or low disk/RAM. No automatic checkpoint deletion or silent cohort reduction.
- Decoder warnings observed: some original UCF AVI container counts exceed decodable frames; existing loader repeats final frames and logs each case. Record this preprocessing limitation rather than claiming all frames decode exactly.
- Full MOT17 JPEGs and both Apache detector models are ready on D:. All 5316 labelled frames extracted once without transcoding. End-to-end detector+tracking runs remain to be scheduled sequentially after classification yields the GPU; do not call public-detection results detector validation. Cat detector needs cat-labelled video GT, not MOT17 person GT.
- Generated report: .claude/wt/real-benchmarks/docs/video-plan/reports/real-benchmarks.md; operation protocol REAL_BENCHMARKS.md beside it. Raw data/models/outputs/cache remain in D:/DeepTuneBenchmarks. User freed D: space. Pre-merge ml-critic review still pending; no merge authorised by this handoff. Separate feature-cache/probe/ensemble/CV/search protocols and DeepTune CtxPL port remain open.

### 2026-11-03 - UCF101 queue stopped on a decoder defect; repair verification active
- Supersedes the ACTIVE queue note above: campaign01 stopped at 32% of its first epoch, with no UCF result/checkpoint. Runner exited and removed its RUNNING.lock. Never describe it as still training.
- Real clip GolfSwing/v_GolfSwing_g22_c03.avi contains 348 timestamped packets but 275 displayed frames. Packet-based metadata falsely claimed exact frame counts; seek fallback merged incompatible packet/display ordinals, then raised for missing frame 277.
- First fix in benchmark worktree datasets/video_io.py: build index/count from actual decoded frames (no RGB conversion); retain presentation order; clear partial seek maps before sequential fallback. Regression on non-display packets added without altering existing tests. Failing real clip now samples 16 frames pixel-equal to independent sequential decoding.
- Targeted decoder/data suite: 76 passed, 3 skipped, 2 warnings in 16.28s. Full-data independent pixel audit of all 13320 UCF videos active (session 50661), log D:/DeepTuneBenchmarks/verification/ucf-decode-audit01.log. Fresh full CPU suite active (session 36284), log D:/DeepTuneBenchmarks/verification/full-cpu-02.log. Do not start another full suite or GPU training until these gates pass.
- The reader fix adds an actual decode pass for exact metadata, so previous IO speed figures do not describe its new cost. Source changes are not yet committed; no merge/push. Preserve campaign01 logs. After passing gates, commit the fix and use a new campaign output directory because the code fingerprint changed. MOT detector images and both checkpoints are ready; no end-to-end detector benchmark run yet.

### 2026-11-03 — R3b merged (coordinator)
- R3b (smart default, random, bayes via optional Optuna, augmentation axis, regret study) built on `video/R3b-smart-search`; ml-critic V-057: merge after fixes (CI without Optuna, stage 3 missed train-mode x rate interaction, overstated regret claims, false frozen-augmentation reason, `--tune_epochs` final stage, vacuous tests, silently ignored foreign flags).
- Fix round f3d546d, a1be5fb, 0fd063c: joint train-mode x learning-rate group, full-product re-check (`--recheck_full_product`, default 6), two screening views (frozen and trainable), foreign flags refused, Optuna tests skip cleanly and CI installs Optuna.
- Coordinator verification: critic surfaces A and B, smart regret 0 on 4/4 seeds (A was 0.271); no-Optuna run `40 passed, 4 skipped`; tune_final repro 3 final runs.
- Merged `34de59f`. Merged tree: `437 passed, 4 warnings` (desktop, evaluation, ensemble, hub, splits, followups) and `97 passed, 2 warnings` (model selection). e2e on branch: `2 passed`.
- Honest limit: the 30-candidate simulated grid is too small to separate smart from bayes; real comparison is the GPU gate in reports/R3b.md (needs the user).
- A background test run was killed by Claude Code for low memory; reran in the foreground in two batches. Full suite still owed.
- Next: G1 GUI catch-up (worktree `.claude/wt/G1`, branch `video/G1-gui-catchup`).

### 2026-11-03 - Full UCF pixel audit PASSED; guarded sequential continuation installed
- All 13320 UCF101 videos / 101 classes passed independent sequential pixel comparison at all 16 sampled positions (213120 samples), no excluded clips, in 648.33 s. Evidence: D:/DeepTuneBenchmarks/verification/ucf-decode-audit01/result.json and videos.jsonl.
- Decoder fix and independent regression/audit committed as 9da38fa on video/real-benchmarks. Decoder/data suite 76 passed, 3 skipped; benchmark+new regression suite 23 passed in 14.05s. Current fresh full CPU suite still running in session 36284 (actual pytest PID 25516), log full-cpu-02.log; no pass assumed.
- Task-owned coordinator session 39791 waits for that exact full-suite process to exit 0, verifies JUnit, the full-data audit, source revision 9da38fa and absence of uncommitted Python changes, and waits for >=3 GiB RAM before each GPU stage. It then runs full MOT17 OWLv2-person and Grounding-DINO-person end-to-end benchmarks sequentially, followed by the fresh full UCF101 campaign02 (333 jobs). Detection failures are saved independently, never silently retuned; classification can still run. No GPU stages overlap within this controller.
- Coordinator script (artifact-only): .claude/wt/real-benchmarks/.artifacts/benchmark-tests/continue_after_verification.py. Live state: D:/DeepTuneBenchmarks/results/continuation-status.json; log continuation-coordinator.log. Do not launch a second controller, full suite, or concurrent GPU job. Do not change/commit Python code in the benchmark worktree while this verified campaign proceeds.
- All original MOT17 training JPEGs and both detector snapshots are available on D:. This continuation does not make prior public-detection scores end-to-end detector results. The frozen-UCF first attempt failed before an epoch and is preserved in campaign01, with no accuracy claim.
- Full requested campaign remains unfinished. Main-branch code has not been merged or pushed; pre-merge review remains required. Background verification/experiments continue from their task-owned tool sessions. Future status must read continuation-status.json and job logs, not assume training is active or all stages passed.
### 2026-11-03 — G1 GUI catch-up built (builder, branch `video/G1-gui-catchup`)
- Every flag of deeptune.py, infer.py, select_model.py, ensemble.py, extract_features.py, train_feature_head.py and track.py (273) has a GUI control; allow-list empty. Specs in `desktop/cli_options.py`; new pages Model Selection (dry run gates the search; sealed-test score shown as the honest number), Ensemble, Features & Probes; Advanced settings on the Model page; Test options and overrides; More tracking options; sidebar Device (`CUDA_VISIBLE_DEVICES`); reports read from disk on Results/Test.
- `tests/test_gui_coverage.py` drives each flag's control through the GUI's argv builder and the real parser; mutation proof: dropping `--use-peft` or `--save_video` fails it. `tests/test_gui_pages.py` covers the pages. Targeted runs: `98 passed` (new), `315 passed, 2 warnings` (desktop + hub), `9 passed` (followups), `254 passed, 2 skipped` (CLI neighbours). Full suite owed.
- For review: hub backbones offered via `GUI_MODEL_VERSIONS` so `test_hub_backbones.py`'s "GUI list is Phase 7" assertion still holds; its message is now stale. Details in `reports/G1.md`.
- Next: click through the new pages once, a GPU check of a GUI-launched run, ml-critic review, then Wave 3.

### 2026-11-03 — G1 fix round after V-058 (builder)
- Must-fixes done: sealed-test wording from `selection.json` facts; Load recipe file instead of `--config` (allow-listed with reason); Test-page overrides split into test-time and model-defining (confirmation tick, log warning, `overrides.json`, three-way yes/no); coverage test now presses each page's Start handler and parses the captured argv (deeptune.py lines through `deeptune.parse_args`, video flags in a video run); ensemble = exactly the listed runs, labels only from a member; frozen-build launches in model selection. Nice-to-haves done (readers, device records, licences unsaved, strategy-flag sync, resume+validation, Seed tooltip).
- Critic mutants: all 8 caught; my two earlier mutants caught. `test_hub_backbones.py` GUI-list test reworded on its own commit (user decision).
- Runs: `121 passed` (G1 tests), `315 passed, 2 warnings` (desktop + hub), `9 passed` (followups), `53 passed, 1 warning` (model selection). Full suite still owed.
- Disk: C: hit 0 MB free during the round; I deleted only my own pytest temp folders (~800 MB). The coordinator should free space before the full suite.

### 2026-11-03 — G1 merged (coordinator)
- G1 GUI catch-up merged `1eff3ff` after ml-critic V-058 and a fix round. Every flag of deeptune.py, infer.py, select_model.py, ensemble.py, extract_features.py, train_feature_head.py and track.py is reachable from the desktop app through the pages' real Start handlers (272/273; `--config` allow-listed because "Load recipe file" fills the widgets instead).
- The user approved rewording `test_desktop_config_accepts_the_command_line_models` (6b908ea): real hub backbones must be in the GUI list, tiny ones must not.
- Merged tree: `462 passed, 2 warnings` (GUI coverage, GUI pages, desktop, hub, followups, splits).
- Open: nobody has looked at the new pages on screen yet (user click-through requested); no GPU run from the GUI; the full suite is still owed. Another session is running a real-benchmarks campaign (see its entry above): no second full suite or GPU job while it runs.
- Next: Wave 3 (timeline, CtxPL port, unsupervised analysis, explainability), with GUI controls built in.
### 2026-11-03 (evening) — handoff: Update 2 prep, UCF101 split-1 runs active, Wave 3 next (coordinator)
- **Update 2 deck** (23 slides, recap first; the user asked for no CtxPL mention): https://claude.ai/artifact/6FFjkwRFq3FYvHYvhZR2XW. Source in `.artifacts/deck2` (not committed). Email to Dr. Levman: `OneDrive\Desktop\Email_Dr_Levman.txt`.
- **Demo kit** `C:\Users\Ahmed Magdy\deeptune-demo\DEMOS.md` (12 demos). Ready: basics, TSM (0.894), "not sure" (target 0.1 not met; target 0.2 answers 65/66 at 3.1 %), k-fold (0.871), budget (134,922 of 33.3M trainable, 0.894), resume (0.909), predict, device and licence. **Paused, needs about 30 min GPU after the UCF queue:** ensemble, features and probes, model-selection search resume (1 of 2 candidates), fresh tracking overlays. The commands are at the end of DEMOS.md and are untested.
- **UCF101 split-1 key-model runs ACTIVE** in their own PowerShell window: 8 configurations (resnet18 single_frame / mean / tsm / two_stream_mv, r3d18_frozen, r3d_18_full, r2plus1d_18_full, r3d18_lora16), seed 42, code 9da38fa in `.claude/wt/real-benchmarks`. Output and `queue.log` in `D:/DeepTuneBenchmarks/results/ucf101-split1-key01`. First job: epoch 4 val 80.3 %, about 9.5 min per epoch, GPU about 20 % busy (decode-bound, workers 0). Estimate 30–40 h in total. **Do not start another GPU job, and do not edit Python in the real-benchmarks worktree, until `QUEUE EXIT` appears.** The real-benchmarks branch is still unreviewed and unmerged.
- **Full CPU suite on video-analysis is still owed:** two attempts were stopped by Claude Code for low memory, with no result.
- **Disk:** freed about 25 GB of old pytest temp on C: (user OK).
- **Next (user, 2026-11-03):** Wave 3 in a new session. C1: timeline / sliding window plus unsupervised analysis (PCA/LDA, clustering, autoencoder anomaly). C2: weakly-supervised localisation port (CtxPL; deviations go in `docs/video-plan/ctxpl-port.md`). C3: explainability (Grad-CAM 3D, temporal importance, background-reliance score). Each ships with its GUI controls and extends `tests/test_gui_coverage.py`. **CPU only while the UCF queue holds the GPU; one builder at a time (RAM).**
- **Update (user, 2026-11-03 late):** all work stopped. The UCF101 split-1 queue was stopped during r3d18_frozen; per-epoch checkpoints are kept in D:/DeepTuneBenchmarks/results/ucf101-split1-key01, and the stale RUNNING.lock was removed. The runner refuses an interrupted job folder, so resuming needs an explicit checkpoint resume or a new output folder. Demo prep is paused. Wave 3 has not started. Nothing is running.

### 2026-11-04 - CPU verification passed; full UCF101 campaign prioritised (Codex)
- User order: tests first, demos next, then Wave 3; later explicitly reprioritised the full UCF101 benchmark after asking for full-dataset accuracy. Broad permission was given for necessary work; no further discretionary permission questions.
- Main video-analysis full CPU run: 2192 passed, 5 skipped, 99 warnings in 2935.94s (0:48:55). Device cpu 0; two CPU threads, zero workers; pip check clean. Evidence: .artifacts/continue-tests/full.log and full.xml. Only this completed run's pytest-temp scratch was removed; logs/JUnit retained. No existing test modified.
- Demo search resumed and completed its remaining candidate and final refit; selection/search1/selection.json now exists with sealed_test_uses=1. Other demo jobs were prevented from starting after the priority change. The demo controller was stopped; its current search was allowed to finish. Demo controller report: .artifacts/continue-tests/demo-prep-20261104T071325.json and demo-stop.json. GUI automation helper was unavailable after the prescribed retries/reset; no on-screen GUI validation claimed.
- C1 branch/worktree video/C1-timeline-analysis / .claude/wt/C1 was created before the user corrected the order; no implementation edits were made. Wave 3 remains pending.
- Benchmark worktree video/real-benchmarks stays at source 9da38fa. Its fresh complete CPU verification passed: 2094 passed, 5 skipped, 98 warnings in 2477.00s (0:41:17), CPU cpu 0. Evidence: .claude/wt/real-benchmarks/.artifacts/benchmark-tests/full-cpu-03.log, full-cpu-03.xml and full-cpu-03.exit.json. Source and manifest identity still match the interrupted campaign; independent audit covers all 13320 videos / 101 classes and 16 pixel comparisons per video.
- New task-owned controller: .claude/wt/real-benchmarks/.artifacts/benchmark-tests/resume_full_campaign.py. Complete declared matrix: 37 configurations x 3 official splits x 3 seeds = 333 jobs. Output D:/DeepTuneBenchmarks/results/ucf101-campaign03. It explicitly resumes the first model from epoch 5's checkpoint, SHA256 845402e219deada5755ac8fdf7e9d1a3b0cefe7efc2aaaeaeaf3220dbb9b23a7; all settings and cohort hashes match. No --resume_allow_data_change, cohort reduction or test-based epoch selection.
- Controller launch initially missed the already-finished verification PID; the observed successful exec exit and hashed JUnit receipt now handle that case. A launcher XML attribute-count bug was corrected and preflight passed before training. These are artifact-only launcher changes; tracked benchmark Python files are unchanged.
- Campaign03 supervisor is active in tool session 70144 (PID 49416); first child PID 39160 (Python worker 53608 at startup). At 18:24 local, the first job was loading, not yet verified at a training batch. Live truth: campaign03/status.json, active job run.log, results-summary.json and completed-results.csv. Never infer accuracy from validation or the earlier 10-class demo. Official full-test reports must exist before quoting UCF101 accuracy.
- One GPU job at a time; zero data workers; 3 GiB RAM and 8 GiB D: reserve guards; preserve checkpoints. No source edits/commits in real-benchmarks while source-pinned jobs run. No merge/push. Read live state before starting any other GPU job or full test run.
- Next: verify the resumed epoch-six training batches; monitor the complete campaign and report official-test accuracy only when evaluation finishes. The whole 333-job campaign is unfinished; demos and Wave 3 wait behind the user's benchmark priority.

### 2026-11-04 18:27 - Full UCF101 GPU continuation confirmed (Codex)
- Campaign03 first model restored successfully: "5 epochs done, 10725 updates." Epoch-six batches observed advancing through 337/2145 and beyond; GPU allocation rose to about 2036 MiB. No data-change override or resume-settings mismatch was reported. Variable-frame-rate source warnings are informational and preserved in the log.
- Controller remains active in session 70144, supervisor PID 49416; first launcher child 39160, training worker 53608. D:/DeepTuneBenchmarks/results/ucf101-campaign03/status.json is the live state. Completed full-test jobs: 0/333 at this check; no full UCF101 accuracy is available yet. Do not describe the campaign as complete.
- Main checks: 2192 passed, 5 skipped, 99 warnings in 2935.94s (0:48:55); benchmark-branch checks: 2094 passed, 5 skipped, 98 warnings in 2477.00s (0:41:17). Both ran CPU-only; existing tests unchanged. Runner preflight and hashed exit-receipt checks pass.
- Background continuation remains authorised. Preserve the source-pinned benchmark worktree and all experiment checkpoints; no duplicate GPU queue or full CPU run. The whole campaign may take many days and is guarded against low disk/RAM. Next action is to read status.json / results-summary.json and active run.log, then report completed official-test metrics as they become available. Demos and Wave 3 are deferred behind this explicit user priority.
