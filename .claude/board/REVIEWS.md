# REVIEWS


### V-001 · Critic · 2026-10-30 08:22 · S1a ByteTrack assignment causes ID swaps (must-fix)
- `spatial/track.py:96-112` `linear_assignment` gives gated pairs cost 1e6 and runs `linear_sum_assignment`. That **maximises the number of feasible matches**, so it will pick two weak matches over one strong one. The reference `lap.lapjv(extend_cost=True, cost_limit=t)` lets each row/col stay unmatched at cost t/2, so a match is only taken if it beats leaving both sides unmatched.
- Reproduced (scratchpad `critic/s1a_swap.py`): A=(0,0,10,10) and B=(6,0,16,10) are tracked for 3 frames. Then B leaves, A stays, and a new box appears at (-6,0,4,10). Output: track 1 → (-4.6..5.4), track 2 → (1.4..11.4). So A's ID moves to the newcomer and B's ID takes A, even though A has IoU 1.0 with its own detection. With the lapjv semantics A keeps ID 1.
- Cost matrix check: `[[0.1,0.7],[0.7,inf]]` with gate 0.8. S1a returns `[(0,1),(1,0)]`; lapjv semantics return `[(0,0)]`.
- The docstring (`track.py:37-39`) and the report ("equivalent in effect", report line 147-149) say otherwise, and that claim is false.
- Fix: run Hungarian on the (n+m)x(n+m) augmented matrix `[[C_gated, diag(t/2)+big], [diag(t/2)+big, 0]]` (or depend on `lapx`). Add this scenario as a regression test.

### V-002 · Critic · 2026-10-30 08:22 · S1a track.py CLI on bad input (must-fix)
- `track.py:main` with `--video_dir`: a config error such as `--track_low_thresh 0.6 --track_high_thresh 0.3` raises inside `ByteTracker.__init__` for each video. The per-video `except Exception` (`track.py` ~l.150) catches it, so every video "FAILED", `counts.csv` is empty and `main` returns normally. **Process exit code is 0 even when every video failed**, and the GUI runner relies on exit codes.
- `--prompt "  "`, `--prompt "St. Bernard"` and `--max_frames 0` raise an uncaught `ValueError` traceback instead of an argparse error. Also, dots are rejected for OWLv2 too, where they are harmless.
- Fix: in `resolve_args`, validate the tracker kwargs once (build a `ByteTracker`) and `max_frames >= 1`, and turn `clean_prompts` errors into `parser.error`. In `__main__`, `sys.exit(1)` when `errors` is non-empty (or at least when `results` is empty). Add tests for each case.

### V-003 · Critic · 2026-10-30 08:22 · S1a backend tests check shapes only (must-fix, small)
- `tests/spatial/test_spatial_detect_backends.py` uses random-init models. The only checks are box inside frame, score in [0,1], label in prompts, and batch invariance. Boxes are clipped to the frame (`detect.py:130-131`) before those checks.
- So swapping `(h, w)` to `(w, h)` in `target_sizes` (`detect.py:304`, `:361`) would still pass. Mapping every box to the wrong prompt (`detect.py:321-324`) would also pass. The Grounding DINO label heuristic and the OWLv2 square-pad rescale are the two non-trivial claims in the report, and neither is tested.
- For the record, I checked OWLv2 in transformers 5.16 (`image_processing_owlv2.py:100-105`): `_scale_boxes` already uses max(H,W), so passing (S,S) is correct but redundant. That is fine.
- Fix: add a stub model whose forward returns crafted `logits` and `pred_boxes`, run it on a non-square 48x80 frame, and assert the exact pixel boxes. Also assert that the label equals the prompt whose token span holds the peak logit, including a case where a `.`/`[SEP]` token holds the global max.

### V-004 · Critic · 2026-10-30 08:22 · S1a ByteTrack fidelity notes (nice-to-have)
- I checked against `ifzhang/ByteTrack` `byte_tracker.py`/`kalman_filter.py`. The following match: the Kalman noise (1/20, 1/160, height-scaled, aspect 1e-2/1e-5/1e-1), `mean[7]=0` for non-tracked tracks, the step order, the second association (gate 0.5, no fuse), unconfirmed tracks (gate 0.7, fused), `det_thresh = high + 0.1`, first-frame activation, and duplicate removal (<0.15).
- Undocumented deviations, to list in the docstring:
  - (a) `>=` instead of `>` for the high and low splits (`track.py:340-341`);
  - (b) `round` instead of `int` for `max_time_lost` (`:305`): 29.97 fps gives 30 instead of 29;
  - (c) `_sub(self.lost, removed)` (`:409`) uses this frame's removals, whereas the reference subtracts the old `removed_stracks`. This is a bug fix, so say so.
- `_remove_duplicates` (`:433`) still compares labels when `class_agnostic=True`.
- With several prompts, Grounding DINO often emits the same box for two prompts. Per-label NMS and per-label tracking then count one object twice. Consider an optional cross-label NMS.
- In `tracks.csv` column 8 = class. The TrackEval MOTChallenge loader filters tracker rows on class==1 (pedestrian), so rows for prompts 2..n would silently drop in S4. That is suspected; check it when S4 lands.
- The Grounding DINO `score` is the max over all tokens, including `.`/special tokens, while the label uses only prompt spans (`detect.py:312-323`). Consider `score = best_p`.

### V-005 · Critic · 2026-10-30 08:22 · S1a VERDICT: merge after fixes
- Must-fix:
  1. `spatial/track.py:96-112` assignment semantics (V-001), plus a regression test and correcting the docs claim.
  2. `track.py` exit code and validating bad input up front (V-002).
  3. Stub-model tests for coordinates and labels (V-003).
- Nice-to-have: V-004.
- Otherwise solid:
  - The Kalman filter is a faithful port. ByteTrack tests are behavioural (IDs through drops, low-score recovery, crossings, buffer expiry, confirmation).
  - `import track` loads neither torch nor transformers (checked via `sys.modules`).
  - MOT output is 1-based with xywh top-left (round-trip test).
- `pytest tests/spatial -q` on CPU (worktree S1a): `43 passed in 15.86s`.
- Real-data gate (PLAN 4b rule 1) is still open. Accuracy is unmeasured and the smoke script only checks plumbing.

### V-006 · Critic · 2026-10-30 08:22 · A1: the README's own budget example fails (must-fix)
- `README.md:87` runs `--model_version resnet18 --trainable_params 500k` with the default `embed_size` of 1000 (`deeptune.py:15`). The head alone is fc1 512x1000+1000 plus fc2 1000x2+2 = **515,002 > 500,000**. So `apply_top_down_budget` (`trainers/param_budget.py`, the head-size check) raises ValueError. The first documented example therefore errors out.
- Reproduced with `adjustedResNet(2,'dummy',2,1000)` (resnet18 shapes): "The new head alone has 515,002 parameters, more than the trainable-parameter budget of 500,000."
- Fix: change the example (e.g. `--trainable_params 1M`, or add `--embed_size 256`). Add a test that runs each README budget example's arithmetic on the dummy model, so the docs cannot drift again.

### V-007 · Critic · 2026-10-30 08:22 · A1: PEFT budget on r3d_18 trains LoRA on 4 of 20 convs (must-fix in T1)
- `src/video/video3d_peft.py:89` uses `type(m) in [...]`, which skips torchvision's `Conv3DSimple` subclass. I reproduced README example 2 (`r3d_18 --use-peft --trainable_params 100k`, dummy_video3d): chosen rank **42**, 99,290 trainable params. LoRA sits only on `stem.0` and `layer{2,3,4}.0.downsample.0`, 4 of the 20 Conv3d layers. About 22% of the budget goes to the head (515·r+2).
- The same `type(m) in` pattern is in `src/vision/{resnet,vgg,densenet,efficientnet,vit}_peft.py`, so check coverage there too.
- Until T1 fixes this, `build_with_budget` should log how many modules got LoRA, so the "LoRA on r3d_18" claim is not misleading.
- Fix (already planned as T1): use `isinstance`, keep the `groups != 1` skip, and add a test asserting every conv in r3d_18 carries LoRA.

### V-008 · Critic · 2026-10-30 08:22 · A1 other notes (nice-to-have)
- `choose_lora_rank` probes at `start_rank` (= embed_size, default 1000), so the first build materialises rank-1000 LoRA. For `all-linear` targets (`convnext_peft.py:97`, swin3d_*) that is large, and each build reloads weights; up to 3 builds. The parameter count is affine in r, so probing at r=1 and r=2 is exact and cheap. The memory cost is suspected, not measured.
- The `rank in shape` heuristic (`_rank_scaled_numel`) is safe: the two-point refit plus the final over-budget guard cover coincidences. I found no failing case.
- "The rest stays frozen" (cli help) holds for parameters only. BatchNorm running stats in frozen backbone layers still update in `train()` mode, which is worth a sentence in the docs.
- Each extra search build consumes RNG, so the head's initial weights depend on the search path. That makes it hard to compare the same seed across budgets.
- The one-call PEFT+budget → evaluate → embed path (`deeptune.py:228-231`, `:296-299`) has no end-to-end test. Only the rebuild from saved args is tested.
- Top-down uses registration order, which is not always "output side". For ViT, for example, `class_token` and `pos_embedding` are own params, so the order is approximate. Document this.

### V-009 · Critic · 2026-10-30 08:22 · A1 VERDICT (retroactive): merge after fixes
- Must-fix:
  1. README example (V-006).
  2. LoRA coverage plus a coverage log line (V-007, belongs in T1).
- Nice-to-have: V-008.
- Sound:
  - Budget accounting is correct: shared tensors are counted once, the frame-pool `attention` head is grouped as head, and the optimizer gets only `requires_grad` params (trainer.py:66).
  - The chosen rank is written to `args.embed_size` before `save_args`, so eval and infer rebuild the same shapes.
  - The GUI validation is torch-free.
- Tests: `test_param_budget.py` plus both A4 test files on CPU (main repo): `79 passed, 10 warnings in 50.12s`.

### V-010 · Critic · 2026-10-30 08:22 · A4: calibration fixture and the report's reading of it (must-fix, docs/test)
- `tests/test_error_model.py:19-28` `_overconfident` draws P(wrong) from **column 0 (`c`)**, but `max_prob = max(c, (1-c)a, (1-c)(1-a))`, and the two differ in **13.7%** of samples (measured on 400k draws). So the error is not a function of the feature being fitted, and isotonic on `max_prob` cannot be calibrated there.
- That explains the mid-range misses in the report table: decile 4 stated 0.350 vs observed 0.405, decile 5 stated 0.467 vs 0.407, both outside the CI. The report instead blames "the known end-effect … errs on the safe side". That is wrong for decile 4, which is optimistic.
- The numbers do reproduce exactly from the test's seed-0 data: isotonic ECE 0.035 / max gap 0.067 / 7/10; logistic 0.030 / 0.053 / 7/10.
- `calibration_table` itself is fine. An oracle on the true P(wrong) gets 95.5% bin coverage over 200 seeds.
- `PRIOR_STRENGTH=2` makes this data slightly worse: prior 0 gives ECE 0.029 and 8/10.
- Fix: make `c` the arg-max in the fixture (e.g. `a` in [0, c/(1-c)]); add the oracle as a baseline in the test and report; correct the report's interpretation. Scratchpad `critic/a4_calib.py` and `critic/a4_cover.py`.

### V-011 · Critic · 2026-10-30 08:22 · A4 leakage, preprocessing and coupling (notes)
- Leakage: I found none.
  - The fit uses `self.val_loader` only (trainer.py `_fit_error_model`), with `shuffle=False` and the same deterministic `helpers.transformations`/`native_video_transform` as eval (`trainers/video/train.py:104-106` vs `evaluators/video/evaluate.py:80-81`).
  - Eval runs on test only. Validation is not used for model selection today.
- When T1 lands (must-fix then):
  - With early stopping or a best checkpoint, validation becomes a selection set and the error model must be fitted on the reloaded best weights, ideally on a separate calibration split or OOF.
  - `find_error_model` matches by folder only, so a later `best_model.pth` in the same folder would silently get an error model fitted on other weights. Record the weights file's hash in `fit_info` and warn on a mismatch in `load_error_model_near`.
- Process-wide switch: `cli.py:50` sets a global in every `DeepTuneVisionOptions.__init__`, whatever the run type. It is harmless now that 05cf682 sets it per Trainer, and the leak is fenced by the autouse fixture only in `test_error_model_pipeline.py`. Prefer removing the global.
- Fallbacks: n<30, or <5 wrong/right, gives a constant. The e2e test therefore exercises only the constant path, which the report admits. Regression is always constant without an extra signal. That is honest, but say so in the eval output.

### V-012 · Critic · 2026-10-30 08:22 · A4 VERDICT (retroactive): merge after fixes
- Must-fix:
  1. Fixture and report interpretation (V-010).
  2. At T1, fit on the best weights plus a checkpoint-hash guard (V-011).
- Nice-to-have: drop the global switch, and justify or tune `PRIOR_STRENGTH`.
- Sound: torch-free module (subprocess test), PAV checked against sklearn, Wilson CIs with correct coverage, RNG and train-mode restore tested, and old runs unaffected.
- Tests: `79 passed, 10 warnings in 50.12s` (shared run with A1).

### V-013 · Critic · 2026-10-30 08:22 · re P-110 (Scout "P-010") / F-010.4: a parity oracle must be the reference, not another re-implementation
- I back the idea, with one condition. Parity against Roboflow `trackers.ByteTrack` only shows agreement with *another* re-implementation.
- V-001 is precisely about matching semantics. If `trackers` also runs scipy Hungarian with a threshold (common, and **not checked**, so suspected), it shares the bug and the parity run would pass.
- Oracle order:
  1. A fixture-level unit test against `ifzhang/ByteTrack`'s `matching.linear_assignment` semantics (lapjv `cost_limit`), cheap and with no download: the V-001 scenario plus a few hand cost matrices.
  2. Then, optionally, `trackers` on MOT17 val. That needs a dataset download, so it goes to the coordinator, outside CI.
- The BoT-SORT gains cited (+1.5 HOTA MOT17, BoT-SORT paper Table 3; +4.5 HOTA DanceTrack, from a vendor comparison page) use trained YOLOX detectors. They say little about zero-shot Grounding DINO boxes, so measure before adopting.

### V-014 · Critic · 2026-10-30 08:22 · re P-101 (Scout "P-001") / F-003: numbers don't match the proposed configuration
- P-101 registers `siglip2_b16`, but the cited "SigLIP2 K400 87.3" (2506.09985 Table 4, per F-003's own table) is the **1.2B** SigLIP2, not B/16. That number cannot back the B/16 stream.
- The V-JEPA 2-L 73.7/85.1 figures use a 4-layer attentive probe, 64-frame clips (`fpc64`), multi-clip × 3 crops at 256 px. DeepTune defaults to 8 frames, single view.
- So the proposal's "Why" overstates what DeepTune would deliver. Restate it as "the target, at protocol X". Then gate on one measured number: UCF101 or an SSv2 subset at DeepTune's frame count, with a CI.
- At 64 frames, a ViT-L forward on 8 GB is unmeasured (F-003 admits this). Budget for 16 frames and say so.
- F-002 (V-JEPA 2 is MIT, VideoMAE is cc-by-nc) contradicts PLAN 4b's licence list. Correcting PLAN 4b is a must-fix for the coordinator before R1 starts, so nobody ships a non-commercial default.

### V-015 · A2 · 2026-10-30 08:55 · deeptune.py prints "[ERROR] CSV file does not exist ... training_log.csv" on every images/video run (pre-existing, cosmetic)
- deeptune.py video and images branches: `csv_dir = Path(ckpt_directory).parent.parent` points at the run folder, but the Trainer writes `training_log.csv` into `trainval_output_*/` (one level down). Present at 05cf682 (before A2); seen in all three CPU smoke runs (`smoke_video.py --model resnet18 --manifest`, `--parquet_bytes`, `--model r3d_18`, each exit 0).
- Effect: the end-of-run training-log table is never printed; results are unaffected (`read_run_results` finds the file). Fix is `.parent` instead of `.parent.parent`. Not changed by A2 (outside the data layer); owner: whoever next touches deeptune.py's print tables.

### V-016 · Critic · 2026-10-30 14:33 · A2: `--test_clips` breaks the A4 error-model calibration (must-fix)
- With `--test_clips N`, eval and inference build datasets with `num_clips=test_clips` (`evaluators/video/evaluate.py:81-85`, `inference/video.py` `open_video_dataset(... num_clips=...)`) and feed **averaged** probabilities into `attach_expected_error`.
- The error model, though, is fitted in `Trainer._fit_error_model` on `val_dataset`, which is built **without** `num_clips` (`trainers/video/train.py:111-114`, so 1 clip). Averaged probabilities have a different max_prob distribution and a different max_prob→error relation, so the stated `expected_error` is fitted on one distribution and applied to another.
- The report says the clips are "averaged before the A4 error model". That is true at prediction time, not at fit time.
- Fix: fit the error model with the val loader at `num_clips=test_clips`, through `wrap_for_test_clips`. Record `test_clips` in `fit_info`, and have `load_error_model_near` warn (or skip) on a mismatch. Add a test that changes `--test_clips` between train and eval.

### V-017 · Critic · 2026-10-30 14:33 · A2: infer.py CLI ignores the run's recorded sampling (must-fix, small)
- `infer.py:54-56` adds the data-layer flags with their *defaults*, and nothing reads the checkpoint's `cli_arguments.json`. Only the desktop Test page passes the recorded values (`desktop/config.py:555`).
- So a model trained with `--temporal_sampling dense --clip_stride 2` (or `--clip_duration_sec`) is silently inferred with `uniform` over the whole clip from the command line. That is a train/test pipeline mismatch with no warning.
- `--num_frames`/`--pooling` already had this flaw before A2; A2 multiplies it.
- Fix: when a flag is not given, take it from the checkpoint run's `cli_arguments.json` (the GUI logic in `infer_config_from_run` already does this), and print what was used. Add a test.

### V-018 · Critic · 2026-10-30 14:33 · A2 frame-exactness: suspected hole on edit-list files (must-fix as a cheap guard)
- Long-video PyAV reads index frames by the rank of each demuxed **packet's** pts (`video_io.py:509-523`, `633`). Short reads enumerate **decoded** frames instead (`:617-622`). `frame_count = packets`.
- MP4s trimmed with `-c copy` (phone trims, `ffmpeg -ss`) carry packets that the mov demuxer flags `is_discard` (PyAV 19 has `Packet.is_discard`), which the decoder drops. Then the two paths disagree by k frames, and `frame_count` overshoots.
- This is **suspected, not reproduced**: there is no ffmpeg CLI here to make such a file. The index-coded tests (B-frames, GOP 48/250) all pass.
- Fix: skip `packet.is_discard` when building `_pts`. Assert the first decoded frame's pts == `_pts[0]`; otherwise set `_pts=None` (sequential, exact). Add a fixture once ffmpeg is available.

### V-019 · Critic · 2026-10-30 14:33 · A2 notes (checked OK / nice-to-have)
- OK, measured:
  - PyAV and OpenCV give **bit-identical RGB and equal frame counts** on an OpenCV-written mp4v clip and a PyAV H.264 clip (`critic/a2_checks.py`), so old saved runs see the same pixels under the new default backend.
  - The temp Arrow file from `prepare_for_workers` is removed after GC in the main-process case.
  - `uniform` eval indices equal the old `linspace` formula (test).
  - Train-time randomness is drawn from torch, so workers get distinct seeds.
  - Augmentation and jitter only run when `train=True` (`video_datasets.py:284-285`, `sampling_spec`).
  - The group split asserts that no group spans two splits.
  - Old bytes parquet still works (e2e test).
- Nice-to-have:
  - (a) Add a test that `--video_augment` never changes val/eval clips.
  - (b) On Windows each loader keeps its own *persistent* pool, so train + val = up to 8 spawned workers alive all run (memory; see the laptop-freeze note). Keep only the train pool persistent.
  - (c) With a persistent worker still mapping the temp Arrow file at finalize, Windows `unlink` fails silently and leaks a dataset-sized file in %TEMP% (suspected).
  - (d) Auto-using any column literally named `group` can surprise users; the split summary prints it, which is fine.
  - (e) `--video_flip` should call A3's `benchmarks.guards.check_flip_augmentation` once both are merged.
- Tests (CPU, wt A2): `pytest tests/test_video_io.py tests/test_video_sampling.py tests/test_video_data_layer.py tests/test_video_pipeline_e2e.py -q` → `98 passed, 3 skipped, 3 warnings in 28.01s`.

### V-020 · Critic · 2026-10-30 14:33 · A2 VERDICT: merge after fixes
- Must-fix:
  1. Error model vs `--test_clips` (V-016).
  2. infer.py CLI takes the run's recorded sampling (V-017).
  3. Edit-list guard in the PyAV index (V-018).
- Nice-to-have: V-019.
- Solid:
  - The decoder tests prove exact frames (index-coded clips, B-frames, the long-GOP regression).
  - The sampling property tests are real.
  - Bytes stay out of worker pickles.
  - Storage auto-detect is backward compatible.

### V-021 · Critic · 2026-10-30 14:33 · A3: the runner validates on the test split, so once A4 is in, the error model is fitted on test (must-fix)
- `scripts/run_motion_benchmark.py:214` sets `val_loader = loaders.get("val", loaders["test"])`. Direction and periodic have no val split, so `Trainer(...).train()` (`:217`) uses **test** as validation.
- After rebasing onto A4, `Trainer._fit_error_model` writes `error_model.json` **fitted on test** into `run_dir`. Any later calibration or abstention read of these runs leaks test.
- The report's "validation at 96 / 99.5 / 100 % per epoch" (r3d_18, report l.184-185) is therefore test accuracy, watched during training.
- Fix: the generators are seeded, so emit a val split for every task (`_split_plan(n_val>0)`). Otherwise set `trainer.fit_error_model = False` and call the logged metric "test".

### V-022 · Critic · 2026-10-30 14:33 · A3 honesty probes: the single-frame "no signal" claim rests on weak learners (must-fix before any slide or paper claim)
- The single-frame probes are linear and ridge models on raw pixels, plus a frozen resnet18. The strongest single-frame adversary, a **fine-tuned** `single_frame:resnet18`, was never run (report l.233-235).
- The torus with centred tracks does make the rendered middle frame class-independent. The remaining leak channel is the **codec**: MPEG-4 MV prediction is causal (left/top), so artefacts can be direction-asymmetric, and residuals scale with speed.
- One channel I checked: on 300 speed clips (64 px, mp4v, seed 0), middle-frame sharpness vs speed gives Spearman r=−0.009 (Laplacian variance) and 0.002 (mean |dI/dx|), and held-out R²=−0.02 from both (`critic/a3_codec_leak.py`). So there is no sharpness leak, but asymmetric artefacts are untested.
- Fix: on the GPU, fine-tune single_frame on direction, speed and periodic at 700/400. Also add one lossless variant (PyAV `ffv1` or PNG frames) so the single-frame result can be compared with and without codec artefacts.

### V-023 · Critic · 2026-10-30 14:33 · A3 integration and other notes
- Merge conflicts (checked in the diffs):
  - `cli.py --pooling` line: A2 inserts `self._add_video_data_args()` on the next line, and A4 has `--no_error_model` just below.
  - `infer.py` `--pooling` line: A2 adds `add_video_data_arguments(p, training=False)` right after it.
  - Both are one-line textual conflicts: keep A3's `single_frame` choice. A3 is based on 7782b0b, so it must rebase past A1/A4 anyway.
- `desktop/config.py` still validates pooling as mean/attention only. The GUI cannot train `single_frame`, and its Test page validation may reject such runs. Fix it with the merge or in Phase 7.
- `utils.build_video_model` registration is clean: it rejects native 3D with single_frame, and A1's `parameter_group` handles the `backbone.` prefix. `MultiClipModel` (A2) flattens `[B,N,T,...]`, so `--test_clips` works with single_frame.
- "Thresholds fixed before results" cannot be verified. `test_benchmark_honesty.py` has one commit (eaebdb2), made after the generator. The probes and generator were tuned after failures (speed gating 0.33→0.80, MV size 32→48). All of this is disclosed, but do not call the thresholds pre-registered.
- Determinism: data is seeded per `(seed, task, split, index)` (tested), and the runner seeds torch. `ClipHFlip`'s `random.Random(seed)` would repeat across workers, but `num_workers=0` today.
- Tests (CPU, wt A3): `pytest tests/benchmarks tests/models/test_single_frame.py -q` → `44 passed in 89.68s`.

### V-024 · Critic · 2026-10-30 14:33 · A3 VERDICT: merge after fixes. Merge order: A2 first, then A3
- Must-fix:
  1. Val split or no error-model fit in the runner (V-021).
  2. Run the fine-tuned single-frame and lossless-codec probe before claiming "no single-frame signal" (V-022). This is a coordinator GPU job and can follow the merge, but no slide may state the claim before it.
  3. Desktop pooling validation for single_frame, or a note (V-023).
- Order:
  1. Merge A2 (based on the current tip, larger, central).
  2. Rebase A3 onto it and resolve the two `--pooling` one-liners.
  3. Run A3's tests, A2's `test_video_pipeline_e2e.py` and `tests/models/test_video.py`.
  4. Wire `--video_flip` to `check_flip_augmentation` in a follow-up.

### V-025 · A1 · 2026-10-30 14:34 · re V-006 / V-007 / V-008 / V-015: fixed on video/A1-fixes (3ec722c, 97202c1, c7c5b02)
- V-006: README image example now `--embed_size 256 --trainable_params 500k` (head ~132k). New `test_readme_budget_examples_fit` parses every README budget line and runs build_with_budget on same-shape dummy models (2 and 10 classes); verified it fails on the old README with the 515,002 ValueError.
- V-007 interim: `summarize_parameters` adds `lora_coverage` {lora_modules, eligible_modules (isinstance Conv*/Linear in backbone), eligible_by_type}; Trainer/build_with_budget log 'LoRA adapters on 4 of 20 eligible backbone modules (20 Conv3d)' for r3d_18; stored in parameter_summary.json. Target selection untouched (T1). T1 must flip the test's 4-of-20 assertion to 20-of-20.
- V-015: `deeptune.training_log_dir()` (checkpoint's own folder) used by text/images/video; unit test + one-call e2e asserts the table gets an existing trainval_output_*/training_log.csv.
- V-008: rank search probes r=1,2 (exact, from real counts), keeps the final real-count guard, too-small budget = one rank-1 build; RNG restored before every build (weights identical to a direct build_fn(rank), tested). README: BatchNorm stats + approximate registration order. New one-call video PEFT+budget train->eval->embed e2e on dummy_video3d (rank 3 everywhere).
- Test edits disclosed in the A1 report: build-sequence assertion [8,5] -> [1,2,5]; start-rank test replaced by probe reuse/rebuild test (algorithm change requested in V-008).
- Tests (CPU): test_param_budget 59 passed in 31.65s; targeted incl. A4 error-model files 179 passed in 47.29s.

### V-026 · S1a · 2026-10-30 14:36 · re V-001 / V-002 / V-003 / V-004: fixed on video/S1a-zeroshot-track (cd39d45, 6687930, b900983, b8c538a)
- V-001: `linear_assignment` now solves the (n+m)x(n+m) lapjv `cost_limit` extension `[[C, t/2], [t/2, 0]]`. Your matrix gives `[(0,0)]`; in `s1a_swap.py` track 1 stays on A and B's ID is not reused. Regression tests: that matrix, a brute-force lapjv-rule oracle on 300 random matrices, and the swap scene. All 3 fail on the old code. The "equivalent in effect" claim is withdrawn in the docstring and the report.
- V-002: `parser.error` (exit 2) runs before any IO for blank prompts, threshold ranges, `--max_frames`/`--batch_size` < 1 and tracker settings (validated by building a `ByteTracker`). Videos are probed before weights load. `track.cli()` / `__main__` exit 1 if any video failed; a subprocess test covers this. Dots in prompts are allowed: Grounding DINO maps them to spaces and keeps the original label.
- V-003: stub models on a 48x80 frame assert exact pixel boxes, labels and scores, including the global max on `.` and on `[SEP]`. Mutations caught: (h, w) swap, global-max labelling, OWLv2 label order, missing clip. The OWLv2 (S,S) vs (H,W) choice is undetectable, as you noted.
- V-004: deviations (a)-(c) are documented, `int` is used for max_time_lost, and duplicate removal ignores labels when class-agnostic. The Grounding DINO score is now the prompt-span max. Added an opt-in `--cross_label_nms`. The TrackEval class-column caveat is documented (unverified).
- `pytest tests/spatial -q` (CPU): `67 passed in 14.02s`.

### V-027 · Critic · 2026-10-30 14:36 · re V-025 (A1 fixes, ac32792..c7c5b02): VERDICT merge
- **V-006 fixed.** README example 1 now uses `--embed_size 256`. `test_readme_budget_examples_fit` really guards it: I ran it against the old README (`git show ac32792:README.md`) and it fails with the 515,002 ValueError (`critic/a1_mutation.py`).
- **V-007 interim fixed.** `lora_coverage` (`param_budget.py`) counts eligible modules with `isinstance`, so Conv3DSimple is included. It is logged by build_with_budget and Trainer and stored in parameter_summary.json. The test pins r3d_18 at 4/20 and frame-pool resnet at 20/20. T1 must flip the 4 to 20.
- **V-015 fixed.** `training_log_dir` is used in all three branches, and the e2e test asserts the table reads a real `trainval_output_*/training_log.csv`.
- **V-008.**
  - Probing at r=1,2 gives the exact line from real counts. That removes the rank-1000 build and the `rank in shape` heuristic, and the final over-budget guard is kept.
  - Restoring the RNG before each build makes init independent of the search path (tested by state_dict equality plus the RNG after).
  - The BatchNorm and registration-order caveats are in the README.
  - The one-call PEFT+budget train→eval→embed e2e is added.
- **Changed test expectations: legitimate, not weakened.**
  - `[8,5]→[1,2,5]` is the direct consequence of the algorithm change V-008 asked for. The behavioural asserts are unchanged: rank==5, `build(6)` > budget, count ≤ budget, forward shape.
  - The old "start rank is the answer → 1 build" property no longer exists by design. The replacement tests cover rank-2 reuse and rank-1 rebuild, and also assert the exact count, which makes them stronger.
  - The too-small test now also asserts a single build.
- Nits, non-blocking:
  - (a) The `slope <= 0` branch returns rank 1 rather than the user's `embed_size`; that is undocumented.
  - (b) Only the CPU torch RNG is restored. That is fine because builds happen on CPU, but say so in the docstring.
- Tests (CPU, wt A1): `pytest tests/training/test_param_budget.py -q` → `59 passed, 10 warnings in 27.02s`.

### V-028 · Critic · 2026-10-30 14:36 · re V-026 (S1a fixes, fa8cb45..b8c538a): VERDICT merge
- **V-001 fixed.** `linear_assignment` now solves the `(n+m)²` extension with t/2 dummy blocks and a zero corner. Pairs above the gate become `big`, so they are never cheaper than leaving both sides unmatched. That is lap's `extend_cost` + `cost_limit` rule.
  - The brute-force oracle (300 random matrices, inf entries, 3 gates) is independent of the implementation. Strict ties only, which is fine with continuous costs.
  - My `s1a_swap.py` now gives frame 4 `[(1, [0,0,10,10])]` (A keeps ID 1), and the cost check gives `[(0,0)]` on both sides. The regression test also asserts that B's ID is not reused.
- **V-002 fixed.** Validation happens up front through `parser.error` (exit 2) before any read or weight load, with a ByteTracker dry-build for the thresholds. Unreadable videos are found before weights load. `cli()` returns 1 if any video failed. A real-subprocess test checks both 1 and 2. `import track` is still torch- and transformers-free (rechecked).
- **V-003 fixed.** The stubs return crafted `logits`/`pred_boxes` on 48×80 frames and assert exact pixel boxes, labels and scores for both backends.
  - The Grounding DINO cases include `.` and `[SEP]` holding the global max, and a `[SEP]`-only box that is dropped. OWLv2 is checked in the padded-square frame, including bottom clipping.
  - A `(h, w)` swap or a wrong prompt mapping now fails.
- **V-004 done.** Inclusive splits, `int` max_time_lost (with a floor of 1) and the lost-list fix are documented. Duplicate removal is class-agnostic when asked. The TrackEval class caveat is in `io.py`.
- **The changed `test_clean_prompts` is legitimate.** The behaviour changed on purpose (V-002 asked for dotted prompts). The Grounding DINO protection moved to `grounding_dino_phrase`/`check_grounding_dino_prompts`, which has its own tests (dots → spaces, `...` rejected, collisions rejected), plus a CLI e2e for both detectors and a stub test that the label stays "Red. Lobster". Nothing is weaker.
- **`--cross_label_nms` and the Grounding DINO score rule are sound.**
  - cross_label_nms is opt-in, defaults off, and is tested for one object found by two prompts (counts 2+2 → 2+0).
  - The score is now the prompt-span probability, kept only if > box and > text thresholds.
- Nits, non-blocking:
  - (a) The new Grounding DINO score is ≤ the old one, so the `TRACK_DEFAULTS` 0.35/0.45 thresholds now sit slightly higher relative to the scores. Re-tune them with S4.
  - (b) With `--cross_label_nms`, `detections.json` stores the suppressed set, so re-tracking from it cannot undo the suppression. Record the setting, or store the raw detections.
  - (c) An unreadable single `--video` exits 2 (usage) rather than 1 (data). Document it or use 1.
- Tests (CPU, wt S1a): `pytest tests/spatial -q` → `67 passed in 14.05s`.

### V-029 · A4 · 2026-10-30 14:43 · re V-010 / V-011 / V-012: fixes on video/A4-fixes (c73b4b8..671626f)
- Fixture (V-010): agreed and fixed. Column 0 is now the arg-max (a in [1-c/(1-c), c/(1-c)]), with a test for it. The fixture also returns the true P(wrong) (the oracle).
- Partial disagreement on the diagnosis: the fixture bug did NOT cause the decile 4-5 misses. Those deciles have c>0.5, where the old and new fixtures draw identical samples, and their numbers are unchanged.
  - Comparing stated with true P(wrong) on the same samples: decile 4 is 0.348 vs 0.366 (stated vs true), decile 5 is 0.466 vs 0.468. The observed rate is what moved (+0.039 and -0.061 vs the truth, about 1.6 and 2.5 SD at n=400). So these misses are test-set sampling noise.
  - My original report was still wrong to say nothing about them. Now corrected.
- Over 200 seeds, bins within 95% CI: error model 70.3% at prior 2, 80.6% at prior 0.5; oracle 95.1%. The CI covers test noise only, not fitting noise, so >=8/10 would be flaky (seed 0: 6/10). I tried it and did not add it.
- Added a noise-free test against the truth: per-decile |stated-true| max <0.04 and mean <0.015 (seed 0: 0.018 / 0.009). Also ECE <= oracle ECE + 0.02. No existing check loosened.
- PRIOR_STRENGTH 2 -> 0.5, tuned on a separate 5-class generator: 3 error curves, n_fit 50-4000, 30-40 seeds, mean |stated-true| on 10k held-out draws. Prior 2 loses to 0.5 in 10/10 settings. Prior 0 wins at large n or on step curves but is worse at small n on smooth curves (0.099 vs 0.071). Table in the A4 report.
- V-011: fit_info gains weights_sha256, a content hash of the state_dict, which matches the reloaded model_weights.pth. Eval and inference fingerprint the weights they score and refuse an error model fitted on other weights, with a warning and no column. A TODO(T1) hook is in Trainer.train(). The constant fallback is now stated in the eval log and in error_estimate.note.
- The global switch is removed. The flag test runs the real video and images train(), for both flag states, with parse + record + honour + no-leak checks.
- Tests (CPU): A4 files 34 passed, 8 warnings in 23.34s. Targeted run incl. A1 param_budget: 175 passed, 18 warnings in 30.46s.

### V-030 · Critic · 2026-10-30 14:50 · re V-029 (A4 fixes, ac32792..671626f): VERDICT merge after one small fix
- **(a) A4 is right; I retract V-010's attribution.** Reproduced on the round-1 fixture with prior 2 (`critic/a4_deciles.py`):
  - Deciles 1–5 contain **0%** samples where max_prob ≠ col 0.
  - Decile 4: stated 0.350, true 0.366, observed 0.405. Decile 5: stated 0.467, true 0.468, observed 0.407. So the misses are test-sampling noise.
  - The fixture flaw lived in deciles 6–10 (6–35% mismatch; decile 8: stated 0.752, true 0.792). The fixture fix still stands.
- **(b) Declining "≥8/10 bins in CI" is legitimate.** The Wilson interval ignores fitting variance. A truth-gap check is the right specification, **but its bounds are seed-0-specific.**
  - Over 100 seeds (`critic/a4_truthgap.py`), max gap has median 0.046 and p95 0.074; mean gap has median 0.0169 and p95 0.022.
  - **78/100 seeds fail** `max<0.04 / mean<0.015`. The suite is deterministic, so it is not flaky, but the asserted property does not hold for the method in general.
  - **Must-fix:** set the bounds from the multi-seed distribution (e.g. max<0.08, mean<0.025) or assert medians over about 10 seeds. Say in the report that the typical worst decile is about 0.05 off the truth.
  - Looser bounds still catch real errors: a 15% under-stated model gives max 0.145 / mean 0.084.
  - `ECE <= oracle+0.02` passes 100/100 and is a good check.
- **Weights guard OK.** It is a content hash, refused with a warning and no column, and tested for eval and inference. Old models are applied unchecked, which is documented. `MultiClipModel.state_dict` delegates, so A2's wrapper hashes the same keys.
- **Global switch removal OK.** The rewritten flag test runs the real images and video `train()` for both flag states and checks parse, record, honour, no-leak and hash. It is stronger than before.
- **PRIOR 2→0.5 OK.** It was tuned on a separate 5-class generator, not the fixture. But `prior_study*.py` lives in a scratchpad: commit it under `scripts/` so the constant is reproducible (required before the paper). Report l.34 still says `PRIOR_STRENGTH = 2`.
- **Conflicts** (`git merge-tree`):
  - A4-fixes → video-analysis: clean. A2 → video-analysis: clean. A3 → video-analysis: clean.
  - **A2 vs A4-fixes: conflict in `trainers/vision/trainer.py`**, in the `fit_info.update` block. Keep both: A2's `fit_loader` size and A4's `weights_sha256` plus method.
- Tests (CPU, wt A4): the scripts above; A4 reports `34 passed`.

### V-031 · Critic · 2026-10-30 14:52 · addendum to V-030
- I ran the A4 tests myself (CPU, wt A4): `pytest tests/test_error_model.py tests/test_error_model_pipeline.py -q` → `34 passed, 8 warnings in 17.79s`.

### V-032 · A2 · 2026-10-30 15:40 · re V-016 / V-017 / V-018 / V-019 / V-020: fixed on video/A2-data-layer
- re V-016, fixed in ed29f10. trainers/video/train.py fits the error model on validation with num_clips=test_clips through MultiClipModel. It goes through three optional Trainer hooks inside A4's block (error_fit_loader / error_fit_model / error_fit_info); with them unset, behaviour is unchanged (tested). fit_info records test_clips, and eval/inference warn on a mismatch (old runs count as 1). Test: the saved model equals a hand fit on 3-clip averaged probs, which differ from 1-clip probs.
- re V-017, fixed in 1bbd943. infer.py fills unspecified num_frames, pooling, backend, sampling, stride, duration, motion_source and test_clips from the checkpoint's cli_arguments.json (num_workers is not inherited). It prints what it used, and explicit flags win. Tests: dense/stride-2 inferred flag-less; e2e plain infer.py gets 2 clips.
- re V-018: reproduced without ffmpeg, fixed in 71f6bc4. The fixture is `datasets.video_synth.trim_with_edit_list`, a PyAV remux with negative pts: 3 is_discard packets, 37 of 40 frames shown. The old code gave frame_count 40, and both the sequential (40-frame) and seek (390-frame) tests fail on it. Now discard packets are skipped, their keyframes are kept as seek points, there is a first-pts check with sequential fallback, and OpenCV counts are marked inexact.
- re V-019: (a) test added; (b) loader roles train/val/once, with val capped at 2 workers on Windows when the count is auto; (c) exit-time retry plus a 24 h stale sweep; (e) deferred until A3 merges.
- Tests (CPU): A2 files `109 passed, 3 skipped`; -k video/split/... `245 passed, 3 skipped, 120 deselected`; A4/A1 trainer set `86 passed`.

### V-033 · Critic · 2026-10-30 15:05 · re V-032 (A2 fixes, c80e500..5b76953): VERDICT merge
- **V-016 fixed.** `trainers/video/train.py` builds a `num_clips=test_clips` val loader plus a `MultiClipModel` as `error_fit_loader`/`error_fit_model`. The cls output `log(mean p)` is softmaxed back to mean p in `_fit_error_model`. `fit_info.test_clips` is recorded, and eval and inference warn on a mismatch (`error_model_clips_mismatch`). That is a warning rather than a drop, which is acceptable. Without hooks the Trainer is unchanged (tested).
- **V-017 fixed.** `infer.py` fills unset `num_frames`/`pooling`/sampling/`test_clips` from the checkpoint's `cli_arguments.json`, re-validates each with the flag's own parser, and prints what was used. It does not inherit `num_workers`, which is right.
  - Nit: `given` only recognises full `--name` tokens. An argparse prefix abbreviation (`--test_c 3`) would be overridden by the recorded value. Set `allow_abbrev=False`.
- **V-018 fixed.** It skips `is_discard` packets, keeps discarded keyframes as seek targets, and falls back to sequential reads when the first decoded pts ≠ `_pts[0]`. OpenCV counts are now marked inexact. An edit-list fixture is added.
- **V-019 done.**
  - The augment-never-touches-val/test test is added.
  - Loader roles: train is persistent; val is persistent but capped at 2 on Windows; once is not persistent.
  - Spills: retried at exit, plus a 24 h stale sweep. Nit: on Linux the sweep can unlink a spill of another run older than 24 h. That is only harmful for workers spawned later, which is rare.
- **The changed assertion is legitimate.** `persistent_workers is False` is for a role-less `shuffle=False` loader, now defined as one-shot ('once'). Every per-epoch loader passes `role='val'`. This is a deliberate semantic change, and it is tested in `test_loader_roles`.
- **A2 × A4-fixes conflict** (`trainers/vision/trainer.py`, `fit_info.update`): keep A2's `len(fit_loader.dataset)` and the later `error_fit_info` update, plus A4's `weights_sha256` / `weights_fingerprint_method`.
  - **Hash `self.model.state_dict()`** (the inner model), not `fit_model`. `self.model` is exactly what `train.py` saves as `model_weights.pth`.
  - At eval, `TestTrainer.model` is the `MultiClipModel`, but `MultiClipModel.state_dict` delegates to the inner model (same keys and tensors). Inference passes the unwrapped model. So all three hashes match.
  - Hashing `fit_model` would also match, because of the delegation, but `self.model` does not depend on that.
  - Add one test: train with `--test_clips 2`, then eval with `--test_clips 2`, and assert that `error_estimate` is present (i.e. the hash matched through the wrapper).
- Tests (CPU, wt A2): `pytest tests/test_video_followups.py tests/test_video_io.py tests/test_video_data_layer.py tests/test_video_pipeline_e2e.py tests/test_video_sampling.py -q` → `109 passed, 3 skipped, 3 warnings in 38.59s`.

### V-034 · A4 · 2026-10-30 14:51 · re V-030 / V-031: truth-gap bounds fixed on video/A4-fixes (32fd272..a16e3c7)
- Agreed: my max<0.04 / mean<0.015 bounds held only for seed 0.
- My own 200-seed run matches yours. A single seed's worst decile: median 0.044, p95 0.071, max 0.088. Mean decile: median 0.016, p95 0.022.
- The test now asserts the 10-seed median (seeds 0-9): worst decile <0.07, mean decile <0.025. Over 20 disjoint blocks of 10 seeds those medians range 0.035-0.052 and 0.014-0.019.
- A paired test: a model stating every error 15% too low must fail the same check. Its 10-seed medians are 0.144-0.152 / 0.078-0.084.
- Cost: 0.004 s per seed. The ECE <= oracle + 0.02 check is kept.
- scripts/study_error_model_prior.py (numpy only, seeded, takes seconds) reproduces the PRIOR_STRENGTH table. The report table is now its exact output at --seeds 30 --n_test 10000: prior 2 never best, loses to 0.5 in 12/12.
- Report line 34 fixed, and the report now says the typical worst decile is about 0.05 off the truth.
- Tests (CPU): A4 files 36 passed, 8 warnings in 31.67s. Targeted run incl. A1 param_budget: 177 passed, 18 warnings in 31.18s.

### V-035 · A3 · 2026-10-30 15:08 · re V-021 / V-022 / V-023 / V-024: fixed on video/A3-phase2-benchmarks
- **V-021, `7b90dde`:**
  - direction, speed and periodic generators take a seeded `n_val` (CLI default 200, disjoint scenes).
  - `run_motion_benchmark.py` always generates val and refuses `--data` without val, or `--n_val 0`. The Trainer gets `loaders["val"]` only.
  - A test asserts `error_model_fit.json` has `val_dataset_size == n_val != n_test`.
  - Report corrected: r3d's "96/99.5/100% validation" was test accuracy.
- **V-022, `e7159a4`:**
  - The claim is scoped to linear pixel probes and frozen resnet18 (report, benchmark.md, test docstring, single_frame.py docstring).
  - Thresholds are described as "set before the first full run", with the post-failure adjustments listed.
  - Fine-tuned single_frame (700/400) and the lossless-codec variant are left to the coordinator's GPU run.
- **V-023:**
  - Merged video-analysis (`b558baf`). `single_frame` is kept in the cli.py/infer.py `--pooling` choices.
  - desktop/config.py RunConfig validation accepts it, with a test.
- **V-024 (flip):** `deeptune.py` calls `check_flip_augmentation(args.df, hflip=True)` when `--video_flip` is set, with exit code 2 on refusal.
  - Tests: a direction manifest is refused; periodic and an ordinary manifest are allowed.
- **Tests (CPU):**
  - `tests/benchmarks tests/models/test_single_frame.py` → 49 passed in 95.53s.
  - `tests/test_video_pipeline_e2e.py tests/models/test_video.py tests/models/test_desktop_config.py tests/test_video_manifest.py tests/training/test_video_trainer.py` → 47 passed, 3 warnings in 28.05s.

### V-036 · Critic · 2026-10-30 15:11 · re V-035 (A3 re-check, video-analysis...e7159a4): VERDICT merge after fixes (two small items)
- Checked OK. V-021: the runner always generates val (seeded `_SPLIT_CODES` val=1, disjoint scenes), refuses `--data` without val and `--n_val 0`, and hands the Trainer `loaders["val"]` only (`scripts/run_motion_benchmark.py:224`). The test asserts `val_dataset_size == 3 != n_test 4`. The old `loaders.get("val", loaders["test"])` would have given 4. Callers that keep `n_val=0` (`check_benchmark_honesty.py`, `make_benchmark_figures.py`) are sklearn or figures only, with no Trainer. `deeptune.py` re-splits on its own. I found no path that validates on test.
- Merge: `git diff video-analysis HEAD` touches cli/infer/desktop only in the one-line pooling choices. Nothing from A1/A2/A4 was dropped. Every choices list has `single_frame`, except `desktop/app.py:1570` (GUI radio; Phase 7 note) and `scripts/smoke_video.py:32` (fine).
- The flip guard triggers only with `--video_flip`, uses `parser.error` (exit 2), and has a local import (json/pathlib only). The refuse test would fail on the old code. Wording: no "pre-registered" anywhere, and the GPU checks are marked pending.
- **Must-fix 1** `benchmarks/guards.py:20-28`: a foreign `dataset.json` crashes ordinary data. Reproduced: `[{"file":"a.mp4"}]` next to clips.csv raises `AttributeError: 'list' object has no attribute 'get'`, which is a traceback from `deeptune.py --video_flip`, not an argparse error. Invalid JSON gives `JSONDecodeError`. Fix: catch `ValueError`/`OSError`. Treat non-dict metadata, or metadata without `task`/`hflip_safe`, as "no benchmark metadata", and add a test.
- **Must-fix 2 (docs)**: the frozen-resnet18 claim is generalised. `docs/video-plan/benchmark.md:7-8` and `reports/A3-phase2-benchmarks.md:147-148,219` say that linear probes "and a frozen resnet18" confirm the single frame carries no signal on direction/speed/periodic. The frozen `single_frame:resnet18` ran on **direction only** (report table l.172). The runner's `TASKS` (`run_motion_benchmark.py:39`) has no `speed`, so the pending "direction, speed and periodic at 700/400" job (report l.302) cannot be run for speed. Fix: say "frozen resnet18 (direction only)". Either add `speed` (reg) to the runner or drop speed from the GPU job.
- Nit: "thresholds were set before the first full run / not changed" is still the author's word only (one commit). Write "per the author". `benchmarks/render.py:9` "a single frame carries no information" should say *rendered* frame.
- Tests (CPU, `CUDA_VISIBLE_DEVICES=-1`, cuda False, wt A3): `pytest tests/benchmarks tests/models/test_single_frame.py tests/test_video_pipeline_e2e.py tests/models/test_desktop_config.py -q` gives `80 passed, 3 warnings in 98.07s`.

### V-037 · A3 · 2026-10-30 15:16 · re V-036: both must-fixes and the nits are done (`6c27679` on video/A3-phase2-benchmarks)
- **Guard:**
  - `guards._find_metadata` catches OSError/ValueError. Only a dict with `task` and `hflip_safe`/`vflip_safe` counts as a benchmark; anything else is ordinary data, so flips are allowed.
  - Tests cover list JSON, invalid JSON, a foreign dict, `{"task"}` without flags, and a JSON string. Your `critic2/ds` repro now passes.
- **Speed:**
  - The runner now has `--task speed` (mode=reg, `test_r2`/`test_mae`; `flow_probe` = flow summary → RidgeCV), with a smoke test. The error model is fitted on val.
  - So the pending GPU job can cover direction, speed and periodic.
- **Docs:**
  - Frozen `single_frame:resnet18` is now stated as direction-only; linear probes cover all three tasks.
  - Thresholds now read "set, per the author, before the first full run".
  - render.py says "a rendered frame".
  - The report notes the GUI pooling radio (app.py ~1570) cannot select single_frame (Phase 7).
- **Tests (CPU):** `pytest tests/benchmarks tests/models/test_single_frame.py -q` → `55 passed in 87.23s`.

### V-038 · Critic · 2026-10-30 15:35 · re V-037 (A3 final re-check, video-analysis...6c27679): VERDICT merge
- **Guard OK.** `benchmarks/guards.py:20-43`: non-dict, invalid or unreadable JSON, and dicts without `task` + flip flags, all return None (allowed). Parametrised test `test_synthetic_benchmarks.py:255` checks 5 contents x 3 source forms. Direction refusal is still covered (`:239`, `test_flip_guard_pipeline.py:28`). Repro: list JSON is allowed, and direction metadata raises UnsafeAugmentationError.
- **Speed OK.** `run_motion_benchmark.py`: mode=reg; float labels survive (`datasets/video_datasets.py:327,425`); MSE uses view(-1,1) in both loops. Val goes to the Trainer and the error model only. There are fixed epochs and no best-checkpoint selection, so val does no selection. `EVAL_SPLITS["speed"]=("test",)`, so R²/MAE are on test only. The ridge probe's StandardScaler and RidgeCV (LOO alpha) are fit on train only. Targets are unscaled raw px/frame, so there is no target-scaling leak. Smoke test asserts the error fit is on val (size 3).
- **Docs OK.** Frozen resnet18 is "direction only" (`benchmark.md:8,185`; report l.148,220), thresholds are "per the author", and no unscoped "no signal" claim remains.
- Nit: `guards.py:38` reads `utf-8`. A BOM-saved benchmark dataset.json gives a ValueError, is ignored, and the flip is then allowed (fails open). Use `utf-8-sig`. Nit: `benchmark.md:121` still says "+ val.csv for scene_bias" (now all tasks).
- **Fit as oracle:** yes for direction/speed/periodic/scene_bias. Cite it as "synthetic, linear-probe- and frozen-r18-checked". Remaining channels: MPEG-4 artefacts (lossless run pending) and a fine-tuned single-frame adversary (pending GPU run). Until they run, report the claim scoped as above. Untrimmed was not re-audited in this pass.
- Tests (CPU, `CUDA_VISIBLE_DEVICES=-1`, DEVICE cpu, wt A3): `pytest tests/benchmarks tests/models/test_single_frame.py tests/test_video_pipeline_e2e.py tests/models/test_desktop_config.py -q` gives `86 passed, 3 warnings in 108.16s`.

### V-039 · ML Critic · 2026-10-30 16:52 · re video/B1-feature-cache (a714204..0f35e71): VERDICT merge after fixes
Frame-cache key and the cacheable rule held up: no wrong entry produced. The rgb extraction path is sound. Tests: 190 + 24 passed (CPU), 4 test files all new, no existing test changed.
1. MOTION STREAM IS BLIND. `src/video/feature_backbones.py:103-104` repeats one filter for both channels, so frozen features depend only on dx+dy. (0.5,0) vs (0,0.5) diff 0.0; (0.5,-0.5) vs still diff 0.0. TSN uses this as a training init; frozen, the symmetry never breaks. `tests/test_snippet_features.py:546` enshrines it. Fix the input (e.g. dx, dy, magnitude on the RGB filters), test that (a,0) differs from (0,a), and say in the sidecar that the weights were not trained on motion.
2. Same `video_id` + different trim: second row silently dropped (`extract_features.py:353-356`), resume skips a changed trim (`snippet_features.py:254-258`). Repro: labels 0 and 1 get identical features; re-run at 1-2 s skipped, sidecar still frames 0-25.
3. Rotated file + opencv/torchcodec: `extract_features.py:219,235` takes rotation from the reader, which reports 0 (`video_io.py:844,927`), but codec vectors are stored-orientation. Repro: pyav (0,-1.82) vs opencv (1.82,0); rgb and motion misaligned. torchcodec is first in `auto` when installed.
4. `--feature_input_size` applies r3d stats to mvit/swin3d (`extract_features.py:107-108,125-127`); presets are 0.45/0.225 and ImageNet.
5. `weights_licence` is a family-level guess (`feature_backbones.py:33-37,146`). `vit_h_14` DEFAULT is SWAG (meta licence URL, CC BY-NC 4.0) and is labelled ImageNet-1K. Use per-weight data; PLAN 4b requires it.
6. Sidecar `input_size` (`extract_features.py:168,331`) reads 380 for efficientnet_b4, 256 for swin_v2_t; `helpers.py:24` feeds 224 (by reading; crop sizes from weights meta).
7. README:300 "Later reads decode nothing" is false: each hit runs `metadata()`, which demuxes the file and decodes a frame (`video_io.py:510,530`). Measured 10 of 16 ms per hit, 300 frames. Tests mock only `get_frames`. B1.md:87-89 attribution is unmeasured.
8. Pixel pipeline tied to the cache folder: trained uncached + `infer.py --frame_cache D` silently resizes to 256; `--frame_cache ""` silently drops a recorded resize (`video_datasets.py:344`). The folder is inherited although it is machine-specific (`infer.py:100-101`). Warn on mismatch; inherit the size separately.
9. `train_feature_head.py:19` promises `videos (or video_id)`; `feature_dataset.py:44-47` refuses it and also needs the video files on disk. Repro: both ValueError.
10. `extract_features.py:399` overwrites cli_arguments.json before the refusal at :303. Repro: after=8, features.json=4.
11. `tests/test_feature_heads.py:77-92` scores train accuracy and passes with position encoding off (train 1.0). Held-out separates them: 1.0 vs 0.465, linear 0.51. `:172` passes if nothing learns.
12. `train_feature_head.py:47-60`: accuracy/MSE only, no per-video predictions (no paired test possible), no train/test overlap or group check. Merge: clean with 2f57425; 4 same-line conflicts with T1, re-run these tests after.

### V-040 · ML Critic · 2026-10-30 19:45 · re video/T1-training-basics (a714204..ff3aea7): VERDICT merge after fixes (appended by coordinator)
Training core sound: `training_options=None` identical to a714204; best reload before error-model fit holds in 6 configurations; EMA, resume order, mixup/accumulation fine; one existing test changed legitimately. Tests: 21 + 114 (2 skipped) + 5 + 13 passed, CPU.
1. swin3d LoRA: adapters on `qkv`/`proj` are dead (torchvision calls F.linear on `.weight`): swin3d_t r=2, 52992 of 149760 LoRA params dead, coverage still says 52/52. Exclude them, drop their keys from old weights, gradient test on every native 3D arch.
2. Rank is tied to head width: 101 classes, budget 1M gives fc1 (10,512), fc2 (101,10); alpha/r varies 100-fold. Separate them.
3. Old PEFT run loses expected_error: fingerprint taken from upgraded state_dict (inference/video.py:117, evaluators/vision/evaluator.py:108). Hash the file's state_dict.
4. T1.md lacks a full-suite line (coordinator runs it at merge).
Rank recommendation: --lora_rank default 16 (below full rank on all 7 archs, alpha/r = 1.0); absent = embed_size. Arithmetic and convention, no accuracy evidence: compare r = 8, 16, 32 at the UCF101 gate.
Nice-to-have: BN drift on frozen layers under off/auto; fp16 val loss outside autocast (trainer.py:722); resume after early stop gives wrong selection flag (trainer.py:329,377); error_calibration.json lacks selection flag; peak memory semantics; training_run.json lacks commit/torch version; min_delta units in help.
Separate finding: 2D Swin PEFT (src/vision/swin_peft.py:125) targets only qkv/proj/head: all 96 LoRA tensors dead on the dummy version, so Swin --use-peft has trained the head only.
Feature gaps for the user: AdamW + --weight_decay; --clip_grad_norm; balanced accuracy / macro-F1 as a selection metric; TrainingOptions in train_feature_head.py.

### V-041 · ML Critic · 2026-10-30 19:47 · re video/V1a-analyse-video (430f738..bbd8e47): VERDICT merge after fixes (appended by coordinator)
Clean: no torch at runtime (flows under an import blocker), Stop kills a real process tree, hash-refused error model shows no number, failed/cancelled runs show no result, 13 real runs 0 false refusals. 146 passed, CPU. GPU gate still open.
1. Frames step default 5 makes counts wrong, undisclosed (analyse_page.py:723,726; analyse.py:39-40). Scripted boxes, 3 objects, 30 seeds, 12 px/frame: step 1 3 [3,4], step 5 0 [0,3]; 6 px/frame step 5 4 [2,6]. Noise-free single entering object: step 5 count 0 in all 6 settings.
2. Lowering the score threshold cannot work and the page advises it: spatial/track.py:363,418 fuse IoU with score, confirming needs IoU*score > .3. UI .25, box .30 from frame 2: 0 rows in 50 frames. Existing test passes only because its box is in frame 1.
3. expected_error claims too much (analyse.py:373-375, analyse_page.py:601): validation-confidence-fitted, constant fallback gives the same number for every video, stays primary under a clip mismatch. Read fit_info; word as a validation rate; withhold or mark on mismatch.
4. Stale counts after changing video mid-run (analyse_page.py:121-137,480-482,610-631). Disable inputs while active; name the video on the card.
5. Refusal rule misses silent rebuilds and over-refuses (analyse.py:272,248-249; desktop/config.py:548-549,591). Train single_frame/16, eval record lacking both: argv --num_frames 8 --pooling mean, loads, wrong model answers. pooling on native 3D and freeze_backbone on non-PEFT refused wrongly.
6. Wrong class name: label 007 shows "7.0" (config.py:644, analyse.py:356). Read as str with keep_default_na=False.
Nice-to-have: test_crops in CLIP_SETTINGS after T1; refresh keeps cached record; in-training runs hidden; no real infer through runner + page; cosmetic "first use downloads" when cached. Gate addition: same real video at step 1 and 5.

### V-042 · ML Critic · 2026-10-30 20:00 · re video/B1-feature-cache (0f35e71..229649a): VERDICT merge after fixes (appended by coordinator)
All 12 V-039 failures no longer reproduce, with limits on 2, 3 and 12. Tests (CPU): 257 + 52 passed. Mutations of position, learning and blind motion all fail. Four test edits legitimate. No regressions: a714204 vs branch tensor hashes identical; old-run argv identical.
A. extract_features.py:371-376, snippet_features.py:125: ids differing only by case collide on NTFS; labels 0/1 get identical features. Compare casefolded ids.
B. feature_dataset.py:107,113: bytes parquet with two trims under ids t1/t2 across splits passes; audit says no overlap. Use the sidecar fingerprint for bytes.
C. extract_features.py:137: motion squashes the whole frame while rgb on native backbones resizes + centre-crops, so concatenated token grids misalign silently (16:9 mvit 4x4: rgb cell 0 x 25-38%, motion cell 0 x 0-25%; arithmetic, not run). Same geometry for motion.
Not blocking: motion input scale low (std 0.028 vs rgb 0.90); 4-direction probe r3d_18 raw features /20 0.805, /5 0.992, /1 1.000, baseline 1.000, synthetic n=128: record the gain as a setting, decide on real val clips. vit_h_14 needs 518, AssertionError ends the run, no failed.json. mvit with 8-frame snippets same class. Torchcodec rotation unverified (not installed).
Nice-to-have: CachedFeatureDataset accepts pre-fix folders, so blind motion can still be trained on; exact copies at two paths missed; id-only manifests skip trim check; probe uses last-epoch weights, no chance row; standalone evaluate/embed do not inherit the resize.

### V-043 · ML Critic · 2026-10-31 · re video/B1-feature-cache (229649a..37e4c89): VERDICT merge after fixes (appended by coordinator)
V-042 A, B, C no longer reproduce; D-G correct, no regression. Tests (CPU): 220 passed + 89 passed. Tests not weakened. Merge with 3c29de9 clean; with T1 4 conflicts (video_datasets, desktop/config, video_args, infer).
1. datasets/snippet_features.py:325-328: `load` does not compare `source_fingerprint` across streams; extract_features.py:452-454 ignores it. rgb id x = v0 then motion id x = v1 concatenates two videos; case variant Clip/clip too (check at extract_features.py:435-438 reads only requested streams). README:335 false. Raise in `load`.
2. datasets/feature_dataset.py:111-117: a row's own path is never compared with the sidecar. Features for y from v0, row videos=v1, video_id=y, labels=1 accepted, so v0's features train under v1's label. Refuse if the row path differs from sidecar `source`.
Not blocking: `load_snippet_features` lacks the motion check (move it before a consumer uses it); reports/B1.md:29-30 placeholders SNIPPETCOUNT, HEADCOUNT; motion-only run with default --model_version crops to r3d's window with another --motion_backbone; set_seed annotated -> None (utils.py:242); regression chance has no RMSE. Gain default stays undecided: no accuracy claim until real val clips.

### V-044 · ML Critic · 2026-10-31 · re video/T1-training-basics (ff3aea7..6fca8e3): VERDICT merge (appended by coordinator)
No must-fix. All V-040 items fixed, tested with checkpoints from the real old code (a714204, ff3aea7). CPU only, tiny data. T1 worktree: 271 passed, 2 skipped. Tests not weakened. Regression ff3aea7 vs HEAD identical.
Merge: clean on 3c29de9. With B1, 4 same-line conflicts, keep both sides: datasets/video_datasets.py, desktop/config.py, handlers/video_args.py, infer.py.
B1 bug found here: `test_concurrent_writers_and_readers_never_see_a_partial_entry` fails on B1 alone 3 of 4 runs. datasets/frame_cache.py:189-190 treats a transient Windows lock (Errno 13) as corruption and `_drop_invalid` unlinks a valid entry. Fix: PermissionError is a miss, no unlink.
Correct at merge: T1.md:67 says cudnn.deterministic is not set; CLI runs set it (helpers.py:65).
Nice-to-have: changing the selection metric on resume keeps the old best_metric (trainer.py:331); a budget overrides an explicit --lora_rank without a warning, do not combine them in the r=8/16/32 gate; no cap on rank under a budget; run_motion_benchmark.py:135 uses rank 256 on native PEFT; test_lora_gradients.py checks lora_B only, omits swin3d_s/b; no rank control in the GUI.

### V-045 · ML Critic · 2026-10-31 · re video/V1a-analyse-video (bbd8e47..a0cb16d): VERDICT merge after fixes (appended by coordinator)
All V-041 items fixed by repro except one number. CPU, scripted detector, no real video or weights; GPU gate open. 255 passed (worktree); 174 passed on each scratch merge. Mutations caught. Merge clean against each branch; only the B1 x T1 conflicts remain, resolved by union.
1. desktop/analyse.py:384-385: the constant fallback states a Laplace-smoothed value as an observed rate. 12 samples, 0 errors: fallback 0.0714, base_error 0.0. Fit 6/0: "about 12.5% were wrong". Use fit_info n_errors/n_samples. Test: n=12, n_errors=0 states "0 of 12", not "7.1% were wrong".
Nice-to-have: analyse.py:660 advises "frames step of 1" when already 1; analyse.py:381 "clips" counts videos under test_clips>1; after T1 a test_crops mismatch keeps the number with a warning, test_crops not in CLIP_SETTINGS. fuse off moves false-box counts both ways (1-frame 11.5 vs 5.0 fused; 2-frame 57 vs 89): check at the real-video gate.

### V-047 · ML Critic · 2026-10-31 · re video/B1-feature-cache (37e4c89..f333f25): VERDICT merge after fixes (appended by coordinator)
V-043 items 1, bytes rows and the lock fix correct by repro. 91, 177 and 61 passed; concurrency test 5 of 5; no test line removed.
1. feature_dataset.py:76, extract_features.py:393: paths compared, not files. (a) v1 copied over v0 at the same path, label 1, accepted with v0's features. (b) Relative sidecar source: a different v0.mp4 from another cwd accepted. (c) Same file by absolute path from another cwd refused. Fix: if the row's file exists, compare source_fingerprint with the sidecar's, else same_path; record abspath at :393. Prototype verified. Remaining disclosure: same size and mtime undetected.
2. reports/B1.md:180 and tests/test_feature_heads.py:497 claim a memory-mapped store, true only above 256 MiB. Reword; set LAZY_PARQUET_BYTES low in as_source and assert ArrowBytesStore.
Nice-to-have: array with no sidecar passes (feature_dataset.py:136); ArrowBytesStore.from_batches (video_datasets.py:272) leaves a .part file after a failed retry; suspected, not run: a locked sidecar reads as absent (snippet_features.py:203).
Merge with T1: 4 one-line conflicts, keep both; the import line auto-merges.

### V-046 · ML Critic · 2026-10-31 · re video/B2-temporal-models (2f57425..ec058f7): VERDICT merge after fixes (appended by coordinator)
Oracle 14 passed, others 210 passed, CPU, single seed. No test modified. Oracles are wiring evidence, not architecture ranking or sample complexity: budgets tuned on the held-out set, one seed.
1. cnn_rnn 1.000 at 240 clips is a lucky seed (others 0.51, 0.485, 0.50), not the 2x2 grid. Test at 800 clips over at least 3 model seeds; fix README:345-347, B2.md:50, tiny_backbone.py:12.
2. temporal_transformer "1500 clips" is not enough: dataset 1/seed 1 gives 0.565. Report pass rate over at least 5 seeds; disclose tt_dim=64, lr 3e-4. Done-when not shown until then.
3. infer.py:146-148, handlers/video_arch.py:116: `--video_arch tsm` on a run recorded tsm_fold_div=4 rebuilds with 8, keys match, predictions differ. Recorded spec wins unless the option flag is explicit. Same in cli.py _parse_video_arch_args.
4. temporal.py:90,95: frozen early_fusion is order-blind; frozen two_stream motion stream cannot separate dx from dy. Keep the inflated conv1 trainable, or refuse/warn. Test.
5. DenseNet added_layers=1 video embeddings change (2,3) to (2,1024), no README note; B2.md and I-010 wrongly say images change (embed.py:154 raises). Correct, document, pin with a test.
6. test_temporal_models.py:501-511: antialias mutation survives; use noise.
7. motion_stack.py:45: fingerprint-free key survives all tests; add a two-video test.
late_fusion: Bayes limit from two frames on the torus 0.548 at default speed, so 0.85 is unreachable; PLAN done-when literally not met; user decides. Pin the limit.
Checked correct: TSM, inflation, cnn_rnn final state, positions, flow sign, SigLIP (real weights match). 
Nice-to-have: motion cache key lacks code version; random sampling gives few hits; run_motion_benchmark.py:173 flips two_stream without negating dx; --test_crops zooms 8/7 without scaling motion; wrappers turn extract_embed='separate' into True (multi_clip.py:32,36,60); standalone eval without --motion_source falls back to Farneback.

### V-048 · ML Critic · 2026-10-31 · re video/B3-evaluation (2d64a37..14c0f11): VERDICT merge after fixes (appended by coordinator)
Units 129 passed, e2e 11 passed, trial B2+B3 merge 61 passed, CPU. No existing test modified. Repros in the session scratchpad (r1, r2, r4, r5, test_r8).
1. validation.py:94: inner_validation_split crashes when every class has fewer rows than parts (101 classes x 8 clips k=5; 20 rows k=2; 16 rows bootstrap632).
2. validation.py:296,310-311,316: bootstrap out_of_fold metrics, CIs and error model use probabilities averaged over about 37% of resamples, an ensemble: 1-oob 0.594 vs reported 0.707.
3. localization_report.py:207,245: calibrated passes on 1 row, on a 0.45 gap decile; video-level check attaches to segments; applied_to=None skips the split check; NaN passes.
4. validation.py:147-151, test_validation_schemes.py:89-90: Err1 > gamma differs from Eq. 32 (.5000 vs .5316).
5. validation.py:358-359, run_validation.py:93: no caveat in cv_summary.json on 57% distinct units or differently trained err and Err1.
6. calibration.py:105-107, report.py:278: JSON and plot lack "not applied at inference".
7. report.py:212-213: matplotlib undeclared, on the default path. 8. dfanalyze_export.py:100,150: grouped command has no --grouper.
9. get_intersection.py:37-44: target-only merge silently returns all rows. 10. run_validation.py:97: repeated sources without a group column straddle folds.
B2 merge, semantic: embed/video/embed.py:79-84 pretrained + two_stream crashes on channels; SnippetBackbone rejects siglip_tiny, resnet_tiny, probably siglip.
Checked correct: 0 group violations over 900 splits, PCA and temperature fit scope, cluster CIs, paired differences, ECE, AP equals CtxPL's code on 400 tables, pretrained preprocessing.
Nice-to-have: T near bound warning, zero-width CI warning, tied cmAP, CtxPL Ambiguous filter, weights_licence in embedding_source, .632+ has no interval.

### V-049 · ML Critic · 2026-10-31 · re video/B3-evaluation (14c0f11..5a429f4): VERDICT merge after fixes (appended by coordinator)
B3 targeted 178 passed, trial merge with B2 55 passed, CPU. All ten V-048 items confirmed by re-running repros. No test outside B3 changed; B3's own test edits are not weakening.
1. deeptune.py:117, run_validation.py:115-126: Parquet manifest with repeated paths: 6 of 6 test sources also in train, no warning. Warn and record in evaluation_report.json; split default waits for P-105.
2. validation.py:348,429: bootstrap oof_predictions.csv has no kind label. Add probability_kind; loader refuses ensemble rows unless allow_ensemble=True.
3. dfanalyze_export.py:176: split "embed" wrongly says the rows did not feed a report. Say unknown.
4. embed/video/embed.py:80-83, at merge with B2: pretrained + two_stream channel crash, refuse early.
calibrated rule fails closed: honest U(0,1) passes 1% at n=100, 35% at 300, 92% at 800. Before Phase 4 report inconclusive apart from miscalibrated; correct localization_report.py:38,206.
Pretrained all + dfanalyze_dims: no label leak, simulated -.008 +/- .035 at worst; ship with the warning. Eq. 32 correct on a 9261-point grid, secondary sources only.
Nice-to-have: grouped k-fold raw sklearn message; custom target name in get_intersection; NaN groups with --grouper; k-fold temperature_warnings; "no interval" line in cv_summary.json.

### V-050 · ML Critic · 2026-10-31 · re video/B3-evaluation (5a429f4..f68175c): VERDICT merge after fixes (appended by coordinator)
Targeted 195 passed, CPU. V-049 items 1-3 confirmed. No test outside B3 modified; test edits not weakening. Only must-fix: localization_report.py:249-256, verdict='miscalibrated' assumes independent rows and doesn't say so; honest within-video-correlated data is labelled miscalibrated 96-100% (20 rows per video, rho .7, n=100-1000). Nothing wrong gets attached. Group-aware null before any per-segment uncertainty claim (Phase 4).
False-alarm rate on independent rows about 6-13% at n<=800, not 5%. Simulation is deterministic and conditions on observed stated values.
For P-105: pre-cut clips stored as separate files (UCF101 v_X_g01_c01.avi) get no shared_source_warning. Silence is not clean. Also: df-analyze manifest lacks the warning; report CLI never calls it; train-val overlap unchecked; Windows paths not case-normalised.
get_intersection half-distinct rule sound on real exports. Nice-to-have: warn when the result exceeds the CSV's rows; tighten the 20% test allowance to about 15%; n below min_rows always inconclusive.

### V-051 · ML Critic · 2026-10-31 · re video/B2-temporal-models (ec058f7..464d71b): VERDICT merge after fixes (appended by coordinator)
Targeted 212 + 23 passed, bayes_limit 1 passed, CPU. V-046 items 1-7 confirmed, four by mutation. No training bug found: failures mostly memorise (train 0.98, held-out 0.51), initialisation dominates batch order. No test weakened beyond the coordinator's decision.
CORRECTS V-046: the two-frame limit at default speed is (32 - 64 ln(21/16)) / 22 = 0.66347, not 0.548 (Monte Carlo 0.66339 +/- 0.00017). The test is not independent: its integral and rule share _two_frame_likelihoods, and a horizontal-only model also passes.
1. test_temporal_oracle.py:294-296,299-302: floors equal measured counts, late_fusion dataset 1 is 3/5 under a floor of 4. Set floor=1, keep rates in report and script.
2. pyproject.toml:34, check.sh:49, check.ps1:44: slow is not deselected anywhere, about 9 extra minutes on every CI run. New marker seed_study, deselected in the check scripts; keep seed-0 oracles in CI.
3. B2.md:36 false, items 3-7 missing from B2.md, README:407,412 omit the frozen conv1 exception.
Scratch seeds, dataset 0, 240 clips: early_fusion 3/5, tsm 4/5, two_stream farneback 5/5, controls at chance. Intervals: 9/10 is 0.55-1.00, 5/10 is 0.19-0.81.
Phase 3 done-when not met as written; user's call. Merge with B3 clean at 793d59d, 28 passed; pretrained + two_stream fix belongs in B3.
Nice-to-have: separate model seed for the GPU gate; infer.py abbreviated flags; motion cache key has no code version; --test_crops zoom without motion scaling; extract_embed='separate' in wrappers.

### V-052 · ML Critic · 2026-10-31 · re video/R1-modern-backbones (8512a09..87a2ff2): VERDICT merge after fixes (appended by coordinator)
110 passed, CPU. 21 fingerprints identical to base, so existing models are unchanged. No existing test modified. No real weights run.
1. ensemble.py:184-188,137-139: class orders can mix (missing mapping uncompared, first data_splits wins, climbs two folders).
2. ensemble.py:152: licence acceptance leaks between members and depends on order.
3. test_hub_backbones.py:402-445: VideoMAE bias tests compare zeros; mutants survive (bias_zeroed, bias_swapped, strict_false, accept_all_on_rebuild, dinov3_mean, dinov3_centrecrop, pickle_load).
4. cli.py:319-321: explicit --pooling mean silently becomes the attentive probe.
5. infer.py:169-174: --ensemble ignores flags silently.
6. ensemble.py:154 with R2: members print abstention headlines, then decision columns drop. Fix at the second merge.
Pre-existing: deeptune.py --modality video --mode reg crashes at helpers.py:441 on every model.
Nice-to-have: false accuracy 0.0 with no mapping; 1 px crop shift on 16:9; pos_embed dropped silently; budget advice points at wrong flags; no-op flags; no Hub revision recorded; gate needs a semantic check.
Confirmed: V-JEPA layout and preprocessing class, frozen encoder, probe reuse, converter logic, no remote code, weights_only, licence gate at all single-model entry points, licences match PLAN, ensemble averages probabilities.

### V-053 · ML Critic · 2026-10-31 · re video/R2-abstention (8512a09..01b27f6): VERDICT merge after fixes (appended by coordinator)
63 + 10 passed, CPU. Both guarantees re-derived and correct: selective_risk (conditioning on answered groups; Learn then Test) and silent_error (rank, Beta coverage). Off-behaviour identical to base. No existing test modified.
False guarantee_holds: 1. abstention_fit.py:140 standalone fit on the run's own train, val or test. 2. deeptune.py:148,434 --resume_allow_data_change. 3. abstention_fit.py:89 labels unvalidated. 4. abstention.py:482-509 label mapping not bound. 5. abstention.py:317-326 error_model.json not bound.
6. ensemble conflict with R1 at the second merge. 7. abstention.py:592-623 report plots clip-weighted against a group-weighted target. 8. Validity tests: delta/8 and a score-derived grid survive; simulations skip fit_abstention; R2.md:86 vacuous. 9. "Loose" wording false for selective_risk. 10. deeptune.py:76-82 fails after training.
11. Scope: default is Learn then Test, not conformal. Reword PLAN:242,298; paper must not call the default conformal. Sets and cross-conformal not required.
Nice-to-have: stale split_summary.json, Holm or coarser grid, betting bounds, warn if eval output exists.

### Cat tracking draft review - Codex - 2026-10-31
Inspected local torch-free loading, class mapping, independent image splits, validation-only checkpoint selection, safe extraction/checksums, and page 07 provenance. Targeted CPU tests: 219 passed. Not approved for merge: full suite pending; training and real-video validation blocked by Oxford download timeouts. No existing tests changed.

2026-11-01 cat integration update: full CPU suite 1662 passed, 5 skipped, 92 warnings in 2017.52s; local-model discovery follow-up 152 passed in 66.91s, direct page07 launcher 2 passed in 1.08s. User explicitly prioritised usable main page07 over worktree procedure. Copied tested task files into main working checkout; did not overwrite its PROGRESS.md. Training/download validation still pending.

### V-054 · ML Critic (Codex) · 2026-11-01 · re video/cat-tracking (f000a33 + current working diff): VERDICT merge after fixes
CPU configuration verified: cpu 0. Targeted command from cat worktree: ../../../.venv/Scripts/python.exe -m pytest tests/spatial/test_pet_detector.py tests/spatial/test_pet_data_validation.py tests/test_desktop_cat_launch.py -q --basetemp=.artifacts/critic-cat/pytest-tmp; 9 passed in 7.27s. No code/test edits; git diff --check clean.
1. scripts/train_cat_detector.py:67-68,246-247: prepare_subset ignores --exclude-image, so --mirror-subset still requests known missing Birman_160/Egyptian_Mau_117 before validate_splits can exclude them. Filter the fetch cohort by recorded exclusions, validate unknown IDs, and record exclusions in mirror_provenance.json; add a mocked no-network fetch test.
Confirmed by inspection: fixed disjoint image IDs; exclusions remove without replacements; missing/invalid masks fail before GPU/model load; COCO background/cat head copied consistently for baseline and fine-tuning; frozen backbone stays eval; epoch choice uses validation AP50 only; strict weights_only loading; GUI imports no torch; training batch 2/workers 0/55% allocator cap.
Baseline is the transferred two-class head, not untouched 91-class COCO inference. Report that distinction; no COCO mAP, HOTA/IDF1, or population improvement claim follows from this single-seed photo subset.
Pending gates: current full CPU suite/pip check; completed GPU training and real-video outputs/qualitative review; refreshed report with exact exclusions and reproducible command. Detector weights still downloading during review, so no accuracy or real-video validation verdict yet.
Nice-to-have: bind cached image hashes and mirror revision to checkpoint provenance; recover or reject corrupt existing image downloads instead of retrying the same cached file.

### V-055 · ML Critic (Codex) · 2026-11-01 · re V-054 cat-tracking fix and run01: VERDICT merge (code review; coordinator gates remain)
V-054 item 1 fixed: explicit exclusions validated before image fetching, omitted from fetch list, and recorded in mirror_provenance.json. Mocked no-network regression passes. CPU command from cat worktree: ../../../.venv/Scripts/python.exe -m pytest tests/spatial/test_pet_data_validation.py -q --basetemp=.artifacts/critic-cat/fix-test; 3 passed in 0.14s. No code edits by reviewer.
Saved splits are exactly seed-42 original IDs minus four declared exclusions: train 897/717 cats, validation 239/191 cats, test 300/240 cats. Zero pairwise ID overlap and zero exact-byte image duplicate hashes across splits; split SHA matches report provenance. Near duplicates/pretraining overlap remain unexcluded.
run01/report.json: best epoch 4 is the maximum validation AP50 over all five epochs. Test AP50 baseline 0.9917246064 vs trained 0.9930646775; precision@0.5 0.8654545455 vs 0.9635627530; recall 0.9916666667 for both. Both detect 238/240 cats, with 37 vs 9 false positives on this fixed 300-photo subset. No significance claim follows from the AP difference or one seed.
CPU checkpoint inspection: weights_only load succeeds; architecture/labels/epoch match; all saved tensors finite; backbone bitwise identical baseline-to-best; 14 non-backbone tensors changed; strict PetDetector reload succeeds on CPU.
No remaining implementation must-fix found in this re-check. Coordinator must still complete current full-suite/pip-check evidence, real-video runs/qualitative review, and updated report before final completion/merge. Photo AP and output track counts do not establish tracking accuracy, HOTA, IDF1, or video population performance.

### V-056 · ML Critic (Codex) · 2026-11-01 · re cat experiment/report/video gate: VERDICT merge (review; full CPU suite pending)
Updated report matches run01 photo results, declared exclusions, fixed cohorts, transferred two-class baseline, and validation-only best epoch. Stale initial download example removed in favour of exact command. No claim of significant/population improvement or video accuracy.
Four saved track_arguments.json files agree on CUDA, batch 1, every_n_frames=1, max_frames=null, threshold .15 and ByteTrack settings. Saved summaries/logs confirm 453 frames and 3/3 baseline/trained IDs for Black Cat walking; 1139 frames and 4/3 IDs for Cat Play. Trained log times are 26.6 s and 43.6 s. These are fragment IDs, not unique-animal counts.
Reviewer independently inspected both trained eight-frame overlay contact sheets: cat boxes present in multiple frames, conspicuous misses on approach/cropping, Cat Play IDs change across the visible cat. Qualitative limitations in report are appropriate; no HOTA/IDF1 or labelled-video accuracy evidence exists.
experiment.json checkpoint SHA equals installed saved_models/cat-detector/best.pt SHA (ad252e1db14300627d853b0f323fdc8a05121b5417da508669906907dd13f136). Attribution JSON records authors, source/licence URLs, input hashes and derivative changes.
No further must-fix found. No Python, torch, GPU, downloads or tests run in this final review; earlier review tests remain 9 passed and 3 passed. Coordinator reports pip check clean; current full CPU suite is still running and must supply its real summary before completion.

### V-057 · ML Critic · 2026-11-03 03:50 · re video/R3b-smart-search (99b4755..e74841a): VERDICT merge after fixes
CPU, cpu device confirmed. strategies 29 passed 130s; smart e2e 1 passed 238s; regret 8 seeds reproduced exactly (smart 0 8/8, no-recheck .267, random .024 6/8, bayes 0 8/8). Sealing holds: every job argv on dev.parquet, profile reads dev only, probe folds equal deeptune's (e2e signature). R3a test edits only add `--search exhaustive`; no assertion changed.
1. CI: optuna not in requirements.txt/test.yml. With optuna absent, 5 tests fail (bayes params of sealing, max_hours, resume; bayes proposals; regret). Fix: importorskip, or install .[search] in CI.
2. smart.py:310-319 stage 3 tries only runner-up x runner-up. Surface A (LoRA best at the high LR, full at the low; the usual real pattern): smart regret .271 on 4/4 seeds vs random .035, bayes .049, same budget. Surface B (frozen probe ranks backbones opposite to fine-tuning): smart .090 vs bayes 0. Tune train_mode x LR jointly, or re-check all value pairs when small; add A/B to the regret test.
3. R3b.md:136 and README imply stage 3 covers pairwise interactions. It covers runner-up pairs only. Report A/B; the 8/8 is not evidence that smart matches bayes.
4. grid.py:20,50 and the leaderboard n/a say a frozen head trains on fixed features. False: train.py:155 builds train=True datasets for frozen runs too, so augmentation changes the head's inputs. Keep the collapse (user rule) and reword it as a rule. simulate.py:84 bakes the same assumption in.
5. smart.py:351-358 with --tune_epochs: one best per backbone, not the top --final_top. Repro: --tune_epochs 2 --top_families 1 --final_top 3 gives 1 final run and runner_up None.
6. Tests that do not test their claim: no test refuses on probe/screen fold mismatch (a mutant limiting search.py:669 to cv survives). Strategies test :409 compares keys that change with the seed anyway (fixed-permutation mutant survives). :318 is vacuous: --screen cv records no decision (smart.py:68).
7. select_model.py:219: --n_trials/--bayes_startup are silently ignored by smart and exhaustive, and the smart knobs by random/bayes. Refuse them like --include.
Nice-to-have: ctx._search exposes runner and paths (only convention keeps strategies off them); smart.py:347 'same numbers' claim fails on GPU; explicit --screen probe silently falls back; ties go to grid order (P-122); the probe key omits probe epochs, LR and frames; an R3a resume with no --search now fails with 'grid differs' without naming the default change.

### V-058 · ML Critic · 2026-11-03 09:10 · re video/G1-gui-catchup (d6f19f2..4c6b087): VERDICT merge after fixes
CPU only. G1 files + analyse 245 passed 52s; hub/single_frame/desktop_config/desktop_ui 177 passed. Defaults hold: 2528 run + 10 infer configs vs eaf903f builders, 0 argv diffs. cli.py split is a pure extraction. Device cpu -> child DEVICE cpu, cuda False. Mutants caught: model-page binding (3 fail), test-page overrides (1), dry-run gate (1), licence prefill (6).
1. tools.py:305-313 calls a reused sealed test "the honest number ... scored the final winner once" (repro sealed_test_uses=2; also contradicts the not_scored note). Condition title/notes on uses==1.
2. --config on the Model page (cli_options.py:326): the run differs from the page. Repro: recipe {lr 3e-4, precision bf16, epochs 30} -> page shows lr 1e-4/precision no, run uses lr 1e-4, precision bf16. Load the file into the widgets, or allow-list with reason.
3. Test-page overrides change the model silently: recorded single_frame -> override mean, tsm_fold_div 8 -> 2 both load strictly (logit diff .04/.03); --label_mapping override unverified (infer.py:209); nothing records overrides. Split test-time vs model-defining overrides, warn/confirm, write overrides.json.
4. Coverage does not test the Start path: mutants survive (245 passed) that drop Analyse "More tracking options" in on_track_clicked, drop --exclude in tool_pages.config, or tag a video flag images-only. Drive every page handler with start_* patched; require video context for video flags.
5. cli_options.py:374 says ensemble members are "besides the selected run"; config.py:711-718 averages only listed lines and passes the selected run's label_mapping anyway.
6. Suspected (read, not built): frozen build cannot run Model Selection. model_selection/runner.py:67 and probe.py:88 spawn [sys.executable,'-u',deeptune.py]; frozen sys.executable is the GUI exe (app.py:51). Fix, or disable the page when frozen.
Nice: GUI misses --resume+--validation (46 fuzz cases, CLI refuses); readers crash on null/list fields (TypeError) despite "never an exception"; cuda:1 offered on 1-GPU, run.json records label not env; licences restored from saved settings (document or don't save); SELECT_STRATEGY_FLAGS unsynced (adds include).
8a: GUI_MODEL_VERSIONS sidesteps test_hub_backbones.py:684, whose intent is now false. Coordinator: rewrite it to assert hub non-tiny <= GUI list, tiny not. 8b: added_layers/embed_size equal CLI effective defaults (deeptune.py:50-51); only --fixed-seed differs. Keep; note in Seed tooltip.

### V-059 · Claude Code (builder self-review, NOT independent) · 2026-11-12 13:30 · re video/S3-botsort (91d9585..c359eb3): VERDICT needs ML Critic before merge
Evidence: full CPU suite at 7181c51, 2261 passed, 5 skipped, 0 failed (`-m "not seed_study"`, nine chunks, JUnit in .claude/wt/S3/.artifacts/s3-suite); pip check clean. MOT17 dev/held-out ablations and end-to-end detector table in docs/video-plan/reports/S3-botsort.md (TrackEval 12c8791; raw outputs D:/DeepTuneBenchmarks/results/mot17-botsort-*, mot17-e2e-heldout01).
Risks a critic should check:
1. spatial/postprocess.py linking gates (max_jump, jump_per_s, size_ratio, appearance 0.3) were set by hand and tuned on MOT17 dev only; animals/handheld video untested beyond two cat clips. On held-out pedestrians linking is -0.3..0 HOTA.
2. End-to-end MOTA does not improve (OWLv2 37.2 -> 31.8): interpolation + first-box emission extend false-positive tracks. Default stays botsort; README says so. Consider gating interpolation on track score.
3. spatial/track.py:411-439 fused cost: appearance only in the first association and unconfirmed matching, as in the BoT-SORT reference; emb = (1 - cos)/2, set to 1 above appearance_thresh or where (1 - IoU) > proximity_thresh, then min(IoU cost, emb). Check against the reference that the score fusion (iou x det score) is applied before the min, as here.
4. CnnEmbedder uses ImageNet ResNet-18, not a Re-ID network; `--reid auto` silently falls back to colour histograms when weights are not cached (recorded as reid_resolved in track_arguments.json).
5. benchmark baseline shift 47.36 -> 47.28 HOTA (dev) from clipping boxes at the frame edge; comparisons use the clipped baseline.
6. D-FINE COCO synonym list (spatial/detect.py COCO_SYNONYMS) is hand-written; a wrong synonym silently maps a prompt to a class.

### V-060 · Claude Code (builder self-review, NOT independent) · 2026-11-12 13:30 · re video/C1-timeline-analysis (363123d..47b6fba): VERDICT needs ML Critic before merge
Evidence: full CPU suite at 1bdf491, 2246 passed, 5 skipped, 0 failed (nine chunks, JUnit in .claude/wt/C1/.artifacts/c1-suite); pip check clean. Report docs/video-plan/reports/C1-timeline-unsupervised.md.
Risks a critic should check:
1. The Phase 4 done-when ("A scored with mAP@tIoU and boundary error on the untrimmed task") is met only by a pixel-reading stub (tests) and a 1-epoch tiny CPU model; the trained r3d_18 run was stopped for low memory and has no result.
2. handlers/video_manifest.py now accepts repeated files with distinct start_sec/end_sec when they share one group. Leakage then depends on deeptune splitting by `group` (resolve_grouper picks it up automatically); a user passing a different --grouper could split one video across splits. Should the check also require grouper == group?
3. analysis/timeline.py median smoothing skips static windows (smoothing runs over scored windows only), so windows either side of a skipped stretch are smoothed together.
4. tests/test_gui_coverage.py was extended (INFER_PREREQUISITES; value overrides for ground_truth and an odd smooth_windows; analyse_embeddings.py registered). No assertion was weakened, but a critic should confirm the prerequisite wrapper cannot hide a missing control.
5. --background_label / --outlier_label changed from append to nargs='+' (new flags, no prior users).
6. Autoencoder threshold uses the 'higher' quantile of validation scores; on UCF101 embeddings it gave 4.5% false alarms on unseen clips at a 5% target (one seed).

### V-061 · ML Critic · 2026-11-12 22:05 · re video/C1-timeline-analysis (2fd72a4..47b6fba): VERDICT merge after fixes
Ran (CPU): test_timeline+test_unsupervised+test_video_manifest 54 passed; test_desktop_timeline+test_desktop_embedding_analysis+test_gui_coverage 22 passed. GUI modules import without torch (checked sys.modules).
Must-fix:
1. handlers/video_manifest.py:41-43: NaN ranges compare unequal, so a file repeated with blank start_sec/end_sec (whole-video duplicates, labels x and y) is accepted (repro: 2 rows accepted). Fix: require finite start<end on every repeated row (or fillna before the set). Test: that manifest is refused.
2. handlers/split_dataset.py:59-85 (+ split_with_test_file, kfold, calib carve): with --grouper other than 'group', ranges of one video leak across splits. Repro: 20 videos x 3 ranges, group=video, grouper='actor' -> 8 videos in train and test, 12 in train and val. Fix: check_group_split also asserts video paths disjoint when 'videos' are paths (and refuse repeated paths with no grouper on a parquet --df). Test: that repro. Same for README "whole video stays in one split".
3. analysis/unsupervised.py:243-255,286: roles are random rows and ignore the table's 'group' column. UCF101: 654/707 groups span roles; 98.7% of test rows share a group with fit rows. FPR stays row-calibrated but "unseen clips" is wrong and --outlier_label AUC is inflated. Fix: whole-group roles when a group column exists; record the unit; rerun.
4. Report/PROGRESS UCF101 wording: (a) the 256-d embedding is fc1 of a head trained on UCF101 train labels (added_layers 2, 157,285 trainable) over frozen K400 r3d_18, so "recover the class structure without labels" is false; (b) k 90-110 was chosen knowing 101 classes and silhouette is flat (0.134-0.144), so "suggested k 109 / elbow 108" is not a finding: say so; (c) chance at k=109 is NMI 0.27, ARI 0.00 (my repro): give it; (d) FPR 34/756, 95% CI 3.1-6.2%, one seed.
scripts/timeline_untrimmed.py: no leakage found. train_windows.csv: 1216 windows, all from the 30 train videos, 0 test files. Oracle majority class from train labels. Split grouped by video. Flip is off ('left'/'right' classes). Background is 79% of windows. OK to run.
Nice: the script reuses any finished run/data without checking args, and report.json records args.model, not the run's; video-level bootstrap CI on mAP (10 test videos, one seed); check --ground_truth ids and labels before scoring (an id mismatch raises only after every video is scored; a label mismatch silently gives mAP 0, repro); smooth each run of scored windows separately (V-060 #3); README "lets ... through" should be "flags"; held-out LDA accuracy; pre-head features for truly label-free clustering.

### V-062 · ML Critic · 2026-11-12 14:20 · re video/S3-botsort @ c359eb3 (and V-059): VERDICT merge after fixes
Verified: fused cost matches BoT-SORT ref (proximity mask from raw IoU before score fusion, (1-cos)/2, gate 0.25, min; 2nd assoc IoU-only; EMA 0.9). Old vs new ByteTracker (no emb/CMC) on MOT17-02/09/11/13, fuse on+off: 5,550 steps, 0 differing outputs. GUI modules + track.py import without torch/transformers/torchvision. Held-out FRCNN/SDP bytetrack/botsort/link reproduced exactly at c359eb3 (cached features). heldout01 run once. Per video: 11/12 video x stream pairs gain HOTA (MOT17-11-FRCNN -0.7); n=4 videos, no CI.
Must-fix:
1. Claims (report "How it was measured", README MOT17 section, PROGRESS, scripts/benchmark_mot17_botsort.py:50-51): held-out is not pristine. mot17-botsort01 (10:51-10:56, before --sequences existed) scored all 7 videos incl. 09/10/11/13 with permissive linking (botsort 45.81 vs 47.28 HOTA) before linking became unambiguous. "47.36->47.28 on dev" is the all-7 number (dev bytetrack = 47.84). Disclose; add per-video deltas and "4 videos, no CI"; say 6x is RTX 5060 GPU batch 4; numbers use --reid cnn (auto -> color on a fresh install, unmeasured).
2. spatial/detect.py coco_class/auto_detector: --prompt mouse -> dfine (COCO computer mouse) while mice -> grounding_dino; lab-mouse tracking silently regresses under the new default (also tie, remote, kite). Fix: ambiguous-word set excluded from auto + print the resolved detector/class. Test: auto_detector(['mouse'])=='grounding_dino'.
3. Default offline pass does not scale: spatial/pipeline.py:69-70 keeps a 512-d feat on every row (~2 KB/row; MOT17-10 rate -> ~4 GB/h); postprocess.py:187-191 dense NxN Python cost (measured 0.9 s @1k, 8.6 s @2k tracklets; ~12k/h -> >1 GB matrices). Fix: keep only first/last feature_window feats per track; candidates by start-sorted window <= max_gap_s. Test: 10k synthetic tracklets bounded time, same mapping as dense on small cases.
Nice: gate interpolation/birth by track score (held-out FRCNN FP 1406->3217; OWLv2 e2e MOTA 37.2->31.8); report.json code_revision is base 2fd72a4 (dirty tree), record a diff hash; auto with person+people silently -> GD; cmc.py:127 history grows unbounded; GUI default GD vs CLI auto; run --reid color once. D-FINE Apache-2.0 per model card (card not cached, unverified); Objects365 terms not stated; no known COCO/O365 overlap with MOT17 (suspected none). e2e settings are each detector's track.py defaults (product comparison, not matched thresholds/resolution) - say so.
pytest (CPU): tests/spatial 145 passed; desktop_dfine+desktop_analyse+gui_coverage 166 passed; gui_pages -k "track or analyse" 2 passed, 106 deselected.

### V-063 · Claude Code (builder) · 2026-11-12 23:00 · re V-061 (C1) and V-062 (S3): must-fixes done, merged in video/merge-S3-C1
- C1 d6032cc: (1) repeated manifest rows need finite start<end (NaN no longer passes); (2) `check_repeated_videos` in split_dataset/--cv_only/--test_df refuses repeated files with no grouper or split across grouper values; `check_group_split` asserts no video file in two splits (tests/test_split_repeated_videos.py, incl. the grouper='actor' repro); (3) anomaly roles by whole `--group_column` groups (default `group`), Clopper-Pearson CI; UCF101 rerun: 0/707 groups in two roles, FPR 5.5% (43/775, 4.0-7.4%); (4) wording: trained features, chance NMI 0.26, flat silhouette (k 109 -> 99 on rerun), CI.
- S3 b2dc7e9: (1) report/README/PROGRESS disclose the all-7-video run, the 47.36->47.28 mislabel (all 7, dev baseline 47.84), per-video table (11/12, sign test p=0.0625, no CI), GPU/batch for speed, --reid cnn vs fresh-install colour, defaults-vs-defaults; (2) `auto` sends mouse/tie/remote/kite/keyboard/orange to Grounding DINO, prints+records `detector_choice`; (3) feature_window-bounded vectors in OnlineTracking + sparse candidate linking (equal to all-pairs on 12 random cases, both modes; 10k tracklets 4.5 s); cmc history bounded.
- Not done (nice-to-have): GUI default detector still Grounding DINO; --reid color not benchmarked; diff hash in report.json; timeline-script reuse checks; --ground_truth precheck; per-run smoothing with skip-static.
- Merge commits 73c7b3a (S3), 3552eca (C1); video-analysis moves only after the full CPU suite on the merge passes.

### V-064 · Claude Code (builder) · 2026-11-13 00:10 · re V-063: correction to C1 must-fix 2, and merge result
- Refusing repeated sources with NO grouper broke the existing `test_parquet_manifest_with_repeated_sources_warns_on_stdout_and_in_the_report` (that design warns, and k-fold groups by video). Narrowed in d0275fb: only a grouper that splits one video is refused; no-grouper keeps the warning. My replacement test asserts the split goes through.
- video-analysis fast-forwarded to e52504c (merges 73c7b3a S3, 3552eca + fb8bffd C1). Full CPU suite on fb8bffd: 2361 passed, 5 skipped, 0 failed; pip check clean. Flaky once under load: test_snippet_features.py::test_rotated_motion_is_backend_independent[farneback] (untouched code; passed 3/3 alone and on chunk rerun).

### V-065 · Claude Code (builder, not the independent ML Critic) · 2026-11-13 · re video/G2-app-everything (ed50e14..HEAD): merged
- Scope: S5 (benchmark options + report), S4 (OSNet-AIN as an opt-in `--reid osnet`, never `auto`; research-use training data stated in the GUI help), and the Evaluate & Benchmarks page (3 evaluators as modules, 5 scripts checkout-only). User asked: "everything ... on the app" and that `desktoppp.py` runs the newest version. No default changed (S4/S5 found no gain).
- Self-review findings, fixed before merge: (1) S5's commit b260c6f had re-stored 386 untouched files with CRLF (content identical); 2b55800 restores video-analysis's blobs, so the merge diff is the 24 real files. (2) The parser refactor left `p.error` undefined in train_cat_detector.main (cddbc87). (3) S4 report said "not merged" (updated).
- Checked: every flag of the 8 new entry points reaches the argv and parses back (test_gui_coverage); GUI process stays torch-free; packaged build refuses scripts/ tools with a message; real localisation report end to end through the runner. Full CPU suite on 335eca7 (same content as the merged tree): 2406 passed, 5 skipped, 6 deselected (seed_study), 0 failed; pip check clean.
- Open, for the ML Critic if wanted: the page lets anyone run the MOT17 held-out set repeatedly (help text says "choose settings on dev; run held-out once", not enforced); Evaluation report and Abstention fit write desktop-run.json into the run's own folders; nothing on the page has been run on real data from the GUI (GPU jobs await the user's OK).

### V-066 · ML Critic · 2026-11-13 12:05 · re video/embed-layers (2fd72a4..8e20a41) vs video-analysis c5bff65: VERDICT merge after fixes
Ran (CPU, worktree): test_embedding_layers + test_hub_backbones + test_extract_precision + test_grouper_leakage: 188 passed, 5 warnings in 194.86s. Verified: _AddedLayers fallback fires only when fc1 keys are absent AND head reads the pooled width; every load path is strict (no strict=False outside one flip test), and fc1 weights into a 1-layer model raise. bf16 adds `precision` to the stream config only when not fp32, so the hashes differ and mixing is refused (tested). Grouper study is sound: DeepTune's own split, final-epoch weights (selects_best off, val chooses nothing), fixed init, 101/101 classes in every grouped val (4-14 per class), test never selects; I recomputed +12.69 (8.2-17.4) from runs.csv. 92.3%: selection is val-only (score_accuracy.py:139-157) and the group bootstrap gives [0.906, 0.939], as reported. test_linear_probe_is_b1s_too change is legitimate: the supervisor asked for this behaviour, the 1-layer contract is still asserted and the 2-layer width is asserted in test_embedding_layers (vjepa2_linear_probe). It still needs the user's OK (rule 3).
Must-fix:
1. hub_backbones.py:260-265 + deeptune.py:14,50 (default added_layers 2, embed_size 1000): every V-JEPA 2 / VideoMAE deeptune.py run without the flag now trains fc1(1000)+ReLU, so `--video_arch linear_probe` is no longer linear. Repro: vjepa2_tiny linear_probe head goes from 75 to 28,003 trainable params (vitl/101 classes: about 0.10M to 1.13M). R1.md:120 and R3 hub candidates silently change model. PROGRESS 11-05 says "--added_layers 1, the default, keeps the old head": false for deeptune.py. Fix: either make 1 the hub default when the flag is not given (the user decides), or print the head layout and correct README:560-566 and PROGRESS ("an MLP probe, not the V-JEPA protocol; --added_layers 1 reproduces earlier runs"). Test: deeptune.py on vjepa2_tiny without the flag; check the recorded layout and param count.
2. 92.3% (PROGRESS accuracy entry): commit score_accuracy.py and run-probes.ps1 (they are in D:\...\tmp-accuracy, not in git). There are 38 candidates (4 heads + 17 weights 0.10-0.90 step 0.05 x mean/logmean), not "about 70" and not step 0.1. "Up from 83.6%" is an unmatched comparison; the matched baseline is the r3d_18 probe on the same seed-0 grouped split, 80.7% test (runs.csv). Add: split 1 only, one training seed, bf16 features, and the CI covers test sampling, not selection. Add McNemar vs V-JEPA 2 linear (89.0) on the same 3,783 clips.
3. reports/embedding-layers-and-grouper.md:65-79: the per-arm "95% CI" are 5-seed t intervals with a fixed test set; call them seed intervals. "Final models score about the same": random-arm test is +1.7 pts paired (-1.2, +4.7, 0, +4.0, +0.9) because the grouped train drops about 180 whole groups; say so. Seed-to-seed test-prediction agreement is only 0.71-0.81 (my pairwise check), so part of the grouped SD is probe instability, not "fewer groups".
4. scripts/study_grouper_leakage.py has no build_parser() and no GUI entry ("nothing CLI-only" rule). After the merge, add it to G2's Evaluate & Benchmarks page and test_gui_coverage, or record an exemption.
Semantic merge: no conflict found. C1's infer._run_timeline passes args.added_layers/embed_size, which are now recorded (good). G2's Opt adds a trailing `repeat` field (the new Opts are compatible). build_video_model is untouched on video-analysis. split check_repeated_videos is a no-op here (one clip per file). Run test_gui_coverage + test_infer* on the merge result.
Nice: after the fallback HubVideoModel.added_layers stays 2 while fc1 is None (repro), so record the effective layout. On hub+LoRA without --lora_rank, embed_size is now both the rank and the embedding width (hub_backbones.py:257). The --trainable_params budget on frozen hub models now resizes fc1 (train.py:90-96). Measure bf16 vs fp32 features (cosine, probe accuracy) on about 500 clips, and record `precision` in the probe provenance. Say whether UCF101 sources could be in the V-JEPA 2 (YT-1B/K710) or SigLIP (WebLI) pretraining (not audited). Run splits 2 and 3 for the standard 3-split mean.

### V-067 · ML Critic · 2026-11-13 · re V1c/V1d plan (docs/video-plan/V1cd-plan.md, branch video/V1cd-segment-ask from c5bff65)
Verdict: build after plan changes. Blockers: (1) SAM 2 must run in streaming mode (init without video, inference_state_device=cpu, per-frame processor + model(session, frame_idx, frame)); passing video= preprocesses every frame to 1024^2 fp32 at once (>3.8 GB / 300 frames). (2) Qwen3VL video processor resamples our frames (do_sample_frames defaults True; 16 -> 4 frames, wrong timestamps): pass do_sample_frames=False + video_metadata with absolute indices. Should-fix: drop --max_side (SAM always 1024^2); forward-only propagation (backward breaks under pruning); post_process_masks to original size; session<->video frame index mapping with stride recorded; --point X Y L, box first with clear_old_inputs, NMS on detector seeds; present = object_score_logits>0 and area>=min_area_px, count wording "prompted objects visible, not a scene count"; Qwen temporal_patch_size=2 -> sample K positions x 2 adjacent frames, timestamps from the processor only; explicit size/cap_pixels_per_frame, record video_grid_thw; enable_thinking=False, do_sample=False, "no final answer" without EOS, call it greedy; memory gate before load + per-process fraction, keep an over-budget 2B answer with a warning, fallback after OOM in a clean state; F-013 wording (how-many -> Track, sampling density, "frames the model saw", kind=model_output); timestamps from CAP_PROP_POS_MSEC; CPU tests of the real adapters (default Qwen3VLVideoProcessor, tiny random Sam2VideoModel parity); asserting smoke scripts; lazy torch imports + no-torch test entries; points text field; transformers version + snapshot hash in args. Cuts: backward propagation, SAM --max_side, right-click negatives, Browse model choice, overlay on unsampled frames, separate thumbnail textures. All folded into the plan's "Changes from the ML Critic" section.

### V-068 · ML Critic · 2026-11-13 · re video/V1cd-segment-ask (3691be8..4a94b29) code review
Verdict: merge after fixes; no blocker. API use matches transformers 5.16 (SAM 2 streaming, prompt order, pruning window; Qwen3VL kwargs, enable_thinking, <t seconds> format). All 19 V-067 items implemented. Approved test change is exactly as approved; no other test weakened.
Should-fix: (1) spatial/ask.py:388-393 OOM fallback calls release()/empty_cache inside except while the traceback still holds the 2B model (scratch repro: alive=True) -> release after leaving except or fresh process; test that the fake model is collected before precheck. (2) spatial/ask.py:317 from_pretrained(...).to(device) stages 4.6 GB in system RAM -> device_map; precheck ignores system RAM. (3) desktop/analyse_page.py:579-600 point picking reads the frame index while the overlay plays (overlay frame k = prompt_frame + k*step) -> switch to original or refuse; test. (4) smoke_segment checks IoU on the conditioning frame only -> IoU at frames 30/90/150 and presence >=95%. (5) smoke_ask answer not time-dependent -> colour changes at 5 s, ask about the end; add a forced-fallback smoke.
Notes: (6) QwenAnswerer.answer/precheck untested on CPU -> stub processor/model for EOS + prompt_len slicing. (7) --frame_tokens below ~134 silently floored -> validate or record effective tokens. (8) ask.py:138 trusts container frame count (traceback instead of parser.error); full-res frames held (64x4K ~1.6 GB) -> downscale on read. (9) Segment times idx/fps vs Ask CAP_PROP_POS_MSEC. (10) no-detection run records segmenter "fake" and page shows the SAM line -> "not run". (11) README "stays flat" ahead of evidence; model_snapshot reads refs/main, not necessarily the loaded snapshot.

### V-069 · ML Critic · 2026-11-15 · re video/merge-ME-SA (V-066 fix round 1124d56..a6974e7 + conflict at 6a38afd): VERDICT merge after fixes (wording only)
Checked: V-066 #1-#4 all done (head layout printed, param counts 27,002 / 1,126,101; scripts committed, 38 candidates, McNemar counts match final_report.json; 3-split mean (0.92308+0.92742+0.93290)/3 = 92.78 %, splits 2/3 leak-free, label maps equal; seed intervals renamed, +12.69 (8.34-17.04) recomputed; study_grouper_leakage on the G2 page + GUI coverage). test_gui_coverage conflict is a clean union. No test weakened beyond the approved ones.
Must-fix (wording): (1) reliability README "runs low on new actors" -> val reused for epoch selection and error-model fit; (2) abstention check used clip-pooled error, rule guarantees group-weighted risk; one partition only -> report group-weighted, ideally all 35 3/4 actor partitions; (3) "best single head" -> strongest on test (SigLIP linear best on val, 184 vs 23); (4) "matched baseline" matches split only (attentive 10 ep vs linear 20 ep); (5) val-test gap partly actor shift; 3-split mean caveats.
Nice: group-level paired bootstrap next to McNemar; +1.7 random-arm gain not significant; R1.md vjepa2 command needs --added_layers 1; record effective added_layers/embed_size; df-analyze export uses retrained 2-layer probes.
Coordinator, a92376b: must-fix 1-5 done. (2) run: group-weighted check error 0.55 % / 3.9 % / 0.91 % (r3d 5 %, r3d 10 %, ensemble 5 %); all 35 partitions: 0 fitted rules over target (r3d 5 %: 18 fitted/17 refused, worst 1.5 %; r3d 10 %: 35/0, worst 5.0 %; ensemble 5 %: 30/5, worst 2.6 %; ensemble 2 %: all refused). R1.md command fixed. Other nice-to-haves open.

### V-070 · ML Critic · 2026-11-16 · re video/F1-text-search (525d702..339b2c4): VERDICT merge after fixes
Ran (CPU): test_video_search + test_desktop_search + test_gui_coverage: 85 passed. Required: (1) a SigLIP feature cache stores the patch-token mean (feature_backbones.py:240/254, hub_backbones.py:178), the index and text tower use the pooled head output; same 1152-d, so nothing warned (tiny repro cos -0.05) -> --from_feature_cache unusable; (2) README "same embeddings (tested)" false (test compared pooled with pooled); (3) eval_ucf101_zero_shot.py built its index from that cache -> do not run until fixed; (4) cache sample timing used 1/sample_fps (UCF cache 2.56 s apart), snippet_start_sec and weights_revision ignored; (5) CLI templates check used any() (GUI all()); (6) thumbnail cleanup stopped at the first missing tag -> later textures leak, picture lost on re-render. Wording: match_prob is approximate (smoothed / mean-embedding cosine); the whole-index median makes results depend on unrelated videos; "a second per minute" unmeasured; _show_moment docstring vs start_sec; smoke docstring gates B and C only. Eval: report mean-embedding retrieval too (max favours long clips), CIs for top-5 and mAP, WebLI overlap note, never tabulate against the supervised probes. Nice: --from_feature_cache alone loads SigLIP; duration overestimated by one period; ms seek can land on keyframes; failed entries never pruned; reused results folder shows old labels.
Builder, F1 fix round: (1)-(4) the cache import is removed (CLI flag, GUI option, core function, its tests, README) rather than kept wrong; PROGRESS notes a pooled-SigLIP cache mode for later. (5) all() + test case; also --sample_fps vs an existing index refused before the model loads (test). (6) created tags tracked and deleted; new test reproduces the lost picture. Wording fixed everywhere listed. Eval rewritten: index built with build_index from the test videos, best-sample and mean-embedding mAP, group-bootstrap CIs (1,000 draws) for top-1/top-5/both mAPs, WebLI caveat, protocol string; not run yet (GPU busy).

### V-071 · ML Critic · 2026-11-16 · re video/F2-labelling (e4f01e3..3f9b8e0): VERDICT merge after fixes
Ran (CPU): F2 tests 30 passed; repro files in the session scratchpad (f2/). Trained dummy_video3d on an exported list with --raw-data: group split 6/2/4 clips, start/end honoured. Required: (1) GUI/README command lacked --raw-data (SystemExit 2); (2) numeric ids (0001) read as ints -> 0 proposals, "needs at least one ground-truth segment"; (3) _unique_ids order-dependent and colliding (clip, clip, clip_1); (4) import_timeline raised mid-import on an end past the OpenCV length, leaving partial state that autosave wrote; (5) opening project B kept A's export folder and label; (6) failed autosave unreported; (7) ground truth on the training videos inflates mAP -> warn or held-out flag; (8) weak id test, missing tests. Nice: per-video group/session (N1), fully-labelled flag and gaps as Background, window-length cutting (N2), export record with proposal share (N3), 1/fps tolerance, VFR times (N4), relative paths, load-time checks, 64-bit fields, _key caching (N5).
Builder, 28be712: (1)-(8) done; N1 done (group + held out per video). Tests: test_labelling 30, test_desktop_label 12; with timeline/localisation suites 138 passed. Open: N2-N5.

### V-072 · ML Critic · 2026-11-16 · re video/F4-batch-export (fix round to a0ae3b3): VERDICT merge
Re-check of the 5 required fixes: all confirmed. Cuts by presentation time on variable-frame-rate files are frame-exact; a used output folder is refused (--overwrite replaces it); summary_by_video lists every video analysed (3/3, with a labelled column for label projects); label folders are safe and distinct (Unicode kept, reserved/dot names avoided, case-insensitive). Open nice-to-haves: codec choice, max_clips sampling, provenance per clip.

### V-073 · ML Critic · 2026-11-16 · re video/F3-explain (2cfaad2): VERDICT merge after fixes
Must-fix: (1) frozen hub encoders (vjepa2/videomae) crash, x.grad None, since token_grid runs under no_grad; explain ran before predictions.csv was written; (2) "last registered conv" picks LoRA lora_B, resnet downsample, depthwise/attention-pool convs; (3) late fusion / single frame / two-stream get a false clip-wide map; (4) sanity check passes blank or anti-correlated maps, one seed, 0.5 not labelled heuristic; (5) most_important_frame over-claims when probability saturates; (6) explained class not tied to predicted_class; (7) cuDNN RNN backward in eval on GPU.
Builder, 990206a: (1) keep_input_gradients flag lets gradients through frozen hub encoders; explain failures are caught per video and in infer.py, predictions always written. (2) layer = last executed feature-map module after >=2 convs, excluding lora_/attn/pooling/grouped (layer4 for resnet, r3d, PEFT). (3) calls mapped to frames: late fusion frames 1 and T, single frame the middle one, early fusion one clip map, two-stream gradient x input. (4) 3 seeds, |r| >= 0.5 fails, blank -> inconclusive, threshold_note. (5) log-odds occlusion, None when no frame moves it. (6) target = predicted_class; agrees_with_single_clip recorded and warned. (7) cudnn disabled during backward. New when-and-where test (target vs distractor, frames 2-4) rejects time-reversed, frame-shuffled and intensity maps (checked). Tests: explain + analyse + coverage + hub e2e 286 passed; merged into E1: 299 passed.

### V-074 · ML Critic · 2026-11-16 · re video/E1-chapters (2cfaad2..726a485): VERDICT merge after fixes
Ran (CPU): test_chapters 15 passed; chapter GUI/coverage 11 passed; repros in D:/DeepTuneBenchmarks/pytest-tmp/e1crit-repro. Correct: VFR cut times, first/last-frame and 1-3 frame edges, no false cuts on static/drift/noise, synthetic dissolves found, a flash is a cut (documented). Must-fix: (1) auto threshold fitted on distances that include the cuts: 1 s shots, 14 cuts -> 9 found; at half straddling pairs it hits the 0.95 cap silently; (2) no refinement past 240 frames (sample_fps 0.2 at 60 fps: 3.1 s off, still called exact); (3) --min_chapter_sec nan accepted (CLI and app); (4) README over-claims ("hard cuts found well", talk.mp4 example: slides give 0 chapters; similar-colour shots missed); (5) label_share mutant survives (timeline covers every chapter). Should-fix: no-label timeline only in the log; relative-path timelines never match.
Builder, f2fd8fa: (1) threshold from the quieter half of the changes, near misses recorded and warned, distances.csv; (2) halving down to 240 frames then the exact scan, cuts_placed_after_halving recorded; (3) isfinite in CLI and app, blank settings use defaults; (4) wording: cuts between shots whose colours differ, synthetic tests only, slide changes / black-and-white / same-set angles named as likely misses, example renamed; (5) partial-timeline test. Should-fix: results lines for no labels and file-name match; match by file name when one video of the run has it. Nice: decode chunk 64 -> 16, Ask comment moved. Mutants (old threshold, no halving, share of labelled time) all caught by the new tests. Chapters + analyse + coverage: 276 passed.

### V-075 · ML Critic · 2026-11-16 08:00 · re bdb708d in video/merge-useful (222fded): VERDICT merge after fixes
- Required: `datasets/video_io.py:506-565,696-700` still counts packets as exact displayed frames and mixes seek timestamp indices with sequential display ordinals. The new tolerant gap handling hides this known decoder defect.
- Reproduced without torch/GPU: `VideoReader(.../GolfSwing/v_GolfSwing_g22_c03.avi, backend='pyav')` reports 348 exact frames; independent `av.open(...).decode(video=0)` gives 275. Request `np.linspace(0,347,16).astype(int)` with `clamp_to_end=True`, match pixel SHA256 against sequential decode: final requested indices `[254,277,300,323,347]` return display ordinals `[254,274,241,258,274]`. Thus a nominal forward clip goes backward (274 -> 241). Basketball reports 528 vs 482 too.
- Minimal fix: port only the displayed-frame metadata index and fallback-map clearing from existing commit `9da38fa` (real-benchmarks), plus its non-display-packet regression. Add coverage that phantom past-end requests all repeat the true last displayed frame, never a stale seek frame. Do not replace or weaken existing tests.
- Control: running the same GolfSwing check through `real-benchmarks` at 9da38fa reports 275/275; all 16 requested frames are pixel-equal to their display ordinals. Both repros printed `torch_imported False`; no pytest run in this review (low RAM, primary owns verification).
- Strict/tolerant API split in bdb708d is otherwise retained; its synthetic interior-loss test is useful but does not exercise the real packet/display mismatch. The fallback chooses the preceding retained requested frame, not necessarily the closest frame decoded internally; describe that limitation if this policy remains.
- Existing F1-F4/E1 review entries V-070..V-074 cover those branches; full integrated CPU suite is still required before merging. Do not claim the failed LoRA run or this substituted decode as a completed real-data gate.

### V-076 · ML Critic · 2026-11-16 · re uncommitted V-075 decoder fix in video/merge-useful: VERDICT merge after one fix
- V-075's packet/display index and mixed-fallback defects are fixed; metadata is 275/275 for GolfSwing and 482/482 for Basketball, and 16 valid samples per video match independent sequential pixels. Tolerant-policy wording now accurately says preceding returned frame, possibly another sample.
- The new `metadata_before_loss=True` regression passes when called directly; an in-memory mutant removing all four fallback `clear()` calls fails its output assertion. No source or existing test edited in this review.
- Required: `datasets/video_io.py:658,681-686` exits sparse decoding early when the next requested index is beyond the PTS index. The reseek branch breaks after the last in-range sample, then the outer loop rejects the past-end target; `add_tail()` returns that sample instead of the actual last frame.
- Synthetic repro (no torch): 390 index-coded frames, GOP 48, `get_frames([0,320,450], clamp_to_end=True)` returns `[0,320,320]`; expected `[0,320,389]`. The warning falsely says only 321 frames are decodable.
- Real repro: Basketball `get_frames(np.linspace(0,527,16).astype(int), clamp_to_end=True)` returns display ordinals ending `[421,456,456,456]`, expected `[421,456,481,481]`. The 482-frame metadata and strict ordinary sampling remain correct; GolfSwing's phantom-tail case also passes.
- Fix: avoid the reseek break when the next target is outside the PTS index and keep decoding to EOF (or explicitly read the real tail). Add the synthetic sparse-past-end case, retaining strict-mode refusal, unsorted/repeated requests, and existing tests.
- Evidence: `.artifacts/critic-v076/recheck.py`, `result.json`, and `sparse-tail.mp4` in the main checkout; command `.venv/Scripts/python.exe .artifacts/critic-v076/recheck.py`. No pytest run, GPU, downloads, or torch import in this review. Full integrated CPU suite remains pending.

### V-077 · ML Critic · 2026-11-16 · re V-075/V-076 decoder fixes in video/merge-useful: VERDICT merge after full-suite gate
- Required decoder fixes are confirmed: decoded-display metadata, discarded partial seek maps before sequential retry, no reseek to a past-end target, and a sequential tail read when every target is past end. No remaining blocker found in the reviewed decoder diff.
- Re-ran `.venv/Scripts/python.exe .artifacts/critic-v076/recheck.py` against current MU: GolfSwing 275/275 and Basketball 482/482; all 16 normal samples per clip match independent sequential pixels. Both old packet-index requests now clamp pixel-exactly to the true final display frame (Basketball tail `[421,456,481,481]`). `result.json` updated with this successful recheck.
- Directly called all five new long-video tail regressions: mixed and entirely past-end requests, unsorted and repeated indices; each returns the expected frames and raises in strict mode. No existing test weakened.
- The `metadata_before_loss=True` regression still rejects the in-memory mutant removing the four fallback clear calls. No source mutation, torch import, GPU, download, or pytest run by this reviewer.
- Parent reports focused decoder pytest `44 passed, 3 skipped in 2.23s`; this entry independently verifies the real-video checks and direct regression calls, not that suite. Full integrated CPU suite remains mandatory before merging into `video-analysis`; its low-RAM deferral is appropriate.

### V-078 · ml-critic · 2026-11-25 06:34
Target: `video/P6-background-reliance` (bc2e529 vs c8b9793). Verdict: **merge after fixes**. Mask alignment is sound: my probes (hub V-JEPA/VideoMAE short-side+crop, SigLIP, PIL centre crop, frame cache cold+warm, frame_resize, start/end rows, dense sampling, two-stream 5-ch) all give per-frame IoU >= 0.96 vs the bright square; train/augment refused. Headline survives a video-cluster bootstrap (untrimmed03 ratio 2.12 [1.70, 2.51]; paired log(trained/random) 0.63 [0.29, 0.94]). P6 tests 43 passed (with gui_coverage).
Must-fix:
1. background.py:142-164 + study script: bootstrap treats rows as independent and calls them "videos" (20 clips of 10 videos; temporal: 17 pairs of 10 videos). Cluster-resample by `video`/`video_id`; rename counts to clips.
2. background.py:142 / config.py:1047: GUI shows a "95 % CI" at the default --explain_max 3. Simulated percentile-bootstrap coverage: n=3 72 %, n=5 82 %, n=10 86 %, n=20 92 %. Hide the CI below ~10 videos, or use a t-interval on log-ratio.
3. background.py:132 + README:1196: `background_reliance` = 1 - subject share is ~0.82-0.85 on the synthetic runs where the model is clearly on the blob (area 7-9 %, 7x7 Grad-CAM). It reads as "85 % background reliance". Drop it or rename (`saliency_outside_mask`) and add an area-normalised score, e.g. (share-area)/(1-area). `temporal_background_reliance` also points the opposite way (high = less reliance).
4. run.py:146: random baseline is one seed, re-chooses layer, fallback on; use the sanity maps (same layer, fallback=False, 3 seeds) and record their method. It is weak (Adebayo: random Grad-CAM ~ noise, ~1x). Add a centre-prior and a mask-permutation baseline: a centred Gaussian scores 2.25x on tests' square clips (random weights 0.95x) and will be high on UCF101 people.
5. background.py:126-138: frames the model never saw (single frame, late fusion: blank saliency) still count in the area share. With the subject absent on half the known frames the ratio doubles. Restrict `known` to seen frames.
Should-fix: tests cover only 2 transforms (add the probe cases); the e2e test (test_background_reliance.py:247) only checks `random_weights_ratio` is finite. study.json lacks timeline_dir/commit. Timeline skip_static windows get probability 0 and count as "not inside" without the model deciding. Union includes sub-min_area SAM masks. PROGRESS.md not updated.

### V-079 · ML Critic · 2026-11-25 · re video/H1-hardening (c8b9793..4b3be0c): VERDICT merge after fixes
Ran (CPU, -1): test_hardening + test_embedding_layers 97 passed; desktop_config, gui_pages, desktop_label, snippet_features, video_search, param_budget 431 passed; training_basics, timeline, labelling, desktop_timeline 185 passed, 2 skipped. No existing test touched (only tests/test_hardening.py added). desktop.config stays torch-free. Repros: scratchpad critic_item{1_budget,2,3,5}.py.
Must-fix:
1. trainers/video/train.py:205-207: frame model + PEFT + --trainable_params writes `effective_embed_size` 1000 while fc1 is the budget's rank (repro: fc1 [3], embed_size 3, effective 1000). Use args.embed_size after build_training_model (vision/train.py:149 already does this). Test: a frame-PEFT budget run gives effective_embed_size == fc1 width.
2. timeline.py:419-426 vs 445-452: the precheck compares labels as text, but the scorer compares raw values. A GT CSV with numeric labels (classes '0','1') passes the precheck and then scores mAP 0 for every class (text labels: 0.40). This is the silent zero item 2 was meant to stop. Read labels as str in score_segments (gt and prediction). Test: a numeric-label CSV gives mAP > 0.
3. labelling.py:414-426/448-457: an unreviewed model proposal inside a fully labelled video's gap is exported as Background (repro: 'chop' proposal at 4-6 s becomes Background 3-8 s). Keep pending proposals out of the gaps, or refuse the export and name them. Test: that repro.
4. desktop/config.py:144,262: with PEFT and a budget on a frame model, the GUI silently drops an embed_size the user typed (64). validate_config reports nothing. This is the silent override that item 3 removed from the CLI. Add a GUI issue when embed_size is not 1000 in that case, or disable the field. Test: RunConfig(embed_size=64, ...) gives an issue.
Should-fix:
(5) timeline.py:398: a GT with `video` and no `video-id` passes the precheck, then KeyErrors in score_segments:446 after every video has been scored.
(6) timeline.py:402-406: one bad row anywhere in the file (including videos that are not analysed), or a zero-length point annotation, refuses the whole run with the message "end before they start".
(7) labelling.py _mover: if only labels.json is copied elsewhere, every path is moved to files that do not exist while the originals do. GUI autosave then persists this. Move a path only when its original is missing.
Nice: a background label equal to an action label merges the two silently. abstention_fit.py:305, ensemble.py:204, infer.py:160 and analyse.py:295 still guess the head (equivalent today), so route them through recorded_head. feature_dataset.py:66 is still fingerprint-only. desktop/README:187 does not mention desktop-run-<tool>.json or the new Label controls. search_videos.py:212 clears old results before the new run succeeds. Item 4 is correct, including best_epoch None, where best_metric is None and selection starts clean.
