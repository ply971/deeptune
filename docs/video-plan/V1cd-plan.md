# V1c Segment and V1d Ask: build plan (2026-11-13)

User priority 3 (after the supervisor requests and the overnight real-data queue). Branch `video/V1cd-segment-ask`
from `video-analysis` (c5bff65), worktree `.claude/wt/SA`. Fills the two "coming later" cards that V1a reserved on the
Analyse Video page (`desktop/analyse.py` RESERVED_ACTIONS). Models fixed by the accepted board items (PLAN.md, F-012,
F-013, F-014; download approved by the user 2026-10-30):

| Step | Model | Licence | Where the weights are |
|---|---|---|---|
| V1c Segment | `facebook/sam2.1-hiera-small` (`transformers.Sam2VideoModel`) | Apache-2.0 | HF cache (0.18 GB) |
| V1d Ask | `Qwen/Qwen3.5-2B` (`Qwen3_5ForConditionalGeneration`), fallback `Qwen/Qwen3.5-0.8B` | Apache-2.0 | `D:\DeepTuneBenchmarks\models\Qwen3.5-*` (C: has 10 GB free) |

## Rules that apply
- GUI never imports torch: both actions are new root scripts run as subprocesses (`segment.py`, `ask.py`), like `track.py`.
- Every CLI flag reachable from the GUI (`tests/test_gui_coverage.py`); flags recorded in an args JSON in the output folder.
- CPU-only tests with fake backends (no downloads in tests); real-model checks go in `scripts/smoke_segment.py` and
  `scripts/smoke_ask.py`, run once on a real video on the GPU (the real-data gate), never while the overnight queue runs.
- The page says which model produced each result. Ask's answer is labelled "model output, not a measured result".

## V1c `segment.py`
- Input: `--video`, `--out`, and the object to segment, given one of two ways:
  - `--point X Y [--label 1|0]` (repeatable; clicks in original-video pixels, positive or negative) and/or `--box x1 y1 x2 y2`,
    all on `--prompt_frame N` (default 0);
  - `--prompt TEXT` (repeatable): boxes from the existing zero-shot detectors (`spatial.detect.build_detector`, same
    `--detector`/thresholds as track.py) on the prompt frame, one SAM 2 object per box above threshold. Says how many
    objects it started from.
- Propagation: `Sam2VideoProcessor` + inference session, forward from the prompt frame (and backward if
  `--prompt_frame > 0`). Frames held on CPU (`video_storage_device=cpu`), inference in bf16/fp16 on CUDA, fp32 on CPU.
  Bounded memory for long videos: `--max_frames`, `--every_n_frames`, `--max_side` (resize before SAM), and the
  per-frame pruning of F-014 (keep the session's memory bank to its window; drop non-conditioning frames' cached outputs).
- Outputs (`--out/<video stem>/`): `masks.npz` (run-length or packed bits per object per processed frame),
  `mask_stats.csv` (frame, time_s, object_id, area_px, area_frac, present), `summary.json` (objects, frames where present,
  mean/max area, count of objects present per frame over time, model id, licence, prompt, timing, peak GPU memory),
  `overlay.mp4` with `--save_video` (coloured masks + ids, reusing `spatial.draw` colours), `segment_args.json`.
- Count over time = number of objects whose mask is non-empty on the frame (objects come from the prompts; SAM 2 does
  not find new objects later; the summary says so).
- Code: `spatial/segment.py` (session wrapper, a `Segmenter` interface with a `FakeSegmenter` for tests, RLE encode/decode,
  stats), `segment.py` CLI (parser, resolve, main(argv, segmenter=None) like track.py).

## V1d `ask.py`
- Input: `--video`, `--question`, `--out`, `--model` (hub id or local folder; GUI default = the D: folder when it exists),
  `--num_frames` (default 16), `--start_s/--end_s` (optional window), `--max_side` (default 448), `--max_new_tokens`
  (default 256), `--device`.
- Frames sampled evenly over the window (segment midpoints, like TSN), each with its timestamp; the prompt tells the model
  the timestamps and to answer from what is visible, saying when it cannot tell. Greedy decoding (deterministic).
  Thinking mode off.
- Memory gate (F-012/F-013): record peak GPU memory; if 2B goes OOM or peaks above `--max_gpu_gb` (default 5.5), retry
  once with the fallback model and say so in the result. Evidence frames saved as JPEG thumbnails.
- Outputs: `answer.json` (question, answer text, model id, licence, frames used with timestamps, sampling settings,
  peak memory, time, fallback used, the "model output, not a measured result" label), `frames/NN_tSSS.jpg`, `ask_args.json`.
- Code: `spatial/ask.py` (frame sampling, prompt building, `Answerer` interface with `FakeAnswerer`), `ask.py` CLI.

## GUI (desktop/analyse.py, analyse_page.py)
- Remove `segment` and `ask` from RESERVED_ACTIONS; add two cards using the existing `_begin` / `_poll_action` pattern.
- Segment card: prompt text box, or "Pick points on the frame" (click the preview to add positive points, right-click
  for negative; points converted from display to video pixels; frame slider sets the prompt frame), save-video checkbox,
  max frames / every n frames / max side. Result: overlay plays in the existing player; a text table of objects with
  frames present and mean area; path to mask_stats.csv.
- Ask card: question box, number of frames, optional window, model choice (2B / 0.8B / browse). Result: the answer with
  the label, model id, and the evidence thumbnails with timestamps (Dear PyGui textures, loaded by the page without torch).
- Command building, validation, result parsing in `desktop/analyse.py` (pure functions, tested without a window).

## Tests (CPU, no downloads)
- `tests/test_segment.py`: parser and validation (point/box/prompt combinations, out-of-frame points), RLE round trip,
  stats and counts from a FakeSegmenter on a synthetic 8-frame clip, every_n/max_frames bookkeeping, backward propagation
  ordering, outputs written and readable, args JSON round trip, prompt→boxes path with FakeDetector.
- `tests/test_ask.py`: frame sampling (counts, timestamps, window, short videos with fewer frames than asked), prompt
  contains timestamps and the question, fallback logic on a simulated OOM / over-budget peak, outputs and label present.
- `tests/test_desktop_analyse.py` (additive): command lines for both actions, validation messages, result parsing,
  display→video point mapping, reserved list no longer has them; the existing "no torch in the GUI" check covers the new
  modules.
- `tests/test_gui_coverage.py` (additive entries only).
- Real-data gate: `scripts/smoke_segment.py` and `scripts/smoke_ask.py` on one real clip on the GPU; results and peak
  memory recorded in PROGRESS.

## Risks
- SAM 2 memory on long videos: bounded by max_side, max_frames, frames on CPU, pruning; a 5-minute 1080p video must not
  freeze the laptop (the page warns and suggests a frames step).
- Qwen3.5-2B may exceed 5.5 GB at 16 frames: fallback to 0.8B, or fewer frames; recorded honestly.
- Transformers 5.16 API details of the SAM 2 video session (pinned in the smoke script).
- Click mapping errors (letterboxed preview): tested as a pure function.
- Ask answers can be wrong or invented: the label, the evidence frames, and greedy decoding; no accuracy claim.

## Changes from the ML Critic's pre-build review (V-067, 2026-11-13); these override the sections above
Paths below are in `.venv/Lib/site-packages/transformers/`.

Segment (V1c):
1. **Blocker: use streaming mode.** Passing `video=` preprocesses every frame to 1024² float32 at once, more than 3.8 GB for 300 frames.
   - Init the session with no video and `inference_state_device='cpu'`.
   - Per frame: `processor(images=frame)`, then `model(session, frame_idx=i, frame=px)`.
   - Pass `original_size` with the prompt frame.
2. **Drop `--max_side` for Segment.** The SAM processor always resizes to 1024², so it saves no memory. Memory limits are `--max_frames`, `--every_n_frames` and pruning.
3. **Forward propagation only.** Run from the prompt frame and say so in the summary; backward propagation is cut. Add a pruned-vs-unpruned parity test.
4. **Upscale masks.** Masks go through `processor.post_process_masks(..., original_sizes)` to the video resolution.
5. **Two frame numberings.** With `--every_n_frames`, session index and video frame index differ.
   - Map them both ways.
   - Reject a prompt frame that was not sampled.
   - Record the stride, and warn that a stride above 1 weakens tracking.
6. **Manual prompts.** `--point X Y L` (L = 1 positive / 0 negative, one flag per point), plus an optional `--box`.
   - All manual prompts together form one object.
   - When a box is given, it goes first with `clear_old_inputs=True`.
   - Text prompts: detector boxes are deduplicated by NMS, and each remaining box seeds one object.
7. **Present and count.** Present = `object_score_logits > 0` and area ≥ `--min_area_px`; store both.
   - The summary states: "number of prompted objects visible on the frame, not a count of objects in the scene".
   - It also states: objects come only from the prompt frame; identity can drift to a look-alike without notice; masks may overlap.
   - It also gives the stride and the frames segmented.

Ask (V1d):
8. **Blocker: no second resampling.** Call the processor with `do_sample_frames=False` and `video_metadata={fps, frames_indices (absolute), total_num_frames}`. Otherwise it resamples our frames down to as few as 4, with wrong timestamps.
9. **Sample frame pairs.** `temporal_patch_size=2` fuses consecutive frames, so sample K positions × 2 adjacent frames about 0.5 s apart.
   - Do not write timestamps into the prompt text; the processor inserts `<t seconds>` itself.
   - Store the processor's timestamps.
10. **Resolution comes from the processor.** Set `size`/`longest_edge` and `cap_pixels_per_frame` explicitly; `--max_side` is dropped for Ask too. Record `video_grid_thw` and the token count.
11. **Decoding.**
    - Pass `enable_thinking=False` and `do_sample=False` explicitly, and strip any `<think>` text.
    - If generation hits `max_new_tokens` without EOS, show "no final answer".
    - Call it greedy, not deterministic.
12. **Memory gate.**
    - Check free GPU memory before loading (`torch.cuda.mem_get_info`), and cap the process with `set_per_process_memory_fraction`, so Windows does not spill into shared RAM.
    - Keep a successful 2B answer even if its peak was above budget; warn instead.
    - The fallback runs only after OOM or a failed pre-check, with the model deleted and `empty_cache` first, or in a fresh process.
    - On CPU the default model is 0.8B, and 2B is refused unless forced.
13. **What the page says.**
    - "How many" questions are pointed to Track.
    - It shows the sampling density ("1 frame pair per X s").
    - It uses the wording "frames the model saw".
    - `answer.json` has `"kind": "model_output"`.
14. **Timestamps.** Take them from the decoded frame's `CAP_PROP_POS_MSEC`, not `idx/fps` (variable-frame-rate phone video).

Tests, GUI, records:
15. **CPU tests of the real adapters, no download.**
    - A default `Qwen3VLVideoProcessor()`: grid T = N/2, and timestamps match the given absolute indices.
    - A tiny random-config `Sam2VideoModel` running the real streaming session, if feasible: pruned vs unpruned parity, and per-frame state stays flat.
    - A synthetic clip with frame-index-coded colours: evidence frame ↔ timestamp ↔ index.
16. **Smoke scripts assert, not print.**
    - Segment: prompt-frame mask IoU with the box > 0.5; flat GPU peak at frame 30 vs 150; transformers version.
    - Ask: expanded prompt has the expected `<t seconds>`; generation ended on EOS; a known-answer question on a coloured synthetic clip.
17. **No torch in the GUI import path.** `segment.py`, `ask.py`, `spatial/segment.py` and `spatial/ask.py` import torch and transformers lazily, and they are added to the no-torch test.
18. **Points field.** An editable points text field (`x,y,±`) synced with clicks, so `--point` is a real GUI widget. A ± toggle replaces right-click.
19. **Records.** The transformers version and the model snapshot hash go into both args JSON files.

Cut for the deadline:
- backward propagation;
- `--max_side` for SAM;
- right-click negatives;
- a "Browse" model choice (2B / 0.8B only; the D: folder by default);
- overlay on frames that were not sampled;
- separate thumbnail textures (one contact-sheet image instead).

## Order
1. V1c CLI + tests, commit. 2. V1c GUI + tests, commit. 3. V1d CLI + tests, commit. 4. V1d GUI + tests, commit.
5. Docs (README, desktop README), full suite, smoke on the GPU when the coordinator says the GPU is free, PROGRESS.
