"""Ask (V1d) smoke run with the REAL Qwen3.5 weights. Asserts; it does not just print.

Uses the local folder under DEEPTUNE_LOCAL_MODELS (default D:\\DeepTuneBenchmarks\\models\\Qwen3.5-2B / -0.8B) when it
is complete, else downloads from Hugging Face (Apache-2.0; about 4.6 GB for 2B, 1.8 GB for 0.8B). Not part of the
unit tests. Uses the GPU when present.

Without ``--video`` it renders a synthetic clip with a known answer (a large red square on a white background, 10 s)
and asks for its colour. Checks (V1cd-plan.md, V-067 item 16):

1. the expanded prompt carries the ``<t seconds>`` the processor should write: index / fps averaged over each frame
   pair, for exactly the frames sampled (so nothing was resampled);
2. generation ended on an end-of-sequence token (a final answer, not one cut off at the token limit);
3. the known answer: "red" is in the answer (synthetic clip, or ``--expect`` with ``--video``);
4. the records: ``"kind": "model_output"``, the label, the transformers version and the model snapshot hash.

Run from the repository root:
    python scripts/smoke_ask.py                                   # 2B on a GPU (0.8B if it does not fit)
    python scripts/smoke_ask.py --model Qwen3.5-0.8B
    python scripts/smoke_ask.py --video kitchen.mp4 --question "What is on the table?" --expect cup
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

QUESTION = 'What colour is the large square in these frames? Answer with one word.'


def synthetic_clip(path: Path, seconds: float = 10.0, fps: float = 10.0, size=(320, 240)) -> Path:
    w, h = size
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for f in range(int(seconds * fps)):
        img = np.full((h, w, 3), 255, np.uint8)
        x = 60 + (f % 20)  # a small drift, so frames differ
        cv2.rectangle(img, (x, 50), (x + 160, 190), (0, 0, 230), -1)  # BGR: red
        out.write(img)
    out.release()
    return path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--video', type=str, default=None, help='A real clip. Default: the synthetic red-square clip.')
    p.add_argument('--question', type=str, default=None, help=f'Default: "{QUESTION}"')
    p.add_argument('--expect', type=str, default=None, help='A word the answer must contain (default "red" on the '
                                                            'synthetic clip; no check on a real clip without it).')
    p.add_argument('--model', type=str, default=None, help='Qwen3.5-2B or Qwen3.5-0.8B (default: ask.py default).')
    p.add_argument('--num_frames', type=int, default=16)
    p.add_argument('--out', type=str, default=None, help='Output folder (default: a temporary folder).')
    args = p.parse_args(argv)

    import transformers
    import ask
    from spatial import ask as sask

    out = Path(args.out or tempfile.mkdtemp(prefix='smoke_ask_'))
    if args.video:
        video, expect = Path(args.video), args.expect
    else:
        video, expect = synthetic_clip(out / 'red_square.mp4'), args.expect or 'red'
    argv = ['--video', str(video), '--question', args.question or QUESTION, '--out', str(out / 'ask'),
            '--num_frames', str(args.num_frames)]
    if args.model:
        argv += ['--model', args.model]
    record = ask.main(argv)
    vdir = Path(record['out_dir'])
    print(f"[smoke_ask] model {record['model']} on {record['device']}; fallback used: {record['fallback_used']} "
          f"{record['fallback_reason']}")
    print(f"[smoke_ask] answer: {record['raw_answer']!r}; peak GPU {record['peak_gpu_gb']} GB; "
          f"grid {record['video_grid_thw']}, {record['video_tokens']} video tokens, {record['generated_tokens']} new")
    assert not record['error'], record['error']

    # 1. the processor's own timestamps, for exactly our frames
    indices = [f['frame'] for f in record['frames']]
    fps = record['sampling']['fps']
    expected = [round(t, 1) for t in sask.processor_timestamps(indices, fps)]
    got = record['prompt_timestamps_s']
    print(f'[smoke_ask] <t seconds> in the expanded prompt: {got}')
    assert len(got) == len(indices) // 2, f'{len(got)} timestamps for {len(indices)} frames: the processor resampled'
    assert np.allclose(got, expected, atol=0.051), f'prompt timestamps {got} != expected {expected}'
    grid_t = sum(t for t, _, _ in record['video_grid_thw'])
    assert grid_t == len(indices) // 2, f'grid T {grid_t} != {len(indices) // 2} frame pairs'

    # 2. a final answer
    assert record['final_answer'] is True, f"no final answer (generation did not end on EOS): {record['raw_answer']!r}"

    # 3. the known answer
    if expect:
        assert expect.lower() in record['answer'].lower(), f"expected {expect!r} in the answer {record['answer']!r}"

    # 4. the records
    saved = json.loads((vdir / 'answer.json').read_text(encoding='utf-8'))
    assert saved['kind'] == 'model_output' and saved['label'] == sask.LABEL
    assert (vdir / 'frames' / 'contact_sheet.jpg').is_file() and all((vdir / f['file']).is_file() for f in saved['frames'])
    args_saved = json.loads((vdir / 'ask_args.json').read_text(encoding='utf-8'))
    print(f"[smoke_ask] transformers {args_saved.get('transformers')}, model snapshot {args_saved.get('model_snapshot')}")
    assert args_saved.get('transformers') == transformers.__version__, 'ask_args.json has the wrong transformers version'
    assert args_saved.get('model_snapshot'), 'ask_args.json has no model snapshot hash'
    for warning in record['warnings']:
        print(f'[smoke_ask] warning: {warning}')
    print(f'[smoke_ask] outputs in {vdir}')
    print('SMOKE ASK PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
