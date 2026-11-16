"""Auto chapters: where a video's scene changes, one thumbnail per chapter, and a one-page summary sheet.

Measured, not a model: frames are sampled by presentation time (``sample_fps``), each is reduced to a colour
histogram (HSV, 16 x 4 x 4 bins) and consecutive samples are compared (Bhattacharyya distance, 0 = same colours,
1 = no colour in common). A change bigger than the threshold is a cut; it is then placed on the exact frame by
comparing every frame between the two samples. The automatic threshold is robust to the video's own level of change:
``max(THRESHOLD_FLOOR, median + 6 x 1.4826 x MAD)`` of the distances. Cuts closer than ``min_chapter_sec`` to a
stronger cut (or to the start or end) are dropped.

Hard cuts are found well; slow fades and dissolves spread their change over many samples and can be missed, and a
big change inside one scene (a light switched on, a flash) can count as a cut.

With a timeline run (``infer.py --timeline``) of the same video, each chapter also gets the class the model
predicted for most of its time (model output). Torch-free.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

THRESHOLD_FLOOR = 0.3
MAD_FACTOR = 6.0
ANALYSIS_WIDTH = 160  # frames are compared at this width: colour histograms do not need more
REFINE_MAX_FRAMES = 240  # a cut is placed on the exact frame when the samples around it are at most this far apart
_CHUNK = 64


@dataclass
class Chapter:
    chapter: int
    start_sec: float
    end_sec: float
    duration_sec: float
    start_frame: int
    cut_strength: Optional[float]  # the change that opened the chapter (None for the first)
    thumbnail: str = ''
    label: str = ''  # with a timeline run: the class predicted for most of the chapter (model output)
    label_share: Optional[float] = None


def _small(frame: np.ndarray) -> np.ndarray:
    import cv2
    h, w = frame.shape[:2]
    if w <= ANALYSIS_WIDTH:
        return frame
    return cv2.resize(frame, (ANALYSIS_WIDTH, max(1, round(h * ANALYSIS_WIDTH / w))), interpolation=cv2.INTER_AREA)


def colour_histogram(rgb: np.ndarray) -> np.ndarray:
    import cv2
    hsv = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256])
    return cv2.normalize(hist, hist).astype(np.float32)


def histogram_distance(a: np.ndarray, b: np.ndarray) -> float:
    import cv2
    return float(np.clip(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA), 0.0, 1.0))


def auto_threshold(distances: np.ndarray) -> float:
    d = np.asarray(distances, dtype=np.float64)
    if len(d) < 3:
        return THRESHOLD_FLOOR
    median = float(np.median(d))
    mad = float(np.median(np.abs(d - median))) * 1.4826
    return float(min(0.95, max(THRESHOLD_FLOOR, median + MAD_FACTOR * mad)))


def _histograms(reader, indices) -> list:
    out = []
    for i in range(0, len(indices), _CHUNK):
        out.extend(colour_histogram(_small(f)) for f in reader.get_frames(indices[i:i + _CHUNK]))
    return out


def find_cuts(reader, sample_fps: float = 2.0, threshold: Optional[float] = None,
              log: Callable[[str], None] = print) -> tuple:
    """(cuts [(frame index, strength)], threshold used, sampled distances). ``reader`` is a VideoReader."""
    meta = reader.metadata()
    times = reader.frame_times()
    count = len(times) if times is not None and len(times) else int(meta.frame_count or 0)
    duration = float(meta.duration or (count / meta.fps if meta.fps else 0.0))
    if count < 2 or duration <= 0:
        return [], threshold if threshold is not None else THRESHOLD_FLOOR, np.zeros(0)
    wanted = np.arange(0.0, duration, 1.0 / sample_fps)
    samples = sorted({reader.time_to_index(t) for t in wanted} | {count - 1})
    log(f'Comparing {len(samples)} frames ({sample_fps:g} per second) of {duration:.1f} s...')
    hists = _histograms(reader, samples)
    distances = np.array([histogram_distance(a, b) for a, b in zip(hists, hists[1:])])
    used = auto_threshold(distances) if threshold is None else float(threshold)
    cuts = []
    for k in np.flatnonzero(distances > used):
        a, b = samples[k], samples[k + 1]
        cut, strength = b, float(distances[k])
        if 1 < b - a <= REFINE_MAX_FRAMES:  # the exact frame: the biggest change between consecutive frames
            span = _histograms(reader, list(range(a, b + 1)))
            steps = [histogram_distance(x, y) for x, y in zip(span, span[1:])]
            j = int(np.argmax(steps))
            cut, strength = a + j + 1, max(strength, float(steps[j]))
        cuts.append((int(cut), round(strength, 4)))
    return cuts, used, distances


def keep_apart(cuts, time_of: Callable[[int], float], duration: float, min_chapter_sec: float) -> list:
    """Strongest cuts first; a cut closer than ``min_chapter_sec`` to a kept one, the start or the end is dropped."""
    kept = []
    for frame, strength in sorted(cuts, key=lambda c: (-c[1], c[0])):
        t = time_of(frame)
        if t < min_chapter_sec or duration - t < min_chapter_sec:
            continue
        if all(abs(t - time_of(f)) >= min_chapter_sec for f, _ in kept):
            kept.append((frame, strength))
    return sorted(kept)


def timeline_labels(run, video) -> list:
    """[(start, end, label)] of ``video`` in a timeline run, or [] when the run does not cover it."""
    from analysis.event_export import load_events
    events = load_events(run)
    if events.kind != 'timeline':
        raise ValueError(f'{run} is not a timeline run')
    target = Path(video).resolve()
    rows = events.table[[Path(v).resolve() == target if v else False for v in events.table['video']]]
    return [(float(r.start_sec), float(r.end_sec), str(r.label)) for r in rows.itertuples()]


def label_chapters(chapters, segments) -> None:
    for c in chapters:
        overlap = {}
        for start, end, label in segments:
            o = min(end, c.end_sec) - max(start, c.start_sec)
            if o > 0:
                overlap[label] = overlap.get(label, 0.0) + o
        if overlap and c.duration_sec > 0:
            label = max(sorted(overlap), key=overlap.get)
            c.label, c.label_share = label, round(min(1.0, overlap[label] / c.duration_sec), 3)


def _clock(seconds: float) -> str:
    seconds = int(round(seconds))
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}' if seconds >= 3600 else \
        f'{seconds // 60}:{seconds % 60:02d}'


def summary_sheet(thumbs, chapters, path, title: str, columns: int = 4, tile: int = 240) -> Path:
    """One image: a thumbnail per chapter with its number, time range and (when known) label."""
    import cv2
    rows = max(1, -(-len(thumbs) // columns))
    th = max(1, round(tile * thumbs[0].shape[0] / thumbs[0].shape[1])) if thumbs else tile * 9 // 16
    caption, head = 34, 30
    sheet = np.full((head + rows * (th + caption), columns * tile, 3), 255, np.uint8)

    def text(s, x, y, scale=0.45):
        s = s.encode('ascii', 'replace').decode('ascii')  # OpenCV's font is ASCII only
        cv2.putText(sheet, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 1, cv2.LINE_AA)
    text(title[:80], 6, 20, 0.55)
    for i, (thumb, c) in enumerate(zip(thumbs, chapters)):
        r, k = divmod(i, columns)
        y, x = head + r * (th + caption), k * tile
        sheet[y:y + th, x:x + tile] = cv2.resize(thumb, (tile, th), interpolation=cv2.INTER_AREA)
        text(f'{c.chapter}  {_clock(c.start_sec)}-{_clock(c.end_sec)}', x + 4, y + th + 14)
        if c.label:
            text(f'{c.label} ({c.label_share:.0%})', x + 4, y + th + 29, 0.4)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet[:, :, ::-1])
    return path


def find_chapters(video, out_dir, sample_fps: float = 2.0, threshold: Optional[float] = None,
                  min_chapter_sec: float = 2.0, timeline=None, log: Callable[[str], None] = print) -> dict:
    """Write ``chapters.csv``, ``chapters.json``, ``thumbnails/`` and ``summary_sheet.png`` to ``out_dir``."""
    import cv2
    import pandas as pd

    from datasets.video_io import VideoReader
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    segments = timeline_labels(timeline, video) if timeline else []
    if timeline and not segments:
        log(f'WARNING: the timeline run {timeline} has no segments of this video; chapters are not labelled.')
    with VideoReader(str(video), backend='pyav') as reader:
        meta = reader.metadata()
        times = reader.frame_times()
        count = len(times) if times is not None and len(times) else int(meta.frame_count or 0)
        duration = float(meta.duration or (count / meta.fps if meta.fps else 0.0))
        if count < 1 or duration <= 0:
            raise ValueError(f'{video} has no frames to read')

        def time_of(i: int) -> float:
            if times is not None and i < len(times):
                return float(times[i])
            return duration if i >= count else i / meta.fps
        cuts, used, distances = find_cuts(reader, sample_fps, threshold, log)
        kept = keep_apart(cuts, time_of, duration, min_chapter_sec)
        starts = [(0, None)] + kept
        chapters = []
        for n, (frame, strength) in enumerate(starts):
            end = time_of(starts[n + 1][0]) if n + 1 < len(starts) else duration
            begin = time_of(frame)
            chapters.append(Chapter(n + 1, round(begin, 3), round(end, 3), round(end - begin, 3), int(frame), strength))
        label_chapters(chapters, segments)
        middles = [min(count - 1, reader.time_to_index((c.start_sec + c.end_sec) / 2)) for c in chapters]
        thumbs = []
        for i in range(0, len(middles), _CHUNK):
            for frame in reader.get_frames(middles[i:i + _CHUNK]):
                h, w = frame.shape[:2]
                scale = min(1.0, 320 / max(h, w))
                thumbs.append(cv2.resize(frame, (max(1, round(w * scale)), max(1, round(h * scale))),
                                         interpolation=cv2.INTER_AREA) if scale < 1 else frame)
    (out_dir / 'thumbnails').mkdir(exist_ok=True)
    for c, thumb in zip(chapters, thumbs):
        c.thumbnail = f'thumbnails/chapter_{c.chapter:03d}.jpg'
        cv2.imwrite(str(out_dir / c.thumbnail), thumb[:, :, ::-1])
    summary_sheet(thumbs, chapters, out_dir / 'summary_sheet.png',
                  f'{Path(video).name}: {len(chapters)} chapter(s), {_clock(duration)}')
    pd.DataFrame([asdict(c) for c in chapters]).to_csv(out_dir / 'chapters.csv', index=False)
    record = {
        'kind': 'measured: colour change between frames, no model',
        'video': str(video), 'duration_sec': round(duration, 3), 'frames': count,
        'sample_fps': sample_fps, 'threshold': round(used, 4), 'threshold_auto': threshold is None,
        'min_chapter_sec': min_chapter_sec, 'cuts_found': len(cuts), 'cuts_kept': len(kept),
        'largest_change': round(float(distances.max()), 4) if len(distances) else None,
        'timeline': str(timeline) if timeline else None,
        'labels_kind': 'model_output' if segments else None,
        'chapters': [asdict(c) for c in chapters],
        'files': {'chapters': 'chapters.csv', 'summary_sheet': 'summary_sheet.png', 'thumbnails': 'thumbnails/'},
    }
    (out_dir / 'chapters.json').write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding='utf-8')
    log(f'{len(chapters)} chapter(s) ({len(kept)} cut(s) kept of {len(cuts)} found, threshold {used:.2f}).')
    return record
