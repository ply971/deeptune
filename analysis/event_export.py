"""Batch export of events (feature F4): one table of what happens when across many videos, summaries per label and
per video, and one MP4 per event.

Events come from:
- a timeline run (``infer.py --timeline`` on a folder: ``segments.csv`` + ``timeline_run.json``): model output;
- a search result (``search_videos.py``: ``search_results.json``): model output, labelled with the query;
- a label project (the app's Label Videos page, ``analysis/labelling.py``): confirmed segments only, made by a person.

Clips are cut with OpenCV (frames decoded and written again as MP4 with the ``mp4v`` codec): no ffmpeg needed,
no sound, and frame-exact by frame index. Torch-free, so the GUI can read the results.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import pandas as pd

EVENT_COLUMNS = ('event', 'label', 'video', 'video_id', 'start_sec', 'end_sec', 'duration_sec', 'score', 'source',
                 'clip')
SOURCE_KINDS = ('timeline', 'search', 'labels')


@dataclass
class Events:
    table: pd.DataFrame
    kind: str  # one of SOURCE_KINDS
    note: str  # what the events are, in words
    durations: dict  # video path -> seconds, when known


def detect_source(path) -> str:
    path = Path(path)
    if path.is_dir() and (path / 'timeline_run.json').is_file() and (path / 'segments.csv').is_file():
        return 'timeline'
    if path.is_dir() and (path / 'search_results.json').is_file():
        return 'search'
    if path.is_file() and path.suffix.lower() == '.json':
        try:
            if 'segments' in json.loads(path.read_text(encoding='utf-8')):
                return 'labels'
        except (OSError, ValueError):
            pass
    raise ValueError(f'{path} is not a timeline run (segments.csv + timeline_run.json), a search result '
                     '(search_results.json) or a label project (.json)')


def load_events(source) -> Events:
    kind = detect_source(source)
    source = Path(source)
    rows, durations = [], {}
    if kind == 'timeline':
        record = json.loads((source / 'timeline_run.json').read_text(encoding='utf-8'))
        paths = {v['video_id']: v['video'] for v in record.get('videos', [])}
        durations = {v['video']: v.get('duration_sec') for v in record.get('videos', [])}
        table = pd.read_csv(source / 'segments.csv', dtype={'video-id': str})  # 0001.mp4 keeps its id
        for vid, start, end, label, score in table[['video-id', 't-start', 't-end', 'label', 'score']].itertuples(
                index=False, name=None):
            rows.append({'label': str(label), 'video': paths.get(str(vid), ''), 'video_id': str(vid),
                         'start_sec': float(start), 'end_sec': float(end), 'score': float(score)})
        note = 'model output: segments of a timeline run'
    elif kind == 'search':
        data = json.loads((source / 'search_results.json').read_text(encoding='utf-8'))
        query = data.get('query', {})
        label = str(query.get('text') or query.get('type') or 'match')
        for m in data.get('moments', []):
            rows.append({'label': label, 'video': m['path'], 'video_id': Path(m['path']).stem,
                         'start_sec': float(m['start_sec']), 'end_sec': float(m['end_sec']), 'score': m.get('score')})
        note = 'model output: moments of a search'
    else:
        from analysis.labelling import CONFIRMED, LabelProject
        project = LabelProject.load(source)
        ids = project.video_ids()
        from analysis.labelling import _key
        for s in project.sorted_segments():
            if s.status == CONFIRMED:
                rows.append({'label': s.label, 'video': s.video, 'video_id': ids[_key(s.video)], 'start_sec': s.start_sec,
                             'end_sec': s.end_sec, 'score': None})
        durations = {v: project.durations.get(_key(v)) for v in project.videos}
        note = 'your labels: confirmed segments of a label project'
    table = pd.DataFrame(rows, columns=['label', 'video', 'video_id', 'start_sec', 'end_sec', 'score'])
    table['duration_sec'] = (table['end_sec'] - table['start_sec']).round(3)
    table['source'] = kind
    return Events(table, kind, note, {k: v for k, v in durations.items() if v})


def filter_events(events: Events, labels: Sequence[str] = (), skip_labels: Sequence[str] = (),
                  min_score: Optional[float] = None, min_duration_sec: float = 0.0) -> Events:
    t = events.table
    if labels:
        t = t[t['label'].isin(set(labels))]
    if skip_labels:
        t = t[~t['label'].isin(set(skip_labels))]
    if min_score is not None:
        t = t[pd.to_numeric(t['score'], errors='coerce').fillna(-math.inf) >= min_score]
    if min_duration_sec > 0:
        t = t[t['duration_sec'] >= min_duration_sec - 1e-9]
    t = t.sort_values(['video', 'start_sec', 'end_sec', 'label'], kind='stable').reset_index(drop=True)
    t.insert(0, 'event', range(1, len(t) + 1))
    return Events(t, events.kind, events.note, events.durations)


def summary_by_label(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return pd.DataFrame(columns=['label', 'events', 'total_sec', 'mean_sec', 'videos', 'mean_score'])
    g = table.groupby('label', sort=True)
    out = pd.DataFrame({'events': g.size(), 'total_sec': g['duration_sec'].sum().round(2),
                        'mean_sec': g['duration_sec'].mean().round(2), 'videos': g['video'].nunique(),
                        'mean_score': pd.to_numeric(table['score'], errors='coerce').groupby(table['label']).mean().round(4)})
    return out.reset_index().sort_values('total_sec', ascending=False, kind='stable').reset_index(drop=True)


def summary_by_video(table: pd.DataFrame, durations: dict) -> pd.DataFrame:
    """Seconds of each label per video, and the share of the video they cover (when its length is known; events of
    different labels may overlap in a timeline, so shares can add up to more than 1)."""
    if table.empty:
        return pd.DataFrame(columns=['video', 'video_id', 'duration_sec', 'events'])
    pivot = table.pivot_table(index=['video', 'video_id'], columns='label', values='duration_sec', aggfunc='sum',
                              fill_value=0.0).round(2)
    pivot.columns = [f'sec_{c}' for c in pivot.columns]
    pivot = pivot.reset_index()
    pivot.insert(2, 'events', table.groupby(['video', 'video_id']).size().to_numpy())
    pivot.insert(2, 'duration_sec', [durations.get(v) for v in pivot['video']])
    for c in [c for c in pivot.columns if c.startswith('sec_')]:
        pivot[f'share_{c[4:]}'] = (pivot[c] / pd.to_numeric(pivot['duration_sec'], errors='coerce')).round(4)
    return pivot


def safe_name(text: str, limit: int = 40) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', str(text)).strip('_')[:limit] or 'event'


def cut_clip(video, start_sec: float, end_sec: float, out_path, pad_sec: float = 0.0, max_side: int = 0) -> dict:
    """Write frames [start - pad, end + pad) of ``video`` to ``out_path`` (MP4, mp4v). Frames are chosen by index
    (round(t * fps)), so the clip is frame-exact; the actual times are returned."""
    import cv2
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f'cannot open {video}')
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not (math.isfinite(fps) and fps > 0):
            raise ValueError(f'{video} does not say its frame rate')
        first = max(0, int(round((start_sec - pad_sec) * fps)))
        last = int(round((end_sec + pad_sec) * fps))  # exclusive
        if count > 0:
            last = min(last, count)
        if last <= first:
            raise ValueError(f'nothing to cut between {start_sec:.2f} and {end_sec:.2f} s')
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        writer, written = None, 0
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            for _ in range(last - first):
                ok, frame = capture.read()
                if not ok:
                    break
                if max_side and max(frame.shape[:2]) > max_side:
                    scale = max_side / max(frame.shape[:2])
                    frame = cv2.resize(frame, (max(2, round(frame.shape[1] * scale) // 2 * 2),
                                               max(2, round(frame.shape[0] * scale) // 2 * 2)),
                                       interpolation=cv2.INTER_AREA)
                if writer is None:
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                             (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError(f'cannot write {out_path}')
                writer.write(frame)
                written += 1
        finally:
            if writer is not None:
                writer.release()
        if written == 0:
            raise ValueError(f'no frames could be read from {start_sec:.2f} s')
        return {'frames': written, 'clip_start_sec': round(first / fps, 3), 'clip_end_sec': round((first + written) / fps, 3)}
    finally:
        capture.release()


def export_events(source, out_dir, labels: Sequence[str] = (), skip_labels: Sequence[str] = (),
                  min_score: Optional[float] = None, min_duration_sec: float = 0.0, clips: bool = False,
                  pad_sec: float = 0.0, max_clips: int = 200, max_side: int = 0,
                  log: Callable[[str], None] = print) -> dict:
    """Write ``events.csv``, ``summary_by_label.csv``, ``summary_by_video.csv``, ``export.json`` and, with
    ``clips``, ``clips/<label>/<event>_<video>_<start>-<end>.mp4`` for the first ``max_clips`` events."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events = filter_events(load_events(source), labels, skip_labels, min_score, min_duration_sec)
    table = events.table.copy()
    table['clip'] = ''
    record = {'kind': 'model_output' if events.kind != 'labels' else 'labels', 'what': events.note,
              'source': str(source), 'source_kind': events.kind,
              'filters': {'labels': list(labels), 'skip_labels': list(skip_labels), 'min_score': min_score,
                          'min_duration_sec': min_duration_sec},
              'events': int(len(table)), 'videos': int(table['video'].nunique()), 'clips': {}}
    if clips:
        made, failed, skipped = 0, [], max(0, len(table) - max_clips)
        for i, row in table.head(max_clips).iterrows():
            name = (f"{int(row['event']):04d}_{safe_name(Path(row['video']).stem)}_"
                    f"{row['start_sec']:.2f}-{row['end_sec']:.2f}.mp4")
            path = out_dir / 'clips' / safe_name(row['label']) / name
            try:
                if not Path(row['video']).is_file():
                    raise FileNotFoundError(f"video not found: {row['video']}")
                cut_clip(row['video'], row['start_sec'], row['end_sec'], path, pad_sec, max_side)
                table.at[i, 'clip'] = str(path.relative_to(out_dir)).replace('\\', '/')
                made += 1
            except (OSError, ValueError) as exc:
                failed.append({'event': int(row['event']), 'error': f'{type(exc).__name__}: {exc}'})
            if (made + len(failed)) % 25 == 0:
                log(f'{made + len(failed)}/{min(len(table), max_clips)} clips')
        record['clips'] = {'made': made, 'failed': failed, 'not_made_over_max_clips': skipped, 'pad_sec': pad_sec,
                           'max_side': max_side, 'codec': 'mp4v (OpenCV), no sound'}
    table = table[list(EVENT_COLUMNS)]
    table.to_csv(out_dir / 'events.csv', index=False)
    summary_by_label(table).to_csv(out_dir / 'summary_by_label.csv', index=False)
    summary_by_video(table, events.durations).to_csv(out_dir / 'summary_by_video.csv', index=False)
    (out_dir / 'export.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record
