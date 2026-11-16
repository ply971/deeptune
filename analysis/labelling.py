"""Label your own videos: time ranges with class names, saved as a project file, exported for training (feature F2).

A label project is one JSON file: the videos, the class names, and segments (video, start, end, label). A segment
is *confirmed* (you marked or accepted it) or *proposed* (a model suggested it: a timeline run's segments or a
search's moments). Only confirmed segments are exported:

- a training manifest (``videos, labels, start_sec, end_sec, group``) that ``deeptune.py --df ... --raw-data``
  reads with segment-level labels: every clip cut from one video shares that video's group (by default its name;
  give videos of one recording session the same group), so a video never lands in two splits
  (handlers/video_manifest.py checks this);
- ground truth (``video-id, t-start, t-end, label, video``) for the localisation report and ``infer.py --timeline
  --ground_truth``. Video ids are file stems, as the timeline names them; the ``video`` column holds the path, so
  the timeline matches its videos by path whatever their order. Videos marked *held out* go only to the ground
  truth, never to the training list, so a timeline scored on them is scored on videos the model never saw.

Confirmed segments of one video may not overlap (a moment with two labels cannot be one training clip); proposals
may, until you accept one. Torch-free, so the GUI uses it directly.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence

PROJECT_VERSION = 1
CONFIRMED, PROPOSED = 'confirmed', 'proposed'
MANIFEST_COLUMNS = ('videos', 'labels', 'start_sec', 'end_sec', 'group')
GROUND_TRUTH_COLUMNS = ('video-id', 't-start', 't-end', 'label', 'video')
SEGMENT_TABLE_COLUMNS = ('video-id', 't-start', 't-end', 'label', 'score')  # analysis.timeline's (torch-free copy)
EPS = 1e-6


def _key(path) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve()))


@dataclass
class Segment:
    video: str
    start_sec: float
    end_sec: float
    label: str
    status: str = CONFIRMED
    source: str = 'manual'
    score: Optional[float] = None

    @property
    def duration(self) -> float:
        return self.end_sec - self.start_sec

    def overlaps(self, other: 'Segment') -> bool:
        return (_key(self.video) == _key(other.video) and self.start_sec < other.end_sec - EPS
                and other.start_sec < self.end_sec - EPS)


@dataclass
class LabelProject:
    path: Optional[Path] = None
    videos: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    segments: list = field(default_factory=list)
    durations: dict = field(default_factory=dict)  # video key -> seconds, when known (checks segment ends)
    groups: dict = field(default_factory=dict)  # video key -> group set by the user (default: the video's id)
    held_out: list = field(default_factory=list)  # video keys kept for evaluation: ground truth only

    # --- files
    @classmethod
    def load(cls, path) -> 'LabelProject':
        path = Path(path)
        data = json.loads(path.read_text(encoding='utf-8'))
        if data.get('format_version') != PROJECT_VERSION:
            raise ValueError(f'{path}: label project format {data.get("format_version")} is not supported')
        project = cls(path=path, videos=list(data.get('videos', [])), labels=list(data.get('labels', [])),
                      durations=dict(data.get('durations', {})), groups=dict(data.get('groups', {})),
                      held_out=list(data.get('held_out', [])))
        project.segments = [Segment(**s) for s in data.get('segments', [])]
        return project

    @classmethod
    def open_or_create(cls, path) -> 'LabelProject':
        path = Path(path)
        return cls.load(path) if path.is_file() else cls(path=path)

    def save(self, path=None) -> Path:
        path = Path(path or self.path)
        if path is None:
            raise ValueError('no project file chosen')
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {'format_version': PROJECT_VERSION, 'videos': self.videos, 'labels': self.labels,
                'durations': self.durations, 'groups': self.groups, 'held_out': self.held_out,
                'segments': [asdict(s) for s in self.sorted_segments()]}
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
        tmp.replace(path)
        return path

    # --- videos and labels
    def add_videos(self, paths: Iterable, duration_of=None) -> int:
        """Add video files (absolute paths, no duplicates). ``duration_of(path)`` records each one's length."""
        known = {_key(v) for v in self.videos}
        added = 0
        for p in paths:
            p = Path(p).expanduser().resolve()
            if not p.is_file():
                raise ValueError(f'not a file: {p}')
            if _key(p) in known:
                continue
            self.videos.append(str(p))
            known.add(_key(p))
            if duration_of is not None:
                try:
                    d = float(duration_of(p))
                    if math.isfinite(d) and d > 0:
                        self.durations[_key(p)] = d
                except Exception:  # an unreadable length only means ends are not checked
                    pass
            added += 1
        return added

    def remove_video(self, path) -> int:
        """Remove a video and its segments; returns how many segments went with it."""
        k = _key(path)
        before = len(self.segments)
        self.segments = [s for s in self.segments if _key(s.video) != k]
        self.videos = [v for v in self.videos if _key(v) != k]
        self.durations.pop(k, None)
        self.groups.pop(k, None)
        self.held_out = [h for h in self.held_out if h != k]
        return before - len(self.segments)

    def set_group(self, video, group: Optional[str]) -> None:
        """Videos with the same group always land in the same split (e.g. one recording session). Blank: own group."""
        group = str(group or '').strip()
        if ',' in group:
            raise ValueError('a group cannot contain a comma')
        if group:
            self.groups[_key(video)] = group
        else:
            self.groups.pop(_key(video), None)

    def set_held_out(self, video, held: bool) -> None:
        k = _key(video)
        self.held_out = [h for h in self.held_out if h != k] + ([k] if held else [])

    def is_held_out(self, video) -> bool:
        return _key(video) in self.held_out

    def add_label(self, name: str) -> str:
        name = str(name).strip()
        if not name:
            raise ValueError('a label needs a name')
        if ',' in name or '\n' in name:
            raise ValueError('a label cannot contain a comma or a line break')
        if name not in self.labels:
            self.labels.append(name)
        return name

    def rename_label(self, old: str, new: str) -> int:
        new = self.add_label(new)
        changed = 0
        for s in self.segments:
            if s.label == old:
                s.label, changed = new, changed + 1
        if old != new and old in self.labels:
            self.labels.remove(old)
        return changed

    # --- segments
    def sorted_segments(self) -> list:
        order = {_key(v): i for i, v in enumerate(self.videos)}
        return sorted(self.segments, key=lambda s: (order.get(_key(s.video), len(order)), s.start_sec, s.end_sec,
                                                    s.status != CONFIRMED, s.label))

    def segments_of(self, video, status: Optional[str] = None) -> list:
        k = _key(video)
        return [s for s in self.sorted_segments() if _key(s.video) == k and (status is None or s.status == status)]

    def _check(self, seg: Segment, ignore: Optional[Segment] = None) -> None:
        if not (math.isfinite(seg.start_sec) and math.isfinite(seg.end_sec)):
            raise ValueError('start and end must be numbers')
        if seg.start_sec < 0:
            raise ValueError('a segment cannot start before 0 s')
        if seg.end_sec <= seg.start_sec + EPS:
            raise ValueError('a segment must end after it starts')
        d = self.durations.get(_key(seg.video))
        if d is not None and seg.end_sec > d + 0.05:
            raise ValueError(f'the segment ends at {seg.end_sec:.2f} s, after the video ({d:.2f} s)')
        if seg.status == CONFIRMED:
            for other in self.segments:
                if other is not ignore and other.status == CONFIRMED and seg.overlaps(other):
                    raise ValueError(f'it overlaps the {other.label!r} segment {other.start_sec:.2f}-{other.end_sec:.2f} s; '
                                     'confirmed segments of one video cannot overlap')

    def add_segment(self, video, start_sec: float, end_sec: float, label: str, status: str = CONFIRMED,
                    source: str = 'manual', score: Optional[float] = None) -> Segment:
        if status not in (CONFIRMED, PROPOSED):
            raise ValueError(f'unknown status {status!r}')
        if _key(video) not in {_key(v) for v in self.videos}:
            self.add_videos([video], duration_of=video_duration)
        seg = Segment(str(Path(video).expanduser().resolve()), round(float(start_sec), 3), round(float(end_sec), 3),
                      self.add_label(label), status, source, None if score is None else float(score))
        self._check(seg)
        self.segments.append(seg)
        return seg

    def remove_segment(self, seg: Segment) -> None:
        self.segments = [s for s in self.segments if s is not seg]

    def update_segment(self, seg: Segment, start_sec=None, end_sec=None, label=None) -> Segment:
        new = Segment(seg.video, round(float(seg.start_sec if start_sec is None else start_sec), 3),
                      round(float(seg.end_sec if end_sec is None else end_sec), 3),
                      self.add_label(seg.label if label is None else label), seg.status, seg.source, seg.score)
        self._check(new, ignore=seg)
        seg.start_sec, seg.end_sec, seg.label = new.start_sec, new.end_sec, new.label
        return seg

    def accept(self, seg: Segment) -> Segment:
        """A proposal becomes a confirmed segment (refused if it overlaps a confirmed one)."""
        trial = Segment(seg.video, seg.start_sec, seg.end_sec, seg.label, CONFIRMED, seg.source, seg.score)
        self._check(trial, ignore=seg)
        seg.status = CONFIRMED
        return seg

    def reject_proposals(self, video=None) -> int:
        before = len(self.segments)
        self.segments = [s for s in self.segments if s.status != PROPOSED or (video is not None and _key(s.video) != _key(video))]
        return before - len(self.segments)

    # --- model proposals
    def import_timeline(self, run_dir, min_score: float = 0.0, skip_labels: Sequence[str] = ()) -> tuple[int, int]:
        """A timeline run's segments (``infer.py --timeline``: segments.csv + timeline_run.json) become proposals.
        Returns (added, skipped): rows of missing videos or that fail the checks are skipped, not fatal."""
        import pandas as pd
        run_dir = Path(run_dir)
        record = json.loads((run_dir / 'timeline_run.json').read_text(encoding='utf-8'))
        paths = {str(v['video_id']): v['video'] for v in record.get('videos', [])}
        table = pd.read_csv(run_dir / 'segments.csv', dtype={'video-id': str})
        skip, rows = set(skip_labels), []
        for vid, start, end, label, score in table[list(SEGMENT_TABLE_COLUMNS)].itertuples(index=False, name=None):
            score = float(score)
            if score < min_score or str(label) in skip:
                continue
            rows.append((paths.get(str(vid)), float(start), float(end), str(label), score))
        return self._import(rows, f'timeline:{run_dir.name}')

    def import_search(self, results_dir, label: str, top_k: Optional[int] = None) -> tuple[int, int]:
        """A search's moments (search_videos.py: search_results.json) become proposals with ``label``.
        Returns (added, skipped)."""
        data = json.loads((Path(results_dir) / 'search_results.json').read_text(encoding='utf-8'))
        rows = [(m['path'], float(m['start_sec']), float(m['end_sec']), label, m.get('score'))
                for m in data.get('moments', [])[:top_k]]
        return self._import(rows, 'search')

    def _import(self, rows, source: str) -> tuple[int, int]:
        """All or nothing: the proposals are made and checked on a copy first, so a bad row never leaves half an
        import. Ends past a video's known length are cut to it (the timeline reads lengths another way)."""
        import copy
        trial = copy.deepcopy(self)
        added = skipped = 0
        for video, start, end, label, score in rows:
            if not video or not Path(video).is_file():
                skipped += 1
                continue
            if _key(video) not in {_key(v) for v in trial.videos}:
                trial.add_videos([video], duration_of=video_duration)
            d = trial.durations.get(_key(video))
            if d is not None:
                end = min(end, d)
            if trial._has_same(video, start, end, label):
                continue
            try:
                trial.add_segment(video, start, end, label, PROPOSED, source, score)
                added += 1
            except ValueError:
                skipped += 1
        self.videos, self.labels, self.segments = trial.videos, trial.labels, trial.segments
        self.durations = trial.durations
        return added, skipped

    def _has_same(self, video, start, end, label) -> bool:
        return any(_key(s.video) == _key(video) and abs(s.start_sec - float(start)) < 1e-3
                   and abs(s.end_sec - float(end)) < 1e-3 and s.label == label for s in self.segments)

    # --- summaries and exports
    def summary(self) -> dict:
        confirmed = [s for s in self.segments if s.status == CONFIRMED]
        per_label = {}
        for s in confirmed:
            entry = per_label.setdefault(s.label, {'segments': 0, 'seconds': 0.0, 'videos': set()})
            entry['segments'] += 1
            entry['seconds'] += s.duration
            entry['videos'].add(_key(s.video))
        return {'videos': len(self.videos), 'labelled_videos': len({_key(s.video) for s in confirmed}),
                'confirmed': len(confirmed), 'proposed': len(self.segments) - len(confirmed),
                'per_label': {k: {'segments': v['segments'], 'seconds': round(v['seconds'], 2), 'videos': len(v['videos'])}
                              for k, v in sorted(per_label.items())}}

    def training_warnings(self) -> list[str]:
        """What will make training or evaluation weak, in words (export still works)."""
        s = self.summary()
        warnings = []
        if len(s['per_label']) < 2:
            warnings.append('Training needs at least two labels with confirmed segments.')
        for label, v in s['per_label'].items():
            if v['videos'] < 3:
                warnings.append(f'{label!r} is in {v["videos"]} video(s): the split is by video, so it may be missing '
                                'from validation or test. Label it in more videos.')
        if s['proposed']:
            warnings.append(f'{s["proposed"]} proposed segment(s) are not exported until you accept them.')
        labelled = {_key(x.video) for x in self.segments if x.status == CONFIRMED}
        if not labelled & set(self.held_out):
            warnings.append('No labelled video is held out for evaluation: a timeline scored against this ground '
                            'truth is scored on the training videos, which overstates its mAP.')
        stems = [Path(v).stem.lower() for v in self.videos]
        repeated = sorted({Path(v).stem for v, s in zip(self.videos, stems) if stems.count(s) > 1})
        if repeated:
            warnings.append(f'Several videos are called {", ".join(repeated)}: their ids get a number '
                            '(ground_truth.csv also lists each path, which the timeline matches).')
        return warnings

    def video_ids(self) -> dict:
        """Id of each video as the timeline names it: its file stem, plus a number when the stem is taken."""
        from analysis.timeline import _unique_ids
        return dict(zip((_key(v) for v in self.videos), _unique_ids(self.videos)))

    def video_groups(self) -> dict:
        """Split group of each video: the one the user set, else the video's id."""
        ids = self.video_ids()
        return {k: self.groups.get(k, vid) for k, vid in ids.items()}

    def train_args(self, manifest) -> list:
        """The deeptune.py flags that train on an exported list (model flags come on top)."""
        return ['--modality', 'video', '--df', str(manifest), '--raw-data']

    def export_manifest(self, out_csv) -> Path:
        import pandas as pd
        groups = self.video_groups()
        rows = [{'videos': s.video, 'labels': s.label, 'start_sec': s.start_sec, 'end_sec': s.end_sec,
                 'group': groups[_key(s.video)]} for s in self.sorted_segments()
                if s.status == CONFIRMED and not self.is_held_out(s.video)]
        if not rows:
            raise ValueError('nothing to export: confirm or mark at least one segment in a video that is not held out')
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)).to_csv(out_csv, index=False)
        return out_csv

    def export_ground_truth(self, out_csv) -> Path:
        import pandas as pd
        ids = self.video_ids()
        evaluation = [s for s in self.sorted_segments() if s.status == CONFIRMED]
        if any(self.is_held_out(s.video) for s in evaluation):  # held-out videos only, when there are any
            evaluation = [s for s in evaluation if self.is_held_out(s.video)]
        rows = [{'video-id': ids[_key(s.video)], 't-start': s.start_sec, 't-end': s.end_sec, 'label': s.label,
                 'video': s.video} for s in evaluation]
        if not rows:
            raise ValueError('nothing to export: confirm or mark at least one segment')
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=list(GROUND_TRUTH_COLUMNS)).to_csv(out_csv, index=False)
        return out_csv


def video_duration(path) -> Optional[float]:
    """Length in seconds from the container (OpenCV, as the preview reads it), or None when it does not say."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    finally:
        capture.release()
    return count / fps if math.isfinite(fps) and fps > 0 and count > 0 else None
