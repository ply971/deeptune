"""``infer.py --explain``: explanations for the first videos of an inference run (feature F3).

The model and the clip come from the same code as the predictions (utils.build_video_model, the run's recorded
sampling through open_video_dataset), one clip per video; test-time crops are not used, so the explained
probability can differ a little from a prediction made with --test_crops / --test_clips. For each video,
``<out>/explanations/<n>_<name>/`` gets:

- ``saliency_sheet.png`` - each sampled frame with the Grad-CAM (or gradient x input) heatmap over it;
- ``frames_sheet.png`` - the same frames without it;
- ``overlay.mp4`` - the overlaid frames as a short video;
- ``temporal_importance.png`` and the numbers in ``explanation.json`` - the drop in the explained class's
  probability when each frame is hidden (temporal occlusion);
- ``explanation.json`` - method, layer, explained class and its probability, per-frame importance and saliency
  mass, and with ``--explain_sanity`` the randomised-weights check.

These show what the model's output depends on; they are not proof that the model is right.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from explain import render
from explain import video_saliency as vs


def load_model(checkpoint, model_version, num_classes, added_layers, embed_size, freeze_backbone, mode, use_peft,
               pooling, lora_rank=None, device='cpu'):
    from utils import build_video_model
    model = build_video_model(model_version=model_version, num_classes=num_classes, added_layers=added_layers,
                              embed_size=embed_size, freeze_backbone=freeze_backbone, mode=mode, use_peft=use_peft,
                              pooling=pooling, lora_rank=lora_rank)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return model.to(device).eval()


def clips_of(df: pd.DataFrame, model_version: str, num_frames: int, video_options):
    """One clip per row, made exactly as predict_video makes them (without test-time clips or crops)."""
    from dataclasses import replace

    from datasets.video_datasets import native_video_transform, open_video_dataset
    from inference.video import transformations  # the very transform the predictions used
    options = replace(video_options, test_clips=1) if hasattr(video_options, 'test_clips') else video_options
    data = df.drop(columns=['labels']) if 'labels' in df.columns else df
    dataset = open_video_dataset(data, transform=transformations, num_frames=num_frames,
                                 clip_transform=native_video_transform(model_version), options=options, num_clips=1)
    for i in range(len(dataset)):
        yield i, dataset[i][0]


def explain_clip(model, clip: torch.Tensor, out_dir: Path, class_names: dict, window: int = 1, sanity: bool = False,
                 title: str = '', device='cpu') -> dict:
    clip = clip.to(device).float()
    if clip.dim() == 5:  # [N, T, C, H, W] from a multi-clip dataset: the first clip
        clip = clip[0]
    sal = vs.gradcam(model, clip)
    importance, target, p0 = vs.temporal_occlusion(model, clip, sal.target, window)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = render.display_frames(clip)
    T = len(frames)
    labels = [str(k + 1) for k in range(T)]
    overlaid = render.overlay(frames, sal.saliency)
    render.contact_sheet(overlaid, labels=labels, path=out_dir / 'saliency_sheet.png')
    render.contact_sheet(frames, labels=labels, path=out_dir / 'frames_sheet.png')
    render.write_mp4(overlaid, out_dir / 'overlay.mp4', fps=4.0, repeat=2)
    name = class_names.get(target, str(target))
    render.importance_plot(importance, labels, out_dir / 'temporal_importance.png',
                           f'{title}: hiding a frame lowers P({name}) by' if title else f'Hiding a frame lowers P({name}) by')
    record = {
        'kind': 'model_output', 'explained_class': name, 'explained_index': target,
        'probability': round(p0, 4), 'method': sal.method, 'layer': sal.layer, 'notes': sal.notes,
        'frames': T, 'temporal_occlusion': {'window_frames': max(1, min(window, T - 1)) if T > 1 else 1,
                                            'fill': 'mean colour (0 after normalisation)',
                                            'drop_per_frame': [round(float(v), 4) for v in importance],
                                            'most_important_frame': int(np.argmax(importance)) + 1},
        'saliency_mass_per_frame': [round(float(v), 4) for v in
                                    (sal.saliency.sum(axis=(1, 2)) / max(sal.saliency.sum(), 1e-12))],
        'files': {'saliency_sheet': 'saliency_sheet.png', 'frames_sheet': 'frames_sheet.png',
                  'overlay': 'overlay.mp4', 'temporal_importance': 'temporal_importance.png'},
    }
    if sanity:
        record['sanity_check'] = vs.sanity_check(model, clip, sal)
    (out_dir / 'explanation.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
    return record


def explain_predictions(df: pd.DataFrame, predictions: pd.DataFrame, out: Path, checkpoint, model_version,
                        num_classes, added_layers, embed_size, freeze_backbone, mode, use_peft, num_frames, pooling,
                        label_mapping: Optional[dict], video_options, lora_rank=None, max_videos: int = 3,
                        window: int = 1, sanity: bool = False, device='cpu', log=print) -> pd.DataFrame:
    """Explain the first ``max_videos`` rows; adds an ``explanation`` column (folder, relative to ``out``)."""
    if mode != 'cls':
        raise ValueError('--explain is for classification runs')
    model = load_model(checkpoint, model_version, num_classes, added_layers, embed_size, freeze_backbone, mode,
                       use_peft, pooling, lora_rank, device)
    names = {int(v): str(k) for k, v in (label_mapping or {}).items()}
    column = [''] * len(predictions)
    rows = df.head(max_videos).reset_index(drop=True)
    for i, clip in clips_of(rows, model_version, num_frames, video_options):
        source = rows['videos'].iloc[i]
        stem = Path(source).stem if isinstance(source, (str, Path)) else f'clip{i}'
        folder = out / 'explanations' / f'{i + 1:03d}_{"".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:40]}'
        record = explain_clip(model, clip, folder, names, window, sanity, title=stem, device=device)
        column[i] = str(folder.relative_to(out)).replace('\\', '/')
        log(f'Explained {stem}: {record["explained_class"]} ({record["probability"]:.2f}) by {record["method"]}; '
            f'most important frame {record["temporal_occlusion"]["most_important_frame"]}'
            + (f'; sanity check {"passed" if record["sanity_check"]["passed"] else "FAILED"} '
               f'(rank correlation {record["sanity_check"]["rank_correlation"]})' if sanity else ''))
    predictions = predictions.copy()
    predictions['explanation'] = column[:len(predictions)]
    return predictions
