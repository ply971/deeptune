"""``infer.py --explain``: explanations for the first videos of an inference run (feature F3).

The model and the clip come from the same code as the predictions (utils.build_video_model, the run's recorded
sampling through open_video_dataset), one clip per video; test-time crops are not used, so the explained
probability can differ a little from a prediction made with --test_crops / --test_clips. For each video,
``<out>/explanations/<n>_<name>/`` gets:

- ``saliency_sheet.png`` - each sampled frame with the Grad-CAM (or gradient x input) heatmap over it;
- ``frames_sheet.png`` - the same frames without it;
- ``overlay.mp4`` - the overlaid frames as a short video;
- ``temporal_importance.png`` and the numbers in ``explanation.json`` - the drop in the explained class's
  log-odds when each frame is hidden (temporal occlusion; the probability drop is recorded too);
- ``explanation.json`` - method, layer, the explained class (always the *predicted* class, also when the prediction
  averaged several clips or crops; ``agrees_with_single_clip`` says whether this one clip alone gives it too), per-frame
  importance and saliency mass, and with ``--explain_sanity`` the randomised-weights check (three draws).

A video that cannot be explained is skipped with a warning; its prediction is kept.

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


def clip_dataset(df: pd.DataFrame, model_version: str, num_frames: int, video_options):
    """One clip per row (``dataset[i][0]``), made exactly as predict_video makes them (without test-time clips or
    crops)."""
    from dataclasses import replace

    from datasets.video_datasets import native_video_transform, open_video_dataset
    from inference.video import transformations  # the very transform the predictions used
    options = replace(video_options, test_clips=1) if hasattr(video_options, 'test_clips') else video_options
    data = df.drop(columns=['labels']) if 'labels' in df.columns else df
    return open_video_dataset(data, transform=transformations, num_frames=num_frames,
                              clip_transform=native_video_transform(model_version), options=options, num_clips=1)


def clips_of(df: pd.DataFrame, model_version: str, num_frames: int, video_options):
    dataset = clip_dataset(df, model_version, num_frames, video_options)
    for i in range(len(dataset)):
        yield i, dataset[i][0]


def explain_clip(model, clip: torch.Tensor, out_dir: Path, class_names: dict, window: int = 1, sanity: bool = False,
                 title: str = '', device='cpu', target: Optional[int] = None,
                 prediction_confidence: Optional[float] = None) -> dict:
    """Explain ``target`` (the predicted class; the clip's own top class when None) on one clip."""
    clip = clip.to(device).float()
    if clip.dim() == 5:  # [N, T, C, H, W] from a multi-clip dataset: the first clip
        clip = clip[0]
    with torch.no_grad():
        single_top = int(model(clip.unsqueeze(0)).argmax(1)[0])
    target = single_top if target is None else int(target)
    sal = vs.gradcam(model, clip, target)
    occ = vs.temporal_occlusion(model, clip, target, window)
    importance = occ.importance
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
                           f'{title}: hiding a frame lowers the log-odds of {name} by' if title
                           else f'Hiding a frame lowers the log-odds of {name} by')
    record = {
        'kind': 'model_output', 'explained_class': name, 'explained_index': target,
        'probability': round(occ.probability, 4), 'prediction_confidence': prediction_confidence,
        'single_clip_class': class_names.get(single_top, str(single_top)),
        'agrees_with_single_clip': single_top == target,
        'method': sal.method, 'layer': sal.layer, 'notes': sal.notes,
        'frames': T, 'temporal_occlusion': {'window_frames': occ.window, 'fill': 'mean colour (0 after normalisation)',
                                            'unit': 'log-odds of the explained class',
                                            'drop_per_frame': [round(float(v), 4) for v in importance],
                                            'probability_drop_per_frame': [round(float(v), 4)
                                                                           for v in occ.probability_drop],
                                            'most_important_frame': occ.most_important_frame},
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
    predicted = predictions['predicted_class'].tolist() if 'predicted_class' in predictions else []
    confidence = predictions['confidence'].tolist() if 'confidence' in predictions else []
    dataset = clip_dataset(rows, model_version, num_frames, video_options)
    for i in range(len(rows)):
        source = rows['videos'].iloc[i]
        stem = Path(source).stem if isinstance(source, (str, Path)) else f'clip{i}'
        folder = out / 'explanations' / f'{i + 1:03d}_{"".join(c if c.isalnum() or c in "-_." else "_" for c in stem)[:40]}'
        try:  # one video that cannot be explained must not cost the predictions
            clip = dataset[i][0]  # a video that cannot be decoded fails here, alone
            record = explain_clip(model, clip, folder, names, window, sanity, title=stem, device=device,
                                  target=int(predicted[i]) if i < len(predicted) else None,
                                  prediction_confidence=float(confidence[i]) if i < len(confidence) else None)
        except Exception as exc:  # noqa: BLE001 - reported, the prediction stays
            log(f'WARNING: could not explain {stem}: {type(exc).__name__}: {exc}')
            continue
        column[i] = str(folder.relative_to(out)).replace('\\', '/')
        frame = record['temporal_occlusion']['most_important_frame']
        sanity_text = ''
        if sanity:
            check = record['sanity_check']
            sanity_text = f"; sanity check {check['status'].upper()} (max |rank correlation| {check['rank_correlation']})"
        log(f'Explained {stem}: {record["explained_class"]} ({record["probability"]:.2f}) by {record["method"]}; '
            + (f'most important frame {frame}' if frame else 'no single frame stands out') + sanity_text)
    predictions = predictions.copy()
    predictions['explanation'] = column[:len(predictions)]
    return predictions
