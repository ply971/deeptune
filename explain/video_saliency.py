"""Where and when a video model looked (feature F3, a slim Phase 6).

- :func:`gradcam` - Grad-CAM (Selvaraju et al., ICCV 2017) on the model's last convolution:
  * a 3D convolution (r3d_18, mc3_18, r2plus1d_18, ...) gives a spatio-temporal map [T', h, w], upsampled
    to the clip's [T, H, W];
  * a 2D convolution run on every frame (frame pooling, CNN+RNN, temporal transformer, late fusion over a 2D
    backbone) gives one map per frame; when the frames were stacked into channels (early fusion), one map
    covers the clip.
  * Models whose only convolution is a patch embedding (ViT / Swin / VideoMAE / V-JEPA style transformers) and
    models with no convolution get gradient x input instead (Grad-CAM on a patch embedding says nothing about
    the decision). ``SaliencyMap.method`` says which was used.
- :func:`temporal_occlusion` - model-agnostic importance over time: a window of frames is replaced by a frame of
  the dataset's mean colour (0 after normalisation) and the drop in the target class's probability is measured.
  (Not the neighbouring frame: a run of similar important frames would then stand in for each other, and only the
  first of them would look important.)
- :func:`sanity_check` - the randomised-weights test (Adebayo et al., NeurIPS 2018): the same method on the same
  clip with every weight re-drawn should give a different map (low rank correlation); if it does not, the map
  shows the input, not what was learned.

Clips are ``[T, C, H, W]`` tensors as the run's own pipeline makes them (the model gets ``[1, T, C, H, W]``).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SANITY_MAX_RANK_CORRELATION = 0.5  # a map from random weights that agrees more than this fails the check


@dataclass
class SaliencyMap:
    saliency: np.ndarray  # [T, H, W] in [0, 1]
    method: str  # gradcam_3d | gradcam_2d_per_frame | gradcam_2d_clip | gradient_x_input
    layer: str
    target: int
    probability: float  # of the target class, on the unchanged clip
    notes: list = field(default_factory=list)


def _probabilities(model: nn.Module, clips: torch.Tensor) -> torch.Tensor:
    return torch.softmax(model(clips).float(), dim=1)


def convolutions(model: nn.Module) -> list:
    return [(name, m) for name, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Conv3d))]


def choose_layer(model: nn.Module) -> tuple[Optional[str], Optional[nn.Module]]:
    """The last convolution, unless it is the model's only one (a patch embedding): then None."""
    convs = convolutions(model)
    if len(convs) < 2:
        return None, None
    return convs[-1]


def _normalise(x: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(np.asarray(x, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.maximum(x, 0.0)
    top = float(x.max()) if x.size else 0.0
    return x / top if top > 0 else np.zeros_like(x)


def _target(probs: torch.Tensor, target: Optional[int]) -> int:
    t = int(probs[0].argmax()) if target is None else int(target)
    if not 0 <= t < probs.shape[1]:
        raise ValueError(f'target class {t} is not one of the model\'s {probs.shape[1]} classes')
    return t


def gradcam(model: nn.Module, clip: torch.Tensor, target: Optional[int] = None,
            layer: Optional[str] = None) -> SaliencyMap:
    """Grad-CAM for one clip ``[T, C, H, W]`` (see the module docstring for which form each model gets)."""
    model.eval()
    T, _, H, W = clip.shape
    name, module = (layer, dict(model.named_modules())[layer]) if layer else choose_layer(model)
    if module is None:
        return gradient_x_input(model, clip, target)
    store = {}

    def keep(_m, _i, out):
        if out.requires_grad:
            out.retain_grad()
        store['a'] = out
    handle = module.register_forward_hook(keep)
    try:
        x = clip.unsqueeze(0).detach().clone().requires_grad_(True)  # a frozen backbone still passes gradients
        with torch.enable_grad():
            logits = model(x)
            probs = torch.softmax(logits.float(), dim=1)
            t = _target(probs, target)
            model.zero_grad(set_to_none=True)
            logits[0, t].backward()
    finally:
        handle.remove()
    if 'a' not in store or store['a'].grad is None:
        return gradient_x_input(model, clip, target)
    a, g = store['a'].detach().float(), store['a'].grad.detach().float()
    notes = []
    if a.dim() == 5:  # [1, C, T', h, w]
        weights = g.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((weights * a).sum(1, keepdim=True))  # [1, 1, T', h, w]
        cam = F.interpolate(cam, size=(T, H, W), mode='trilinear', align_corners=False)[0, 0]
        method = 'gradcam_3d'
    elif a.dim() == 4 and a.shape[0] == T:  # each frame through a 2D backbone: [T, C, h, w]
        weights = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * a).sum(1, keepdim=True))  # [T, 1, h, w]
        cam = F.interpolate(cam, size=(H, W), mode='bilinear', align_corners=False)[:, 0]
        method = 'gradcam_2d_per_frame'
    elif a.dim() == 4:  # frames stacked into channels: one map for the clip
        weights = g.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * a).sum(1, keepdim=True))[:1]
        cam = F.interpolate(cam, size=(H, W), mode='bilinear', align_corners=False)[0, 0].expand(T, H, W)
        method = 'gradcam_2d_clip'
        notes.append('one map for the whole clip: this model sees its frames together in one 2D convolution')
    else:
        return gradient_x_input(model, clip, target)
    return SaliencyMap(_normalise(cam.cpu().numpy()), method, name, t, float(probs[0, t]), notes)


def gradient_x_input(model: nn.Module, clip: torch.Tensor, target: Optional[int] = None) -> SaliencyMap:
    """|gradient x input| summed over colour, lightly smoothed (3x3) so single pixels do not dominate."""
    model.eval()
    x = clip.unsqueeze(0).detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(x)
        probs = torch.softmax(logits.float(), dim=1)
        t = _target(probs, target)
        model.zero_grad(set_to_none=True)
        logits[0, t].backward()
    sal = (x.grad[0] * x[0]).abs().sum(1, keepdim=True).float()  # [T, 1, H, W]
    sal = F.avg_pool2d(sal, 3, stride=1, padding=1)[:, 0]
    return SaliencyMap(_normalise(sal.detach().cpu().numpy()), 'gradient_x_input', '(input)', t, float(probs[0, t]))


def temporal_occlusion(model: nn.Module, clip: torch.Tensor, target: Optional[int] = None, window: int = 1,
                       batch_size: int = 8) -> tuple[np.ndarray, int, float]:
    """Importance of each frame: the drop in the target class's probability when a window of ``window`` frames
    starting there is replaced by mean-colour frames (zeros of the normalised input), averaged over every window
    that covers the frame. Returns (importance [T], target, probability of the unchanged clip). Negative
    values mean hiding the frames made the model more sure."""
    model.eval()
    T = clip.shape[0]
    window = max(1, min(int(window), T - 1)) if T > 1 else 1
    with torch.no_grad():
        base = _probabilities(model, clip.unsqueeze(0))
        t = _target(base, target)
        p0 = float(base[0, t])
        starts = list(range(0, T - window + 1))
        drops = []
        for i in range(0, len(starts), batch_size):
            batch = []
            for s in starts[i:i + batch_size]:
                occluded = clip.clone()
                occluded[s:s + window] = 0.0
                batch.append(occluded)
            drops.extend((p0 - _probabilities(model, torch.stack(batch))[:, t]).cpu().tolist())
    importance, covered = np.zeros(T, np.float64), np.zeros(T, np.float64)
    for s, d in zip(starts, drops):
        importance[s:s + window] += d
        covered[s:s + window] += 1
    return (importance / np.maximum(covered, 1)).astype(np.float32), t, p0


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's rank correlation of two maps (ties get their mean rank)."""
    def ranks(x):
        x = np.asarray(x, dtype=np.float64).ravel()
        order = np.argsort(x, kind='stable')
        r = np.empty(len(x), np.float64)
        r[order] = np.arange(len(x))
        _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        sums = np.bincount(inverse, weights=r)
        return (sums / counts)[inverse]
    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def randomised_copy(model: nn.Module, seed: int = 0) -> nn.Module:
    """The same architecture with every weight drawn again (reset_parameters where a layer has it, else normal)."""
    torch.manual_seed(seed)
    other = copy.deepcopy(model)
    done = set()
    for module in other.modules():
        reset = getattr(module, 'reset_parameters', None)
        if callable(reset) and any(True for _ in module.parameters(recurse=False)):
            reset()
            done.update(id(p) for p in module.parameters(recurse=False))
    with torch.no_grad():
        for p in other.parameters():
            if id(p) not in done:
                p.normal_(0.0, 0.02)
    return other.eval()


def sanity_check(model: nn.Module, clip: torch.Tensor, explained: SaliencyMap,
                 method: Callable = None, seed: int = 0) -> dict:
    """Randomised-weights test for ``explained`` (made by ``method``, default :func:`gradcam`), same target."""
    method = method or gradcam
    random_map = method(randomised_copy(model, seed), clip, explained.target)
    r = rank_correlation(explained.saliency, random_map.saliency)
    return {'test': 'randomised weights (Adebayo et al. 2018)', 'rank_correlation': round(r, 4),
            'threshold': SANITY_MAX_RANK_CORRELATION, 'passed': bool(r < SANITY_MAX_RANK_CORRELATION),
            'method': explained.method, 'random_method': random_map.method}


def mass_inside(saliency: np.ndarray, mask: np.ndarray) -> dict:
    """Share of the saliency inside a mask, against the mask's share of the clip (1x = no better than uniform)."""
    saliency, mask = np.asarray(saliency, np.float64), np.asarray(mask, bool)
    total = saliency.sum()
    inside = float(saliency[mask].sum() / total) if total > 0 else 0.0
    area = float(mask.mean())
    return {'mass_inside': inside, 'area_fraction': area, 'ratio': inside / area if area > 0 else float('nan')}
