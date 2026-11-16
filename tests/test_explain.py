"""F3: explanations of video predictions (explain/). The phase-6 assurance checks on CPU with tiny models:
temporal occlusion finds the frames a stub depends on; Grad-CAM of a small trained 3D CNN puts its mass on the
object it learned (well beyond uniform) and fails to agree with a randomised copy of itself; maps are in [0, 1]
with the clip's shape; rendering writes what it says; infer.py --explain works end to end."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from explain import render
from explain import video_saliency as vs


class FramesFourToSix(nn.Module):
    """Logits depend only on the brightness of frames 4-6 (indices 3-5)."""

    def forward(self, x):
        s = x[:, 3:6].mean(dim=(1, 2, 3, 4)) * 6
        return torch.stack([s, -s], 1)


class Tiny3D(nn.Module):
    def __init__(self, classes=2):
        super().__init__()
        self.body = nn.Sequential(nn.Conv3d(3, 8, 3, padding=1), nn.ReLU(), nn.Conv3d(8, 16, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(16, classes)

    def forward(self, x):
        return self.head(self.body(x.permute(0, 2, 1, 3, 4)).mean(dim=(2, 3, 4)))


class TinyPerFrame(nn.Module):
    """A 2D CNN on every frame, mean over time (the frame-pooling shape)."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 8, 3, padding=1), nn.ReLU())
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        b, t = x.shape[:2]
        f = self.body(x.flatten(0, 1)).mean(dim=(2, 3)).view(b, t, -1).mean(1)
        return self.head(f)


class PatchEmbedOnly(nn.Module):
    """A transformer-like model whose only convolution is a patch embedding."""

    def __init__(self):
        super().__init__()
        self.patch = nn.Conv2d(3, 8, 4, stride=4)
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        b, t = x.shape[:2]
        return self.head(self.patch(x.flatten(0, 1)).mean(dim=(2, 3)).view(b, t, -1).mean(1))


def square_clips(n, seed, T=8, size=32, side=8):
    """Class 1: a bright square somewhere in every frame (moving a little); class 0: noise only. Returns clips
    [n, T, 3, H, W], labels and the square masks [n, T, H, W]."""
    rng = np.random.default_rng(seed)
    clips = rng.normal(0, 0.3, (n, T, 3, size, size)).astype(np.float32)
    masks = np.zeros((n, T, size, size), bool)
    labels = rng.integers(0, 2, n)
    for i in np.flatnonzero(labels):
        x0, y0 = rng.integers(0, size - side - T, 2)
        for t in range(T):
            clips[i, t, :, y0:y0 + side, x0 + t:x0 + t + side] += 2.0
            masks[i, t, y0:y0 + side, x0 + t:x0 + t + side] = True
    return torch.from_numpy(clips), torch.from_numpy(labels), masks


@pytest.fixture(scope='module')
def trained():
    torch.manual_seed(0)
    model = Tiny3D()
    clips, labels, _ = square_clips(96, seed=1)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(60):
        for i in range(0, 96, 16):
            loss = nn.functional.cross_entropy(model(clips[i:i + 16]), labels[i:i + 16])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    test, test_labels, masks = square_clips(24, seed=2)
    with torch.no_grad():
        accuracy = (model(test).argmax(1) == test_labels).float().mean().item()
    return model, test, test_labels, masks, accuracy


def test_temporal_occlusion_finds_exactly_the_frames_the_stub_uses():
    clip = torch.zeros(10, 3, 8, 8)
    clip[3:6] = 1.0
    importance, target, p0 = vs.temporal_occlusion(FramesFourToSix(), clip, window=1)
    assert target == 0 and p0 > 0.99
    assert set(np.flatnonzero(importance > 1e-6)) == {3, 4, 5}  # frames 4-6
    assert np.allclose(importance[[0, 1, 2, 6, 7, 8, 9]], 0, atol=1e-7)
    wide, *_ = vs.temporal_occlusion(FramesFourToSix(), clip, window=2)
    assert wide.argmax() in (3, 4, 5) and np.allclose(wide[[0, 1, 8, 9]], 0, atol=1e-7)


def test_gradcam_of_a_trained_3d_cnn_sits_on_the_square_well_beyond_uniform(trained):
    model, test, labels, masks, accuracy = trained
    assert accuracy >= 0.9, f'the tiny model did not learn the task ({accuracy:.2f})'
    ratios = []
    for i in np.flatnonzero(labels.numpy() == 1):
        sal = vs.gradcam(model, test[i], target=1)
        assert sal.method == 'gradcam_3d' and sal.layer == 'body.2'
        ratios.append(vs.mass_inside(sal.saliency, masks[i])['ratio'])
    assert np.median(ratios) >= 2.0, ratios  # the phase-6 check: at least twice the square's share of the clip


def test_the_randomised_weights_check_passes_for_the_trained_model(trained):
    model, test, labels, _, _ = trained
    i = int(np.flatnonzero(labels.numpy() == 1)[0])
    sal = vs.gradcam(model, test[i], target=1)
    result = vs.sanity_check(model, test[i], sal, seed=3)
    assert result['passed'] and result['rank_correlation'] < vs.SANITY_MAX_RANK_CORRELATION
    same = vs.rank_correlation(sal.saliency, vs.gradcam(model, test[i], target=1).saliency)
    assert same == pytest.approx(1.0)  # and the method itself is deterministic


def test_randomised_copy_changes_every_weight_and_keeps_the_original(trained):
    model = trained[0]
    before = [p.detach().clone() for p in model.parameters()]
    other = vs.randomised_copy(model, seed=0)
    for p, q, b in zip(model.parameters(), other.parameters(), before):
        assert torch.equal(p, b) and not torch.equal(p, q)


@pytest.mark.parametrize('model, method', [(Tiny3D(), 'gradcam_3d'), (TinyPerFrame(), 'gradcam_2d_per_frame'),
                                           (PatchEmbedOnly(), 'gradient_x_input')])
def test_every_kind_of_model_gets_a_map_of_the_clips_shape_in_0_1(model, method):
    torch.manual_seed(0)
    clip = torch.randn(6, 3, 16, 20)
    sal = vs.gradcam(model, clip)
    assert sal.method == method and sal.saliency.shape == (6, 16, 20)
    assert sal.saliency.min() >= 0 and sal.saliency.max() == pytest.approx(1.0) and 0 <= sal.probability <= 1


def test_a_frozen_backbone_still_gets_a_gradcam_map():
    model = Tiny3D()
    for p in model.body.parameters():
        p.requires_grad_(False)
    sal = vs.gradcam(model, torch.randn(4, 3, 12, 12))
    assert sal.method == 'gradcam_3d' and sal.saliency.max() == pytest.approx(1.0)


def test_a_bad_target_is_refused():
    with pytest.raises(ValueError, match='not one of'):
        vs.gradcam(Tiny3D(), torch.randn(4, 3, 8, 8), target=5)


def test_rank_correlation_and_mass_inside_have_the_right_extremes():
    a = np.arange(20, dtype=float)
    assert vs.rank_correlation(a, a * 3) == pytest.approx(1.0)
    assert vs.rank_correlation(a, -a) == pytest.approx(-1.0)
    assert vs.rank_correlation(a, np.ones(20)) == 0.0
    mask = np.zeros((2, 4, 4), bool)
    mask[:, :2, :2] = True
    assert vs.mass_inside(mask.astype(float), mask)['ratio'] == pytest.approx(1 / mask.mean())  # the maximum
    assert vs.mass_inside(np.ones((2, 4, 4)), mask)['ratio'] == pytest.approx(1.0)  # uniform = area fraction
    assert vs.mass_inside((~mask).astype(float), mask)['mass_inside'] == 0.0  # background only


def test_rendering_writes_a_sheet_a_curve_and_a_video_of_the_right_length(tmp_path):
    import cv2
    clip = torch.randn(5, 3, 24, 32)
    frames = render.display_frames(clip)
    assert frames.shape == (5, 24, 32, 3) and frames.dtype == np.uint8 and frames.min() == 0 and frames.max() == 255
    over = render.overlay(frames, np.linspace(0, 1, 5 * 24 * 32).reshape(5, 24, 32))
    sheet = render.contact_sheet(over, columns=3, tile=64, labels=list('abcde'), path=tmp_path / 's.png')
    assert sheet.shape[1] == 3 * 64 and (tmp_path / 's.png').is_file()
    render.importance_plot(np.array([0.1, -0.05, 0.3, 0, 0]), list('12345'), tmp_path / 'c.png', 'x')
    assert cv2.imread(str(tmp_path / 'c.png')) is not None
    render.write_mp4(over, tmp_path / 'o.mp4', repeat=2)
    cap = cv2.VideoCapture(str(tmp_path / 'o.mp4'))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 10


# --- infer.py --explain end to end ------------------------------------------------------------------------------------
@pytest.fixture(scope='module')
def run_dir(tmp_path_factory):
    """A tiny dummy_video3d run on synthetic clips (the e2e pipeline's settings)."""
    from tests.test_video_pipeline_e2e import SMALL, _clips
    import desktop.config as config
    import embed.video.embed as embed_mod
    import evaluators.video.evaluate as eval_mod
    import inference.video as infer_mod
    import trainers.video.train as train_mod
    mp = pytest.MonkeyPatch()
    for module in (train_mod, eval_mod, embed_mod, infer_mod):
        mp.setattr(module, 'transformations', SMALL)
    mp.setattr(config, 'MODEL_VERSIONS_BY_MODALITY', {**config.MODEL_VERSIONS_BY_MODALITY,
                                                      'video': [*config.MODEL_VERSIONS_BY_MODALITY['video'], 'dummy_video3d']})
    root = tmp_path_factory.mktemp('explain_run')
    manifest = root / 'clips.csv'
    _clips(root).to_csv(manifest, index=False)
    import deeptune
    deeptune.main(['--modality', 'video', '--out', str(root / 'out'), '--model_version', 'dummy_video3d', '--num_epochs', '1',
                   '--batch_size', '4', '--num_frames', '4', '--added_layers', '1', '--embed_size', '16', '--fixed-seed',
                   '--df', str(manifest), '--raw-data'])
    yield next((root / 'out').glob('deeptune-*')), root
    mp.undo()


def test_infer_explain_writes_the_pictures_and_points_to_them_from_predictions(run_dir):
    import infer
    from tests.test_video_pipeline_e2e import SMALL
    import inference.video as infer_mod
    run, root = run_dir
    weights = next(run.rglob('model_weights.pth'))
    mp = pytest.MonkeyPatch()
    mp.setattr(infer_mod, 'transformations', SMALL)
    try:
        out = root / 'infer'
        assert infer.main(['--modality', 'video', '--checkpoint', str(weights), '--data', str(root / 'left_0.mp4'),
                           '--out', str(out), '--model_version', 'dummy_video3d', '--num_classes', '2',
                           '--added_layers', '1', '--embed_size', '16', '--num_frames', '4', '--explain',
                           '--explain_sanity']) == 0
    finally:
        mp.undo()
    predictions = pd.read_csv(out / 'predictions.csv')
    folder = out / predictions['explanation'][0]
    record = json.loads((folder / 'explanation.json').read_text(encoding='utf-8'))
    assert record['method'] == 'gradcam_3d' and record['frames'] == 4 and record['kind'] == 'model_output'
    assert len(record['temporal_occlusion']['drop_per_frame']) == 4
    assert sum(record['saliency_mass_per_frame']) == pytest.approx(1.0, abs=1e-3)
    assert set(record['sanity_check']) >= {'rank_correlation', 'passed', 'threshold'}
    for name in record['files'].values():
        assert (folder / name).is_file()
    assert record['explained_index'] == int(predictions['predicted_class'][0])


@pytest.mark.parametrize('extra, message', [
    (['--explain_max', '2'], 'only apply with --explain'),
    (['--explain', '--timeline'], 'without --timeline'),
    (['--explain', '--explain_max', '0'], 'at least 1'),
    (['--explain', '--mode', 'reg'], 'classification'),
])
def test_explain_flag_mistakes_stop_before_anything_loads(tmp_path, capsys, extra, message):
    import infer
    with pytest.raises(SystemExit) as exc:
        infer.main(['--modality', 'video', '--checkpoint', str(tmp_path / 'w.pth'), '--data', str(tmp_path),
                    '--out', str(tmp_path / 'o'), '--model_version', 'dummy_video3d', '--num_classes', '2', *extra])
    assert exc.value.code == 2 and message in capsys.readouterr().err
