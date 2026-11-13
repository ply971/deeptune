"""Real-data check of the "not sure" rule (R2) on UCF101 split 1, with no retraining.

UCF101 puts every group into train, validation or test, so there are no unseen groups left for a calibration split. The
models never saw the test list, though, so it is split by actor: test actors g01-g03 calibrate the rule, g04-g07 check it.
No actor (person, scene, camera) is on both sides. The rule's unit is the group (class x actor), as in deeptune.py; groups
of one actor can still be correlated across classes, which the guarantee does not model.

Models: the frozen r3d_18 run (campaign03 job 1, 83.6 %) and the 92.3 % V-JEPA 2 + SigLIP ensemble (geometric mean,
weight 0.3, chosen on validation). Scores are uncalibrated max probabilities, as the rule uses at inference.

    python docs/video-plan/experiments/ucf101-reliability/abstention_on_test_actors.py OUT_DIR
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from evaluators.abstention import clopper_pearson, fit_abstention  # noqa: E402

RUN = Path(r'D:\DeepTuneBenchmarks\results\ucf101-campaign03\r3d18_frozen\split1\seed42\deeptune-20261104-exp1')
ENSEMBLE = Path(r'D:\DeepTuneBenchmarks\results\ucf101-accuracy01')
CALIBRATION_ACTORS = {'g01', 'g02', 'g03'}
TARGETS = {'r3d_18': (0.05, 0.10), 'vjepa2_siglip_ensemble': (0.02, 0.05)}
RNG = np.random.default_rng(0)


def r3d18():
    pred = pd.read_csv(next(RUN.glob('eval_output_*/predictions.csv'))).sort_values('sample_index')
    test = pd.read_parquet(next(RUN.glob('data_splits_*/test_split.parquet')))
    probs = np.load(next(RUN.glob('eval_output_*/probabilities.npy')))
    assert len(pred) == len(test) == len(probs)
    assert (probs.argmax(1) == pred['predicted_class'].to_numpy()).all()
    return probs.max(1), ~pred['correct'].to_numpy(bool), test['group'].astype(str).to_numpy()


def ensemble(weight=0.3):
    def load(name):
        df = pd.read_csv(ENSEMBLE / name / 'predictions.csv').sort_values('video_id').reset_index(drop=True)
        cols = sorted((c for c in df.columns if c.startswith('probability_')), key=lambda c: int(c.split('_')[1]))
        return df, df[cols].to_numpy(np.float64)
    a_df, a = load('vjepa-linear')
    b_df, b = load('siglip-linear')
    assert (a_df['video_id'] == b_df['video_id']).all()
    mix = np.exp(weight * np.log(np.clip(a, 1e-12, 1)) + (1 - weight) * np.log(np.clip(b, 1e-12, 1)))
    mix /= mix.sum(1, keepdims=True)
    y = a_df['target'].to_numpy(int)
    return mix.max(1), mix.argmax(1) != y, a_df['group'].astype(str).to_numpy()


def group_bootstrap(wrong, answered, groups, n=2000):
    """95 % interval of the selective error, resampling whole groups."""
    uniq, inv = np.unique(groups, return_inverse=True)
    err = np.bincount(inv, wrong & answered, minlength=len(uniq))
    ans = np.bincount(inv, answered, minlength=len(uniq))
    values = []
    for _ in range(n):
        pick = RNG.integers(0, len(uniq), len(uniq))
        if ans[pick].sum():
            values.append(err[pick].sum() / ans[pick].sum())
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, loader in (('r3d_18', r3d18), ('vjepa2_siglip_ensemble', ensemble)):
        score, wrong, groups = loader()
        actor = np.array([re.search(r'_(g\d+)$', g).group(1) for g in groups])
        calib = np.isin(actor, sorted(CALIBRATION_ACTORS))
        check = ~calib
        for target in TARGETS[name]:
            rule = fit_abstention(score[calib], wrong[calib], groups[calib], target_error=target, num_classes=101,
                                  split='calibration', provenance={'study': 'UCF101 split 1, test actors g01-g03'})
            rule.save(out / f'{name}_target{target:g}.json')
            answered = rule.answers(score[check])
            n_ans = int(answered.sum())
            k = int((wrong[check] & answered).sum())
            lo, hi = clopper_pearson(k, n_ans) if n_ans else (None, None)
            rows.append({
                'model': name, 'target_error': target, 'threshold': rule.threshold,
                'calibration_clips': int(calib.sum()), 'calibration_groups': int(len(np.unique(groups[calib]))),
                'check_clips': int(check.sum()), 'check_groups': int(len(np.unique(groups[check]))),
                'error_answering_all_check': float(wrong[check].mean()),
                'coverage_check': n_ans / int(check.sum()),
                'selective_error_check': (k / n_ans) if n_ans else None,
                'selective_error_ci95_clip_cp': [lo, hi],
                'selective_error_ci95_group_bootstrap': group_bootstrap(wrong[check], answered, groups[check]) if n_ans else None,
                'met_target_on_check': (k / n_ans) <= target if n_ans else None,
                'headline': rule.info['headline'],
            })
    (out / 'abstention_on_test_actors.json').write_text(json.dumps(rows, indent=2), encoding='utf-8')
    table = pd.DataFrame(rows).drop(columns=['headline'])
    table.to_csv(out / 'abstention_on_test_actors.csv', index=False)
    print(table.to_string())
    for r in rows:
        print(f"{r['model']} target {r['target_error']}: {r['headline']}")


if __name__ == '__main__':
    main(Path(sys.argv[1] if len(sys.argv) > 1 else r'D:\DeepTuneBenchmarks\results\ucf101-abstention-actors01'))
