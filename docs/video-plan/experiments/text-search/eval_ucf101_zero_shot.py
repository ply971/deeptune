"""F1 on real data: zero-shot UCF101 labels and text-to-video retrieval with search_videos' own code, no training.

    python docs/video-plan/experiments/text-search/eval_ucf101_zero_shot.py \
        --cache D:/DeepTuneBenchmarks/cache/ucf101-split1-siglip-bf16 \
        --test_df D:/DeepTuneBenchmarks/manifests/ucf101/split1/test.parquet \
        --out D:/DeepTuneBenchmarks/results/f1-text-search-ucf101

What it measures, on the 3,783 split-1 test videos (the list the probes report on):
- zero-shot accuracy (top-1, top-5) of analysis.video_search.zero_shot_labels with the 101 class names, with a
  95 % bootstrap interval over the 707 actor-and-scene groups (videos of one group stay together);
- text-to-video retrieval: for each class, its prompt ranks every test video by its best sample's similarity
  (what a search's peak is); average precision per class, mean AP, precision at 10.
Chance: top-1 1/101; AP of a random ranking = the class's share of the test videos.

The prompt templates are the CLI defaults (analysis.video_search.DEFAULT_TEMPLATES), fixed before any result was
seen; none is chosen on these test videos. The index is built from the existing SigLIP feature cache
(--from_feature_cache path), so no video is decoded; the cache's snippet embedding is the mean of 8 frames'.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd()))
from analysis import video_search as vs  # noqa: E402


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    order = np.argsort(-scores, kind='stable')
    hits = relevant[order].astype(float)
    if hits.sum() == 0:
        return float('nan')
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / hits.sum())


def group_bootstrap(correct: np.ndarray, groups: np.ndarray, draws: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    names, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=correct.astype(float))
    counts = np.bincount(inverse)
    stats = []
    for _ in range(draws):
        pick = rng.integers(0, len(names), len(names))
        stats.append(sums[pick].sum() / counts[pick].sum())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main(argv=None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True)
    p.add_argument('--test_df', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--model', default=None, help='SigLIP checkpoint (default: the one the cache was made with)')
    p.add_argument('--device', default='auto')
    args = p.parse_args(argv)
    from analysis.siglip_embedder import DEFAULT_MODEL, SiglipEmbedder
    started = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    test = pd.read_parquet(args.test_df)
    classes = sorted(test['labels'].unique())
    embedder = SiglipEmbedder(args.model or DEFAULT_MODEL, device=args.device)
    info = embedder.info()

    index_dir = out / 'index'
    index = vs.SearchIndex.open_or_create(index_dir, info, 1.0)
    if not index.meta['videos']:
        vs.import_feature_cache(args.cache, index, expected_backbone='siglip')
    by_path = {Path(r.path).name.lower(): r for r in index.records}
    missing = [v for v in test['videos'] if Path(v).name.lower() not in by_path]
    if missing:
        raise SystemExit(f'{len(missing)} test videos are not in the cache, e.g. {missing[:3]}')

    # Zero-shot labels with the product code, then kept to the test videos.
    rows = {r['video'].lower(): r for r in vs.zero_shot_labels(index, embedder, classes, top=5)}
    preds = [[rows[Path(v).name.lower()][f'label_{k}'] for k in range(1, 6)] for v in test['videos']]
    truth = test['labels'].to_numpy()
    top1 = np.array([p[0] == t for p, t in zip(preds, truth)])
    top5 = np.array([t in p for p, t in zip(preds, truth)])
    groups = test['group'].to_numpy()
    lo, hi = group_bootstrap(top1, groups)

    # Retrieval: each class prompt ranks the test videos by their best sample.
    class_emb = np.stack([vs.text_query_embedding(embedder, vs.class_phrase(c), vs.DEFAULT_TEMPLATES) for c in classes])
    best = np.zeros((len(test), len(classes)), np.float32)
    for i, v in enumerate(test['videos']):
        _, emb = index.load(by_path[Path(v).name.lower()].video_id)
        best[i] = (emb @ class_emb.T).max(0)
    per_class = []
    for j, c in enumerate(classes):
        relevant = truth == c
        order = np.argsort(-best[:, j], kind='stable')
        per_class.append({'class': c, 'phrase': vs.class_phrase(c), 'test_videos': int(relevant.sum()),
                          'ap': average_precision(best[:, j], relevant),
                          'precision_at_10': float(relevant[order[:10]].mean()),
                          'chance_ap': float(relevant.mean()),
                          'zero_shot_recall': float(top1[relevant].mean())})
    table = pd.DataFrame(per_class).sort_values('ap')
    table.to_csv(out / 'per_class.csv', index=False)
    pd.DataFrame({'video': test['videos'], 'label': truth, 'pred_1': [p[0] for p in preds],
                  'group': groups}).to_csv(out / 'predictions.csv', index=False)
    result = {
        'kind': 'measured', 'what': 'zero-shot UCF101 split-1 test (3,783 videos), no training',
        'model': info['name'], 'model_revision': info['revision'], 'templates': list(vs.DEFAULT_TEMPLATES),
        'templates_chosen_on_test': False, 'test_videos': int(len(test)), 'classes': len(classes),
        'top1': float(top1.mean()), 'top1_group_bootstrap_95': [lo, hi], 'top5': float(top5.mean()),
        'chance_top1': 1 / len(classes),
        'retrieval_map': float(table['ap'].mean()), 'retrieval_precision_at_10': float(table['precision_at_10'].mean()),
        'chance_map': float(table['chance_ap'].mean()),
        'worst_classes_ap': table.head(5)[['class', 'ap']].to_dict('records'),
        'best_classes_ap': table.tail(5)[['class', 'ap']].to_dict('records'),
        'seconds': round(time.time() - started, 1), 'cache': str(args.cache),
    }
    (out / 'result.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('top1', 'top1_group_bootstrap_95', 'top5', 'retrieval_map',
                                               'retrieval_precision_at_10', 'chance_map', 'seconds')}, indent=2))
    return result


if __name__ == '__main__':
    main()
