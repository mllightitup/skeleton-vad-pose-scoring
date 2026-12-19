"""
The tables and the headline numbers of the paper from the results of scripts/evaluate.py (results/*.json).

    python scripts/tables.py                  # everything that has been evaluated
    python scripts/tables.py --bootstrap 0    # skip the bootstrap over the test videos (about a minute)

Every table uses the first 30 models of a config; the paragraph on the reproducibility of STG-NF uses all models of
sht-alphapose that were evaluated (100 in the paper). Differences are paired by seed; p is the two-sided Wilcoxon
signed-rank test.
"""
import argparse
import json
import os

import numpy as np
from scipy.stats import rankdata, wilcoxon

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
N = 30
FINAL = 'flip+cal+drop1'


def load(name):
    path = os.path.join('results', name + '.json')
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def col(res, rule, split='test', metric='auc', n=N):
    return np.array(res[metric][split][rule][:n])


def ms(a, digits=2):
    return '{:.{d}f} ± {:.{d}f}'.format(a.mean(), a.std(ddof=1), d=digits)


def paired(a, b):
    """b - a over the common seeds: mean difference, number of seeds where b is better, their number, p-value."""
    m = min(len(a), len(b))
    d = b[:m] - a[:m]
    return d.mean(), int((d > 0).sum()), m, (wilcoxon(d).pvalue if np.any(d != 0) else float('nan'))


def diff_text(a, b):
    return '{:+.2f}  {:2d}/{}  p={:.0e}'.format(*paired(a, b))


def table1(r):
    print('\nTable 1. Pose extraction on ShanghaiTech, original scoring rule (AUC, %; difference to the first row)')
    rows = [('AlphaPose poses (base method)', 'sht-alphapose'), ('new pipeline, delta = 0.41 (default)', 'sht-d041'),
            ('new pipeline, delta = 0.7', 'sht-d07'), ('set A: delta = 0.7 + confidence filter', 'sht-A'),
            ('set B: as A, ByteTrack', 'sht-B')]
    base = col(r['sht-alphapose'], 'original')
    for title, name in rows:
        if r.get(name):
            a = col(r[name], 'original')
            print('  {:42s} {}   {}'.format(title, ms(a), '' if name == 'sht-alphapose' else diff_text(base, a)))


def table2(r):
    print('\nTable 2. Scoring rules and the height threshold on ShanghaiTech (AUC, %; in brackets the gain to the row above)')
    print('  {:42s} {:>18s} {:>18s}'.format('', 'AlphaPose poses', 'set A'))
    prev = {}
    for title, rule in (('original rule', 'original'), ('mirrored copy + per-camera normalisation', 'flip+cal'),
                        ('the same + trimmed joint sum, k = 1', FINAL)):
        cells = []
        for name in ('sht-alphapose', 'sht-A'):
            a = col(r[name], rule)
            cells.append('{:.2f}'.format(a.mean()) + (' ({:+.2f})'.format(a.mean() - prev[name].mean()) if name in prev else ''))
            prev[name] = a
        print('  {:42s} {:>18s} {:>18s}'.format(title, *cells))
    if r.get('sht-A-h24'):
        a = col(r['sht-A-h24'], FINAL)
        print('  {:42s} {:>18s} {:>18s}'.format('the same + height threshold of 24 px', 'not applied',
                                              '{:.2f} ({:+.2f})'.format(a.mean(), a.mean() - prev['sht-A'].mean())))
    for title, rule in (('mirrored copy alone', 'flip'), ('per-camera normalisation alone', 'cal')):
        print('  {:42s} {:>18s} {:>18s}'.format(title + ', gain', *[
            '{:+.2f}'.format(paired(col(r[n], 'original'), col(r[n], rule))[0]) for n in ('sht-alphapose', 'sht-A')]))


def auc_rows(y, s):
    """AUC of every row of s [models, frames]; y = 1 for normal frames, s = normality scores (ties averaged)."""
    ranks = rankdata(s, axis=1)
    n1 = (y == 1).sum()
    return (ranks[:, y == 1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def headline(r, n_boot):
    base, ours = r['sht-alphapose'], r['sht-A-h24']
    print('\nProposed method (set A with the height threshold, three scoring rules) against the base method, ShanghaiTech')
    print('  {:22s} {:>16s} {:>16s} {:>16s}'.format('', 'AUC, %', 'AUC on HR, %', 'AP, %'))
    for title, res, rule in (('base method', base, 'original'), ('proposed method', ours, FINAL)):
        print('  {:22s} {:>16s} {:>16s} {:>16s}'.format(title, ms(col(res, rule)), ms(col(res, rule, 'test-HR')),
                                                       ms(col(res, rule, metric='ap'), 1)))
    print('  difference, seed-paired: ' + diff_text(col(base, 'original'), col(ours, FINAL)))

    files = [os.path.join('results', n + '_frames.npz') for n in ('sht-alphapose', 'sht-A-h24')]
    if not all(os.path.exists(f) for f in files):
        return
    fb, fo = (np.load(f) for f in files)
    y, clip = fb['gt'], fb['clip']
    assert np.array_equal(y, fo['gt']), 'the two results must list the test frames in the same order'
    sb, so = fb['original'][:N].astype(np.float64), fo[FINAL.replace('+', '_')][:N].astype(np.float64)
    cams = np.array([int(str(c)[:2]) for c in fb['clips']])[clip]
    better = total = 0
    for c in np.unique(cams):
        m = cams == c
        if 0 < y[m].mean() < 1:  # cameras with both normal and abnormal test frames
            total += 1
            better += auc_rows(y[m], so[:, m]).mean() > auc_rows(y[m], sb[:, m]).mean()
    print('  better than the base method in {} of {} cameras with abnormal frames'.format(better, total))
    if n_boot:
        # the test videos are resampled with replacement; the AUC averaged over the models is recomputed on every sample
        n_clips = int(clip.max()) + 1
        frames_of = [np.flatnonzero(clip == i) for i in range(n_clips)]
        rng = np.random.default_rng(0)
        d = np.empty(n_boot)
        for b in range(n_boot):
            idx = np.concatenate([frames_of[i] for i in rng.integers(0, n_clips, n_clips)])
            d[b] = (auc_rows(y[idx], so[:, idx]).mean() - auc_rows(y[idx], sb[:, idx]).mean()) * 100
        lo, hi = np.percentile(d, [2.5, 97.5])
        print('  bootstrap over the {} test videos, {} samples: 95 % interval of the difference [{:+.2f}, {:+.2f}], '
              'positive in {:.1f} % of the samples'.format(n_clips, n_boot, lo, hi, 100 * (d > 0).mean()))


def reproducibility(r):
    a = col(r['sht-alphapose'], 'original', n=None)
    print('\nReproducibility of STG-NF on ShanghaiTech (AlphaPose poses, original rule; published: 85.9)')
    print('  {} runs: {}, maximum {:.2f}, runs with at least 85.9: {}'.format(len(a), ms(a), a.max(), int((a >= 85.9).sum())))
    print('  first {} runs: {}, minimum {:.2f}'.format(N, ms(a[:N]), a[:N].min()))


def table4(r):
    print('\nTable 4. The components on UBnormal and Avenue with unchanged parameters (AUC, %)')
    rows = [('1. AlphaPose poses (base method)', 'alphapose', 'original'), ('2. new pipeline, delta = 0.41', 'd041', 'original'),
            ('3. new pipeline, delta = 0.7', 'd07', 'original'), ('4. row 3 + confidence filter', 'A', 'original'),
            ('5. row 4 + height threshold', 'A-h24', 'original'), ('6. row 3 + mirrored copy + normalisation', 'd07', 'flip+cal'),
            ('7. row 6 + trimmed joint sum', 'd07', FINAL)]
    cols = [('UBnormal test', 'ub-', 'test'), ('UBnormal validation', 'ub-', 'validation'), ('Avenue', 'av-', 'test'),
            ('HR-Avenue', 'av-', 'test-HR')]
    print('  {:44s}'.format('') + ''.join('{:>26s}'.format(c[0]) for c in cols))
    for title, pose, rule in rows:
        cells = [ms(col(r[p + pose], rule, sp)) if r.get(p + pose) else '-' for _, p, sp in cols]
        print('  {:44s}'.format(title) + ''.join('{:>26s}'.format(c) for c in cells))
    pairs = [('rows 1 -> 3, new pipeline', 'alphapose', 'original', 'd07', 'original'),
             ('rows 2 -> 3, delta 0.41 -> 0.7', 'd041', 'original', 'd07', 'original'),
             ('rows 3 -> 4, confidence filter', 'd07', 'original', 'A', 'original'),
             ('rows 4 -> 5, height threshold', 'A', 'original', 'A-h24', 'original'),
             ('rows 3 -> 6, mirrored copy + normalisation', 'd07', 'original', 'd07', 'flip+cal'),
             ('  mirrored copy alone', 'd07', 'original', 'd07', 'flip'),
             ('  normalisation alone', 'd07', 'original', 'd07', 'cal'),
             ('rows 6 -> 7, trimmed joint sum', 'd07', 'flip+cal', 'd07', FINAL)]
    print('  seed-paired differences (mean, runs where better, p):')
    for title, pa, ra, pb, rb in pairs:
        cells = [diff_text(col(r[p + pa], ra, sp), col(r[p + pb], rb, sp)) if r.get(p + pa) and r.get(p + pb) else '-'
                 for _, p, sp in cols]
        print('  {:44s}'.format(title) + ''.join('{:>26s}'.format(c) for c in cells))
    if r.get('ub-alphapose'):
        a = col(r['ub-alphapose'], 'original', n=None)
        print('  UBnormal, AlphaPose poses: maximum over {} runs {:.2f} (published: 71.8)'.format(len(a), a.max()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bootstrap', type=int, default=1000, help='number of bootstrap samples (0: skip)')
    a = p.parse_args()
    names = [f[:-5] for f in sorted(os.listdir('results')) if f.endswith('.json')] if os.path.isdir('results') else []
    r = {n: load(n) for n in names}
    if not r:
        raise SystemExit('no results yet: run scripts/evaluate.py first')
    if r.get('sht-alphapose'):
        reproducibility(r)
        table1(r)
        if r.get('sht-A'):
            table2(r)
        if r.get('sht-A-h24'):
            headline(r, a.bootstrap)
    if any(n.startswith(('ub-', 'av-')) for n in r):
        table4(r)


if __name__ == '__main__':
    main()
