"""
Train STG-NF for several seeds of one config with the unchanged training code (train_eval.py).

    python scripts/train.py sht-A-h24                 # seeds 0-29, as in the paper
    python scripts/train.py sht-A-h24 --seeds 0-2

Config names: scripts/configs.py. A run goes to runs/<config>/seed<N>/ (checkpoint, TensorBoard log, train.log);
finished seeds are skipped, so the command can be repeated after an interruption. The AUC printed here is that of the
original scoring rule; `python scripts/evaluate.py <config> --models runs` applies the scoring rules of the paper to
the trained models.
"""
import argparse
import os
import re
import subprocess
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(REPO)
from configs import Config, parse_seeds  # noqa: E402

DONE = re.compile(r'Done with ([0-9.]+)% AuC')


def finished_auc(log):
    """The AUC that train_eval.py printed at the end of a run, or None if the run did not finish."""
    if not os.path.exists(log):
        return None
    with open(log, encoding='utf-8', errors='replace') as f:
        found = DONE.findall(f.read())
    return float(found[-1]) if found else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('config')
    p.add_argument('--seeds', default='0-29')
    p.add_argument('--device', default=None, help="passed to train_eval.py (default: cuda:0)")
    a = p.parse_args()
    cfg = Config(a.config)
    aucs = []
    for seed in parse_seeds(a.seeds):
        out = cfg.run_dir(seed)
        log = os.path.join(out, 'train.log')
        auc = finished_auc(log)
        if auc is None:
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, 'train_eval.py'] + cfg.argv + ['--seed', str(seed), '--exp_dir', out]
            if a.device:
                cmd += ['--device', a.device]
            with open(log, 'w', encoding='utf-8') as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONUTF8='1'))
            auc = finished_auc(log)
        if auc is None:
            print('{} seed {}: failed, see {}'.format(cfg.name, seed, log), flush=True)
            continue
        aucs.append(auc)
        print('{} seed {}: AUC {:.3f}'.format(cfg.name, seed, auc), flush=True)
    if len(aucs) > 1:
        print('{}: {:.2f} ± {:.2f} over {} runs (original scoring rule)'.format(
            cfg.name, np.mean(aucs), np.std(aucs, ddof=1), len(aucs)))


if __name__ == '__main__':
    main()
