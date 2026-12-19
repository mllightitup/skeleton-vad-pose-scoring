"""
The pose sets of the paper and the STG-NF arguments used with each of them.

A config is named <dataset>-<pose set>:

    sht  ShanghaiTech        ub  UBnormal (windows of 16 frames, as in STG-NF)        av  CUHK Avenue

    alphapose   the AlphaPose poses released with STG-NF (the base method)
    d041        new pipeline, BoT-SORT with the library default confirmation threshold (delta = 0.41)
    d07         new pipeline, delta = 0.7
    A           d07 + detector-confidence filter (score >= 0.4, interpolated boxes removed)
    A-h24       A + height threshold of 24 px (on ShanghaiTech: the pose set of the proposed method)
    B           as A, with ByteTrack instead of BoT-SORT (ShanghaiTech only)

The new pipeline is RF-DETR 2XL -> tracker -> ViTPose++-H (annotation/run_pipeline.sh).
"""
import os

POSE_SETS = {
    'alphapose': 'pose',
    'd041': 'pose_rfdetr2xl_botsort_vitpose-h',
    'd07': 'pose_rfdetr2xl_botsort-loose_vitpose-h',
    'A': 'pose_rfdetr2xl_botsort-loose_vitpose-h_min04',
    'A-h24': 'pose_rfdetr2xl_botsort-loose_vitpose-h_min04_minh24',
    'B': 'pose_rfdetr2xl_bytetrack_vitpose-h_min04',
}
DATASETS = {'sht': 'ShanghaiTech', 'ub': 'UBnormal', 'av': 'Avenue'}
NAMES = (['sht-' + s for s in ('alphapose', 'd041', 'd07', 'A', 'A-h24', 'B')]
         + ['ub-' + s for s in ('alphapose', 'd041', 'd07', 'A', 'A-h24')]
         + ['av-' + s for s in ('d041', 'd07', 'A', 'A-h24')])


class Config:
    """name -> the train_eval.py arguments (without --seed and --exp_dir) and the evaluation splits."""

    def __init__(self, name):
        if name not in NAMES:
            raise SystemExit('unknown config {!r}; choose from: {}'.format(name, ', '.join(NAMES)))
        self.name = name
        ds, pose = name.split('-', 1)
        self.dataset = DATASETS[ds]
        self.root = 'data/{}/{}'.format(self.dataset, POSE_SETS[pose])
        paths = ['--pose_path_train', self.root + '/train/', '--pose_path_test', self.root + '/test/']
        if ds == 'sht':
            self.argv = ['--dataset', 'ShanghaiTech'] + paths
        elif ds == 'ub':
            self.argv = ['--dataset', 'UBnormal', '--seg_len', '16'] + paths
        else:
            # Avenue is not known to the STG-NF code: its clips are named as ShanghaiTech clips of one camera
            # (01_00NN) and its frame labels are stored in the ShanghaiTech layout under data/Avenue/stgnf/
            self.argv = ['--dataset', 'ShanghaiTech', '--data_dir', 'data/Avenue/stgnf/'] + paths
        # the name under which train_eval.py files its checkpoints
        self.exp_name = 'UBnormal' if ds == 'ub' else 'ShanghaiTech'
        # evaluation splits: extra arguments that replace the test poses
        self.splits = {'test': []}
        if ds == 'ub':
            self.splits['validation'] = ['--pose_path_test', self.root + '/validation/']

    def run_dir(self, seed, runs='runs'):
        return os.path.join(runs, self.name, 'seed{}'.format(seed))


def parse_seeds(text):
    """'0-29' or '0,3,7-9' -> list of seeds."""
    seeds = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        seeds += list(range(int(lo), int(hi or lo) + 1))
    return seeds
