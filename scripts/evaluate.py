"""
Frame-level AUC of trained STG-NF models under the original scoring rule and under the scoring rules of the paper.

    python scripts/evaluate.py sht-A-h24                  # the released models of one config (checkpoints/paper/)
    python scripts/evaluate.py all                        # every config of the paper
    python scripts/evaluate.py sht-A-h24 --models runs    # the models trained by scripts/train.py

Config names: scripts/configs.py. Rules (the score of a window, higher = more normal):

    original         the STG-NF score: minus the negative log-likelihood (NLL) of the window
    flip             the lower of the scores of the window and of its mirrored copy
    cal              robust z per camera (scene of UBnormal): median and MAD over the training windows of that camera
    flip+cal         both
    flip+cal+drop1   both, on the trimmed joint sum: the joint with the largest NLL is left out (k = 1)

The last rule is the scoring of the proposed method. Nothing is trained here: the rules are applied to the trained
models, and window scores become frame scores through the unchanged STG-NF code (the lowest score among the people of a
frame, then smoothing). Subsets: ShanghaiTech-HR (the 101 human-related test videos), HR-Avenue (Morais et al., 2019),
the validation split of UBnormal.

Written to results/<config>.json (AUC and AP of every model) and, for ShanghaiTech, results/<config>_frames.npz (the
frame scores that scripts/tables.py resamples for the bootstrap over the test videos).
"""
import argparse
import contextlib
import glob
import io
import json
import math
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
from args import init_parser, init_sub_args  # noqa: E402
from configs import NAMES, Config, parse_seeds  # noqa: E402
from dataset import SHANGHAITECH_HR_SKIP, get_dataset_and_loader  # noqa: E402
from models.STG_NF.model_pose import STG_NF, FlowStep  # noqa: E402
from utils.data_utils import trans_list  # noqa: E402
from utils.scoring_utils import get_dataset_scores, smooth_scores  # noqa: E402
from utils.train_utils import init_model_params  # noqa: E402

RULES = ['original', 'flip', 'cal', 'flip+cal', 'flip+cal+drop1']
DUMPED = ['original', 'flip+cal+drop1']  # rules whose frame scores are saved for the bootstrap
# HR-Avenue (Morais et al., CVPR 2019, Appendix A): segments of five test videos are ignored. The paper gives them as
# "Frames X to Y"; they are taken as 1-based and inclusive, as the frame numbering of the dataset's labels.
HR_AVENUE = {1: [(75, 120), (390, 436), (864, 910), (931, 1000)], 2: [(272, 319), (723, 763)], 3: [(293, 340)],
             6: [(561, 624), (814, 1006)], 16: [(728, 739)]}


def load_split(cfg, extra, device, only_test):
    args, _ = init_sub_args(init_parser().parse_args(cfg.argv + ['--device', device] + extra))
    if extra:  # the validation split of UBnormal: frame labels built from the track files of the dataset
        args.gt_path = 'data/UBnormal/gt_validation_frames'
    with contextlib.redirect_stdout(io.StringIO()):
        dataset, _ = get_dataset_and_loader(args, trans_list, only_test=only_test)
    return args, dataset


def checkpoint_path(cfg, seed, models):
    if models == 'paper':
        path = os.path.join('checkpoints', 'paper', cfg.name, 'seed{}.pt'.format(seed))
        return path if os.path.exists(path) else None
    files = sorted(glob.glob(os.path.join(cfg.run_dir(seed), cfg.exp_name, '*', '*checkpoint.pth.tar')))
    return files[-1] if files else None


def load_model(path, args, shape, device):
    with torch.serialization.safe_globals([argparse.Namespace]):  # checkpoints of train_eval.py pickle their arguments
        state = torch.load(path, map_location='cpu', weights_only=True)['state_dict']
    model = STG_NF(**init_model_params(args, shape)).to(device)
    model.load_state_dict(state, strict=False)
    model.set_actnorm_init()
    return model.eval()


@torch.inference_mode()
def window_nll(model, x, bs=8192):
    """The NLL of every window by the model's own forward pass. train_eval.py evaluates in batches of 256; with the
    larger batch used here a score differs by about 1e-6, which leaves the AUC unchanged to at least 6 digits."""
    return torch.cat([model(x[i:i + bs], label=torch.ones(len(x[i:i + bs]), device=x.device))[1].reshape(-1)
                      for i in range(0, len(x), bs)])


@torch.inference_mode()
def joint_nll(model, x, bs=8192):
    """x [N, C, T, V] -> the NLL of every joint [N, V], in nats.

    With the default graph (every joint connected to every joint with equal weight) the NLL of a window is a sum of
    terms of single points (t, v): the prior term of the latent values of the point and the log-scale of every coupling
    at the point. Summed over the frames they give the contribution of a joint; the contributions sum to the window NLL.
    """
    out = []
    for i in range(0, len(x), bs):
        z = x[i:i + bs]
        logdet = torch.zeros(z.shape[0], z.shape[2], z.shape[3], device=z.device)
        for layer in model.flow.layers:
            assert isinstance(layer, FlowStep), 'multi-level flows (--L > 1) are not supported here'
            z, _ = layer.actnorm(z, 0.0)
            logdet = logdet + layer.actnorm.logs.sum()
            z, _ = layer.flow_permutation(z, 0.0)
            c = z.shape[1] // 2
            z1, z2 = z[:, :c], z[:, c:]
            h = z1.clone()
            for j, gcn in enumerate(layer.block):
                h, _ = gcn(h, layer.A if layer.edge_importance is None else layer.A * layer.edge_importance[j])
            shift, scale = h[:, 0::2], h[:, 1::2]
            scale = torch.sigmoid(scale + 2.) + 1e-6
            z2 = (z2 + shift) * scale
            logdet = logdet + torch.log(scale).sum(dim=1)
            z = torch.cat((z1, z2), dim=1)
        prior = 0.5 * ((z - model.R) ** 2 / (1.0 + 1e-6) + math.log(2 * math.pi))  # -log N(z; R, 1) of every latent value
        out.append((prior.sum(1) - logdet).sum(1))
    return torch.cat(out)


def trimmed(joints, k, norm):
    """Window score from the joint NLL [N, V]: minus the sum without the k largest joints, in the units of STG-NF."""
    srt = joints.sort(dim=1).values
    return (-srt[:, :srt.shape[1] - k].sum(1) / norm).double().cpu().numpy()


def calibrated(win, cam, train, cam_train):
    """Robust z of the window scores per camera; a camera without training windows uses all training windows."""
    z = win.copy()
    for c in np.unique(cam):
        ref = train[cam_train == c] if np.any(cam_train == c) else train
        med = np.median(ref)
        z[cam == c] = (win[cam == c] - med) / max(np.median(np.abs(ref - med)), 1e-12)
    return z


def frame_scores(win, metadata, args):
    """Window scores -> (labels per clip, smoothed frame scores of the whole split), by the STG-NF scorer."""
    with contextlib.redirect_stdout(io.StringIO()):
        gt, scores = get_dataset_scores(win.astype(np.float32).copy(), metadata, args)
    return gt, np.concatenate(smooth_scores(scores))


def hr_mask(cfg, args, gt):
    """Frames of the human-related subset (ShanghaiTech-HR, HR-Avenue); clips are scored in the order of their label
    files, <camera>_<clip>.npy."""
    clips = sorted(fn for fn in os.listdir(args.gt_path) if fn.endswith('.npy'))
    masks = []
    for fn, g in zip(clips, gt):
        scene, clip = int(fn[:2]), int(fn[3:7])
        if cfg.dataset == 'Avenue':
            m = np.ones(len(g), bool)
            for lo, hi in HR_AVENUE.get(clip, []):
                m[lo - 1:hi] = False
        else:
            m = np.full(len(g), (scene, clip) not in SHANGHAITECH_HR_SKIP)
        masks.append(m)
    return np.concatenate(masks), [fn[:-4] for fn in clips]


def evaluate(name, models, seeds, device):
    from sklearn.metrics import average_precision_score, roc_auc_score
    cfg = Config(name)
    if seeds is None:  # every model that is there
        seeds = [s for s in range(1000) if checkpoint_path(cfg, s, models)]
    missing = [s for s in seeds if not checkpoint_path(cfg, s, models)]
    if missing or not seeds:
        raise SystemExit('{}: no model for seeds {} ({})'.format(name, missing or 'at all', 'checkpoints/paper/ - see README'
                                                                 if models == 'paper' else 'run scripts/train.py first'))
    loaded = {sp: load_split(cfg, extra, device, only_test=bool(extra)) for sp, extra in cfg.splits.items()}
    train = loaded['test'][1]['train']
    n = train.num_samples  # train.x holds the windows and then their mirrored copies
    cam_train = train.metadata.array[:, 0]
    c, t, v = train.sample_shape
    norm = math.log(2.0) * c * t * v
    splits = {sp: (args, ds['test']) for sp, (args, ds) in loaded.items()}
    print('{}: {} models; windows: train {}, {}'.format(
        name, len(seeds), n, ', '.join('{} {}'.format(sp, len(te.x)) for sp, (_, te) in splits.items())), flush=True)

    hr = cfg.dataset in ('ShanghaiTech', 'Avenue')
    subsets = list(splits) + (['test-HR'] if hr else [])
    auc = {sp: {r: [] for r in RULES} for sp in subsets}
    ap = {sp: {r: [] for r in RULES} for sp in subsets}
    labels, keep, dump = {}, None, {r: [] for r in DUMPED}
    for s in seeds:
        model = load_model(checkpoint_path(cfg, s, models), loaded['test'][0], train.sample_shape, device)
        j_train, j_train_flip = joint_nll(model, train.x[:n]), joint_nll(model, train.x[n:2 * n])
        for sp, (args, test) in splits.items():
            cam = test.metadata.array[:, 0]
            flip = test.x.clone()
            flip[:, 0] *= -1  # the mirrored copy: the sign of the horizontal coordinate is changed
            original = (-window_nll(model, test.x)).float().cpu().numpy()
            j, j_flip = joint_nll(model, test.x), joint_nll(model, flip)
            w = {k: (trimmed(j, k, norm), trimmed(j_flip, k, norm), trimmed(j_train, k, norm), trimmed(j_train_flip, k, norm))
                 for k in (0, 1)}
            gap = np.abs(w[0][0] - original).max()
            assert gap < 1e-3, 'the joint contributions do not sum to the window score (max difference {})'.format(gap)
            win = {'original': original, 'flip': np.minimum(w[0][0], w[0][1]),
                   'cal': calibrated(w[0][0], cam, w[0][2], cam_train)}
            for rule, k in (('flip+cal', 0), ('flip+cal+drop1', 1)):
                win[rule] = calibrated(np.minimum(w[k][0], w[k][1]), cam, np.minimum(w[k][2], w[k][3]), cam_train)
            for rule in RULES:
                gt, f = frame_scores(win[rule], test.metadata, args)
                if sp not in labels:
                    labels[sp] = np.concatenate(gt)  # 1 = normal, 0 = abnormal
                    if sp == 'test' and hr:
                        keep, clips = hr_mask(cfg, args, gt)
                        labels['test-HR'] = labels[sp][keep]
                        clip_of_frame = np.repeat(np.arange(len(gt)), [len(g) for g in gt])
                subsets_of_split = [(sp, labels[sp], f)]
                if sp == 'test' and hr:
                    subsets_of_split.append(('test-HR', labels['test-HR'], f[keep]))
                for sub, y, sc in subsets_of_split:
                    auc[sub][rule].append(roc_auc_score(y, sc) * 100)
                    ap[sub][rule].append(average_precision_score(1 - y, -sc) * 100)  # the abnormal frames are the positives
                if sp == 'test' and rule in dump:
                    dump[rule].append(f.astype(np.float32))
        print('  seed {:3d}  '.format(s) + '   '.join('{} {:.2f} -> {:.2f}'.format(
            sp, auc[sp]['original'][-1], auc[sp]['flip+cal+drop1'][-1]) for sp in subsets), flush=True)

    os.makedirs('results', exist_ok=True)
    with open(os.path.join('results', name + '.json'), 'w') as f:
        json.dump({'config': name, 'models': models, 'seeds': seeds, 'auc': auc, 'ap': ap,
                   'frames': {sp: [len(y), int((y == 0).sum())] for sp, y in labels.items()}}, f)
    if cfg.dataset == 'ShanghaiTech':
        np.savez_compressed(os.path.join('results', name + '_frames.npz'), gt=labels['test'], hr=keep, clip=clip_of_frame,
                            clips=np.array(clips), seeds=np.array(seeds),
                            **{r.replace('+', '_'): np.stack(dump[r]) for r in DUMPED})
    print('\n{}: frame-level AUC, %, mean ± std over {} models'.format(name, len(seeds)))
    for sp in subsets:
        print('  {} ({} frames, {} abnormal)'.format(sp, len(labels[sp]), int((labels[sp] == 0).sum())))
        for rule in RULES:
            a = np.array(auc[sp][rule])
            print('    {:16s} {:6.2f} ± {:.2f}'.format(rule, a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0))
    print(flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('configs', nargs='+', help="config names (scripts/configs.py) or 'all'")
    p.add_argument('--models', default='paper', choices=['paper', 'runs'],
                   help='paper: the released models in checkpoints/paper/ (default); runs: the models of scripts/train.py')
    p.add_argument('--seeds', default=None, help="e.g. 0-29 (default: every model that is there)")
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    for name in (NAMES if a.configs == ['all'] else a.configs):
        evaluate(name, a.models, parse_seeds(a.seeds) if a.seeds else None, a.device)


if __name__ == '__main__':
    main()
