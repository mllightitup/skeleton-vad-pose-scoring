"""
Segment scores -> per-frame scores -> frame-level AUC.

Same arithmetic as the original implementation. The segments are grouped by clip and person once
(O(N log N)) instead of scanning the whole metadata array for every clip and person.
"""
import os
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d

from dataset import shanghaitech_hr_skip
from utils import pose_store


def score_dataset(score, metadata, args):
    gt_arr, scores_arr = get_dataset_scores(score, metadata, args)
    scores_arr = smooth_scores(scores_arr)
    gt_np = np.concatenate(gt_arr)
    scores_np = np.concatenate(scores_arr)
    return score_auc(scores_np, gt_np), scores_np


def _clip_list(args):
    if args.dataset == 'UBnormal':
        files = pose_store.listdir(args.pose_path['test'])
        return sorted(fn.replace("alphapose_tracked_person.json", "tracks.txt") for fn in files if fn.endswith('.json'))
    return sorted(fn for fn in os.listdir(args.gt_path) if fn.endswith('.npy'))


def _clip_key(clip, args, clip_index):
    """GT file name -> (scene, clip index in the metadata), or None if the clip is skipped/absent."""
    if args.dataset == 'UBnormal':
        kind, scene_id, clip_id = re.findall(r'(abnormal|normal)_scene_(\d+)_scenario(.*)_tracks.*', clip)[0]
        return int(scene_id), clip_index.get(kind + "_" + clip_id, -1)
    scene_id, clip_id = [int(i) for i in clip.replace("label", "001").split('.')[0].split('_')]
    if shanghaitech_hr_skip(args.dataset == 'ShanghaiTech-HR', scene_id, clip_id):
        return None
    return scene_id, clip_index.get(clip_id, -1)


def get_dataset_scores(scores, metadata, args):
    meta = metadata.array
    clip_index = {c: i for i, c in enumerate(metadata.clip_ids)}
    # Sort once by (scene, clip, person); the sort is stable so each person's segments keep their order
    order = np.lexsort((meta[:, 2], meta[:, 1], meta[:, 0]))
    sorted_meta = meta[order]
    clip_keys = sorted_meta[:, 0] * (1 << 32) + sorted_meta[:, 1]
    boundaries = np.flatnonzero(np.diff(clip_keys)) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(order)]))
    groups = {int(clip_keys[s]): (s, e) for s, e in zip(starts, ends)} if len(order) else {}
    half = int(args.seg_len / 2)

    dataset_gt_arr, dataset_scores_arr = [], []
    clip_list = _clip_list(args)
    print("Scoring {} clips".format(len(clip_list)))
    for clip in clip_list:
        key = _clip_key(clip, args, clip_index)
        if key is None:
            continue
        clip_gt = np.load(os.path.join(args.gt_path, clip))
        if args.dataset != "UBnormal":
            clip_gt = np.ones(clip_gt.shape) - clip_gt  # 1 is normal, 0 is abnormal
        clip_score = np.ones(clip_gt.shape[0]) * np.inf
        s, e = groups.get(key[0] * (1 << 32) + key[1], (0, 0))
        if e > s:
            rows, person = order[s:e], sorted_meta[s:e, 2]
            cuts = np.flatnonzero(np.diff(person)) + 1
            for p_rows in np.split(rows, cuts):  # one array per person
                person_scores = np.ones(clip_gt.shape[0]) * np.inf
                person_scores[meta[p_rows, 3] + half] = scores[p_rows]
                clip_score = np.minimum(clip_score, person_scores)
        dataset_gt_arr.append(clip_gt)
        dataset_scores_arr.append(clip_score)

    # Frames without anyone get the most "normal" finite score (and -inf the lowest), over the whole test set
    lengths = [len(s) for s in dataset_scores_arr]
    scores_np = np.concatenate(dataset_scores_arr, axis=0)
    scores_np[scores_np == np.inf] = scores_np[scores_np != np.inf].max()
    scores_np[scores_np == -1 * np.inf] = scores_np[scores_np != -1 * np.inf].min()
    return dataset_gt_arr, np.split(scores_np, np.cumsum(lengths)[:-1])


def score_auc(scores_np, gt):
    from sklearn.metrics import roc_auc_score  # imported here: it is the slowest import of the whole program
    scores_np[scores_np == np.inf] = scores_np[scores_np != np.inf].max()
    scores_np[scores_np == -1 * np.inf] = scores_np[scores_np != -1 * np.inf].min()
    return roc_auc_score(gt, scores_np)


def smooth_scores(scores_arr, sigma=7):
    for s in range(len(scores_arr)):
        for sig in range(1, sigma):
            scores_arr[s] = gaussian_filter1d(scores_arr[s], sigma=sig)
    return scores_arr
