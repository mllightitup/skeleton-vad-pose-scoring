"""
Reading AlphaPose track files and cutting them into fixed-length pose segments.

The segmentation reproduces the original implementation bit for bit (same windows, same
float64 arithmetic, same ordering), but builds each person's segments with one gather
instead of growing an array with np.append in a loop, which was quadratic in track length.
"""
import os
import re

import numpy as np

try:  # orjson parses the multi-GB pose JSON several times faster; floats are decoded identically
    import orjson

    def _read_json(path):
        with open(path, 'rb') as f:
            return orjson.loads(f.read())
except ImportError:  # pragma: no cover
    import json

    def _read_json(path):
        with open(path, 'r') as f:
            return json.load(f)

# COCO-17 keypoint order -> OpenPose-18 order, with the neck (17) added as the mean of the shoulders
OPENPOSE18_FROM_COCO17 = np.array([0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3])


def keypoints17_to_coco18(kps):
    """Add a neck keypoint (mean of the shoulders) and reorder to the OpenPose-18 layout."""
    kp_np = np.asarray(kps)
    neck_kp_vec = 0.5 * (kp_np[..., 5, :] + kp_np[..., 6, :])
    kp_np = np.concatenate([kp_np, neck_kp_vec[..., None, :]], axis=-2)
    return kp_np[..., OPENPOSE18_FROM_COCO17, :]


def person_track(single_person):
    """One tracked person -> (poses [n, 17, 3] float64, scores [n] float64, frame keys sorted numerically).

    Poses are stacked in *string* order of the frame keys while segment start frames use the
    *numeric* order, exactly like the original code (identical when keys are zero-padded).
    """
    if isinstance(single_person, list):
        merged = {}
        for sub_dict in single_person:
            merged.update(**sub_dict)
        single_person = merged
    keys_str = sorted(single_person.keys())
    poses = np.asarray([single_person[k]['keypoints'] for k in keys_str], dtype=np.float64).reshape(len(keys_str), -1, 3)
    # AlphaPose writes 'scores'; some third-party annotation tools write 'score'
    scores = np.asarray([single_person[k].get('scores', single_person[k].get('score', np.nan)) for k in keys_str],
                        dtype=np.float64)
    keys_num = np.array(sorted(int(k) for k in keys_str), dtype=np.int64)
    return poses, scores, keys_num


def segment_starts(keys_num, seg_len, seg_stride, start_ofst=0, missing_th=2):
    """Indices of the windows the original split_pose_to_segments keeps.

    A window of seg_len consecutive track entries starting at entry i is kept when at least
    seg_len - missing_th of them fall inside frames [k_i, k_i + seg_len).
    """
    n = len(keys_num)
    num_segs = int(np.ceil((n - seg_len) / seg_stride))
    if num_segs <= 0:
        return np.empty(0, dtype=np.int64)
    starts = start_ofst + np.arange(num_segs, dtype=np.int64) * seg_stride
    in_range = np.searchsorted(keys_num, keys_num[starts] + seg_len, side='left')
    overlap = np.minimum(starts + seg_len, in_range) - starts
    return starts[overlap >= seg_len - missing_th]


def clip_segments(clip_dict, seg_len, seg_stride, scene_id, clip_id, start_ofst=0, tracks=None):
    """All segments of one clip.

    Returns poses [m, seg_len, 18, 3] float64 (OpenPose-18 order), detector scores [m, seg_len]
    float64, and metadata rows [scene_id, clip_id, person_id, start_frame].
    tracks: the people already as person_track output, [(key, poses, scores, keys_num)] sorted by int(key)
    (utils.pose_store.clip_tracks); clip_dict is then not used.
    """
    if tracks is None:
        tracks = ((idx,) + person_track(clip_dict[idx]) for idx in sorted(clip_dict.keys(), key=lambda x: int(x)))
    poses_out, scores_out, meta = [], [], []
    for idx, poses, scores, keys_num in tracks:
        starts = segment_starts(keys_num, seg_len, seg_stride, start_ofst)
        if len(starts) == 0:
            continue
        window = starts[:, None] + np.arange(seg_len)
        poses_out.append(poses[window])
        scores_out.append(scores[window])
        person = int(idx)
        meta.extend([scene_id, clip_id, person, int(k)] for k in keys_num[starts])
    if not poses_out:
        return np.empty((0, seg_len, 18, 3)), np.empty((0, seg_len)), []
    poses = keypoints17_to_coco18(np.concatenate(poses_out, axis=0))
    return poses, np.concatenate(scores_out, axis=0), meta


def apply_pose_transform(pose, trans_mat):
    """Apply a 3x3 affine matrix to the (x, y) channels of a [3, T, V] pose sequence; confidence is kept."""
    conf = np.expand_dims(pose[2], axis=0)
    pose_w_ones = np.concatenate([pose[:2], np.ones_like(conf)], axis=0)
    pose_transformed_wo_conf = np.einsum('ktv,ck->ctv', pose_w_ones, trans_mat)
    return np.concatenate([pose_transformed_wo_conf[:2], conf], axis=0)


def normalize_pose(pose_data, vid_res=(856, 480)):
    """Normalise [N, T, V, 3] pose sequences: divide by the frame size, subtract the mean over all
    frames and joints, divide by the std of y. Returns float64 (the confidence channel is untouched).
    """
    pose_data = pose_data / np.array(list(vid_res) + [1])
    pose_data[..., :2] = (pose_data[..., :2] - pose_data[..., :2].mean(axis=(1, 2))[:, None, None, :]) /         pose_data[..., 1].std(axis=(1, 2))[:, None, None, None]
    return pose_data


def model_inputs(segs, trans_mats, normalize, channels):
    """Apply each augmentation and the normalisation sample by sample, exactly as the original
    Dataset.__getitem__ did (a vectorised normalisation sums in a different order and is not
    bit-identical). trans_mats holds one 3x3 matrix per augmentation, or None for none.
    Returns [len(trans_mats), n, channels, T, V] float32."""
    out = np.empty((len(trans_mats), len(segs), channels) + segs.shape[2:], dtype=np.float32)
    for t, mat in enumerate(trans_mats):
        for i in range(len(segs)):
            sample = np.array(segs[i])
            if mat is not None:
                sample = apply_pose_transform(sample, mat)
            if normalize:
                sample = normalize_pose(sample.transpose((1, 2, 0))[None, ...]).squeeze(axis=0).transpose(2, 0, 1)
            out[t, i] = sample[:channels]
    return out


def process_file(job):
    """Worker for one JSON file -> raw float32 segments [m, 3, T, 18], model inputs, detector scores, metadata.
    Runs in a separate process; imports only numpy (and orjson). job[0] is the JSON path, or (path, tracks) when the
    people come from a pose store (utils.pose_store.clip_tracks)."""
    path, dataset, seg_len, seg_stride, trans_mats, normalize, channels = job
    tracks = None
    if isinstance(path, tuple):
        path, tracks = path
    scene_id, clip_id = parse_clip_name(os.path.basename(path), dataset)
    poses, scores, meta = clip_segments(None if tracks is not None else _read_json(path), seg_len, seg_stride,
                                        scene_id, clip_id, tracks=tracks)
    segs = np.transpose(poses, (0, 3, 1, 2)).astype(np.float32)
    x = model_inputs(segs, trans_mats, normalize, channels)
    return segs, x, scores, meta


def parse_clip_name(fname, dataset):
    """'01_0014_alphapose_tracked_person.json' -> (1, 14); UBnormal -> (scene, 'abnormal__1_fog')."""
    if dataset == 'UBnormal':
        kind, scene_id, clip_id = re.findall(r'(abnormal|normal)_scene_(\d+)_scenario(.*)_alphapose_.*', fname)[0]
        return int(scene_id), kind + '_' + clip_id
    scene_id, clip_id = fname.split('_')[:2]
    return int(scene_id), int(clip_id)


def get_ab_labels(segs_ab, segs_meta_ab, path_to_vid_dir='', segs_root=''):
    """Supervised UBnormal: label abnormal-train segments (-1) using the per-pixel video annotations.

    Unchanged logic from the original; needs data/UBnormal/videos/Scene*/<clip>_annotations.
    segs_meta_ab is the original string metadata array [scene, clip, person, start].
    """
    from PIL import Image
    from utils import pose_store
    clip_list = sorted(
        fn.replace("alphapose_tracked_person.json", "annotations") for fn in pose_store.listdir(segs_root)
        if fn.endswith('.json'))
    labels = np.ones_like(segs_ab)
    for clip in clip_list:
        kind, scene_id, clip_id = re.findall(r'(abnormal|normal)_scene_(\d+)_scenario(.*)_annotations.*', clip)[0]
        if kind == "normal":
            continue
        clip_id = kind + "_" + clip_id
        clip_metadata = segs_meta_ab[np.where((segs_meta_ab[:, 1] == clip_id) & (segs_meta_ab[:, 0] == scene_id))[0]]
        clip_res_fn = os.path.join(path_to_vid_dir, "Scene{}".format(scene_id), clip)
        clip_gt_lst = [np.array(Image.open(os.path.join(clip_res_fn, fname)).convert('L'))
                       for fname in sorted(os.listdir(clip_res_fn))]
        clip_shapes = set(clip_gt.shape for clip_gt in clip_gt_lst)
        min_width = min(s[0] for s in clip_shapes)
        min_height = min(s[1] for s in clip_shapes)
        clip_labels = np.array([clip_gt[:min_width, :min_height] for clip_gt in clip_gt_lst])
        gt_file = os.path.join("data/UBnormal/gt", clip.replace("annotations", "tracks.txt"))
        clip_gt = np.zeros_like(clip_labels)
        with open(gt_file) as f:
            for ab in f.readlines():
                i, start, end = ab.strip("\n").split(",")
                for t in range(int(float(start)), int(float(end))):
                    clip_gt[t][clip_labels[t] == int(float(i))] = 1
        for t in range(clip_gt.shape[0]):
            if (clip_gt[t] != 0).any():  # frame has an abnormal event
                ab_metadata_inds = np.where(clip_metadata[:, 3].astype(int) == t)[0]
                for person_id in set(arr[2] for arr in segs_meta_ab[ab_metadata_inds]):
                    person_metadata_inds = np.where((segs_meta_ab[:, 1] == clip_id) &
                                                    (segs_meta_ab[:, 0] == scene_id) &
                                                    (segs_meta_ab[:, 2] == person_id) &
                                                    (segs_meta_ab[:, 3].astype(int) == t))[0]
                    data = np.floor(segs_ab[person_metadata_inds].T).astype(int)
                    if data.shape[-1] != 0:
                        if clip_gt[t][np.clip(data[:, 0, 1], 0, clip_gt.shape[1] - 1),
                                      np.clip(data[:, 0, 0], 0, clip_gt.shape[2] - 1)].sum() > data.shape[0] / 2:
                            labels[person_metadata_inds] = -1
    return labels[:, 0, 0, 0]
