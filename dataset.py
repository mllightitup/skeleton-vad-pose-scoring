"""
Pose-segment datasets, cached as ready-to-use model inputs.

Every run reads the pose set (the AlphaPose JSON files, or the one-file store <set>/poses.npz, see
utils/pose_store.py), cuts the tracks into segments, applies the train-time augmentations and the
per-segment normalisation with the original numpy code (in parallel; a few seconds per set) and moves
the float32 model inputs to the training device in one copy, so there is no DataLoader, no worker
processes and no per-sample Python work during training or evaluation. The inputs are also stored in
--cache_dir/<key>/ (data/cache) and memory-mapped by later runs; the cache keeps the most recently used entries
within --cache_max_gb.

Batches are produced on the device. For shuffled training batches the random number generator is
consumed exactly like torch.utils.data.DataLoader(shuffle=True) does, so a given --seed yields the
same batches, and therefore the same model, as the original DataLoader-based pipeline.
"""
import contextlib
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np
import torch

from utils import pose_store
from utils.pose_utils import get_ab_labels, parse_clip_name, process_file

CACHE_VERSION = 1
SHANGHAITECH_HR_SKIP = [(1, 130), (1, 135), (1, 136), (6, 144), (6, 145), (12, 152)]


def shanghaitech_hr_skip(shanghaitech_hr, scene_id, clip_id):
    return bool(shanghaitech_hr) and (int(scene_id), int(clip_id)) in SHANGHAITECH_HR_SKIP


# ----------------------------------------------------------------------------------------------
# Building the cache
# ----------------------------------------------------------------------------------------------

def _json_files(pose_dir, dataset, specific_clip):
    files = sorted(fn for fn in pose_store.listdir(pose_dir) if fn.endswith('tracked_person.json'))
    if specific_clip is not None:
        files = [files[specific_clip]]
    if dataset == 'ShanghaiTech-HR':
        files = [fn for fn in files if not shanghaitech_hr_skip(True, *parse_clip_name(fn, dataset))]
    return [os.path.join(pose_dir, fn) for fn in files]


@contextlib.contextmanager
def _workers_without_main():
    """Start the worker processes without the main script.

    A spawned process (the only kind on Windows) first imports the script that started the program, and with it torch:
    seconds and about a gigabyte per worker, which makes the start of 16 workers fail on a busy machine. The workers only
    run utils.pose_utils.process_file (numpy), so the main module is hidden from them while they are started.
    """
    main = sys.modules['__main__']
    hidden = {k: main.__dict__.pop(k) for k in ('__file__', '__spec__') if k in main.__dict__}
    main.__spec__ = None
    try:
        yield
    finally:
        main.__dict__.update(hidden)


def _gen_segments(pose_dir, cfg, transforms, num_workers):
    files = _json_files(pose_dir, cfg['dataset'], cfg['specific_clip'])
    trans_mats = [None if t is None else t.trans_mat for t in transforms]
    if pose_store.clip_tracks(files[0]) is not None if files else False:
        # one-file store: the parent reads the people of every clip once and hands them to the workers
        files = [(f, pose_store.clip_tracks(f)) for f in files]
    jobs = [(f, cfg['dataset'], cfg['seg_len'], cfg['seg_stride'], trans_mats, cfg['normalize'], cfg['channels'])
            for f in files]
    if num_workers > 1 and len(jobs) > 1:
        try:
            with _workers_without_main(), ProcessPoolExecutor(max_workers=min(num_workers, len(jobs))) as pool:
                parts = list(pool.map(process_file, jobs, chunksize=1))
        except (BrokenProcessPool, OSError) as err:  # e.g. not enough memory for the workers
            print('Worker processes failed ({}); building the inputs in this process'.format(err))
            parts = [process_file(j) for j in jobs]
    else:
        parts = [process_file(j) for j in jobs]
    segs = np.concatenate([p[0] for p in parts], axis=0)
    x = np.concatenate([p[1] for p in parts], axis=1)
    scores = np.concatenate([p[2] for p in parts], axis=0)
    meta = [row for p in parts for row in p[3]]
    if cfg['train_seg_conf_th'] > 0.0:
        keep = scores.mean(axis=1) > cfg['train_seg_conf_th']
        segs, x, scores = segs[keep], x[:, keep], scores[keep]
        meta = [row for row, k in zip(meta, keep) if k]
    return segs, x, scores, meta


def _cache_key(cfg, pose_dirs):
    """Everything the cached arrays depend on, including the size and mtime of every input file."""
    stamp = []
    for d in pose_dirs:
        if not os.path.isdir(d):  # one-file store: its size and mtime stand for the files
            st = os.stat(os.path.join(os.path.dirname(os.path.normpath(d)), pose_store.STORE))
            stamp.append((pose_store.STORE, st.st_size, int(st.st_mtime)))
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith('tracked_person.json'):
                st = os.stat(os.path.join(d, fn))
                stamp.append((fn, st.st_size, int(st.st_mtime)))
    blob = json.dumps({'v': CACHE_VERSION, 'cfg': cfg, 'dirs': [os.path.abspath(d) for d in pose_dirs], 'files': stamp},
                      sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:16]


def _trim_cache(cache_root, max_gb, keep):
    """Delete the least recently used cache entries until the cache is at most max_gb (never the entry just made)."""
    import shutil
    entries = []
    for d in os.listdir(cache_root):
        p = os.path.join(cache_root, d)
        done = os.path.join(p, 'done')
        if not os.path.isfile(done):
            continue
        size = sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))
        entries.append((os.path.getmtime(done), size, p))
    total = sum(e[1] for e in entries)
    for _, size, p in sorted(entries):
        if total <= max_gb * 1e9:
            break
        if os.path.abspath(p) == os.path.abspath(keep):
            continue
        shutil.rmtree(p, ignore_errors=True)
        total -= size
        print('Cache: removed the least recently used entry {}'.format(p))


def build_or_load(cfg, pose_dir, abnormal_dir, vid_dir, transforms, cache_root, num_workers, cache_max_gb=None):
    """Return a dict of numpy arrays for one split; with a cache_root, build the cache on first use."""
    pose_dirs = [pose_dir] + ([abnormal_dir] if abnormal_dir else [])
    cache_dir = None if not cache_root else os.path.join(cache_root, '{}_{}_{}'.format(cfg['dataset'], cfg['split'], _cache_key(cfg, pose_dirs)))
    names = ['x', 'labels', 'meta', 'score']
    if cache_dir and os.path.exists(os.path.join(cache_dir, 'done')):
        os.utime(os.path.join(cache_dir, 'done'))  # last use, for the eviction in _trim_cache
        arrays = {n: np.load(os.path.join(cache_dir, n + '.npy'), mmap_mode='c')  # copy-on-write: no read, no copy
                  for n in names if os.path.exists(os.path.join(cache_dir, n + '.npy'))}
        with open(os.path.join(cache_dir, 'clips.json')) as f:
            arrays['clip_ids'] = json.load(f)
        print('Loaded cached {} split: {} ({} samples)'.format(cfg['split'], cache_dir, arrays['x'].shape[0]))
        return arrays

    print('Building the {} inputs from {} ...'.format(cfg['split'], pose_dir))
    segs, x, scores, meta = _gen_segments(pose_dir, cfg, transforms, num_workers)
    labels = np.ones(len(segs), dtype=np.int8)
    if abnormal_dir is not None:  # supervised UBnormal: append abnormal-train segments labelled from video masks
        segs_ab, x_ab, scores_ab, meta_ab = _gen_segments(abnormal_dir, cfg, transforms, num_workers)
        ab_labels = get_ab_labels(segs_ab, np.array(meta_ab), vid_dir, abnormal_dir)
        print('Num of abnormal samples: {} | Num of normal samples: {}'.format(
            (ab_labels == -1).sum(), len(segs) + (ab_labels == 1).sum()))
        labels = np.concatenate((labels, ab_labels.astype(np.int8)))
        x = np.concatenate((x, x_ab), axis=1)
        scores = np.concatenate((scores, scores_ab))
        meta = meta + meta_ab

    # Metadata as integers; UBnormal clip names are stored once and referenced by index
    clip_ids = sorted({row[1] for row in meta}, key=str)
    clip_index = {c: i for i, c in enumerate(clip_ids)}
    meta_np = np.array([[r[0], clip_index[r[1]], r[2], r[3]] for r in meta], dtype=np.int64).reshape(-1, 4)

    arrays = {'x': x.reshape((-1,) + x.shape[2:]), 'labels': labels, 'meta': meta_np}
    if cfg['channels'] == 3:  # detector confidence is only used with --model_confidence
        arrays['score'] = scores.min(axis=1)
    if not cache_dir:
        arrays['clip_ids'] = clip_ids
        print('Built {} samples'.format(arrays['x'].shape[0]))
        return arrays
    os.makedirs(cache_dir, exist_ok=True)
    for n, a in arrays.items():
        np.save(os.path.join(cache_dir, n + '.npy'), a)
    with open(os.path.join(cache_dir, 'clips.json'), 'w') as f:
        json.dump(clip_ids, f)
    with open(os.path.join(cache_dir, 'done'), 'w') as f:
        json.dump(cfg, f)
    if cache_max_gb:
        _trim_cache(cache_root, cache_max_gb, cache_dir)
    arrays['clip_ids'] = clip_ids
    print('Cached {} samples in {}'.format(arrays['x'].shape[0], cache_dir))
    return arrays


# ----------------------------------------------------------------------------------------------
# Runtime objects
# ----------------------------------------------------------------------------------------------

class SegmentMetadata:
    """Integer metadata [scene, clip_index, person, start_frame] plus the clip id behind each index."""

    def __init__(self, meta, clip_ids):
        self.array = np.asarray(meta)
        self.clip_ids = clip_ids

    def __len__(self):
        return len(self.array)


class PoseSegments:
    """All model inputs of one split, resident on the target device.

    x[t * num_samples + i] is sample i under augmentation t, the same indexing as the original Dataset.
    """

    def __init__(self, arrays, num_transform, device):
        self.x = torch.from_numpy(arrays['x']).to(device)
        self.num_transform = num_transform
        self.num_samples = self.x.shape[0] // num_transform
        # labels/scores are stored once per sample; every augmented copy shares them (index % num_samples)
        self.labels = torch.from_numpy(arrays['labels']).to(device).repeat(num_transform)
        score = arrays.get('score')
        self.score = None if score is None else torch.from_numpy(score).to(device).repeat(num_transform)
        self.metadata = SegmentMetadata(arrays['meta'], arrays['clip_ids'])
        self.sample_shape = tuple(self.x.shape[1:])

    def __len__(self):
        return self.x.shape[0]


class DeviceBatches:
    """Iterates (x, label, score) batches of a PoseSegments set without leaving the device.

    With shuffle=True each epoch draws from torch's global RNG in the same order as
    DataLoader(shuffle=True): one draw for the worker base seed, one for the RandomSampler seed,
    then torch.randperm on a CPU generator seeded with it.
    """

    def __init__(self, segments, batch_size, shuffle):
        self.segments = segments
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.segments) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n, bs, seg = len(self.segments), self.batch_size, self.segments
        if self.shuffle:
            torch.empty((), dtype=torch.int64).random_()                      # DataLoader iterator _base_seed
            seed = int(torch.empty((), dtype=torch.int64).random_().item())   # RandomSampler seed
            order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).to(seg.x.device)
            for s in range(0, n, bs):
                idx = order[s:s + bs]
                yield seg.x[idx], seg.labels[idx], None if seg.score is None else seg.score[idx]
        else:
            for s in range(0, n, bs):
                yield seg.x[s:s + bs], seg.labels[s:s + bs], None if seg.score is None else seg.score[s:s + bs]


def get_dataset_and_loader(args, trans_list, only_test=False):
    channels = 3 if args.model_confidence else 2
    dataset, loader = {}, {}
    for split in (['test'] if only_test else ['train', 'test']):
        transforms = list(trans_list[:args.num_transform]) if split == 'train' else [None]
        cfg = {'dataset': args.dataset, 'split': split, 'seg_len': args.seg_len,
               'seg_stride': args.seg_stride if split == 'train' else 1,  # no stride on the test set
               'train_seg_conf_th': args.train_seg_conf_th, 'specific_clip': args.specific_clip,
               'normalize': bool(args.global_pose_segs), 'channels': channels,
               'num_transform': len(transforms)}
        abnormal = args.pose_path_train_abnormal if split == 'train' else None
        arrays = build_or_load(cfg, args.pose_path[split], abnormal, args.vid_path_train, transforms,
                               args.cache_dir, args.num_workers, getattr(args, 'cache_max_gb', None))
        dataset[split] = PoseSegments(arrays, len(transforms), args.device)
        loader[split] = DeviceBatches(dataset[split], args.batch_size if split == 'train' else args.test_batch_size,
                                      shuffle=(split == 'train'))
    if only_test:
        loader['train'] = None
    return dataset, loader
