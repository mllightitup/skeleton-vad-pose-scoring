"""
Stage 3: top-down pose estimation on the tracked boxes with ViTPose++-H, written in the STG-NF/AlphaPose JSON format.
Environment: requirements.txt (Python 3.14).

    python -m annotation.pose --tracks data/ShanghaiTech/annot/tracks/rfdetr-2xl_botsort-loose_gsi \
        --engine data/engines/vitpose-plus-huge_fp16.engine --out data/ShanghaiTech/pose_rfdetr2xl_botsort-loose_vitpose-h

The model is the TensorRT FP16 engine built by annotation/trt_vitpose.py, run with the flip test on every tracked box.
Frames are read by annotation/frames.py (the raw data directory is STG_RAW). --clips restricts a run to some clips.

Output (packed at the end into one file <out>/poses.npz by utils/pose_store.py, which serves the same paths):
<out>/{train,test}/<clip>_alphapose_tracked_person.json with
{track_id: {"0000": {"keypoints": [x, y, conf] * 17 (COCO order, image pixels), "scores": detection score}}}
plus <out>/<split>/<clip>.npz with the same data as arrays, and <out>/run.json (settings, timing).
"scores" holds the detector confidence of the box (interpolated boxes keep the interpolated value); STG-NF only
reads it with --model_confidence.
"""
import argparse
import json
import os
import time

import numpy as np
import orjson
import torch

from annotation.frames import iter_batches
from utils import pose_store

SUFFIX = '_alphapose_tracked_person.json'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tracks', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--engine', required=True, help='TensorRT FP16 engine of ViTPose++-H (annotation/trt_vitpose.py)')
    p.add_argument('--splits', default='test,train')
    p.add_argument('--clips', default=None, help='comma-separated clip names to process (default: all clips of the splits)')
    p.add_argument('--frame_batch', type=int, default=32)
    p.add_argument('--batch', type=int, default=128)
    a = p.parse_args()

    from annotation.trt_vitpose import TrtVitPoseRunner
    runner = TrtVitPoseRunner(a.engine)
    only = set(a.clips.split(',')) if a.clips else None
    os.makedirs(a.out, exist_ok=True)
    pose_store.prepare_write(a.out)   # a packed set: its per-clip files come back, the run resumes clip by clip
    run_file = os.path.join(a.out, 'run.json')
    info = {'tracks': a.tracks, 'model': 'usyd-community/vitpose-plus-huge', 'dtype': 'tensorrt-fp16', 'engine': a.engine,
            'flip': True, 'clips': {}}
    if os.path.exists(run_file):
        with open(run_file) as f:
            info['clips'] = json.load(f).get('clips', {})
    for split in a.splits.split(','):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
        names = sorted(fn[:-4] for fn in os.listdir(os.path.join(a.tracks, split)) if fn.endswith('.npz'))
        names = [c for c in names if only is None or c in only]
        for ci, clip in enumerate(names):
            json_path = os.path.join(a.out, split, clip + SUFFIX)
            if os.path.exists(json_path):
                continue
            t0 = time.perf_counter()
            t = np.load(os.path.join(a.tracks, split, clip + '.npz'))
            frame, xyxy = t['frame'], t['xyxy']
            kps = np.zeros((len(frame), 17, 3), dtype=np.float32)
            order = np.argsort(frame, kind='stable')
            for start, imgs in iter_batches(split, clip, a.frame_batch):
                lo, hi = np.searchsorted(frame[order], [start, start + len(imgs)])
                rows = order[lo:hi]
                if len(rows) == 0:
                    continue
                fidx = torch.as_tensor(frame[rows] - start, device='cuda')
                kps[rows] = runner(imgs, fidx, torch.as_tensor(xyxy[rows], device='cuda'), batch=a.batch).numpy()
            out = {}
            for i in np.argsort(frame, kind='stable'):
                out.setdefault(str(int(t['track_id'][i])), {})['%04d' % int(frame[i])] = {
                    'keypoints': [round(float(v), 3) for v in kps[i].reshape(-1)], 'scores': round(float(t['score'][i]), 4)}
            with open(json_path, 'wb') as f:
                f.write(orjson.dumps(out))
            np.savez_compressed(os.path.join(a.out, split, clip + '.npz'), frame=frame, track_id=t['track_id'],
                                xyxy=xyxy, score=t['score'], interp=t['interp'], keypoints=kps)
            dt = time.perf_counter() - t0
            info['clips'][f'{split}/{clip}'] = {'persons': int(len(frame)), 'seconds': dt}
            with open(run_file, 'w') as f:
                json.dump(info, f, indent=1)
            print(f'[{split} {ci + 1}/{len(names)}] {clip}: {len(frame)} persons, {len(frame) / max(dt, 1e-9):.0f} persons/s',
                  flush=True)
    pose_store.finish(a.out)   # one file <out>/poses.npz instead of the per-clip JSON + npz (utils/pose_store.py)


if __name__ == '__main__':
    main()
