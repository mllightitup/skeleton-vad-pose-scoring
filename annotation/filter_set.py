"""
Derive a pose set from another by dropping instances (post-hoc filter, no re-tracking or re-posing).
Environment: any with numpy and orjson (both environments of the pipeline have them).

    python -m annotation.filter_set --src data/ShanghaiTech/pose_X --dst data/ShanghaiTech/pose_X_min04 \
        --min_score 0.4 --drop_interp
    python -m annotation.filter_set --src data/ShanghaiTech/pose_X_min04 --dst data/ShanghaiTech/pose_X_min04_minh24 \
        --min_box_h 24

Reads <src>/<split>/<clip>.npz (written by annotation/pose.py) and writes STG-NF JSON + npz with the kept rows.
Dropped rows become gaps in the tracks; STG-NF then discards windows with more than 2 missing frames.
Filters: --min_score drops rows whose detection score is below the threshold, --drop_interp the rows created by track
interpolation, --min_box_h the rows whose box is lower than the threshold in pixels (this also drops a lying person,
whose box is wide but low). --clips restricts a run to some clips (a quick test).
"""
import argparse
import json
import os

import numpy as np
import orjson

from utils import pose_store

SUFFIX = '_alphapose_tracked_person.json'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True)
    p.add_argument('--dst', required=True)
    p.add_argument('--min_score', type=float, default=0.0, help='drop rows whose detection score is below this')
    p.add_argument('--drop_interp', action='store_true', help='drop rows created by track interpolation')
    p.add_argument('--min_box_h', type=float, default=0.0, help='drop rows whose box is lower than this (px)')
    p.add_argument('--clips', default=None, help='comma-separated clip names to process (default: all clips)')
    a = p.parse_args()
    only = set(a.clips.split(',')) if a.clips else None
    stats = {}
    for split in ('test', 'train', 'validation'):  # 'validation' exists for UBnormal only
        if not pose_store.exists(os.path.join(a.src, split)):
            continue
        os.makedirs(os.path.join(a.dst, split), exist_ok=True)
        kept = total = 0
        for fn in sorted(f for f in pose_store.listdir(os.path.join(a.src, split)) if f.endswith('.npz')):
            if only is not None and fn[:-4] not in only:
                continue
            t = pose_store.load_npz(os.path.join(a.src, split, fn))
            keep = t['score'] >= a.min_score
            if a.drop_interp:
                keep &= ~t['interp']
            keep &= (t['xyxy'][:, 3] - t['xyxy'][:, 1]) >= a.min_box_h
            total += len(keep); kept += int(keep.sum())
            out = {}
            for i in np.flatnonzero(keep)[np.argsort(t['frame'][keep], kind='stable')]:
                out.setdefault(str(int(t['track_id'][i])), {})['%04d' % int(t['frame'][i])] = {
                    'keypoints': [round(float(v), 3) for v in t['keypoints'][i].reshape(-1)],
                    'scores': round(float(t['score'][i]), 4)}
            with open(os.path.join(a.dst, split, fn[:-4] + SUFFIX), 'wb') as f:
                f.write(orjson.dumps(out))
            np.savez_compressed(os.path.join(a.dst, split, fn), **{k: (v[keep] if v.ndim and len(v) == len(keep) else v)
                                                                    for k, v in t.items()})
        stats[split] = {'rows': total, 'kept': kept}
        print(split, stats[split], flush=True)
    with open(os.path.join(a.dst, 'run.json'), 'w') as f:
        json.dump({'src': a.src, 'min_score': a.min_score, 'drop_interp': a.drop_interp, 'min_box_h': a.min_box_h,
                   'splits': stats}, f, indent=1)
    # one file <dst>/poses.npz; when <src> is packed, it is a bit mask over the rows of <src> (keep <src>!)
    pose_store.finish(a.dst)


if __name__ == '__main__':
    main()
