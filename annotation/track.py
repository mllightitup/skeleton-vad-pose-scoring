"""
Stage 2: multi-object tracking of the stage-1 person detections. Environment: requirements-track.txt (Python 3.13,
with BoxMOT 26.0; it does not run in the Python 3.14 detection environment).

    python -m annotation.track --dets data/ShanghaiTech/annot/dets/rfdetr-2xl --tracker botsort-loose \
        --out data/ShanghaiTech/annot/tracks/rfdetr-2xl_botsort-loose_gsi

Trackers (BoxMOT, no ReID, no camera-motion compensation):
  botsort        BoT-SORT with the library defaults (confirmation threshold of a new track unconfirmed_match_thresh 0.41)
  botsort-loose  BoT-SORT with unconfirmed_match_thresh 0.7
  bytetrack      ByteTrack
Writes <clip>.npz per clip: frame, track_id, xyxy, score (detection score; interpolated rows keep the
interpolated score) and interp (True for rows filled by interpolation), plus run.json with the settings.

The tracker settings are fixed a priori, not tuned (there are no ground-truth tracks): a detection counts as confident
at score >= 0.5 (the usual COCO operating point), low-score boxes down to 0.1 may extend existing tracks, lost tracks
survive 30 frames (1.25 s at 24 fps). Post-processing GSI = linear interpolation of gaps shorter than 20 frames followed
by Gaussian-process smoothing (tau 10), as in StrongSORT++. --clips restricts a run to some clips (a quick test).
"""
import argparse
import json
import os
import time

import numpy as np

CONF_HI, CONF_LO, MAX_LOST = 0.5, 0.1, 30

TRACKERS = {
    'bytetrack': ('bytetrack', dict(track_thresh=CONF_HI, min_conf=CONF_LO, max_lost_frames=MAX_LOST, use_cmc=False)),
    'botsort': ('botsort', dict(track_high_thresh=CONF_HI, new_track_thresh=CONF_HI, track_low_thresh=CONF_LO,
                                max_lost_frames=MAX_LOST, use_cmc=False, use_embeddings=False)),
    'botsort-loose': ('botsort', dict(track_high_thresh=CONF_HI, new_track_thresh=CONF_HI, track_low_thresh=CONF_LO,
                                      max_lost_frames=MAX_LOST, use_cmc=False, use_embeddings=False,
                                      unconfirmed_match_thresh=0.7)),
}


def tracker_input(dets):
    """The detections the tracker sees, in the order it sees them: (frame, xyxy, score), sorted by frame."""
    b = np.asarray(dets['xyxy'], dtype=np.float32)
    keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
    if not keep.all():  # empty boxes (seen at scores near the detection threshold): the tracker refuses them
        dets = {k: dets[k][keep] for k in ('frame', 'xyxy', 'score')}
    order = np.argsort(dets['frame'], kind='stable')
    return dets['frame'][order], dets['xyxy'][order], dets['score'][order]


def track_clip(dets, n_frames, make_tracker):
    tracker = make_tracker()
    fr, xyxy, sc = tracker_input(dets)
    bounds = np.searchsorted(fr, np.arange(n_frames + 1))
    rows = []
    for f in range(n_frames):
        s, e = bounds[f], bounds[f + 1]
        d = np.concatenate([xyxy[s:e], sc[s:e, None], np.zeros((e - s, 1), np.float32)], axis=1).astype(np.float32)
        out = tracker.update(d, None)
        if len(out):
            out = np.asarray(out, dtype=np.float64)
            # MOT row: frame, id, x, y, w, h, conf, cls, det_index
            rows.append(np.stack([np.full(len(out), f), out[:, 4], out[:, 0], out[:, 1], out[:, 2] - out[:, 0],
                                  out[:, 3] - out[:, 1], out[:, 5], out[:, 6], out[:, 7]], axis=1))
    return np.concatenate(rows) if rows else np.zeros((0, 9))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dets', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--tracker', default='botsort', choices=sorted(TRACKERS))
    p.add_argument('--splits', default='test,train')
    p.add_argument('--clips', default=None, help='comma-separated clip names to process (default: all clips of the splits)')
    a = p.parse_args()

    from boxmot import create_tracker
    from boxmot.postprocessing.gsi import gaussian_smooth, linear_interpolation
    name, opts = TRACKERS[a.tracker]

    def make_tracker():
        return create_tracker(name, **opts)

    info = {'tracker': a.tracker, 'boxmot_name': name, 'options': opts, 'post': 'gsi', 'dets': a.dets,
            'reid_weights': None, 'clips': {}}
    run_file = os.path.join(a.out, 'run.json')
    if os.path.exists(run_file):  # resumed run: keep the records of finished clips
        with open(run_file) as f:
            info['clips'] = json.load(f).get('clips', {})
    only = set(a.clips.split(',')) if a.clips else None
    for split in a.splits.split(','):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
        for fn in sorted(os.listdir(os.path.join(a.dets, split))):
            clip = fn[:-4]
            path = os.path.join(a.out, split, fn)
            if os.path.exists(path) or (only is not None and clip not in only):
                continue
            t0 = time.perf_counter()
            d = np.load(os.path.join(a.dets, split, fn))
            n = int(d['n_frames'])
            rows = track_clip(d, n, make_tracker)
            n_raw = len(rows)
            if len(rows):
                rows = linear_interpolation(rows, interval=20)
                rows = gaussian_smooth(rows, tau=10)
                rows = rows[np.lexsort((rows[:, 1], rows[:, 0]))]
            xyxy = np.stack([rows[:, 2], rows[:, 3], rows[:, 2] + rows[:, 4], rows[:, 3] + rows[:, 5]], 1) if len(rows) \
                else np.zeros((0, 4))
            np.savez_compressed(path, frame=rows[:, 0].astype(np.int32), track_id=rows[:, 1].astype(np.int32),
                                xyxy=xyxy.astype(np.float32), score=rows[:, 6].astype(np.float32),
                                interp=(rows[:, 8] < 0) if len(rows) else np.zeros(0, bool), n_frames=n)
            info['clips'][f'{split}/{clip}'] = {'seconds': time.perf_counter() - t0, 'rows_raw': n_raw,
                                                'rows': int(len(rows)),
                                                'tracks': int(len(np.unique(rows[:, 1]))) if len(rows) else 0}
            with open(run_file, 'w') as f:
                json.dump(info, f, indent=1)
            print(f'[{split}] {clip}: {info["clips"][f"{split}/{clip}"]}', flush=True)


if __name__ == '__main__':
    main()
