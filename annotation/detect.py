"""
Stage 1: person detection with RF-DETR 2XL on every frame of a dataset. Environment: requirements.txt (Python 3.14).

    python -m annotation.detect --out data/ShanghaiTech/annot/dets/rfdetr-2xl
    python -m annotation.detect --out data/UBnormal/annot/dets/rfdetr-2xl --splits test,validation,train \
        --engine data/engines/rfdetr-2xl_fp16.trt

Frames are read by annotation/frames.py (the raw data directory is STG_RAW, default data/ShanghaiTech/raw).
Writes one <clip>.npz per clip with the person detections (frame, xyxy in pixels, score) at a low score threshold
(0.05), so trackers can apply their own thresholds later, plus run.json with the settings and per-clip timing.
Without --engine the detector runs in FP32 (checkpoint of the rfdetr[plus] package); --engine selects the TensorRT FP16
engine built by annotation/export_detector.py. Already finished clips are skipped, so the run can be resumed;
--clips restricts a run to some clips (a quick test).
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from annotation.frames import clips, iter_batches

COCO_PERSON = 1  # RF-DETR returns COCO category ids


def load_detector():
    from rfdetr_plus.models.detection import RFDETR2XLarge
    return RFDETR2XLarge(num_classes=90)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', required=True)
    p.add_argument('--splits', default='test,train')
    p.add_argument('--clips', default=None, help='comma-separated clip names to process (default: all clips of the splits)')
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--threshold', type=float, default=0.05)
    p.add_argument('--engine', default=None,
                   help='TensorRT FP16 engine from annotation.export_detector; replaces the FP32 model')
    a = p.parse_args()

    if a.engine:
        from rfdetr import RFDETRInference
        model = RFDETRInference(a.engine)  # same predict(); person keeps COCO id 1 (checked against eager FP32)
        with open(os.path.splitext(a.engine)[0] + '.json') as f:
            meta = json.load(f)
        dtype = 'tensorrt-' + meta['build']['precision']
    else:
        model, dtype = load_detector(), 'fp32'
    info = {'model': 'rfdetr-2xl', 'engine': a.engine, 'threshold': a.threshold, 'shape': None, 'dtype': dtype,
            'batch': a.batch, 'classes': [COCO_PERSON],
            'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0), 'clips': {}}
    run_file = os.path.join(a.out, 'run.json')
    if os.path.exists(run_file):
        with open(run_file) as f:
            info['clips'] = json.load(f).get('clips', {})
    only = set(a.clips.split(',')) if a.clips else None
    for split in a.splits.split(','):
        os.makedirs(os.path.join(a.out, split), exist_ok=True)
        names = [c for c in clips(split) if only is None or c in only]
        for ci, clip in enumerate(names):
            path = os.path.join(a.out, split, clip + '.npz')
            if os.path.exists(path):
                continue
            t0 = time.perf_counter()
            frames, boxes, scores, n = [], [], [], 0
            for start, batch in iter_batches(split, clip, a.batch):
                imgs = list(batch.float().div_(255.0))
                with torch.inference_mode():
                    dets = model.predict(imgs, threshold=a.threshold)
                for i, d in enumerate(dets):
                    keep = d.class_id == COCO_PERSON
                    frames.append(np.full(int(keep.sum()), start + i, dtype=np.int32))
                    boxes.append(d.xyxy[keep].astype(np.float32))
                    scores.append(d.confidence[keep].astype(np.float32))
                n = start + len(imgs)
            np.savez_compressed(path, frame=np.concatenate(frames), xyxy=np.concatenate(boxes).reshape(-1, 4),
                                score=np.concatenate(scores), n_frames=n)
            dt = time.perf_counter() - t0
            info['clips'][f'{split}/{clip}'] = {'frames': n, 'seconds': dt, 'detections': int(sum(len(s) for s in scores))}
            with open(run_file, 'w') as f:
                json.dump(info, f, indent=1)
            print(f'[{split} {ci + 1}/{len(names)}] {clip}: {n} frames, {info["clips"][f"{split}/{clip}"]["detections"]} '
                  f'dets, {n / dt:.1f} fps', flush=True)


if __name__ == '__main__':
    main()
