"""
Prepare a dataset for the annotation pipeline: write raw/frame_counts.json and, for Avenue and UBnormal, extract the
videos and write raw/videos.json (the layout annotation/frames.py reads; point STG_RAW at <root>/raw).
Environment: requirements.txt.

    python -m annotation.prepare_dataset shanghaitech    # root data/ShanghaiTech
    python -m annotation.prepare_dataset avenue          # root data/Avenue
    python -m annotation.prepare_dataset ubnormal        # root data/UBnormal

ShanghaiTech: expects the public archive unpacked as data/ShanghaiTech/raw/training/videos/<clip>.avi and
data/ShanghaiTech/raw/testing/frames/<clip>/NNN.jpg; only the frames are counted.

CUHK Avenue: expects data/Avenue/raw/Avenue_Dataset.zip and data/Avenue/raw/ground_truth_demo.zip (the public archives).
  - videos are extracted to raw/videos/{train,test}/NN.avi;
  - clips are named as ShanghaiTech clips of one camera, 01_00NN, so that the unchanged STG-NF code can read them with
    --dataset ShanghaiTech --data_dir data/Avenue/stgnf/ and --pose_path_train / --pose_path_test;
  - frame labels (1 = abnormal) come from the per-pixel masks of ground_truth_demo/testing_label_mask/N_label.mat
    (a frame is abnormal when its mask is not empty) and go to data/Avenue/stgnf/ShanghaiTech/gt/test_frame_mask/.

UBnormal: expects data/UBnormal/raw/UBnormal.zip (the public archive), plus the clip lists and frame labels that
STG-NF uses for UBnormal: data/UBnormal/pose/{train,validation,test}/<clip>_alphapose_tracked_person.json (only the file
names are used, to assign every clip to its split) and data/UBnormal/gt/<clip>_tracks.txt (numpy arrays of frame labels,
only compared with the video lengths). The videos of the normal training, validation and test clips are extracted to
raw/videos/SceneN/<clip>.mp4; the abnormal training clips are not needed in the unsupervised setting and are skipped.
The frame labels of the validation clips are then built from the track files of the dataset (ubnormal_validation_labels).
"""
import json
import os
import sys
import zipfile

import numpy as np

from utils import pose_store


def count_frames(path):
    import av
    with av.open(path) as container:
        return sum(1 for _ in container.decode(container.streams.video[0]))


def avenue(root='data/Avenue'):
    import scipy.io
    raw = os.path.join(root, 'raw')
    videos, counts = {'train': {}, 'test': {}}, {'train': {}, 'test': {}}
    with zipfile.ZipFile(os.path.join(raw, 'Avenue_Dataset.zip')) as z:
        for m in z.infolist():
            parts = m.filename.replace('\\', '/').split('/')
            if not m.filename.lower().endswith('.avi') or len(parts) < 2:
                continue
            split = {'training_videos': 'train', 'testing_videos': 'test'}.get(parts[-2])
            num = os.path.splitext(parts[-1])[0]
            if split is None or not num.isdigit():
                continue
            rel = os.path.join('videos', split, '%02d.avi' % int(num))
            dst = os.path.join(raw, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst) or os.path.getsize(dst) != m.file_size:
                with z.open(m) as src, open(dst, 'wb') as out:
                    while chunk := src.read(1 << 20):
                        out.write(chunk)
            clip = '01_%04d' % int(num)
            videos[split][clip] = rel.replace('\\', '/')
            counts[split][clip] = count_frames(dst)
    gt_dir = os.path.join(root, 'stgnf', 'ShanghaiTech', 'gt', 'test_frame_mask')
    os.makedirs(gt_dir, exist_ok=True)
    report = []
    with zipfile.ZipFile(os.path.join(raw, 'ground_truth_demo.zip')) as z:
        for m in z.infolist():
            name = os.path.basename(m.filename)
            if not name.endswith('_label.mat'):
                continue
            num = int(name.split('_')[0])
            with z.open(m) as f:
                vol = scipy.io.loadmat(f)['volLabel'].ravel()
            labels = np.array([int(np.asarray(mask).any()) for mask in vol], dtype=np.uint8)
            clip = '01_%04d' % num
            n = counts['test'][clip]
            report.append((clip, n, len(labels), int(labels.sum())))
            if len(labels) != n:  # the label volume and the decoded video may differ by a frame at the end
                labels = np.concatenate([labels, np.full(max(n - len(labels), 0), labels[-1], np.uint8)])[:n]
            np.save(os.path.join(gt_dir, clip + '.npy'), labels)
    with open(os.path.join(raw, 'videos.json'), 'w') as f:
        json.dump(videos, f, indent=1)
    with open(os.path.join(raw, 'frame_counts.json'), 'w') as f:
        json.dump(counts, f, indent=1)
    print('train: {} clips, {} frames; test: {} clips, {} frames'.format(
        len(counts['train']), sum(counts['train'].values()), len(counts['test']), sum(counts['test'].values())))
    print('test labels: {} abnormal frames of {}'.format(sum(r[3] for r in report), sum(r[2] for r in report)))
    bad = [r for r in report if r[1] != r[2]]
    print('clips whose label volume and video differ in length (clip, video frames, labels):', [r[:3] for r in bad])


def shanghaitech(root='data/ShanghaiTech'):
    raw = os.path.join(root, 'raw')
    counts = {'train': {}, 'test': {}}
    for fn in sorted(os.listdir(os.path.join(raw, 'training', 'videos'))):
        if fn.endswith('.avi'):
            counts['train'][fn[:-4]] = count_frames(os.path.join(raw, 'training', 'videos', fn))
    for clip in sorted(os.listdir(os.path.join(raw, 'testing', 'frames'))):
        counts['test'][clip] = sum(f.endswith('.jpg') for f in os.listdir(os.path.join(raw, 'testing', 'frames', clip)))
    with open(os.path.join(raw, 'frame_counts.json'), 'w') as f:
        json.dump(counts, f, indent=1)
    for s in counts:
        print('{}: {} clips, {} frames'.format(s, len(counts[s]), sum(counts[s].values())))


def ubnormal_validation_labels(root='data/UBnormal'):
    """Frame labels of the validation clips (1 = normal, 0 = abnormal, as the test arrays of data/UBnormal/gt), written
    to data/UBnormal/gt_validation_frames/<clip>_tracks.txt.

    The data package of STG-NF holds frame-level arrays only for the test clips. For the validation clips data/UBnormal/gt
    holds the original track files of UBnormal: text lines "object id, first frame, end frame" for every abnormal object
    (normal clips have no file). In the test arrays an object "id, 0, 450" of a 451-frame clip makes frames 0..449
    abnormal, so the end frame is exclusive. The clip lengths come from raw/frame_counts.json.
    """
    with open(os.path.join(root, 'raw', 'frame_counts.json')) as f:
        counts = json.load(f)['validation']
    out = os.path.join(root, 'gt_validation_frames')
    os.makedirs(out, exist_ok=True)
    for clip, n in sorted(counts.items()):
        src = os.path.join(root, 'gt', clip + '_tracks.txt')
        rows = np.loadtxt(src, delimiter=',', ndmin=2) if os.path.exists(src) else np.zeros((0, 3))
        labels = np.ones(n)
        for _, start, end in rows:
            labels[int(start):int(end)] = 0
        with open(os.path.join(out, clip + '_tracks.txt'), 'wb') as f:
            np.save(f, labels)
    print('validation labels: {} clips -> {}'.format(len(counts), out))


def ubnormal(root='data/UBnormal'):
    raw = os.path.join(root, 'raw')
    suffix = '_alphapose_tracked_person.json'
    split_of = {}
    for split in ('train', 'validation', 'test'):
        for fn in pose_store.listdir(os.path.join(root, 'pose', split)):
            if fn.endswith(suffix):
                split_of[fn[:-len(suffix)]] = split
    videos = {s: {} for s in ('train', 'validation', 'test')}
    counts = {s: {} for s in ('train', 'validation', 'test')}
    with zipfile.ZipFile(os.path.join(raw, 'UBnormal.zip')) as z:
        for m in z.infolist():
            parts = m.filename.replace('\\', '/').split('/')
            clip = os.path.splitext(parts[-1])[0]
            if not m.filename.lower().endswith('.mp4') or clip not in split_of or len(parts) != 2:
                continue
            scene = parts[0]
            if not (scene.startswith('Scene') and scene[5:].isdigit()):
                continue
            rel = os.path.join('videos', scene, clip + '.mp4')
            dst = os.path.join(raw, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst) or os.path.getsize(dst) != m.file_size:
                with z.open(m) as src, open(dst, 'wb') as out:
                    while chunk := src.read(1 << 22):
                        out.write(chunk)
            split = split_of[clip]
            videos[split][clip] = rel.replace('\\', '/')
            counts[split][clip] = count_frames(dst)
    with open(os.path.join(raw, 'videos.json'), 'w') as f:
        json.dump(videos, f, indent=1)
    with open(os.path.join(raw, 'frame_counts.json'), 'w') as f:
        json.dump(counts, f, indent=1)
    for s in videos:
        print('{}: {} clips, {} frames'.format(s, len(counts[s]), sum(counts[s].values())))
    gt = os.path.join(root, 'gt')
    diff = [(c, n, len(np.load(os.path.join(gt, c + '_tracks.txt')))) for c, n in counts['test'].items()]
    print('test clips whose video length differs from the released frame labels:', [d for d in diff if d[1] != d[2]][:10],
          'of', len(diff))
    ubnormal_validation_labels(root)


if __name__ == '__main__':
    {'shanghaitech': shanghaitech, 'avenue': avenue, 'ubnormal': ubnormal}[sys.argv[1]]()
