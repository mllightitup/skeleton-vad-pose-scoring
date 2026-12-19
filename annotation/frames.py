"""
Frame sources of the pipeline: stage 1 (annotation/detect.py) and stage 3 (annotation/pose.py) read frames through
iter_batches(). The raw data directory is RAW = $STG_RAW, default data/ShanghaiTech/raw. Every raw directory holds
frame_counts.json: {"train": {clip: number of frames}, "test": {...}} ("validation" too for UBnormal); the clip names
are the names of the clips in the pose sets, and clips() lists them from it.

ShanghaiTech (no videos.json in the raw directory):
    raw/frame_counts.json
    raw/training/videos/<clip>.avi         training videos, e.g. 01_001.avi (decoded with PyAV on the CPU)
    raw/testing/frames/<clip>/NNN.jpg      test clips as folders of JPEG frames, e.g. 01_0014/000.jpg, 001.jpg, ...
                                           (the public archive's layout; read in sorted file-name order, decoded
                                           with nvJPEG on the GPU, so the clip order is the file-name order)
Avenue and UBnormal (the videos are decoded with PyAV for every split):
    raw/frame_counts.json
    raw/videos.json                        {split: {clip: video path relative to raw/}}
    raw/<video paths of videos.json>       Avenue: videos/{train,test}/NN.avi; UBnormal: videos/SceneN/<clip>.mp4
Both json files and the extracted videos are written by `python -m annotation.prepare_dataset avenue|ubnormal` from the
public archives; for ShanghaiTech frame_counts.json has to be written by hand: {split: {clip: number of frames}} with the
number of .jpg files of a test folder and the number of frames of a training video (only the clip names are read from it).
"""
import glob
import json
import os
import queue
import threading

import torch

RAW = os.environ.get('STG_RAW', 'data/ShanghaiTech/raw')


def clips(split):
    """Sorted clip names of a split, from raw/frame_counts.json."""
    with open(os.path.join(RAW, 'frame_counts.json')) as f:
        return sorted(json.load(f)[split])


def video_path(split, clip):
    """Path of the clip's video file, or None for the JPEG folders of the ShanghaiTech test split."""
    manifest = os.path.join(RAW, 'videos.json')
    if os.path.exists(manifest):
        with open(manifest) as f:
            return os.path.join(RAW, json.load(f)[split][clip])
    return None if split == 'test' else os.path.join(RAW, 'training', 'videos', clip + '.avi')


def _video_frames(path):
    import av
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        for frame in container.decode(stream):
            yield torch.from_numpy(frame.to_ndarray(format='rgb24')).permute(2, 0, 1)  # uint8 CHW


def iter_batches(split, clip, batch_size, device='cuda', prefetch=4):
    """Yield (first_frame_index, uint8 tensor [B, 3, H, W] on device) for one clip, in frame order."""
    path = video_path(split, clip)
    if path is None:
        from torchvision.io import decode_jpeg, read_file
        files = sorted(glob.glob(os.path.join(RAW, 'testing', 'frames', clip, '*.jpg')))
        for s in range(0, len(files), batch_size):
            data = [read_file(f) for f in files[s:s + batch_size]]
            yield s, torch.stack(decode_jpeg(data, device=device))
        return
    # training videos: decode on a background thread so the GPU never waits for the CPU decoder
    q = queue.Queue(maxsize=prefetch)

    def worker():
        buf, start = [], 0
        for frame in _video_frames(path):
            buf.append(frame)
            if len(buf) == batch_size:
                q.put((start, torch.stack(buf)))
                start += len(buf)
                buf = []
        if buf:
            q.put((start, torch.stack(buf)))
        q.put(None)

    threading.Thread(target=worker, daemon=True).start()
    while (item := q.get()) is not None:
        yield item[0], item[1].to(device, non_blocking=True)
