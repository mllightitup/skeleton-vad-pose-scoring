"""
Build the TensorRT FP16 engine of the RF-DETR 2XL detector (dynamic batch 1..32, optimised for 16).
Environment: requirements.txt (Python 3.14).

    python -m annotation.export_detector --out_dir data/engines

Writes rfdetr-2xl_fp16.trt (+ .onnx, .json and .rfdetr.json metadata) to --out_dir; an existing engine is kept.
The engine is then used by `python -m annotation.detect --engine <out_dir>/rfdetr-2xl_fp16.trt`.
"""
import argparse
import os
import time

from annotation.detect import load_detector


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out_dir', default='data/engines')
    a = p.parse_args()
    path = os.path.join(a.out_dir, 'rfdetr-2xl_fp16.trt')
    if os.path.exists(path):
        print(f'exists: {path}')
        return
    model = load_detector()
    t = time.perf_counter()
    model.export(format='tensorrt', fp16=True, dynamic_batch=True, batch_size=16, max_batch_size=32,
                 output_dir=a.out_dir, output_name='rfdetr-2xl_fp16', trt_timing_cache=f'{a.out_dir}/rfdetr_timing.cache',
                 trt_metadata=True)
    print(f'built {path} in {time.perf_counter() - t:.0f} s', flush=True)


if __name__ == '__main__':
    main()
