"""
TensorRT FP16 engine for ViTPose++-H (heatmap output), and the runner annotation/pose.py uses.
Environment: requirements.txt (Python 3.14). The weights are downloaded from the Hugging Face hub
(usyd-community/vitpose-plus-huge) on first use.

    python -m annotation.trt_vitpose build --engine data/engines/vitpose-plus-huge_fp16.engine

TensorRT 11 is strongly typed: FP16 has to be in the ONNX graph, so the model is exported from PyTorch already in
FP16 (inputs FP16), with the ViTPose++ expert index fixed to COCO (0). Dynamic batch 1..max_batch.
"""
import argparse
import os

import torch

from annotation.vitpose import COCO_FLIP_PAIRS, VitPoseRunner, boxes_to_center_scale, crop, decode_heatmaps


class _Heatmaps(torch.nn.Module):
    def __init__(self, model, plus):
        super().__init__()
        self.model, self.plus = model, plus

    def forward(self, pixel_values):
        kw = {'dataset_index': torch.zeros(pixel_values.shape[0], dtype=torch.long, device=pixel_values.device)} \
            if self.plus else {}
        return self.model(pixel_values=pixel_values, **kw).heatmaps


def build(model_id, engine_path, max_batch=256, opt_batch=128, workspace_gb=8):
    import tensorrt as trt
    r = VitPoseRunner(model_id, dtype=torch.float16, flip=False)
    wrapper = _Heatmaps(r.model, r.plus).eval()
    onnx_path = engine_path.replace('.engine', '.onnx')
    os.makedirs(os.path.dirname(engine_path), exist_ok=True)
    x = torch.randn(2, 3, 256, 192, device='cuda', dtype=torch.float16)
    torch.onnx.export(wrapper, (x,), onnx_path, input_names=['pixel_values'], output_names=['heatmaps'],
                      dynamic_shapes={'pixel_values': {0: torch.export.Dim('batch', min=1, max=max_batch)}},
                      opset_version=20, dynamo=True, external_data=True)
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        raise RuntimeError('ONNX parse failed: ' + '; '.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    profile = builder.create_optimization_profile()
    profile.set_shape('pixel_values', (1, 3, 256, 192), (opt_batch, 3, 256, 192), (max_batch, 3, 256, 192))
    config.add_optimization_profile(profile)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError('engine build failed')
    with open(engine_path, 'wb') as f:
        f.write(blob)
    return engine_path


class TrtVitPoseRunner:
    """Same interface as annotation.vitpose.VitPoseRunner (__call__ and heatmaps), backed by a TensorRT engine."""
    def __init__(self, engine_path, flip=True):
        import tensorrt as trt
        self.trt = trt
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        with open(engine_path, 'rb') as f:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.flip = flip
        perm = list(range(17))
        for a, b in COCO_FLIP_PAIRS:
            perm[a], perm[b] = b, a
        self.flip_perm = torch.tensor(perm, device='cuda')

    def _run(self, x):
        x = x.half().contiguous()
        self.ctx.set_input_shape('pixel_values', tuple(x.shape))
        out = torch.empty(tuple(self.ctx.get_tensor_shape('heatmaps')), dtype=torch.float16, device='cuda')
        self.ctx.set_tensor_address('pixel_values', x.data_ptr())
        self.ctx.set_tensor_address('heatmaps', out.data_ptr())
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        return out.float()

    @torch.inference_mode()
    def heatmaps(self, x):
        hm = self._run(x)
        if self.flip:
            hf = self._run(x.flip(-1))
            hm = (hm + hf[:, self.flip_perm].flip(-1)) * 0.5
        return hm

    @torch.inference_mode()
    def __call__(self, images, frame_idx, xyxy, batch=128):
        out = []
        for s in range(0, len(xyxy), batch):
            c, roi = boxes_to_center_scale(xyxy[s:s + batch])
            x = crop(images, frame_idx[s:s + batch], c, roi)
            out.append(decode_heatmaps(self.heatmaps(x), c, roi).cpu())
        return torch.cat(out) if out else torch.zeros(0, 17, 3)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('cmd', choices=['build'])
    p.add_argument('--model', default='usyd-community/vitpose-plus-huge')
    p.add_argument('--engine', required=True)
    p.add_argument('--max_batch', type=int, default=256)
    a = p.parse_args()
    print('engine written to', build(a.model, a.engine, a.max_batch))


if __name__ == '__main__':
    main()
