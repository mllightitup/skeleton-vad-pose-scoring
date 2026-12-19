"""
Batched GPU top-down pose estimation with ViTPose / ViTPose++ (Hugging Face transformers checkpoints).
Environment: requirements.txt. The ViTPose++-H weights (usyd-community/vitpose-plus-huge) are only loaded here to build
the TensorRT engine (annotation/trt_vitpose.py); the helpers (crop, decode_heatmaps) are shared with the engine runner.

Reproduces VitPoseImageProcessor (box padding 1.25 at the 192:256 aspect ratio, unbiased (UDP) affine crop with
bilinear sampling and zero fill, ImageNet normalisation; heatmap argmax + DARK refinement with a Gaussian of
sigma 0.8 / kernel 11, UDP back-transform) on the GPU, and adds the standard flip test (heatmaps of the mirrored
crop flipped back with left/right channels swapped, averaged), which the official ViTPose evaluation uses.
"""
import torch
import torch.nn.functional as F

COCO_FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def boxes_to_center_scale(xyxy, in_w=192, in_h=256, padding=1.25):
    """xyxy [N,4] -> center [N,2], size of the ROI in pixels [N,2] (w, h), as box_to_center_and_scale * 200."""
    x0, y0, x1, y1 = xyxy.unbind(-1)
    w, h = x1 - x0, y1 - y0
    center = torch.stack([x0 + w * 0.5, y0 + h * 0.5], -1)
    ar = in_w / in_h
    h = torch.where(w > ar * h, w / ar, h)
    w = torch.where(w < ar * h, h * ar, w)
    return center, torch.stack([w, h], -1) * padding


def crop(images, frame_idx, center, roi, out_w=192, out_h=256):
    """Bilinear UDP crops. images: uint8 [F,3,H,W]; frame_idx [N] -> float [N,3,out_h,out_w] normalised."""
    _, _, H, W = images.shape
    u = torch.arange(out_w, device=images.device, dtype=torch.float32)
    v = torch.arange(out_h, device=images.device, dtype=torch.float32)
    x = u[None, :] * (roi[:, 0:1] / (out_w - 1)) + (center[:, 0:1] - roi[:, 0:1] / 2)   # [N, out_w]
    y = v[None, :] * (roi[:, 1:2] / (out_h - 1)) + (center[:, 1:2] - roi[:, 1:2] / 2)   # [N, out_h]
    gx = (2 * x / (W - 1) - 1)[:, None, :].expand(-1, out_h, -1)
    gy = (2 * y / (H - 1) - 1)[:, :, None].expand(-1, -1, out_w)
    grid = torch.stack([gx, gy], -1)
    src = images[frame_idx].float()
    out = F.grid_sample(src, grid, mode='bilinear', padding_mode='zeros', align_corners=True) / 255.0
    return (out - MEAN.to(out.device)) / STD.to(out.device)


def _gaussian_kernel(sigma=0.8, radius=5, device='cpu'):
    t = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    return k / k.sum()


def decode_heatmaps(hm, center, roi):
    """Heatmaps [N,K,h,w] -> keypoints [N,K,3] (x, y in image pixels, score) with argmax + DARK + UDP."""
    N, K, h, w = hm.shape
    flat = hm.reshape(N, K, -1)
    score, idx = flat.max(-1)
    cx = (idx % w).float()
    cy = torch.div(idx, w, rounding_mode='floor').float()
    # DARK: Gaussian blur (scipy gaussian_filter, mode 'reflect' == torch 'symmetric'), log, 2nd-order Taylor step
    k = _gaussian_kernel(device=hm.device)
    r = (len(k) - 1) // 2
    x = hm.reshape(N * K, 1, h, w)
    x = _sym_pad(x, r)
    x = F.conv2d(x, k.view(1, 1, 1, -1))
    x = F.conv2d(x, k.view(1, 1, -1, 1))
    x = torch.log(x.clamp(0.001, 50)).reshape(N, K, h, w)
    xp = F.pad(x.reshape(N * K, 1, h, w), (1, 1, 1, 1), mode='replicate').reshape(N, K, h + 2, w + 2)
    ix, iy = cx.long() + 1, cy.long() + 1

    def at(dx, dy):
        return xp.gather(-1, (ix + dx).clamp(0, w + 1)[..., None, None].expand(-1, -1, h + 2, 1)).squeeze(-1) \
            .gather(-1, (iy + dy).clamp(0, h + 1)[..., None]).squeeze(-1)

    i_, ix1, ix1_, iy1, iy1_ = at(0, 0), at(1, 0), at(-1, 0), at(0, 1), at(0, -1)
    ix1y1, ix1_y1_ = at(1, 1), at(-1, -1)
    dx = 0.5 * (ix1 - ix1_)
    dy = 0.5 * (iy1 - iy1_)
    dxx = ix1 - 2 * i_ + ix1_
    dyy = iy1 - 2 * i_ + iy1_
    dxy = 0.5 * (ix1y1 - ix1 - iy1 + i_ + i_ - ix1_ - iy1_ + ix1_y1_)
    eps = torch.finfo(torch.float32).eps
    a, b, c, d = dxx + eps, dxy, dxy, dyy + eps
    det = a * d - b * c
    inv = torch.stack([d, -b, -c, a], -1) / det[..., None]
    cx = cx - (inv[..., 0] * dx + inv[..., 1] * dy)
    cy = cy - (inv[..., 2] * dx + inv[..., 3] * dy)
    # UDP back-transform to image coordinates
    px = cx * (roi[:, 0:1] / (w - 1)) + center[:, 0:1] - roi[:, 0:1] * 0.5
    py = cy * (roi[:, 1:2] / (h - 1)) + center[:, 1:2] - roi[:, 1:2] * 0.5
    return torch.stack([px, py, score], -1)


def _sym_pad(x, r):
    """'reflect' padding in the scipy sense (edge sample repeated), i.e. torch 'symmetric' padding."""
    left = x[..., :, :r].flip(-1)
    right = x[..., :, -r:].flip(-1)
    x = torch.cat([left, x, right], -1)
    top = x[..., :r, :].flip(-2)
    bottom = x[..., -r:, :].flip(-2)
    return torch.cat([top, x, bottom], -2)


class VitPoseRunner:
    def __init__(self, model_id='usyd-community/vitpose-plus-huge', device='cuda', dtype=torch.float32, flip=True):
        from transformers import VitPoseForPoseEstimation
        self.model = VitPoseForPoseEstimation.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        self.plus = getattr(self.model.config.backbone_config, 'num_experts', 1) > 1
        self.flip = flip
        self.dtype = dtype
        perm = list(range(17))
        for a, b in COCO_FLIP_PAIRS:
            perm[a], perm[b] = b, a
        self.flip_perm = torch.tensor(perm, device=device)

    @torch.inference_mode()
    def heatmaps(self, x):
        kw = {'dataset_index': torch.zeros(len(x), dtype=torch.long, device=x.device)} if self.plus else {}
        hm = self.model(pixel_values=x.to(self.dtype), **kw).heatmaps.float()
        if self.flip:
            hf = self.model(pixel_values=x.flip(-1).to(self.dtype), **kw).heatmaps.float()
            hm = (hm + hf[:, self.flip_perm].flip(-1)) * 0.5
        return hm

    @torch.inference_mode()
    def __call__(self, images, frame_idx, xyxy, batch=64):
        """images uint8 [F,3,H,W] (device), frame_idx long [N], xyxy float [N,4] -> keypoints [N,17,3] (cpu)."""
        out = []
        for s in range(0, len(xyxy), batch):
            c, roi = boxes_to_center_scale(xyxy[s:s + batch])
            x = crop(images, frame_idx[s:s + batch], c, roi)
            out.append(decode_heatmaps(self.heatmaps(x), c, roi).cpu())
        return torch.cat(out) if out else torch.zeros(0, 17, 3)
