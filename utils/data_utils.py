"""Train-time pose augmentations. The matrices are built with torch here; applying them and the
normalisation is plain numpy (utils.pose_utils), so cache-building worker processes never import torch."""
import math

import torch

from utils.pose_utils import apply_pose_transform, normalize_pose  # noqa: F401  (re-exported)


def get_aff_trans_mat(sx=1, sy=1, tx=0, ty=0, rot=0, shearx=0., sheary=0., flip=False):
    """3x3 float32 affine matrix for transforming pose sequences; rot is in degrees.
    Built with torch matmuls exactly as before so the float32 matrices are unchanged."""
    cos_r = math.cos(math.radians(rot))
    sin_r = math.sin(math.radians(rot))
    flip_mat = torch.eye(3, dtype=torch.float32)
    if flip:
        flip_mat[0, 0] = -1.0
    trans_scale_mat = torch.tensor([[sx, 0, tx], [0, sy, ty], [0, 0, 1]], dtype=torch.float32)
    shear_mat = torch.tensor([[1, shearx, 0], [sheary, 1, 0], [0, 0, 1]], dtype=torch.float32)
    rot_mat = torch.tensor([[cos_r, -sin_r, 0], [sin_r, cos_r, 0], [0, 0, 1]], dtype=torch.float32)
    aff_mat = torch.matmul(rot_mat, trans_scale_mat)
    aff_mat = torch.matmul(shear_mat, aff_mat)
    aff_mat = torch.matmul(flip_mat, aff_mat)
    return aff_mat.numpy()


class PoseTransform:
    def __init__(self, sx=1, sy=1, tx=0, ty=0, rot=0, shearx=0., sheary=0., flip=False):
        self.trans_mat = get_aff_trans_mat(sx, sy, tx, ty, rot, shearx, sheary, flip)

    def __call__(self, x):
        return apply_pose_transform(x, self.trans_mat)


# Train-time augmentations; the first --num_transform of them are used (default 2: identity and mirror)
trans_list = [
    PoseTransform(flip=False),  # 0
    PoseTransform(flip=True),  # 1
    PoseTransform(flip=False, shearx=0.1, sheary=0.1),  # 2
    PoseTransform(flip=True, shearx=0.1, sheary=0.1),  # 3
    PoseTransform(flip=False, shearx=0, sheary=0.1),  # 4
    PoseTransform(flip=True, shearx=0, sheary=0.1),  # 5
    PoseTransform(flip=False, shearx=0.1, sheary=0),  # 6
    PoseTransform(flip=True, shearx=0.1, sheary=0),  # 7
]
