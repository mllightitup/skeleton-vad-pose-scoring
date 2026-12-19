"""
STG-NF model, based on https://github.com/y0ast/Glow-PyTorch.

Forward only: a pose segment x [B, C, T, V] is mapped to z of the same shape, and the model returns
z together with the negative log-likelihood of x in bits per dimension.
"""
import math

import torch
import torch.nn as nn

from models.STG_NF.graph import Graph
from models.STG_NF.modules_pose import ActNorm2d, InvertibleConv1x1, Permute2d, SqueezeLayer, gaussian_likelihood
from models.STG_NF.stgcn import st_gcn
from models.STG_NF.utils import split_feature


def get_stgcn(in_channels, hidden_channels, out_channels, temporal_kernel_size=9, spatial_kernel_size=2, first=False):
    kernel_size = (temporal_kernel_size, spatial_kernel_size)
    if hidden_channels == 0:
        return nn.ModuleList((st_gcn(in_channels, out_channels, kernel_size, 1, residual=(not first)),))
    return nn.ModuleList((
        st_gcn(in_channels, hidden_channels, kernel_size, 1, residual=(not first)),
        st_gcn(hidden_channels, out_channels, kernel_size, 1, residual=(not first)),
    ))


class FlowStep(nn.Module):
    """ActNorm -> channel permutation -> affine coupling whose shift/scale come from an ST-GCN."""

    def __init__(self, in_channels, hidden_channels, actnorm_scale, flow_permutation, LU_decomposed,
                 temporal_kernel_size=4, edge_importance_weighting=False, first=False, strategy='uniform',
                 max_hops=8):
        super().__init__()
        g = Graph(strategy=strategy, max_hop=max_hops)
        # adjacency matrix: a non-persistent buffer so it follows .to(device) and stays out of checkpoints
        self.register_buffer('A', torch.from_numpy(g.A).float(), persistent=False)

        self.actnorm = ActNorm2d(in_channels, actnorm_scale)

        if flow_permutation == "invconv":
            self.invconv = InvertibleConv1x1(in_channels, LU_decomposed=LU_decomposed)
            self.flow_permutation = lambda z, logdet: self.invconv(z, logdet)
        elif flow_permutation == "shuffle":
            self.shuffle = Permute2d(in_channels, shuffle=True)
            self.flow_permutation = lambda z, logdet: (self.shuffle(z), logdet)
        else:  # 'permute' (and the checkpoints' 'invcov' typo) reverse the channel order
            self.reverse = Permute2d(in_channels, shuffle=False)
            self.flow_permutation = lambda z, logdet: (self.reverse(z), logdet)

        self.block = get_stgcn(in_channels // 2, hidden_channels, in_channels,
                               temporal_kernel_size=temporal_kernel_size, spatial_kernel_size=self.A.size(0),
                               first=first)
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList([nn.Parameter(torch.ones(self.A.size())) for _ in self.block])
        else:
            self.edge_importance = None

    def forward(self, input, logdet):
        z, logdet = self.actnorm(input, logdet)
        z, logdet = self.flow_permutation(z, logdet)

        # affine coupling: z2 <- (z2 + shift(z1)) * scale(z1)
        z1, z2 = split_feature(z, "split")
        if len(z1.shape) == 3:
            z1 = z1.unsqueeze(dim=1)
        if len(z2.shape) == 3:
            z2 = z2.unsqueeze(dim=1)
        # The clone is not cosmetic: z1 is a strided channel slice of z, and cuDNN computes the weight
        # gradient of a strided input with a different reduction order. Keeping the contiguous copy
        # keeps training bit-identical to the original code.
        h = z1.clone()
        for i, gcn in enumerate(self.block):
            h, _ = gcn(h, self.A if self.edge_importance is None else self.A * self.edge_importance[i])
        shift, scale = split_feature(h, "cross")
        if len(scale.shape) == 3:
            scale = scale.unsqueeze(dim=1)
        if len(shift.shape) == 3:
            shift = shift.unsqueeze(dim=1)
        scale = torch.sigmoid(scale + 2.) + 1e-6
        z2 = z2 + shift
        z2 = z2 * scale
        logdet = torch.sum(torch.log(scale), dim=[1, 2, 3]) + logdet
        return torch.cat((z1, z2), dim=1), logdet


class FlowNet(nn.Module):
    def __init__(self, pose_shape, hidden_channels, K, L, actnorm_scale, flow_permutation, LU_decomposed,
                 edge_importance=False, temporal_kernel_size=None, strategy='uniform', max_hops=8):
        super().__init__()
        self.layers = nn.ModuleList()
        self.output_shapes = []
        C, T, V = pose_shape
        for i in range(L):
            if i > 1:
                C, T, V = C * 2, T // 2, V
                self.layers.append(SqueezeLayer(factor=2))
                self.output_shapes.append([-1, C, T, V])
            if temporal_kernel_size is None:
                temporal_kernel_size = T // 2 + 1
            for k in range(K):
                self.layers.append(FlowStep(
                    in_channels=C, hidden_channels=hidden_channels, actnorm_scale=actnorm_scale,
                    flow_permutation=flow_permutation, LU_decomposed=LU_decomposed,
                    temporal_kernel_size=temporal_kernel_size, edge_importance_weighting=edge_importance,
                    first=(k == 0), strategy=strategy, max_hops=max_hops))
                self.output_shapes.append([-1, C, T, V])

    def forward(self, z):
        logdet = torch.zeros(z.shape[0], device=z.device)
        for layer in self.layers:
            z, logdet = layer(z, logdet)
        return z, logdet


class STG_NF(nn.Module):
    def __init__(self, pose_shape, hidden_channels, K, L, actnorm_scale, flow_permutation, LU_decomposed, R=0,
                 edge_importance=False, temporal_kernel_size=None, strategy='uniform', max_hops=8):
        super().__init__()
        self.flow = FlowNet(pose_shape=pose_shape, hidden_channels=hidden_channels, K=K, L=L,
                            actnorm_scale=actnorm_scale, flow_permutation=flow_permutation,
                            LU_decomposed=LU_decomposed, edge_importance=edge_importance,
                            temporal_kernel_size=temporal_kernel_size, strategy=strategy, max_hops=max_hops)
        self.R = R
        C, T, V = self.flow.output_shapes[-1][1:]
        # Gaussian prior parameters [mean | log-std]: N(0, 1), N(R, 1) for normal and N(-R, 1) for abnormal samples
        self.register_buffer("prior_h", torch.zeros([1, C * 2, T, V]))
        self.register_buffer("prior_h_normal", torch.concat((torch.ones([C, T, V]) * self.R, torch.zeros([C, T, V])), dim=0))
        self.register_buffer("prior_h_abnormal", torch.concat((torch.ones([C, T, V]) * self.R * -1, torch.zeros([C, T, V])), dim=0))

    def prior(self, data, label=None):
        if label is None:
            h = self.prior_h.repeat(data.shape[0], 1, 1, 1)
        else:
            # same values as masked assignment, without the host sync that boolean indexing needs
            lbl = label.view(-1, 1, 1, 1)
            h = torch.where(lbl == 1, self.prior_h_normal,
                            torch.where(lbl == -1, self.prior_h_abnormal, self.prior_h))
        return split_feature(h, "split")

    def forward(self, x, label=None):
        b, c, t, v = x.shape
        z, objective = self.flow(x)
        mean, logs = self.prior(x, label)
        objective += gaussian_likelihood(mean, logs, z)
        nll = (-objective) / (math.log(2.0) * c * t * v)  # bits per dimension
        return z, nll

    def set_actnorm_init(self):
        for m in self.modules():
            if isinstance(m, ActNorm2d):
                m.inited = True
