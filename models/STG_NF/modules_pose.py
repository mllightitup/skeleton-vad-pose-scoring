"""
STG-NF building blocks, based on https://github.com/y0ast/Glow-PyTorch.
Only the forward (x -> z) direction is kept: anomaly scoring never samples from the flow.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def gaussian_likelihood(mean, logs, x):
    """Sum over (C, T, V) of log N(x; mean, exp(logs)^2)."""
    p = -0.5 * (logs * 2.0 + ((x - mean) ** 2) / (torch.exp(logs * 2.0) + 1e-6) + math.log(2 * math.pi))
    return torch.sum(p, dim=[1, 2, 3])


class ActNorm2d(nn.Module):
    """Per-channel affine normalisation. The bias and log-scale are set from the first training batch
    (zero mean, unit variance per channel) and trained afterwards."""

    def __init__(self, num_features, scale=1.0):
        super().__init__()
        size = [1, num_features, 1, 1]
        self.bias = nn.Parameter(torch.zeros(*size))
        self.logs = nn.Parameter(torch.zeros(*size))
        self.num_features = num_features
        self.scale = scale
        self.inited = False

    def initialize_parameters(self, input):
        if not self.training:
            raise ValueError("In Eval mode, but ActNorm not inited")
        with torch.no_grad():
            bias = -torch.mean(input.clone(), dim=[0, 2, 3], keepdim=True)
            vars = torch.mean((input.clone() + bias) ** 2, dim=[0, 2, 3], keepdim=True)
            logs = torch.log(self.scale / (torch.sqrt(vars) + 1e-6))
            self.bias.data.copy_(bias.data)
            self.logs.data.copy_(logs.data)
            self.inited = True

    def forward(self, input, logdet):
        if not self.inited:
            self.initialize_parameters(input)
        input = input + self.bias
        input = input * torch.exp(self.logs)
        b, c, h, w = input.shape
        return input, logdet + torch.sum(self.logs) * h * w


class Permute2d(nn.Module):
    """Fixed channel permutation: reversed order, or a random shuffle drawn at construction."""

    def __init__(self, num_channels, shuffle):
        super().__init__()
        indices = torch.arange(num_channels - 1, -1, -1, dtype=torch.long)
        if shuffle:
            indices = indices[torch.randperm(num_channels)]
        # a device-side buffer avoids a host-to-device copy of the index on every call; not saved in checkpoints
        self.register_buffer('indices', indices, persistent=False)

    def forward(self, input):
        return input[:, self.indices, :, :]


class SqueezeLayer(nn.Module):
    """Halve T and double C (only used when --L > 2)."""

    def __init__(self, factor):
        super().__init__()
        self.factor = factor

    def forward(self, input, logdet=None):
        B, C, T, V = input.size()
        assert T % self.factor == 0, "T modulo factor is not 0"
        x = input.view(B, C, T // self.factor, self.factor, V).permute(0, 1, 3, 2, 4).contiguous()
        return x.view(B, C * self.factor, T // self.factor, V), logdet


class InvertibleConv1x1(nn.Module):
    """Learned 1x1 channel mixing (--flow_permutation invconv), LU-parameterised."""

    def __init__(self, num_channels, LU_decomposed):
        super().__init__()
        w_shape = [num_channels, num_channels]
        w_init = torch.linalg.qr(torch.randn(*w_shape))[0]
        if not LU_decomposed:
            self.weight = nn.Parameter(torch.Tensor(w_init))
        else:
            p, lower, upper = torch.lu_unpack(*torch.linalg.lu_factor(w_init))
            s = torch.diag(upper)
            self.register_buffer("p", p)
            self.register_buffer("sign_s", torch.sign(s))
            self.lower = nn.Parameter(lower)
            self.log_s = nn.Parameter(torch.log(torch.abs(s)))
            self.upper = nn.Parameter(torch.triu(upper, 1))
            self.register_buffer("l_mask", torch.tril(torch.ones(w_shape), -1), persistent=False)
            self.register_buffer("eye", torch.eye(*w_shape), persistent=False)
        self.w_shape = w_shape
        self.LU_decomposed = LU_decomposed

    def forward(self, input, logdet):
        b, c, h, w = input.shape
        if not self.LU_decomposed:
            weight, dlogdet = self.weight, torch.slogdet(self.weight)[1] * h * w
        else:
            lower = self.lower * self.l_mask + self.eye
            u = self.upper * self.l_mask.transpose(0, 1).contiguous()
            u += torch.diag(self.sign_s * torch.exp(self.log_s))
            weight = torch.matmul(self.p, torch.matmul(lower, u))
            dlogdet = torch.sum(self.log_s) * h * w
        return F.conv2d(input, weight.view(self.w_shape[0], self.w_shape[1], 1, 1)), logdet + dlogdet
