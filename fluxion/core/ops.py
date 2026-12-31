"""Numerical helpers shared by every Fluxion model."""
import torch


class _SafeSqrt(torch.autograd.Function):
    """Exact sqrt forward; backward uses 0.5/sqrt(max(x, 1e-4)) so thin films (g*h < 1e-4, h < 10 um)
    cannot inject huge derivatives when training through many substeps."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return torch.sqrt(x.clamp_min(0.0))

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g * 0.5 / torch.sqrt(x.clamp_min(1e-4))


def ssqrt(x):
    return _SafeSqrt.apply(x)
