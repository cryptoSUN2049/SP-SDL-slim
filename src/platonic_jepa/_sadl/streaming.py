"""Encoder and SIGReg execution paths; objective and parameters are unchanged."""
from types import MethodType

import torch


def _moments(projected, knots, phi, weights):
    phases = projected.unsqueeze(-1) * knots
    cosine = phases.cos().mean(-3)
    sine = phases.sin().mean(-3)
    loss = (((cosine - phi).square() + sine.square()) @ weights)
    return (loss * projected.size(-2)).mean(), cosine, sine


def _moment_backward(projected, knots, phi, weights, cosine, sine, gradient):
    phases = projected.unsqueeze(-1) * knots
    derivative = (-(cosine - phi).unsqueeze(-3) * phases.sin()
                  + sine.unsqueeze(-3) * phases.cos())
    scale = 2.0 / cosine[..., 0].numel()
    return ((derivative * (knots * weights)).sum(-1) * (gradient * scale)).to(projected.dtype)


class _StreamingStatistic(torch.autograd.Function):
    @staticmethod
    def forward(ctx, projected, knots, phi, weights, forward, backward):
        loss, cosine, sine = forward(projected, knots, phi, weights)
        ctx.save_for_backward(projected, knots, phi, weights, cosine, sine)
        ctx.backward_kernel = backward
        return loss

    @staticmethod
    def backward(ctx, gradient):
        projected, knots, phi, weights, cosine, sine = ctx.saved_tensors
        result = ctx.backward_kernel(projected, knots, phi, weights, cosine, sine, gradient)
        return result, None, None, None, None, None


def configure_streaming_sigreg(regularizer, *, compile_kernels=True):
    """Save projected samples and moments, recomputing trigonometry in backward."""
    from .module import SIGReg
    if type(regularizer) is not SIGReg:
        raise ValueError('Streaming SIGReg requires the native SIGReg implementation')
    if any(buffer.requires_grad for buffer in (regularizer.t, regularizer.phi, regularizer.weights)):
        raise ValueError('Quadrature buffers must be fixed')
    options = {'emulate_precision_casts': True, 'fallback_random': True}
    forward = torch.compile(_moments, fullgraph=True, dynamic=False, options=options) if compile_kernels else _moments
    backward = torch.compile(_moment_backward, fullgraph=True, dynamic=False, options=options) if compile_kernels else _moment_backward

    def run(self, proj):
        # Keep sampling, normalization and the autocast projection identical to SIGReg.
        values = proj.float()
        directions = torch.randn(values.size(-1), self.num_proj, device=proj.device, dtype=torch.float32)
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
        projected = values @ directions
        return _StreamingStatistic.apply(projected, self.t, self.phi, self.weights,
                                         forward, backward).to(proj.dtype)

    regularizer.forward = MethodType(run, regularizer)
    return regularizer
