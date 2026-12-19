"""Exact release SADL on already gathered, sample-aligned features."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .._sadl.group import Group
from .._sadl.module import SIGReg
from .._sadl.regularizers import CanonicalCapacityMatching
from .._sadl.streaming import configure_streaming_sigreg


class OfficialSADL(Group, nn.Module):
    """One logical group, batch first. Owns the reference cache and projection RNG."""

    def __init__(self, seed: int, execution: str = "eager", enabled: bool = True):
        super().__init__()
        if execution not in {"eager", "streaming", "sadl_fast"}:
            raise ValueError(f"Unknown SADL execution: {execution}")
        self.execution = execution
        self.enabled = enabled
        self.contract = {"seed": seed}
        endpoint = SIGReg(knots=17, num_proj=1024)
        self.regularizer = CanonicalCapacityMatching(
            endpoint,
            output_weight=0.015,
            bridge_weight=0.01 if enabled else 0.0,
            ridge=1e-3,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
        )
        if execution != "eager":
            configure_streaming_sigreg(endpoint, compile_kernels=execution == "sadl_fast")

    def forward(self, h: torch.Tensor, z: torch.Tensor, step: int) -> dict[str, torch.Tensor]:
        if h.ndim == z.ndim == 2:
            h, z = h[:, None, :], z[:, None, :]
        if h.ndim != 3 or z.ndim != 3 or h.shape[:2] != z.shape[:2]:
            raise ValueError("Expected paired H and Z with matching [B,T] axes")
        if min(*h.shape, *z.shape) < 1 or h.shape[0] * h.shape[1] < 2:
            raise ValueError("SADL requires at least two observations and nonempty feature axes")
        if not h.is_floating_point() or not z.is_floating_point() or h.device != z.device:
            raise ValueError("H and Z must be floating point tensors on the same device")
        if not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        if self.execution == "sadl_fast" and not h.is_cuda:
            raise ValueError("sadl_fast requires CUDA. Use streaming for uncompiled CPU parity.")
        result = self._regularize_group(h, z, step)
        # Snapshot diagnostics that otherwise alias the shape-dependent cache.
        for key in ("output_collapse_reference", "output_energy_scale"):
            result[key] = result[key].clone()
        return result


# Legacy V2 fixed-ridge entropy variant retained for compatibility and diagnostics.
def rankme_effective_rank(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Differentiable RankMe effective rank exp(H(p)) on centered representations [N, D] in FP32."""
    x32 = x.float()
    xc = x32 - x32.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    s2 = s**2
    p = s2 / (s2.sum() + eps)
    entropy = -(p * torch.log(p + eps)).sum()
    return torch.exp(entropy)


@torch.no_grad()
def var_energy_ratio(x: torch.Tensor, eps: float = 1e-8) -> float:
    """Fraction of total representation energy carried by sample-to-sample variation vs shared mean."""
    x32 = x.float()
    mu = x32.mean(dim=0, keepdim=True)
    total_energy = (x32**2).sum()
    var_energy = ((x32 - mu) ** 2).sum()
    return float((var_energy / (total_energy + eps)).item())


def exact_regularized_cca_singular_values(
    h: torch.Tensor,
    z_det: torch.Tensor,
    ridge: float = 1e-3,
) -> torch.Tensor:
    """Computes EXACT singular values of (Sigma_HH + ridge*I)^{-1/2} Sigma_HZ (Sigma_ZZ + ridge*I)^{-1/2}.

    Uses the exact dual thin-SVD identity so it works identically for N < D and N >= D
    in value. Gradients through U can be undefined at repeated singular values.
    """
    h32 = h.float()
    z32 = z_det.float()
    n = max(1, h32.shape[0])
    scale = float(n) ** 0.5

    hc = (h32 - h32.mean(dim=0, keepdim=True)) / scale
    zc = (z32 - z32.mean(dim=0, keepdim=True)) / scale

    # Full-covariance whitening in exact active sample subspace (no diagonal approximation!)
    u_h, s_h, _ = torch.linalg.svd(hc, full_matrices=False)
    with torch.no_grad():
        u_z, s_z, _ = torch.linalg.svd(zc, full_matrices=False)
        w_z = s_z / torch.sqrt(s_z.pow(2) + ridge)

    w_h = s_h / torch.sqrt(s_h.pow(2) + ridge)
    # B = diag(w_h) @ (U_h^T @ U_z) @ diag(w_z); singular values equal exact ridge-CCA canonical correlations
    b_mat = (w_h.unsqueeze(1) * (u_h.T @ u_z)) * w_z.unsqueeze(0)
    return torch.linalg.svdvals(b_mat)


def regularized_canonical_transmission(
    h: torch.Tensor,
    z_det: torch.Tensor,
    ridge: float = 1e-3,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Effective rank k_tr = exp(H(rho^2 / sum(rho^2))) of exact ridge-regularized canonical correlations."""
    rho = exact_regularized_cca_singular_values(h, z_det, ridge=ridge)
    rho2 = rho.pow(2)
    p = rho2 / (rho2.sum() + eps)
    ent = -(p * torch.log(p + eps)).sum()
    return torch.exp(ent)


def sadl_supply_loss(
    h: torch.Tensor,
    z: torch.Tensor,
    demand_reg_loss: torch.Tensor,
    ridge: float = 1e-3,
    eps: float = 1e-4,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Legacy V2 fixed-ridge entropy variant. Use OfficialSADL in new experiments."""
    z_det = z.detach().float()
    h32 = h.float()

    # Demand side (from stop-grad Z)
    q_reg = torch.exp(-0.05 * demand_reg_loss.detach().float().clamp(0.0, 20.0))
    q_exc = rankme_effective_rank(z_det)
    q = q_reg * q_exc

    # Supply side (gradients flow directly into encoder representation H!)
    k_exc = rankme_effective_rank(h32)
    k_tr = regularized_canonical_transmission(h32, z_det, ridge=ridge)
    k = torch.minimum(k_exc, k_tr)

    deficit = F.relu(torch.log(q + eps) - torch.log(k + eps))
    loss = deficit**2

    metrics = {
        "sadl/demand_q": float(q.item()),
        "sadl/supply_k": float(k.item()),
        "sadl/k_exc_rankme_H": float(k_exc.item()),
        "sadl/k_tr_exact_cca": float(k_tr.item()),
        "sadl/q_exc_rankme_Z": float(q_exc.item()),
        "sadl/active": float((k < q).float().item()),
        "manifold/var_energy_ratio_H": var_energy_ratio(h32),
    }
    return loss, metrics
