"""Clean MIT implementation of Sketched Isotropic Gaussian Regularizer (SIGReg) & TC-SIGReg.

References:
  - LeJEPA / SIGReg (Balestriero & LeCun, arXiv:2511.08544) — clean re-implementation from paper math.
  - TC-LeWM (Liu et al., arXiv:2607.26924) — entity/temporally centered residual regularization.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def vicreg_isotropy_loss(z_centered: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Clean MIT variance-hinge + off-diagonal covariance decorrelation on centered residuals [N, D]."""
    z32 = z_centered.float()
    n, d = z32.shape
    if n < 2:
        return z32.new_tensor(0.0)
    std = torch.sqrt(z32.var(dim=0, unbiased=False) + eps)
    var_loss = torch.relu(1.0 - std).mean()
    cov = (z32.T @ z32) / float(max(1, n - 1))  # [D, D]
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / float(d)
    return 2.0 * var_loss + 1.0 * cov_loss


def epps_pulley_sigreg(
    z: torch.Tensor,
    num_slices: int = 256,
    num_t: int = 17,
    t_max: float = 3.0,
    include_vicreg: bool = True,
) -> torch.Tensor:
    """V2 auxiliary sketch with optional covariance and variance penalties.

    Training keeps this contribution separate from SADL's reference demand.
    """
    z32 = z.float()
    _, d = z32.shape
    dirs = F.normalize(torch.randn(d, num_slices, device=z32.device, dtype=torch.float32), dim=0)
    proj = z32 @ dirs  # [N, S]

    t = torch.linspace(-t_max, t_max, num_t, device=z32.device, dtype=torch.float32)
    angles = proj.unsqueeze(-1) * t  # [N, S, T]
    ecf_real = torch.cos(angles).mean(dim=0)  # [S, T]
    ecf_imag = torch.sin(angles).mean(dim=0)  # [S, T]

    target_cf = torch.exp(-0.5 * (t**2))  # N(0, 1) characteristic function
    weight = torch.exp(-0.5 * (t**2))  # Gaussian quadrature weight
    sq_err = ((ecf_real - target_cf) ** 2 + ecf_imag**2) * weight
    # Finite-grid Epps-Pulley integral, averaged over slices.
    ep_integral = torch.trapezoid(sq_err, t, dim=-1).mean()
    if include_vicreg:
        return ep_integral * 5.0 + vicreg_isotropy_loss(z32)
    return ep_integral * float(z32.shape[0])


def tc_sigreg(
    z: torch.Tensor,
    entity_ids: torch.Tensor,
    num_slices: int = 256,
    fallback_global: bool = True,
    include_vicreg: bool = True,
) -> torch.Tensor:
    """Center groups with at least two observations, omitting singleton groups.

    When no group has a pair, fallback_global selects batch centering or zero.
    """
    z32 = z.float()
    residuals = []
    for eid in torch.unique(entity_ids):
        mask = entity_ids == eid
        if int(mask.sum().item()) >= 2:
            group_z = z32[mask]
            residuals.append(group_z - group_z.mean(dim=0, keepdim=True))

    if not residuals:
        if fallback_global:
            return epps_pulley_sigreg(
                z32 - z32.mean(dim=0, keepdim=True),
                num_slices=num_slices,
                include_vicreg=include_vicreg,
            )
        return z32.new_tensor(0.0)

    z_res = torch.cat(residuals, dim=0)
    return epps_pulley_sigreg(z_res, num_slices=num_slices, include_vicreg=include_vicreg)
