"""Clean-room losses for Embodied JEPA World Models (Stage 1 OfficialSADL vs Stage 2 SP-SDL)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from platonic_jepa._sadl.module import SIGReg
from platonic_jepa.losses.sadl import OfficialSADL
from platonic_jepa.losses.spsdl import SPSDLRegularizer
from platonic_jepa.losses.spsdl_candidates import build_spsdl_candidate


def linear_cka(x: Tensor, y: Tensor, eps: float = 1e-6) -> Tensor:
    """Centered linear CKA similarity in [0, 1] between [N, D1] and [N, D2]."""
    xf = x.float()
    yf = y.float()
    xf = xf - xf.mean(dim=0, keepdim=True)
    yf = yf - yf.mean(dim=0, keepdim=True)
    xty = xf.T @ yf
    xtx = xf.T @ xf
    yty = yf.T @ yf
    hsic = (xty * xty).sum()
    denom = torch.sqrt((xtx * xtx).sum().clamp_min(eps)) * torch.sqrt((yty * yty).sum().clamp_min(eps))
    return (hsic / (denom + eps)).clamp(0.0, 1.0)


def tangent_alignment_loss(
    pred_m: Tensor,
    target_dz: Tensor,
    sem_fiber: Tensor | None = None,
    *,
    w_cos: float = 1.0,
    w_l1: float = 2.0,
    w_norm: float = 1.0,
    w_cka: float = 0.6,
    w_pair: float = 0.5,
    eps: float = 1e-6,
) -> dict[str, Tensor]:
    """Hybrid tangent-space alignment loss in T_{z_t} M_z."""
    pm = pred_m.float()
    dz = target_dz.float()
    dz_norm = dz.norm(dim=-1)
    pm_norm = pm.norm(dim=-1)
    valid = dz_norm > 1e-4

    if valid.any():
        cos_sim = F.cosine_similarity(pm[valid], dz[valid], dim=-1, eps=eps)
        loss_cos = (1.0 - cos_sim).mean()
        mean_cos = cos_sim.mean().detach()
    else:
        loss_cos = pm.sum() * 0.0
        mean_cos = pm.new_zeros(())

    loss_l1 = F.smooth_l1_loss(pm, dz, beta=0.05)
    loss_norm = F.smooth_l1_loss(pm_norm, dz_norm, beta=0.05)
    cka_m = linear_cka(pm, dz, eps=eps)
    loss_cka = 1.0 - cka_m
    if sem_fiber is not None:
        cka_sem = linear_cka(sem_fiber.float(), dz, eps=eps)
        loss_cka = 0.5 * loss_cka + 0.5 * (1.0 - cka_sem)
    else:
        cka_sem = cka_m

    pm_diff = pm - torch.roll(pm, shifts=1, dims=0)
    dz_diff = dz - torch.roll(dz, shifts=1, dims=0)
    d_valid = dz_diff.norm(dim=-1) > 1e-4
    if d_valid.any():
        loss_pair = (1.0 - F.cosine_similarity(pm_diff[d_valid], dz_diff[d_valid], dim=-1, eps=eps)).mean()
    else:
        loss_pair = pm.sum() * 0.0

    total = w_cos * loss_cos + w_l1 * loss_l1 + w_norm * loss_norm + w_cka * loss_cka + w_pair * loss_pair
    return {
        "loss": total,
        "cos": mean_cos,
        "cka": cka_m.detach(),
        "cka_sem": cka_sem.detach(),
    }


def action_chunk_loss(mean: Tensor, log_std: Tensor, target_action: Tensor) -> tuple[Tensor, Tensor]:
    """Combined Gaussian NLL + Smooth-L1 loss matching zero-search motor control."""
    m = mean.float()
    ls = log_std.float()
    tgt = target_action.float()
    nll = 0.5 * ((tgt - m).square() * torch.exp(-2.0 * ls) + 2.0 * ls).mean()
    l1 = F.smooth_l1_loss(m, tgt, beta=0.02)
    mae = (m - tgt).abs().mean().detach()
    return 0.25 * nll + 2.5 * l1, mae


class EmbodiedLossBundle(nn.Module):
    """Unified regularizer switch comparing Stage 1 OfficialSADL vs Stage 2 SP-SDL fairly."""

    def __init__(
        self,
        *,
        regularizer_kind: str = "spsdl",
        seed: int = 3072,
        output_weight: float = 0.08,
        bridge_weight: float = 0.02,
        pred_weight: float = 0.01,
        projector_spec_weight: float = 0.005,
        log_tau: float = 0.003,
        differentiable_transmission: bool = False,
        ln_demand_corr: bool = False,
        pred_horizon: int = 1,
        ctrl_weight: float = 0.0,
        ctrl_horizon: int = 1,
        ctrl_target_ratio: float = 0.50,
        loewner_err_weight: float = 0.0,
    ) -> None:
        super().__init__()
        if regularizer_kind not in {"sadl", "spsdl", "spsdl_v31_perf", "spsdl_v33"}:
            raise ValueError(f"Unknown regularizer_kind: {regularizer_kind!r}")
        self.regularizer_kind = regularizer_kind
        if regularizer_kind == "sadl":
            # Exact zero-error official zju3dv/SADL@45dc31a with matched endpoint/bridge weight
            self.sadl = OfficialSADL(seed=seed, execution="eager", enabled=True)
            self.sadl.regularizer.output_weight = float(output_weight)
            self.sadl.regularizer.bridge_weight = float(bridge_weight)
            self.spsdl = None
        elif regularizer_kind == "spsdl":
            self.sadl = None
            self.spsdl = SPSDLRegularizer(
                output_regularizer=SIGReg(knots=17, num_proj=1024),
                mode="control",
                output_weight=output_weight,
                bridge_weight=bridge_weight,
                pred_weight=pred_weight,
                projector_spec_weight=projector_spec_weight,
                log_tau=log_tau,
                use_transmission=True,
                differentiable_transmission=differentiable_transmission,
                ln_demand_corr=ln_demand_corr,
                pred_horizon=pred_horizon,
            )
        else:
            self.sadl = None
            cand_kwargs: dict[str, float | int | bool | str] = {
                "mode": "control",
                "output_weight": output_weight,
                "bridge_weight": bridge_weight,
                "pred_weight": pred_weight,
                "projector_spec_weight": projector_spec_weight,
                "log_tau": log_tau,
                "use_transmission": True,
                "differentiable_transmission": differentiable_transmission,
                "ln_demand_corr": ln_demand_corr,
                "pred_horizon": pred_horizon,
            }
            self.spsdl = build_spsdl_candidate(
                regularizer_kind,
                SIGReg(knots=17, num_proj=1024),
                **cand_kwargs,
            )

    def forward(
        self,
        h_seq: Tensor,
        z_seq: Tensor,
        actions: Tensor,
        step: int,
        *,
        projector: nn.Module | None = None,
    ) -> dict[str, Tensor]:
        if self.sadl is not None:
            return self.sadl(h_seq.float(), z_seq.float(), step=step)
        assert self.spsdl is not None
        return self.spsdl(h_seq.float(), z_seq.float(), actions=actions.float(), projector=projector)
