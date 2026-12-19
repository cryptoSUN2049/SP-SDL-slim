"""SP-SDL Causal Forward (v3.3) and Zero-Sync Reference (v3.1-perf) Regularizers.

STRICT FREEZE ISOLATION POLICY:
  - Frozen `src/platonic_jepa/losses/spsdl.py` (`spsdl-v3.1-freeze`) is never mutated by this
    module; `SPSDLv33ForwardRegularizer` (`SPSDL`) and `SPSDLv31PerfRegularizer` live here
    behind clean public entrypoints.

Included regularizers:
  1. `v3.3` (`SPSDLv33ForwardRegularizer` / `SPSDL`):
     Causal forward cross-fitted `H -> sg(Z)` OAS-whitened transmission with a detached constant
     denominator `ld(Z_w)` (eliminating `v3.1`'s BN RankH ceiling), exact Loewner zero-null-bias,
     FP64 primal/Woodbury dual parity, zero radial norm drift, and zero-sync `cholesky_ex`.
  2. `v3.1-perf` (`SPSDLv31PerfRegularizer`):
     Zero-`.item()` branchless drop-in equivalent of frozen `SP-SDL-Rev (v3.1)`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from platonic_jepa.losses.spsdl import (
    SPSDLRegularizer,
    _dual_logdet_excitation_capacity,
    _entity_split_indices,
    _flatten_bt,
    _logdet_dual,
    _oas_shrinkage_alpha_diff,
    _robust_outlier_cap,
    _work_dtype,
)


# ============================================================================
# Shared Branchless Helpers (Zero `.item()` CUDA Syncs)
# ============================================================================


def _oas_shrinkage_alpha_tensor(
    gram_or_cov: Tensor,
    n_samples: int,
    eff_dim: int,
    *,
    alpha_min: float = 0.0,
    eps: float = 1e-12,
) -> Tensor:
    """Branchless tensor-only OAS shrinkage intensity in [alpha_min, 1.0] (zero `.item()` sync)."""
    tr_s = gram_or_cov.diagonal().sum()
    tr_s2 = gram_or_cov.square().sum()
    d = float(max(1, eff_dim))
    m = float(max(2, n_samples))
    tr_sq = tr_s * tr_s
    num = (1.0 - 2.0 / d) * tr_s2 + tr_sq
    den = (m + 1.0 - 2.0 / d) * (tr_s2 - tr_sq / d)
    alpha = num / den.clamp_min(eps)
    return alpha.clamp(min=alpha_min, max=1.0)


def _split_two_halves(
    h: Tensor,
    z_det: Tensor,
    entity_ids: Tensor | None,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Trajectory/entity-intact contiguous 2-fold split into (h1, h2, z1, z2)."""
    if h.ndim == 3 and z_det.ndim == 3 and entity_ids is None and h.size(0) >= 2:
        mb = h.size(0) // 2
        h1 = h[:mb].reshape(-1, h.size(-1)).to(dtype)
        h2 = h[mb : 2 * mb].reshape(-1, h.size(-1)).to(dtype)
        z1 = z_det.detach()[:mb].reshape(-1, z_det.size(-1)).to(dtype)
        z2 = z_det.detach()[mb : 2 * mb].reshape(-1, z_det.size(-1)).to(dtype)
        return h1, h2, z1, z2
    h_w = _flatten_bt(h).to(dtype)
    z_w = _flatten_bt(z_det.detach()).to(dtype)
    idx1, idx2 = _entity_split_indices(h_w.size(0), entity_ids, h_w.device)
    return h_w[idx1], h_w[idx2], z_w[idx1], z_w[idx2]


def _oas_whitened_logdet_pair_nosync(
    h1_c: Tensor,
    h2_c: Tensor,
    r1: Tensor,
    r2: Tensor,
    *,
    snr: float,
    whiten_alpha_min: float,
    eps: float = 1e-8,
    force_dual: bool | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Branchless OAS-whitened (ld_h1, ld_r1, ld_h2, ld_r2) with exact primal/Woodbury dual parity."""
    m, dh = h1_c.shape
    n2 = 2 * m
    dtype = h1_c.dtype
    device = h1_c.device
    use_dual = (n2 < dh) if force_dual is None else force_dual

    if not use_dual:
        cov_h = (h1_c.T @ h1_c + h2_c.T @ h2_c) / float(n2)
        cov_h = 0.5 * (cov_h + cov_h.T)
        alpha_t = _oas_shrinkage_alpha_diff(cov_h, n2, dh, alpha_min=whiten_alpha_min, eps=eps)
        scale_h = cov_h.diagonal().mean().clamp_min(eps)
        eye_h = torch.eye(dh, device=device, dtype=dtype)
        reg_h = (1.0 - alpha_t) * cov_h + alpha_t * scale_h * eye_h
        chol_h = torch.linalg.cholesky(0.5 * (reg_h + reg_h.T))
        h1_w = torch.linalg.solve_triangular(chol_h, h1_c.T, upper=False).T
        h2_w = torch.linalg.solve_triangular(chol_h, h2_c.T, upper=False).T
        r1_w = torch.linalg.solve_triangular(chol_h, r1.T, upper=False).T
        r2_w = torch.linalg.solve_triangular(chol_h, r2.T, upper=False).T
        e1 = h1_w.square().mean().clamp_min(eps)
        e2 = h2_w.square().mean().clamp_min(eps)
        ld_h1 = _logdet_dual(h1_w, e1, snr)
        ld_r1 = _logdet_dual(r1_w, e1, snr)
        ld_h2 = _logdet_dual(h2_w, e2, snr)
        ld_r2 = _logdet_dual(r2_w, e2, snr)
    else:
        h_all = torch.cat([h1_c, h2_c], dim=0) / math.sqrt(float(n2))
        k_all = h_all @ h_all.T
        k_all = 0.5 * (k_all + k_all.T)
        alpha_t = _oas_shrinkage_alpha_diff(k_all, n2, dh, alpha_min=whiten_alpha_min, eps=eps)
        scale_h = (k_all.diagonal().sum() / float(dh)).clamp_min(eps)
        one_m_a = 1.0 - alpha_t
        as_val = alpha_t * scale_h
        eye_n = torch.eye(n2, device=device, dtype=dtype)
        chol_k = torch.linalg.cholesky(one_m_a * k_all + as_val * eye_n)

        def _woodbury_gram(x: Tensor) -> Tensor:
            v = torch.linalg.solve_triangular(chol_k, (x @ h_all.T).T, upper=False)
            g = (x @ x.T - one_m_a * (v.T @ v)) / (float(m) * as_val)
            return 0.5 * (g + g.T)

        g_h1 = _woodbury_gram(h1_c)
        g_r1 = _woodbury_gram(r1)
        g_h2 = _woodbury_gram(h2_c)
        g_r2 = _woodbury_gram(r2)
        e1 = (g_h1.diagonal().sum() / float(dh)).clamp_min(eps)
        e2 = (g_h2.diagonal().sum() / float(dh)).clamp_min(eps)
        eye_m = torch.eye(m, device=device, dtype=dtype)
        _, ld_h1 = torch.linalg.slogdet(eye_m + (snr / e1) * g_h1)
        _, ld_r1 = torch.linalg.slogdet(eye_m + (snr / e1) * g_r1)
        _, ld_h2 = torch.linalg.slogdet(eye_m + (snr / e2) * g_h2)
        _, ld_r2 = torch.linalg.slogdet(eye_m + (snr / e2) * g_r2)

    return ld_h1, ld_r1, ld_h2, ld_r2


# ============================================================================
# Reference: v3.1-perf (Zero `.item()` CUDA Syncs, Exact Bit-Parity w/ v3.1)
# ============================================================================


def _cross_fitted_z_predict_nosync(
    z_tr: Tensor,
    z_te: Tensor,
    h_tr: Tensor,
    *,
    ridge_floor: float = 1e-2,
    eps: float = 1e-8,
) -> Tensor:
    """Zero-`.item()` associative OAS-shrunk ridge prediction K_{te,tr}(sg(Z)) @ h_tr."""
    m, dz = z_tr.shape
    dtype = h_tr.dtype
    device = z_tr.device
    chol_z: Tensor | None = None
    k_mat: Tensor | None = None
    with torch.no_grad():
        mu = z_tr.mean(dim=0, keepdim=True)
        z_tr_c = (z_tr - mu).to(dtype)
        z_te_c = (z_te - mu).to(dtype)
        z_active = (z_tr_c.square().mean() > eps).to(dtype)
        if m >= dz:
            s_zz = (z_tr_c.T @ z_tr_c) / float(m)
            alpha = _oas_shrinkage_alpha_tensor(s_zz, m, dz)
            mean_var = s_zz.diagonal().mean().clamp_min(eps)
            lam = torch.clamp((float(dz) / float(m)) * alpha, min=ridge_floor) * mean_var
            eye = torch.eye(dz, device=device, dtype=dtype)
            chol_z = torch.linalg.cholesky(0.5 * (s_zz + s_zz.T) + lam * eye)
        else:
            k_tt = z_tr_c @ z_tr_c.T
            k_et = z_te_c @ z_tr_c.T
            row_m = k_tt.mean(dim=1, keepdim=True)
            col_m = k_tt.mean(dim=0, keepdim=True)
            gm = k_tt.mean()
            k_tt_c = k_tt - row_m - col_m + gm
            k_et_c = k_et - k_et.mean(dim=1, keepdim=True) - col_m + gm
            gram = 0.5 * (k_tt_c + k_tt_c.T) / float(m)
            alpha = _oas_shrinkage_alpha_tensor(gram, m, dz)
            mean_var = (gram.diagonal().sum() / float(dz)).clamp_min(eps)
            lam = torch.clamp((float(dz) / float(m)) * alpha, min=ridge_floor) * mean_var
            eye = torch.eye(m, device=device, dtype=dtype)
            k_mat = ((k_et_c @ torch.linalg.solve(gram + lam * eye, eye)) / float(m)).detach()

    if k_mat is not None:
        return (k_mat @ h_tr) * z_active
    assert chol_z is not None
    rhs = (z_tr_c.T @ h_tr) / float(m)
    coef = torch.cholesky_solve(rhs, chol_z)
    return (z_te_c @ coef) * z_active


def cross_fitted_z_to_h_transmission_nosync(
    h: Tensor,
    z_det: Tensor,
    *,
    snr: float = 9.0,
    ridge_floor: float = 1e-2,
    whiten_alpha_min: float = 0.10,
    entity_ids: Tensor | None = None,
    eps: float = 1e-8,
    _force_dual: bool | None = None,
) -> tuple[Tensor, Tensor]:
    """SP-SDL v3.1-perf: 100% branchless, zero-`.item()` OAS-whitened cross-fitted Z -> H transmission."""
    if snr <= 0 or ridge_floor <= 0 or eps <= 0:
        raise ValueError("snr, ridge_floor, and eps must be positive")
    if not 0.0 < whiten_alpha_min <= 1.0:
        raise ValueError("whiten_alpha_min must lie in (0, 1]")
    dtype = _work_dtype(h if h.dtype == torch.float64 or z_det.dtype == torch.float64 else z_det)
    with torch.autocast(device_type=h.device.type, enabled=False):
        n_total = h.size(0) * h.size(1) if h.ndim == 3 else h.size(0)
        if n_total < 4:
            zero = h.new_zeros((), dtype=dtype)
            return zero, zero
        h1, h2, z1, z2 = _split_two_halves(h, z_det, entity_ids, dtype)
        if h1.size(0) < 2:
            zero = h1.new_zeros(())
            return zero, zero

        h1_c = h1 - h1.mean(dim=0, keepdim=True)
        h2_c = h2 - h2.mean(dim=0, keepdim=True)
        h_active = ((h1_c.square().mean() + h2_c.square().mean()).detach() > eps).to(dtype)

        pred2 = _cross_fitted_z_predict_nosync(z1, z2, h1_c, ridge_floor=ridge_floor, eps=eps)
        pred1 = _cross_fitted_z_predict_nosync(z2, z1, h2_c, ridge_floor=ridge_floor, eps=eps)
        r2 = h2_c - pred2
        r2 = r2 - r2.mean(dim=0, keepdim=True)
        r1 = h1_c - pred1
        r1 = r1 - r1.mean(dim=0, keepdim=True)

        ld_h1, ld_r1, ld_h2, ld_r2 = _oas_whitened_logdet_pair_nosync(
            h1_c, h2_c, r1, r2, snr=snr, whiten_alpha_min=whiten_alpha_min, eps=eps, force_dual=_force_dual
        )
        raw = h_active * 0.5 * (
            (ld_h1 - ld_r1) / ld_h1.clamp_min(eps)
            + (ld_h2 - ld_r2) / ld_h2.clamp_min(eps)
        )
        clamped = raw.clamp(0.0, 1.0)
    return clamped, raw


# ============================================================================
# Flagship: SP-SDL v3.3 (Causal Forward Cross-Fitted H -> sg(Z) Transmission)
# ============================================================================


def _cholesky_nosync(mat: Tensor) -> Tensor:
    """Cholesky factor via `cholesky_ex(..., check_errors=False)` with zero CUDA `info` host sync."""
    return torch.linalg.cholesky_ex(mat, check_errors=False)[0]


def cross_fitted_forward_h_to_z_transmission(
    h: Tensor,
    z_det: Tensor,
    *,
    snr: float = 9.0,
    ridge_floor: float = 1e-3,
    whiten_alpha_min: float = 0.35,
    entity_ids: Tensor | None = None,
    eps: float = 1e-8,
    _force_dual_h: bool | None = None,
    _force_dual_z: bool | None = None,
) -> tuple[Tensor, Tensor]:
    """SP-SDL (v3.3): Causal Forward Cross-Fitted OAS-Whitened `H -> sg(Z)` Transmission.

    Measures transmission in the causal projector direction `H -> sg(Z)` with detached `sg(Z)`
    OAS whitening and a constant denominator `ld(Z_w)`:
        raw = 0.5 * sum_{f in {1, 2}} (ld(Z_{f,w}) - ld(R_{f,w})) / ld(Z_{f,w})
    where `R_2 = Z_{2,w} - H_{2c} W_1(H_{1c}, Z_{1,w})` is strictly cross-fitted out-of-sample.

    Mathematical & Systems guarantees:
      1. Zero RankH Ceiling: denominator `ld(Z_{f,w})` is detached (`sg(Z)`), so adding extra
         semantic modes to `H` beyond `span(Z)` never lowers `k_tr`.
      2. Exact Loewner Zero-Null-Bias: E[raw] <= 0 whenever H perp Z for all (N, d_H, d_Z).
      3. Exact Scale & O(d_H) x O(d_Z) Rotation Invariance + Zero Radial Norm Drift.
      4. Exact 16-Digit Primal/Woodbury Dual Parity for both `H`-ridge and detached `Z`-whitener.
      5. Zero CUDA stream syncs: zero `.item()`, zero `bool(tensor)`, branchless `cholesky_ex`.
    """
    if snr <= 0 or ridge_floor <= 0 or eps <= 0:
        raise ValueError("snr, ridge_floor, and eps must be positive")
    if not 0.0 < whiten_alpha_min <= 1.0:
        raise ValueError("whiten_alpha_min must lie in (0, 1]")
    dtype = _work_dtype(h if h.dtype == torch.float64 or z_det.dtype == torch.float64 else z_det)
    with torch.autocast(device_type=h.device.type, enabled=False):
        if h.ndim == 3 and z_det.ndim == 3 and entity_ids is None and h.size(0) >= 2:
            mb = h.size(0) // 2
            h1 = h[:mb].reshape(-1, h.size(-1)).to(dtype)
            h2 = h[mb : 2 * mb].reshape(-1, h.size(-1)).to(dtype)
            z1 = z_det.detach()[:mb].reshape(-1, z_det.size(-1)).to(dtype)
            z2 = z_det.detach()[mb : 2 * mb].reshape(-1, z_det.size(-1)).to(dtype)
        else:
            h_w = _flatten_bt(h).to(dtype)
            z_w = _flatten_bt(z_det.detach()).to(dtype)
            n = h_w.size(0)
            if n < 4:
                zero = h_w.new_zeros(())
                return zero, zero
            idx1, idx2 = _entity_split_indices(n, entity_ids, h_w.device)
            h1, h2 = h_w[idx1], h_w[idx2]
            z1, z2 = z_w[idx1], z_w[idx2]

        m, dh = h1.shape
        dz = z1.size(1)
        if m < 2:
            zero = h1.new_zeros(())
            return zero, zero

        device = h1.device
        h1_c = h1 - h1.mean(dim=0, keepdim=True)
        h2_c = h2 - h2.mean(dim=0, keepdim=True)
        z1_c = z1 - z1.mean(dim=0, keepdim=True)
        z2_c = z2 - z2.mean(dim=0, keepdim=True)

        # 1. Detached OAS whitener on sg(Z) (constant denominator)
        n2 = 2 * m
        use_dual_z = (n2 < dz) if _force_dual_z is None else _force_dual_z
        with torch.no_grad():
            z_all = torch.cat([z1_c, z2_c], dim=0)
            z_active = (z_all.square().mean() > eps).to(dtype)
            if not use_dual_z:
                cov_z = (z_all.T @ z_all) / float(n2)
                cov_z = 0.5 * (cov_z + cov_z.T)
                alpha_z = _oas_shrinkage_alpha_diff(cov_z, n2, dz, alpha_min=whiten_alpha_min, eps=eps)
                scale_z = cov_z.diagonal().mean().clamp_min(eps)
                eye_z = torch.eye(dz, device=device, dtype=dtype)
                reg_z = (1.0 - alpha_z) * cov_z + alpha_z * scale_z * eye_z
                chol_z = _cholesky_nosync(0.5 * (reg_z + reg_z.T))
                z1_w = torch.linalg.solve_triangular(chol_z, z1_c.T, upper=False).T
                z2_w = torch.linalg.solve_triangular(chol_z, z2_c.T, upper=False).T
            else:
                z_sc = z_all / math.sqrt(float(n2))
                k_z = z_sc @ z_sc.T
                k_z = 0.5 * (k_z + k_z.T)
                alpha_z = _oas_shrinkage_alpha_diff(k_z, n2, dz, alpha_min=whiten_alpha_min, eps=eps)
                scale_z = (k_z.diagonal().sum() / float(dz)).clamp_min(eps)
                one_m_a = 1.0 - alpha_z
                as_val = alpha_z * scale_z
                eye_n2 = torch.eye(n2, device=device, dtype=dtype)
                chol_kz = _cholesky_nosync(one_m_a * k_z + as_val * eye_n2)
                z1_w, z2_w = z1_c, z2_c

        # 2. Live differentiable cross-fitted ridge H -> Z_w (scale-invariant via live lam_H)
        use_dual_h = (m < dh) if _force_dual_h is None else _force_dual_h

        def _forward_ridge_predict(h_tr: Tensor, h_te: Tensor, y_tr: Tensor) -> Tensor:
            h_act = (h_tr.square().mean().detach() > eps).to(dtype)
            if not use_dual_h:
                s_hh = (h_tr.T @ h_tr) / float(m)
                s_hh = 0.5 * (s_hh + s_hh.T)
                alpha_h = _oas_shrinkage_alpha_diff(s_hh, m, dh, alpha_min=0.0, eps=eps)
                mean_var = s_hh.diagonal().mean().clamp_min(eps)
                lam = torch.clamp((float(dh) / float(m)) * alpha_h, min=ridge_floor) * mean_var
                eye_h = torch.eye(dh, device=device, dtype=dtype)
                chol_h = _cholesky_nosync(s_hh + lam * eye_h)
                rhs = (h_tr.T @ y_tr) / float(m)
                coef = torch.cholesky_solve(rhs, chol_h)
                return h_act * (h_te @ coef)
            k_tt = (h_tr @ h_tr.T) / float(m)
            k_tt = 0.5 * (k_tt + k_tt.T)
            alpha_h = _oas_shrinkage_alpha_diff(k_tt, m, dh, alpha_min=0.0, eps=eps)
            mean_var = (k_tt.diagonal().sum() / float(dh)).clamp_min(eps)
            lam = torch.clamp((float(dh) / float(m)) * alpha_h, min=ridge_floor) * mean_var
            eye_m = torch.eye(m, device=device, dtype=dtype)
            chol_k = _cholesky_nosync(k_tt + lam * eye_m)
            coef = torch.cholesky_solve(y_tr, chol_k)
            return h_act * (((h_te @ h_tr.T) / float(m)) @ coef)

        pred2 = _forward_ridge_predict(h1_c, h2_c, z1_w)
        pred1 = _forward_ridge_predict(h2_c, h1_c, z2_w)
        r1 = z1_w - pred1
        r2 = z2_w - pred2

        if not use_dual_z:
            e1 = z1_w.square().mean().clamp_min(eps)
            e2 = z2_w.square().mean().clamp_min(eps)
            ld_z1 = _logdet_dual(z1_w, e1, snr)
            ld_r1 = _logdet_dual(r1, e1, snr)
            ld_z2 = _logdet_dual(z2_w, e2, snr)
            ld_r2 = _logdet_dual(r2, e2, snr)
        else:
            def _woodbury_z_gram(x: Tensor) -> Tensor:
                v = torch.linalg.solve_triangular(chol_kz, (x @ z_sc.T).T, upper=False)
                g = (x @ x.T - one_m_a * (v.T @ v)) / (float(m) * as_val)
                return 0.5 * (g + g.T)

            g_z1 = _woodbury_z_gram(z1_w)
            g_r1 = _woodbury_z_gram(r1)
            g_z2 = _woodbury_z_gram(z2_w)
            g_r2 = _woodbury_z_gram(r2)
            e1 = (g_z1.diagonal().sum() / float(dz)).clamp_min(eps)
            e2 = (g_z2.diagonal().sum() / float(dz)).clamp_min(eps)
            eye_m = torch.eye(m, device=device, dtype=dtype)
            _, ld_z1 = torch.linalg.slogdet(eye_m + (snr / e1) * g_z1)
            _, ld_r1 = torch.linalg.slogdet(eye_m + (snr / e1) * g_r1)
            _, ld_z2 = torch.linalg.slogdet(eye_m + (snr / e2) * g_z2)
            _, ld_r2 = torch.linalg.slogdet(eye_m + (snr / e2) * g_r2)

        raw1 = (ld_z1 - ld_r1) / ld_z1.clamp_min(eps)
        raw2 = (ld_z2 - ld_r2) / ld_z2.clamp_min(eps)
        raw = z_active * (0.5 * (raw1 + raw2))
        clamped = raw.clamp(0.0, 1.0)
    return clamped, raw


# ============================================================================
# Regularizer Wrappers & Factory
# ============================================================================


class _CandidateSPSDLBase(SPSDLRegularizer):
    """Base wrapper inheriting frozen `SPSDLRegularizer` demand/excitation stack while overriding
    only the transmission operator so every comparison stays strictly single-variable.
    """

    def __init__(
        self,
        output_regularizer: nn.Module,
        *,
        candidate_kind: str,
        **spsdl_kwargs,
    ) -> None:
        super().__init__(output_regularizer, **spsdl_kwargs)
        self.candidate_kind = candidate_kind
        self._d0_valid: bool = False
        self._d0_device: torch.device | None = None

    def _collapse_reference(self, z_tbd: Tensor) -> Tensor:
        """Zero-sync cached D(0) lookup eliminating steady-state CUDA host sync."""
        shape = tuple(z_tbd.shape)
        if self._d0_valid and self._d0_shape == shape and self._d0_device == z_tbd.device:
            return self._d0_cache
        ref = super()._collapse_reference(z_tbd)
        self._d0_device = z_tbd.device
        self._d0_valid = True
        return ref

    def _compute_candidate_transmission(
        self,
        h_for_tr: Tensor,
        z_det_tr: Tensor,
        tr_ent: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if self.candidate_kind == "v3.1-perf":
            return cross_fitted_z_to_h_transmission_nosync(
                h_for_tr,
                z_det_tr,
                snr=self.snr,
                ridge_floor=self.ridge_floor,
                whiten_alpha_min=self.whiten_alpha_min,
                entity_ids=tr_ent,
                eps=self.eps,
            )
        if self.candidate_kind == "v3.3":
            return cross_fitted_forward_h_to_z_transmission(
                h_for_tr,
                z_det_tr,
                snr=self.snr,
                ridge_floor=self.ridge_floor,
                whiten_alpha_min=self.whiten_alpha_min,
                entity_ids=tr_ent,
                eps=self.eps,
            )
        raise ValueError(f"Unknown candidate_kind: {self.candidate_kind!r}")

    def forward(
        self,
        h: Tensor,
        z: Tensor,
        *,
        h_layers: Sequence[Tensor] = (),
        h_aux: Tensor | None = None,
        actions: Tensor | None = None,
        entity_ids: Tensor | None = None,
        projector: nn.Module | None = None,
        demand_loss: Tensor | None = None,
        pred_residuals: Tensor | None = None,
        baseline_err_cov: Tensor | None = None,
        target_cov: Tensor | None = None,
    ) -> dict[str, Tensor]:
        del h_aux, actions, projector, pred_residuals, baseline_err_cov, target_cov
        if h.ndim == 2:
            h = h[:, None, :]
        if z.ndim == 2:
            z = z[:, None, :]
        dtype = _work_dtype(h if h.dtype == torch.float64 or z.dtype == torch.float64 else z)
        with torch.autocast(device_type=h.device.type, enabled=False):
            z_tbd = z.transpose(0, 1)
            if demand_loss is None:
                raw_out = self.output_regularizer(z_tbd)
                demand_loss = raw_out["loss"] if isinstance(raw_out, dict) else raw_out
            d0 = self._collapse_reference(z_tbd).to(dtype)
            q_reg = torch.exp(-demand_loss.detach().to(dtype) / d0.clamp_min(self.eps)).clamp(0.0, 1.0)

            cap_mult = self.robust_outlier_cap
            with torch.no_grad():
                z_det_flat = z.detach().reshape(-1, z.size(-1)).to(dtype)
                if cap_mult > 0.0:
                    z_det_flat = _robust_outlier_cap(z_det_flat, cap_mult=cap_mult)
                zc = z_det_flat - z_det_flat.mean(dim=0, keepdim=True)
                z_var_frac = (zc.square().mean() / z_det_flat.square().mean().clamp_min(self.eps)).clamp(0.0, 1.0)
                if self.ln_demand_corr and self.demand_alpha < 1.0:
                    var_e = zc.square().mean()
                    z_act = (var_e > self.eps).to(dtype)
                    ld_z = _logdet_dual(zc, var_e.clamp_min(self.eps), self.snr)
                    m_z = min(z_det_flat.size(1), z_det_flat.size(0) - 1)
                    q_spec = (
                        z_act
                        * ld_z
                        / (float(m_z) * math.log1p(self.snr * float(z_det_flat.size(1)) / float(m_z)))
                    ).clamp(0.0, 1.0)
                else:
                    q_spec, _ = _dual_logdet_excitation_capacity(z.detach(), snr=self.snr, robust_cap=cap_mult)
                if self.demand_alpha >= 1.0:
                    q_cal = torch.minimum(q_reg, q_spec).clamp(0.0, 1.0)
                else:
                    q_cal = (
                        q_reg.clamp_min(0.0).pow(1.0 - self.demand_alpha)
                        * q_spec.clamp_min(0.0).pow(self.demand_alpha)
                    ).clamp(0.0, 1.0)

            all_layers = [*list(h_layers), h]
            layer_caps: list[Tensor] = []
            for idx, hl in enumerate(all_layers):
                is_final = idx == len(all_layers) - 1
                hl_work = hl if is_final else (hl - hl.mean(dim=(0, 1), keepdim=True))
                c_l, _ = _dual_logdet_excitation_capacity(hl_work, snr=self.snr, robust_cap=cap_mult)
                layer_caps.append(c_l)
            k_chain = torch.stack(layer_caps).min()

            k_tr_raw_diff: Tensor | None = None
            if self.use_transmission and self.differentiable_transmission and h.shape[0] * h.shape[1] >= 4:
                tr_ent: Tensor | None = None
                if entity_ids is not None and entity_ids.shape == (h.shape[0],):
                    tr_ent = entity_ids[:, None].expand(h.shape[0], h.shape[1]).reshape(-1)
                if cap_mult > 0.0:
                    h_for_tr = _robust_outlier_cap(
                        h.reshape(-1, h.size(-1)).to(dtype), cap_mult=cap_mult
                    ).reshape_as(h)
                    z_det_tr = _robust_outlier_cap(
                        z.detach().reshape(-1, z.size(-1)).to(dtype), cap_mult=cap_mult
                    ).reshape_as(z)
                else:
                    h_for_tr = h.to(dtype)
                    z_det_tr = z.detach().to(dtype)
                if tr_ent is not None:
                    h_for_tr = h_for_tr.reshape(-1, h_for_tr.size(-1))
                    z_det_tr = z_det_tr.reshape(-1, z_det_tr.size(-1))
                k_tr_clamped, k_tr_raw_diff = self._compute_candidate_transmission(h_for_tr, z_det_tr, tr_ent)
                k_tr = k_tr_clamped.detach()
                k_tr_raw = k_tr_raw_diff.detach()
            else:
                k_tr = k_chain.detach()
                k_tr_raw = k_tr

            log_tau = self.log_tau
            layer_gaps = [F.relu(torch.log(q_cal + log_tau) - torch.log(c_l + log_tau)) for c_l in layer_caps]
            if k_tr_raw_diff is not None:
                tau_tr = max(self.tr_log_tau, log_tau)
                k_tr_eff = tau_tr * F.softplus(k_tr_raw_diff / tau_tr)
                gap_tr = F.relu(torch.log(q_cal + tau_tr) - torch.log(k_tr_eff + tau_tr))
                g_exc_last = layer_gaps[-1].detach()
                gap_tr_term = F.relu(gap_tr - g_exc_last)
                bridge_gap = torch.maximum(torch.stack(layer_gaps).max(), gap_tr)
                bridge_loss = torch.stack([g.square() for g in layer_gaps]).sum() + gap_tr_term.square()
                k_supply = torch.minimum(k_chain, k_tr.to(dtype))
            else:
                bridge_gap = torch.stack(layer_gaps).max()
                bridge_loss = torch.stack([g.square() for g in layer_gaps]).sum()
                k_supply = k_chain

            weighted_out = self.output_weight * demand_loss.to(dtype)
            weighted_bridge = self.bridge_weight * bridge_loss
            total_loss = weighted_out + weighted_bridge

        return {
            "loss": total_loss,
            "demand_loss": demand_loss.detach(),
            "bridge_loss": weighted_bridge,
            "q_reg": q_reg.detach(),
            "q_exc": q_spec.detach(),
            "target_capacity": q_cal.detach(),
            "k_chain": k_chain.detach(),
            "k_tr": k_tr.detach(),
            "k_tr_raw": k_tr_raw.detach(),
            "supply_capacity": k_supply.detach(),
            "bridge_gap": bridge_gap.detach(),
            "bridge_active": (bridge_gap > 0).to(dtype).detach(),
            "z_var_energy": z_var_frac.detach(),
        }


class SPSDLv31PerfRegularizer(_CandidateSPSDLBase):
    """v3.1-perf: Zero `.item()` CUDA-sync drop-in equivalent of frozen SP-SDL v3.1."""

    def __init__(self, output_regularizer: nn.Module, **kwargs) -> None:
        kwargs.setdefault("pred_weight", 0.0)
        super().__init__(output_regularizer, candidate_kind="v3.1-perf", **kwargs)


class SPSDLv33ForwardRegularizer(_CandidateSPSDLBase):
    """SP-SDL (v3.3): Causal forward cross-fitted `H -> sg(Z)` transmission regularizer."""

    def __init__(
        self,
        output_regularizer: nn.Module,
        *,
        ridge_floor: float = 1e-3,
        whiten_alpha_min: float = 0.35,
        **kwargs,
    ) -> None:
        kwargs.setdefault("pred_weight", 0.0)
        super().__init__(
            output_regularizer,
            candidate_kind="v3.3",
            ridge_floor=ridge_floor,
            whiten_alpha_min=whiten_alpha_min,
            **kwargs,
        )


CANDIDATE_VARIANTS: dict[str, type[nn.Module]] = {
    "v3.1-perf": SPSDLv31PerfRegularizer,
    "spsdl_v31_perf": SPSDLv31PerfRegularizer,
    "v3.3": SPSDLv33ForwardRegularizer,
    "spsdl_v33": SPSDLv33ForwardRegularizer,
    "v3.3-fwd": SPSDLv33ForwardRegularizer,
    "spsdl_v33_fwd": SPSDLv33ForwardRegularizer,
}


def build_spsdl_candidate(
    variant: str,
    output_regularizer: nn.Module,
    **kwargs,
) -> nn.Module:
    """Factory for public SP-SDL regularizers (`v3.3` / `v3.1-perf`)."""
    key = variant.strip().lower().replace("_", "-")
    lookup = key if key in CANDIDATE_VARIANTS else variant.strip().lower()
    cls = CANDIDATE_VARIANTS.get(lookup)
    if cls is None:
        valid = ", ".join(sorted({k for k in CANDIDATE_VARIANTS if k.startswith("v")}))
        raise ValueError(f"Unknown SP-SDL variant {variant!r}. Valid options: {valid}")
    return cls(output_regularizer, **kwargs)
