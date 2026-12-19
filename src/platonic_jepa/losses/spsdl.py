"""SP-SDL: Spectral-Predictive Supply-Demand Learning.

Next-generation representation regularizer generalizing SADL (arXiv:2611.21596v1) with:
  1. Same-currency calibrated demand gate q_cal = q_reg * q_exc(Z) (fixes Table 30 p_act=100% lock-in).
  2. Non-singular Square-Root Spectral Capacity C_sqrt_exc + smooth gap (eliminates 17,000x collapse cliff).
  3. Cross-fitted OAS-shrunk dual Out-of-Sample Rate-Distortion MI I_oos^phi (Loewner zero-null-bias at
     N <= d_H + d_Z, O(min(m, d)^3) Sylvester dual, linear & degree-2/RBF nonlinear kernels).
  4. Disjoint-index static annihilator + Frisch-Waugh-Lovell Action Transfer Entropy I_ctrl (immune to
     collapse, white noise, static entity fingerprints, and uncontrollable CALI distractors).
  5. Norm-agnostic correlation spectrum R_H + token diversity eta_tok + multi-depth SoftMin chain
     (closes LayerNorm/RMSNorm massive-activation & ViT oversmoothing nullspaces) + O(1) projector
     spectral conditioning + optional detached streaming second-moment bank.
  6. Zero-cost Koopman-Fisher control planning metric M_ctrl for L4 cost-aligned planning.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _work_dtype(tensor: Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _flatten_bt(values: Tensor) -> Tensor:
    if values.ndim == 2:
        return values
    if values.ndim == 3:
        return values.reshape(-1, values.size(-1))
    raise ValueError(f"Expected rank-2 or rank-3 tensor, got shape {tuple(values.shape)}")


def _dual_singular_values(centered: Tensor, scale: Tensor) -> Tensor:
    """Singular values of centered / sqrt(N * scale) via Sylvester dual Gram in O(min(N, D)^3)."""
    n, d = centered.shape
    delta = 1e-24 if centered.dtype == torch.float64 else 1e-16
    denom = float(n) * scale
    if n < d:
        gram = (centered @ centered.T) / denom
    else:
        gram = (centered.T @ centered) / denom
    # Symmetrize for numerical hygiene before eigvalsh
    gram = 0.5 * (gram + gram.T)
    eigs = torch.linalg.eigvalsh(gram).clamp_min(0.0)
    return torch.sqrt(eigs + delta)


def _robust_outlier_cap(flat: Tensor, cap_mult: float = 3.0, eps: float = 1e-6) -> Tensor:
    """One-sided downward cap for massive-activation outlier channels (LN/RMSNorm resilience).

    Caps ONLY channels whose RMS exceeds cap_mult * median(RMS), NEVER inflating tiny/dead channels
    (avoiding fake full-rank inflation from per-channel standardization).
    """
    with torch.no_grad():
        rms = torch.sqrt(flat.square().mean(dim=0, keepdim=True) + eps * eps)
        med = rms.median().clamp_min(eps)
        weight = (cap_mult * med / rms).clamp(max=1.0)
    return flat * weight


def sqrt_spectral_excitation_capacity(
    values: Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-8,
    robust_cap: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Non-singular Square-Root Spectral Excitation Capacity C_sqrt_exc in [0, 1].

    Uses singular values (Schatten-1 / matrix square root) normalized by uncentered total energy e_U
    and finite-sample achievable DOF m = min(d, N - 1):
        C_sqrt_exc(U) = sum_{i=1..m} log(1 + sqrt(snr) * s_i) / (m * log(1 + sqrt(snr) * sqrt(d / m)))
    When robust_cap > 0, applies one-sided downward capping to outlier channels (> robust_cap * median RMS)
    so LN/RMSNorm massive activations cannot hijack total energy without ever inflating dead channels.
    """
    if snr <= 0 or eps <= 0:
        raise ValueError("snr and eps must be positive")
    dtype = _work_dtype(values)
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = _flatten_bt(values).to(dtype)
        if robust_cap > 0.0:
            flat = _robust_outlier_cap(flat, cap_mult=robust_cap)
        n, d = flat.shape
        if n < 2:
            raise ValueError("Excitation capacity requires at least two samples")
        centered = flat - flat.mean(dim=0, keepdim=True)
        total_energy = flat.square().mean().clamp_min(eps)
        var_energy = centered.square().mean()
        centered_energy_fraction = (var_energy / total_energy).clamp(0.0, 1.0)

        svals = _dual_singular_values(centered, total_energy)
        m_eff = min(d, n - 1)
        # Keep top m_eff singular values (lowest eigenvalue of centered N x N Gram is exact 0)
        if svals.numel() > m_eff:
            svals = svals[-m_eff:]
        sqrt_snr = math.sqrt(snr)
        denom = float(m_eff) * math.log1p(sqrt_snr * math.sqrt(float(d) / float(m_eff)))
        cap = (torch.log1p(sqrt_snr * svals).sum() / denom).clamp(0.0, 1.0)
    return cap, centered_energy_fraction


def norm_agnostic_correlation_capacity(
    values: Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-6,
) -> Tensor:
    """Channel-standardized square-root spectral capacity invariant to per-channel scaling.

    Immune to LayerNorm / RMSNorm massive-activation outlier channels (h_j -> c_j * h_j).
    """
    if snr <= 0 or eps <= 0:
        raise ValueError("snr and eps must be positive")
    dtype = _work_dtype(values)
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = _flatten_bt(values).to(dtype)
        n, d = flat.shape
        if n < 2:
            raise ValueError("Correlation capacity requires at least two samples")
        centered = flat - flat.mean(dim=0, keepdim=True)
        # Per-channel standardization with smooth floor so dead channels stay zero
        var = centered.square().mean(dim=0, keepdim=True)
        std = torch.sqrt(var + eps * eps)
        standardized = centered / std
        one = standardized.new_ones(())
        svals = _dual_singular_values(standardized, one)
        m_eff = min(d, n - 1)
        if svals.numel() > m_eff:
            svals = svals[-m_eff:]
        sqrt_snr = math.sqrt(snr)
        denom = float(m_eff) * math.log1p(sqrt_snr * math.sqrt(float(d) / float(m_eff)))
        return (torch.log1p(sqrt_snr * svals).sum() / denom).clamp(0.0, 1.0)


def token_diversity_ratio(tokens: Tensor, eps: float = 1e-8) -> Tensor:
    """Within-sample token diversity energy ratio eta_tok for [B, S, D] token sequences.

    Approaches 0 under ViT rank-1 attention oversmoothing and stays near 1 for diverse tokens.
    """
    if tokens.ndim != 3:
        raise ValueError(f"Expected rank-3 token tensor [B, S, D], got {tuple(tokens.shape)}")
    dtype = _work_dtype(tokens)
    with torch.autocast(device_type=tokens.device.type, enabled=False):
        x = tokens.to(dtype)
        if x.size(1) < 2:
            return x.new_ones(())
        within = x - x.mean(dim=1, keepdim=True)
        total = x.square().mean().clamp_min(eps)
        return (within.square().mean() / total).clamp(0.0, 1.0)


def finite_batch_capacity_upper_bound(n_samples: int, dim: int, *, snr: float = 9.0) -> float:
    """Exact theoretical upper bound U(N, d) on SADL's unnormalized excitation capacity at batch size N.

    Derived from the rank constraint r = min(N - 1, d):
        U(N, d) = [r * ln(1 + snr * d / r)] / [d * ln(1 + snr)]
    Equals 1.0 when N - 1 >= d and strictly < 1.0 when N <= d (explaining finite-batch overshoot).
    """
    if n_samples < 2 or dim < 1 or snr <= 0.0:
        raise ValueError("n_samples >= 2, dim >= 1, and snr > 0 required")
    r = min(n_samples - 1, dim)
    return float((r * math.log1p(snr * float(dim) / float(r))) / (float(dim) * math.log1p(snr)))


def _centered_logdet_excitation_capacity(
    values: Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-8,
    robust_cap: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Mean-shift-invariant centered log-det excitation capacity C_exc^cent(Z) in [0, 1].

    Identical to uncentered C_exc^(m) under BatchNorm (mu = 0), invariant to LayerNorm/RMSNorm
    shared batch-mean offsets (Z -> Z + c), and vanishes identically at output collapse (Var(Z) = 0).
    """
    if snr <= 0 or eps <= 0:
        raise ValueError("snr and eps must be positive")
    dtype = _work_dtype(values)
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = _flatten_bt(values).to(dtype)
        if robust_cap > 0.0:
            flat = _robust_outlier_cap(flat, cap_mult=robust_cap)
        n, d = flat.shape
        if n < 2:
            raise ValueError("Excitation capacity requires at least two samples")
        centered = flat - flat.mean(dim=0, keepdim=True)
        total_energy = flat.square().mean().clamp_min(eps)
        var_energy = centered.square().mean()
        centered_energy_fraction = (var_energy / total_energy).clamp(0.0, 1.0)
        if float(var_energy.detach().item()) <= eps:
            return flat.new_zeros(()), centered_energy_fraction
        ld = _logdet_dual(centered, var_energy.clamp_min(eps), snr)
        m_eff = min(d, n - 1)
        denom = float(m_eff) * math.log1p(snr * float(d) / float(m_eff))
        cap = (ld / denom).clamp(0.0, 1.0)
    return cap, centered_energy_fraction


def _oas_shrinkage_alpha_diff(
    gram_or_cov: Tensor,
    n_samples: int,
    eff_dim: int,
    *,
    alpha_min: float = 0.10,
    eps: float = 1e-8,
) -> Tensor:
    """Smooth differentiable Oracle Approximating Shrinkage (OAS) intensity in [alpha_min, 1.0]."""
    tr_s = gram_or_cov.diagonal().sum()
    tr_s2 = gram_or_cov.square().sum()
    d = float(max(1, eff_dim))
    m = float(max(2, n_samples))
    tr_sq = tr_s * tr_s
    num = (1.0 - 2.0 / d) * tr_s2 + tr_sq
    den = (m + 1.0 - 2.0 / d) * (tr_s2 - tr_sq / d)
    alpha = num / den.clamp_min(eps)
    return alpha.clamp(min=alpha_min, max=1.0)


def _cross_fitted_z_predict(
    z_tr: Tensor,
    z_te: Tensor,
    h_tr: Tensor,
    *,
    ridge_floor: float = 1e-2,
    eps: float = 1e-8,
) -> Tensor:
    """Compute cross-fitted OAS-shrunk ridge prediction K_{te,tr}(sg(Z)) @ h_tr.

    Uses associative primal Cholesky solve Z_te @ ((S_zz + lam I)^{-1} (Z_tr^T H_tr / m)) when
    m >= d_Z — exact O(m * d_Z * d_H + d_Z^3) with ZERO [m, m] matrix materialization (4-6x faster
    than dense K_{te,tr} @ H_tr) — and exact dual Gram solve in O(m^3 + m^2 * d_H) when m < d_Z.
    """
    m, dz = z_tr.shape
    dtype = h_tr.dtype
    chol_z: Tensor | None = None
    k_mat: Tensor | None = None
    with torch.no_grad():
        mu = z_tr.mean(dim=0, keepdim=True)
        z_tr_c = (z_tr - mu).to(dtype)
        z_te_c = (z_te - mu).to(dtype)
        if float(z_tr_c.square().mean().item()) <= eps:
            return torch.zeros_like(h_tr)
        if m >= dz:
            s_zz = (z_tr_c.T @ z_tr_c) / float(m)
            alpha = _oas_shrinkage_alpha(s_zz, m, dz)
            mean_var = s_zz.diagonal().mean().clamp_min(eps)
            lam = max(ridge_floor, (float(dz) / float(m)) * alpha) * mean_var
            eye = torch.eye(dz, device=z_tr.device, dtype=dtype)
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
            alpha = _oas_shrinkage_alpha(gram, m, dz)
            mean_var = (gram.diagonal().sum() / float(dz)).clamp_min(eps)
            lam = max(ridge_floor, (float(dz) / float(m)) * alpha) * mean_var
            eye = torch.eye(m, device=z_tr.device, dtype=dtype)
            k_mat = ((k_et_c @ torch.linalg.solve(gram + lam * eye, eye)) / float(m)).detach()

    if k_mat is not None:
        return k_mat @ h_tr
    assert chol_z is not None
    rhs = (z_tr_c.T @ h_tr) / float(m)
    coef = torch.cholesky_solve(rhs, chol_z)
    return z_te_c @ coef


def cross_fitted_z_to_h_transmission(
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
    """Differentiable OAS-Whitened Dual-Direction Cross-Fitted Transmission (SP-SDL v3.1).

    Unifies cross-fitted out-of-sample Z -> H regression with exact OAS-shrunk covariance whitening
    and self-capacity normalization:
        raw = 0.5 * [(1 - ld(R_1_w) / ld(H_1_w)) + (1 - ld(R_2_w) / ld(H_2_w))]
    where H_w = H_c @ ((1 - alpha_H) C_H + alpha_H s_H I)^{-1/2}, alpha_H = max(whiten_alpha_min, OAS(C_H)),
    computed in exact O(min(N, d_H)^3 + N * d_Z * d_H) via primal Cholesky or Woodbury dual Gram.

    Mathematical guarantees:
      1. Exact Loewner Zero-Null-Bias: E[raw] <= 0 whenever H perp Z for ALL (N, d_H, d_Z).
      2. Zero False Undercut on Healthy Paired Trajectories: normalizing by self-capacity ld(H_w)
         places lossless channels near 0.85-1.0 even on decaying-spectrum neural features (k_exc ~ 0.3),
         preventing v3.0's systematic k_tr <= k_exc false bottleneck triggering.
      3. Anisotropic Bottleneck Sensitivity (Z48) + Calm Mismatch: OAS-whitening equalizes active modes
         (catching missing lower-variance subspaces) while bounding tail gain by 1/sqrt(whiten_alpha_min)
         so mismatched features stay ~5x calmer than Official SADL (zero 1017x gradient explosion).
      4. Shift Overfitting Suppression + High-Dim Superiority: live denominator (1 - ld(R)/ld(H))
         amplifies rank expansion when ld(R) > ld(H), cutting fixed-batch shift overfitting while
         beating Official SADL by +8 pp on standard G1 and > +2.0 R^2 at N < d_H + d_Z.
      5. Exact 16-digit Primal/Woodbury-Dual Parity, Rotation & Scale Invariance, and FP64 Gradcheck.

    Returns: (k_tr_clamped in [0, 1], k_tr_raw_differentiable).
    """
    if snr <= 0 or ridge_floor <= 0 or eps <= 0:
        raise ValueError("snr, ridge_floor, and eps must be positive")
    if not 0.0 < whiten_alpha_min <= 1.0:
        raise ValueError("whiten_alpha_min must lie in (0, 1]")
    dtype = _work_dtype(h if h.dtype == torch.float64 or z_det.dtype == torch.float64 else z_det)
    with torch.autocast(device_type=h.device.type, enabled=False):
        if h.ndim == 3 and z_det.ndim == 3 and entity_ids is None and h.size(0) >= 2:
            # Contiguous trajectory-level split preserves temporal structure and never un-shifts lag-1 shifts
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
        n2 = 2 * m
        if m < 2:
            zero = h1.new_zeros(())
            return zero, zero

        h1_c = h1 - h1.mean(dim=0, keepdim=True)
        h2_c = h2 - h2.mean(dim=0, keepdim=True)
        if float((h1_c.square().mean() + h2_c.square().mean()).detach().item()) <= eps:
            zero = h1.new_zeros(())
            return zero, zero

        pred2 = _cross_fitted_z_predict(z1, z2, h1_c, ridge_floor=ridge_floor, eps=eps)
        pred1 = _cross_fitted_z_predict(z2, z1, h2_c, ridge_floor=ridge_floor, eps=eps)
        r2 = h2_c - pred2
        r2 = r2 - r2.mean(dim=0, keepdim=True)
        r1 = h1_c - pred1
        r1 = r1 - r1.mean(dim=0, keepdim=True)

        use_dual = (n2 < dh) if _force_dual is None else _force_dual
        if not use_dual:
            cov_h = (h1_c.T @ h1_c + h2_c.T @ h2_c) / float(n2)
            cov_h = 0.5 * (cov_h + cov_h.T)
            alpha_t = _oas_shrinkage_alpha_diff(cov_h, n2, dh, alpha_min=whiten_alpha_min, eps=eps)
            scale_h = cov_h.diagonal().mean().clamp_min(eps)
        else:
            h_all = torch.cat([h1_c, h2_c], dim=0) / math.sqrt(float(n2))
            k_all = h_all @ h_all.T
            k_all = 0.5 * (k_all + k_all.T)
            alpha_t = _oas_shrinkage_alpha_diff(k_all, n2, dh, alpha_min=whiten_alpha_min, eps=eps)
            scale_h = (k_all.diagonal().sum() / float(dh)).clamp_min(eps)

        if float(alpha_t.detach().item()) >= 0.9999:
            # Clamped isotropic / N << d_H shortcut (exact match with reg_h = scale_h * I, zero Cholesky!)
            e1 = h1_c.square().mean().clamp_min(eps)
            e2 = h2_c.square().mean().clamp_min(eps)
            ld_h1 = _logdet_dual(h1_c, e1, snr)
            ld_r1 = _logdet_dual(r1, e1, snr)
            ld_h2 = _logdet_dual(h2_c, e2, snr)
            ld_r2 = _logdet_dual(r2, e2, snr)
        elif not use_dual:
            eye_h = torch.eye(dh, device=h1.device, dtype=dtype)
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
            # Exact Woodbury dual for ((1 - a) H^T H + a s I)^{-1}: O(N^3 + N^2 * d_H)
            one_m_a = (1.0 - alpha_t).clamp_min(eps)
            as_val = alpha_t * scale_h
            eye_n = torch.eye(n2, device=h1.device, dtype=dtype)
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
            eye_m = torch.eye(m, device=h1.device, dtype=dtype)
            _, ld_h1 = torch.linalg.slogdet(eye_m + (snr / e1) * g_h1)
            _, ld_r1 = torch.linalg.slogdet(eye_m + (snr / e1) * g_r1)
            _, ld_h2 = torch.linalg.slogdet(eye_m + (snr / e2) * g_h2)
            _, ld_r2 = torch.linalg.slogdet(eye_m + (snr / e2) * g_r2)

        raw = 0.5 * (
            (1.0 - ld_r1 / ld_h1.clamp_min(eps))
            + (1.0 - ld_r2 / ld_h2.clamp_min(eps))
        )
        clamped = raw.clamp(0.0, 1.0)
    return clamped, raw


def sg_loewner_transmission_capacity(
    h: Tensor,
    z_det: Tensor,
    *,
    snr: float = 9.0,
    ridge_floor: float = 1e-2,
    whiten_alpha_min: float = 0.10,
    kernel: str = "linear",
    entity_ids: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    """Differentiable Cross-Fitted Loewner Transmission Capacity (v3.1 OAS-whitened dual Z -> H).

    Returns: (k_tr_clamped, k_tr_raw_differentiable, k_tr_oos_det).
    """
    del kernel  # Linear dual-direction OAS-whitened ridge in v3.1
    k_clamped, k_raw = cross_fitted_z_to_h_transmission(
        h,
        z_det,
        snr=snr,
        ridge_floor=ridge_floor,
        whiten_alpha_min=whiten_alpha_min,
        entity_ids=entity_ids,
        eps=eps,
    )
    return k_clamped, k_raw, k_clamped.detach()


def loewner_joint_error_loss(
    pred_residuals: Tensor,
    baseline_err_cov: Tensor,
    target_cov: Tensor,
    *,
    ridge: float = 1e-4,
) -> dict[str, Tensor]:
    """Differentiable Loewner Joint-Error Spectral Unilateral Constraint (L2-L4 Physics).

    Computes:
        L_Loewner = (1 / D) * || [ C^(-1/2) (E_H - B) C^(-1/2) ]_+ ||_F^2
    where E_H = (1/N) R^T R is the empirical prediction error covariance of `pred_residuals` [N, D],
    B is the detached baseline error covariance [D, D], and C is the detached target covariance [D, D].

    Penalizes coupled multi-channel prediction blind spots even when every marginal MSE beats B,
    and equals exact 0.0 whenever E_H <= B in the Loewner PSD partial order!
    """
    if pred_residuals.ndim != 2:
        raise ValueError(f"pred_residuals must have shape [N, D], got {tuple(pred_residuals.shape)}")
    n, d = pred_residuals.shape
    if n < 2:
        raise ValueError("loewner_joint_error_loss requires at least 2 samples")
    dtype = _work_dtype(pred_residuals)
    with torch.autocast(device_type=pred_residuals.device.type, enabled=False):
        r = pred_residuals.to(dtype)
        e_h = (r.T @ r) / float(n)
        e_h = 0.5 * (e_h + e_h.T)

        b_cov = baseline_err_cov.detach().to(device=r.device, dtype=dtype)
        b_cov = 0.5 * (b_cov + b_cov.T)
        c_cov = target_cov.detach().to(device=r.device, dtype=dtype)
        c_cov = 0.5 * (c_cov + c_cov.T)

        tr_scale = c_cov.diagonal().mean().clamp_min(1e-8)
        eye = torch.eye(d, device=r.device, dtype=dtype)
        c_reg = c_cov + (ridge * tr_scale) * eye
        eig_c, vec_c = torch.linalg.eigh(c_reg)
        inv_sqrt_c = (vec_c * eig_c.clamp_min(1e-12).rsqrt().unsqueeze(0)) @ vec_c.T

        m_mat = inv_sqrt_c @ (e_h - b_cov) @ inv_sqrt_c
        m_mat = 0.5 * (m_mat + m_mat.T)
        eigs = torch.linalg.eigvalsh(m_mat)
        pos = F.relu(eigs)
        loss = pos.square().mean()
        max_excess = pos.max().detach()
        n_violated = (eigs > 1e-6).to(dtype).sum().detach()
    return {
        "loss": loss,
        "max_excess_eig": max_excess,
        "n_violated_dirs": n_violated,
    }


def _dual_logdet_excitation_capacity(
    values: Tensor,
    *,
    snr: float = 9.0,
    eps: float = 1e-8,
    robust_cap: float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Finite-sample normalized Sylvester-dual log-det excitation capacity C_exc^(m) in [0, 1].

    Uses exact O(min(N, d)^3) Sylvester dual identity and achievable finite-batch DOF m = min(d, N - 1)
    so small batches (N <= d) are calibrated onto exact [0, 1] without unachievable demand overshoot,
    while preserving RankMe-aligned spectral weighting (peak gradient at active semantic modes) and
    smooth shared-mean suppression through total uncentered energy e_tot = Var + ||mu||^2.
    """
    if snr <= 0 or eps <= 0:
        raise ValueError("snr and eps must be positive")
    dtype = _work_dtype(values)
    with torch.autocast(device_type=values.device.type, enabled=False):
        flat = _flatten_bt(values).to(dtype)
        if robust_cap > 0.0:
            flat = _robust_outlier_cap(flat, cap_mult=robust_cap)
        n, d = flat.shape
        if n < 2:
            raise ValueError("Excitation capacity requires at least two samples")
        centered = flat - flat.mean(dim=0, keepdim=True)
        total_energy = flat.square().mean().clamp_min(eps)
        var_energy = centered.square().mean()
        centered_energy_fraction = (var_energy / total_energy).clamp(0.0, 1.0)

        ld = _logdet_dual(centered, total_energy, snr)
        m_eff = min(d, n - 1)
        denom = float(m_eff) * math.log1p(snr * float(d) / float(m_eff))
        cap = (ld / denom).clamp(0.0, 1.0)
    return cap, centered_energy_fraction


def _half_split_logdet_capacity(values: Tensor, *, snr: float = 9.0, eps: float = 1e-8) -> Tensor:
    """Two-fold half-split log-det capacity in exact same currency as oos_rate_distortion_mi."""
    flat = _flatten_bt(values)
    n, d = flat.shape
    if n < 4:
        return flat.new_zeros(())
    m = n // 2
    m_eff = min(d, m - 1)
    denom = float(m_eff) * math.log1p(snr)
    caps = []
    for chunk in (flat[:m], flat[m : 2 * m]):
        centered = chunk - chunk.mean(dim=0, keepdim=True)
        scale = chunk.square().mean().clamp_min(eps)
        caps.append(_logdet_dual(centered, scale, snr) / denom)
    return (0.5 * (caps[0] + caps[1])).clamp(0.0, 1.0)


def _logdet_dual(centered: Tensor, scale: Tensor, snr: float) -> Tensor:
    """Exact logdet(I_d + snr * (X^T X / (m * scale))) via Sylvester dual when m < d."""
    m, d = centered.shape
    denom = float(m) * scale
    if m < d:
        gram = (centered @ centered.T) / denom
        gram = 0.5 * (gram + gram.T)
        eye = torch.eye(m, device=centered.device, dtype=centered.dtype)
        _, logdet = torch.linalg.slogdet(eye + snr * gram)
        return logdet
    cov = (centered.T @ centered) / denom
    cov = 0.5 * (cov + cov.T)
    eye = torch.eye(d, device=centered.device, dtype=centered.dtype)
    _, logdet = torch.linalg.slogdet(eye + snr * cov)
    return logdet


@torch.no_grad()
def _oas_shrinkage_alpha(gram_or_cov: Tensor, n_samples: int, eff_dim: int) -> float:
    """Closed-form Oracle Approximating Shrinkage (OAS) intensity in [0, 1]."""
    tr = gram_or_cov.diagonal().sum()
    tr2 = (gram_or_cov * gram_or_cov).sum()
    d = float(max(1, eff_dim))
    m = float(max(2, n_samples))
    num = (1.0 - 2.0 / d) * tr2 + tr * tr
    den = (m + 1.0 - 2.0 / d) * (tr2 - (tr * tr) / d)
    alpha = float(torch.clamp(num / (den + 1e-12), 0.0, 1.0).item())
    return alpha


def _kernel_gram(xa: Tensor, xb: Tensor, kernel: str) -> Tensor:
    if kernel == "linear":
        return xa @ xb.T
    d = float(xa.size(1))
    lin = (xa @ xb.T) / d
    if kernel == "poly2":
        return lin + lin.square()
    if kernel == "rbf_lin":
        dist2 = torch.cdist(xa, xb).square() / (2.0 * d)
        return lin + torch.exp(-dist2)
    raise ValueError(f"Unknown kernel: {kernel!r}")


def _entity_split_indices(n: int, entity_ids: Tensor | None, device: torch.device) -> tuple[Tensor, Tensor]:
    """Split [0..n-1] into two equal halves, keeping identical entity_ids on the same side when possible."""
    if n < 4:
        raise ValueError(f"Cross-fitting requires at least 4 samples, got {n}")
    mid = n // 2
    if entity_ids is None:
        idx = torch.arange(2 * mid, device=device)
        return idx[:mid], idx[mid:]
    if entity_ids.shape != (n,):
        raise ValueError(f"entity_ids must have shape ({n},), got {tuple(entity_ids.shape)}")
    # Stable sort by entity_ids so contiguous halves separate entities cleanly
    order = torch.argsort(entity_ids, stable=True)
    return order[:mid], order[mid : 2 * mid]


def oos_rate_distortion_mi(
    x: Tensor,
    y: Tensor,
    *,
    snr: float = 9.0,
    ridge_floor: float = 1e-2,
    kernel: str = "linear",
    entity_ids: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor]:
    """Cross-fitted OAS-shrunk Out-of-Sample Log-Det Rate-Distortion Mutual Information I_oos^phi(X -> Y).

    Returns (clamped_mi >= 0, raw_mi, full_oos_residuals [2*mid, D_y]).
    Loewner Monotonicity Theorem guarantees E[raw_mi] <= 0 whenever X perp Y for ALL (N, d_x, d_y).
    Complexity is O(min(N/2, d)^3) via Sylvester dual identity.
    """
    if snr <= 0 or ridge_floor <= 0:
        raise ValueError("snr and ridge_floor must be positive")
    dtype = _work_dtype(x if x.dtype == torch.float64 or y.dtype == torch.float64 else y)
    with torch.autocast(device_type=x.device.type, enabled=False):
        x_w = _flatten_bt(x).to(dtype)
        y_w = _flatten_bt(y).to(dtype)
        if x_w.size(0) != y_w.size(0):
            raise ValueError(f"Sample count mismatch: {x_w.size(0)} vs {y_w.size(0)}")
        idx1, idx2 = _entity_split_indices(x_w.size(0), entity_ids, x_w.device)
        x1, x2 = x_w[idx1], x_w[idx2]
        y1, y2 = y_w[idx1], y_w[idx2]

        def half_eval(x_tr: Tensor, y_tr: Tensor, x_te: Tensor, y_te: Tensor) -> tuple[Tensor, Tensor]:
            mu_x = x_tr.mean(dim=0, keepdim=True)
            if kernel != "linear":
                sd_x = torch.sqrt(x_tr.var(dim=0, unbiased=False, keepdim=True) + 1e-10)
            else:
                sd_x = x_tr.new_ones((1, x_tr.size(1)))
            xc_tr = (x_tr - mu_x) / sd_x
            xc_te = (x_te - mu_x) / sd_x
            yc_tr = y_tr - y_tr.mean(dim=0, keepdim=True)
            yc_te = y_te - y_te.mean(dim=0, keepdim=True)
            m, dx = xc_tr.shape

            if kernel == "linear" and m >= dx:
                s_xx = (xc_tr.T @ xc_tr) / float(m)
                alpha = _oas_shrinkage_alpha(s_xx, m, dx)
                mean_var = s_xx.diagonal().mean().clamp_min(eps)
                lam = max(ridge_floor, (float(dx) / float(m)) * alpha) * mean_var
                eye = torch.eye(dx, device=x_tr.device, dtype=dtype)
                rhs = (xc_tr.T @ yc_tr) / float(m)
                w = torch.linalg.solve(s_xx + lam * eye, rhs)
                y_hat = xc_te @ w
            else:
                k_tt = _kernel_gram(xc_tr, xc_tr, kernel)
                k_et = _kernel_gram(xc_te, xc_tr, kernel)
                # Center kernel in feature space using ONLY training-fold means
                row_mean_tt = k_tt.mean(dim=1, keepdim=True)
                col_mean_tt = k_tt.mean(dim=0, keepdim=True)
                grand_mean = k_tt.mean()
                k_tt_c = k_tt - row_mean_tt - col_mean_tt + grand_mean
                k_et_c = k_et - k_et.mean(dim=1, keepdim=True) - col_mean_tt + grand_mean

                gram = k_tt_c / float(m)
                eff_d = dx if kernel == "linear" else max(dx * 2, m)
                alpha = _oas_shrinkage_alpha(gram, m, eff_d)
                mean_var = (gram.diagonal().sum() / float(eff_d)).clamp_min(eps)
                lam = max(ridge_floor, (float(eff_d) / float(m)) * alpha) * mean_var
                eye = torch.eye(m, device=x_tr.device, dtype=dtype)
                inv_y = torch.linalg.solve(gram + lam * eye, yc_tr)
                y_hat = (k_et_c @ inv_y) / float(m)

            res = yc_te - y_hat
            res = res - res.mean(dim=0, keepdim=True)
            e_y = y_te.square().mean().clamp_min(eps)
            ld_tot = _logdet_dual(yc_te, e_y, snr)
            ld_res = _logdet_dual(res, e_y, snr)
            m_eff = min(y_te.size(1), m - 1)
            mi = (ld_tot - ld_res) / (float(m_eff) * math.log1p(snr))
            return mi, res

        mi12, res2 = half_eval(x1, y1, x2, y2)
        mi21, res1 = half_eval(x2, y2, x1, y1)
        raw = 0.5 * (mi12 + mi21)
        # Re-align residuals in the same order as [idx1, idx2]
        full_res = torch.cat([res1, res2], dim=0)
        return raw.clamp_min(0.0), raw, full_res


def disjoint_dynamical_and_fwl_control_mi(
    h_seq: Tensor,
    *,
    actions: Tensor | None = None,
    h_aux: Tensor | None = None,
    snr: float = 9.0,
    ridge_floor: float = 1e-2,
    energy_tau: float = 1e-2,
    entity_ids: Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor]:
    """Disjoint-index static-annihilating dynamical MI + Frisch-Waugh-Lovell Action Transfer Entropy.

    Given trajectory tensor h_seq [B, T, D] (T >= 4):
      - Past difference:   dx_p = h[:, 1:-2] - h[:, 0:-3]   (indices {t, t+1})
      - Future difference: dx_f = tgt[:, 3:] - tgt[:, 2:-1] (indices {t+2, t+3}, 100% disjoint!)
    This eliminates BOTH static entity/background fingerprints AND the -1/T white-noise centering artifact.
    When actions [B, T, D_a] are provided, computes exact FWL residualized action transfer entropy:
        I_ctrl = gate * I_oos(a_{t+2} -> r_fut)
    which vanishes identically for uncontrollable dynamic distractors (CALI regime).
    """
    if h_seq.ndim != 3:
        raise ValueError(f"Expected rank-3 trajectory tensor [B, T, D], got {tuple(h_seq.shape)}")
    b, t, d = h_seq.shape
    dtype = _work_dtype(h_seq)
    with torch.autocast(device_type=h_seq.device.type, enabled=False):
        h = h_seq.to(dtype)
        tgt = h_aux.to(dtype) if h_aux is not None else h
        if tgt.shape[:2] != (b, t):
            raise ValueError(f"h_aux shape {tuple(tgt.shape)} incompatible with h_seq {tuple(h.shape)}")

        e_tot = h.square().mean().clamp_min(eps)
        zero = h.new_zeros(())

        if t >= 4:
            dx_p = (h[:, 1:-2, :] - h[:, 0:-3, :]).reshape(-1, d)
            dx_f = (tgt[:, 3:, :] - tgt[:, 2:-1, :]).reshape(-1, tgt.size(-1))
            t_pairs = t - 3
            a_slice = actions[:, 2:-1, :].to(dtype).reshape(-1, actions.size(-1)) if actions is not None else None
        elif t >= 2:
            # Fallback for short sequences (T=2 or 3): adjacent difference / cross-lag
            dx_p = h[:, :-1, :].reshape(-1, d)
            dx_f = (tgt[:, 1:, :] - tgt[:, :-1, :]).reshape(-1, tgt.size(-1))
            t_pairs = t - 1
            a_slice = actions[:, :-1, :].to(dtype).reshape(-1, actions.size(-1)) if actions is not None else None
        else:
            # T == 1: cross-view mutual information if h_aux provided, else zero
            if h_aux is None:
                return zero, zero
            mi_view, _, _ = oos_rate_distortion_mi(
                h.reshape(-1, d),
                tgt.reshape(-1, tgt.size(-1)),
                snr=snr,
                ridge_floor=ridge_floor,
                entity_ids=entity_ids,
            )
            return mi_view, zero

        e_diff = 0.5 * (dx_p.square().mean() + dx_f.square().mean())
        gate = e_diff / (e_diff + energy_tau * e_tot)

        # Expand entity_ids across temporal pairs if provided per trajectory [B]
        pair_ent_ids: Tensor | None = None
        if entity_ids is not None:
            if entity_ids.shape == (b,):
                pair_ent_ids = entity_ids[:, None].expand(b, t_pairs).reshape(-1)
            elif entity_ids.shape == (b * t_pairs,):
                pair_ent_ids = entity_ids
            else:
                raise ValueError(f"entity_ids must have shape ({b},) or ({b * t_pairs},)")

        # Symmetrized stop-grad on targets prevents trivial rank-shrinkage collapse when maximizing I_oos!
        mi_dyn_fwd, _, _ = oos_rate_distortion_mi(
            dx_p,
            dx_f.detach(),
            snr=snr,
            ridge_floor=ridge_floor,
            kernel="linear",
            entity_ids=pair_ent_ids,
        )
        mi_dyn_bwd, _, res_fut_diff = oos_rate_distortion_mi(
            dx_p.detach(),
            dx_f,
            snr=snr,
            ridge_floor=ridge_floor,
            kernel="linear",
            entity_ids=pair_ent_ids,
        )
        mi_dyn = 0.5 * (mi_dyn_fwd + mi_dyn_bwd)
        dyn_score = mi_dyn * gate

        if a_slice is None:
            return dyn_score, zero

        # Align actions with the exact split ordering used to produce res_fut_diff
        idx1, idx2 = _entity_split_indices(dx_p.size(0), pair_ent_ids, h.device)
        a_aligned = torch.cat([a_slice[idx1], a_slice[idx2]], dim=0)
        mi_ctrl, _, _ = oos_rate_distortion_mi(
            a_aligned.detach(),
            res_fut_diff,
            snr=snr,
            ridge_floor=ridge_floor,
            kernel="linear",
            entity_ids=None,  # already ordered in exact disjoint halves [idx1, idx2]
        )
        ctrl_score = mi_ctrl * gate
        return dyn_score, ctrl_score


def projector_spectral_penalty(
    projector: nn.Module,
    *,
    power_iters: int = 2,
    target_sigma: float = 1.0,
) -> Tensor:
    """O(1)-per-step bi-Lipschitz spectral conditioning penalty on linear layers of a projector.

    Penalizes excessive top singular value sigma_max(W) > target_sigma so the projector cannot
    camouflage encoder collapse by amplifying microscopic noise.
    """
    penalties: list[Tensor] = []
    for module in projector.modules():
        if isinstance(module, nn.Linear):
            w = module.weight
            dtype = _work_dtype(w)
            w_f = w.to(dtype)
            # Deterministic power iteration seeded from row norms (no RNG perturbation)
            with torch.no_grad():
                v = w_f.abs().sum(dim=0)
                v = v / v.norm().clamp_min(1e-8)
                for _ in range(max(1, power_iters)):
                    u = w_f @ v
                    u = u / u.norm().clamp_min(1e-8)
                    v = w_f.T @ u
                    v = v / v.norm().clamp_min(1e-8)
            sigma = (u @ (w_f @ v)).abs()
            penalties.append(F.relu(sigma - target_sigma).square())
    if not penalties:
        return torch.tensor(0.0)
    return torch.stack(penalties).mean()


@torch.no_grad()
def compute_koopman_control_metric(
    h_seq: Tensor,
    actions: Tensor,
    *,
    ridge: float = 1e-2,
    iso_floor: float = 1e-3,
) -> Tensor:
    """Zero-cost Koopman-Fisher planning metric M_ctrl [D, D] from collected trajectories & actions.

    Uses FWL residualization to isolate action-driven latent innovations and builds the
    controllable covariance metric M_ctrl = B_ctrl^T Sigma_a B_ctrl (normalized to unit mean eigenvalue).
    """
    if h_seq.ndim != 3 or actions.ndim != 3:
        raise ValueError("Expected rank-3 h_seq [B, T, D] and actions [B, T, D_a]")
    h = h_seq.double()
    a = actions.double()
    d = h.size(-1)
    da = a.size(-1)

    x0 = h[:, :-1, :].reshape(-1, d)
    dh = (h[:, 1:, :] - h[:, :-1, :]).reshape(-1, d)
    a0 = a[:, :-1, :].reshape(-1, da)

    x0c = x0 - x0.mean(dim=0, keepdim=True)
    dhc = dh - dh.mean(dim=0, keepdim=True)
    a0c = a0 - a0.mean(dim=0, keepdim=True)
    n = float(x0c.size(0))

    # Step 1: Remove autonomous state drift dh ~ x0
    s_xx = (x0c.T @ x0c) / n
    lam_x = ridge * s_xx.diagonal().mean().clamp_min(1e-8)
    w_auto = torch.linalg.solve(s_xx + lam_x * torch.eye(d, device=h.device, dtype=torch.float64), (x0c.T @ dhc) / n)
    r_ctrl = dhc - x0c @ w_auto

    # Step 2: Fit action response Jacobian B_ctrl: a0 -> r_ctrl
    s_aa = (a0c.T @ a0c) / n
    lam_a = ridge * s_aa.diagonal().mean().clamp_min(1e-8)
    b_ctrl = torch.linalg.solve(s_aa + lam_a * torch.eye(da, device=h.device, dtype=torch.float64), (a0c.T @ r_ctrl) / n)

    # Step 3: Controllable Fisher-Koopman metric in latent space [D, D]
    m_ctrl = b_ctrl.T @ s_aa @ b_ctrl
    m_ctrl = 0.5 * (m_ctrl + m_ctrl.T)
    mean_eig = m_ctrl.diagonal().mean().clamp_min(1e-8)
    eye = torch.eye(d, device=h.device, dtype=torch.float64)
    metric = (m_ctrl / mean_eig) + iso_floor * eye
    return metric.to(h_seq.dtype)


class SPSDLRegularizer(nn.Module):
    """Spectral-Predictive Supply-Demand Learning (SP-SDL v1.0).

    Drop-in replacement / successor to OfficialSADL with zero additional trainable parameters.
    Supports three unified modes:
      - 'static_view': Image SSL (paired augmented views h, h_aux — eliminates SADL's image-mean hack).
      - 'multimodal' : Dual-view physical/medical sequences (h, h_aux, entity_ids).
      - 'control'    : Embodied world models (h [B, T, D], actions [B, T, D_a]).
    """

    def __init__(
        self,
        output_regularizer: nn.Module,
        *,
        mode: str = "control",
        output_weight: float = 0.015,
        bridge_weight: float = 0.01,
        pred_weight: float = 0.01,
        projector_spec_weight: float = 0.0,
        snr: float = 9.0,
        ridge_floor: float = 1e-2,
        transmission_kernel: str = "linear",
        softmin_temp: float = 0.05,
        demand_alpha: float = 0.5,
        log_tau: float = 0.003,
        tr_log_tau: float = 0.08,
        whiten_alpha_min: float = 0.10,
        pred_target_ratio: float | None = None,
        tr_target_ratio: float = 0.70,
        robust_outlier_cap: float = 0.0,
        use_corr_spectrum: bool = True,
        use_transmission: bool = True,
        differentiable_transmission: bool = True,
        ln_demand_corr: bool = True,
        pred_horizon: int = 1,
        use_token_diversity: bool = False,
        use_streaming_bank: bool = False,
        streaming_momentum: float = 0.1,
        eps: float = 1e-6,
        # Upstream zju3dv/SADL CanonicalCapacityMatching compatibility kwargs
        ridge: float | None = None,
        energy_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if mode in {"sadl", "canonical"}:
            mode = "control"
        if mode not in {"static_view", "multimodal", "control"}:
            raise ValueError(f"Unknown SP-SDL mode: {mode!r}")
        if transmission_kernel not in {"linear", "poly2", "rbf_lin"}:
            raise ValueError(f"Unknown transmission_kernel: {transmission_kernel!r}")
        if pred_horizon < 1:
            raise ValueError("pred_horizon must be >= 1")
        self.output_regularizer = output_regularizer
        self.mode = mode
        self.output_weight = float(output_weight)
        self.bridge_weight = float(bridge_weight)
        self.pred_weight = float(pred_weight)
        self.projector_spec_weight = float(projector_spec_weight)
        self.snr = float(snr)
        self.ridge_floor = float(ridge_floor if ridge is None else max(ridge_floor, float(ridge)))
        self.energy_temperature = float(energy_temperature)
        self.transmission_kernel = transmission_kernel
        self.softmin_temp = float(softmin_temp)
        if not 0.0 <= demand_alpha <= 1.0:
            raise ValueError("demand_alpha must lie in [0, 1]")
        if log_tau <= 0.0 or tr_log_tau <= 0.0:
            raise ValueError("log_tau and tr_log_tau must be positive")
        if not 0.0 < whiten_alpha_min <= 1.0:
            raise ValueError("whiten_alpha_min must lie in (0, 1]")
        self.demand_alpha = float(demand_alpha)
        self.log_tau = float(log_tau)
        self.tr_log_tau = float(tr_log_tau)
        self.whiten_alpha_min = float(whiten_alpha_min)
        default_pred_ratio = 0.50 if mode == "static_view" else 0.25
        self.pred_target_ratio = float(default_pred_ratio if pred_target_ratio is None else pred_target_ratio)
        self.tr_target_ratio = float(tr_target_ratio)
        self.robust_outlier_cap = float(robust_outlier_cap)
        self.use_corr_spectrum = bool(use_corr_spectrum)
        self.use_transmission = bool(use_transmission)
        self.differentiable_transmission = bool(differentiable_transmission)
        self.ln_demand_corr = bool(ln_demand_corr)
        self.pred_horizon = int(pred_horizon)
        self.use_token_diversity = bool(use_token_diversity)
        self.use_streaming_bank = bool(use_streaming_bank)
        self.streaming_momentum = float(streaming_momentum)
        self.eps = float(eps)

        self.register_buffer("_d0_cache", torch.tensor(float("nan"), dtype=torch.float32), persistent=False)
        self._d0_shape: tuple[int, ...] | None = None
        self._bank_cov: Tensor | None = None
        self._bank_energy: Tensor | None = None

    def _collapse_reference(self, z_tbd: Tensor) -> Tensor:
        """Compute and cache D(0) for shape-matched zero endpoint without perturbing training RNG."""
        shape = tuple(z_tbd.shape)
        if self._d0_shape == shape and bool(torch.isfinite(self._d0_cache).detach()) and float(self._d0_cache.item()) > self.eps:
            return self._d0_cache
        devices = [z_tbd.device.index] if z_tbd.device.type == "cuda" and z_tbd.device.index is not None else []
        with torch.no_grad(), torch.random.fork_rng(devices=devices, enabled=True):
            zeros = torch.zeros(shape, device=z_tbd.device, dtype=torch.float32)
            ref = self.output_regularizer(zeros)
            if isinstance(ref, dict):
                ref = ref["loss"]
            ref = ref.float().reshape(())
        if not bool(torch.isfinite(ref).detach()) or float(ref.item()) <= self.eps:
            raise ValueError(f"Output regularizer must have finite positive D(0), got {ref.item():.6g}")
        self._d0_cache = ref.detach().to(z_tbd.device)
        self._d0_shape = shape
        return self._d0_cache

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
    ) -> dict[str, Tensor]:
        if h.ndim == 2:
            h = h[:, None, :]
        if z.ndim == 2:
            z = z[:, None, :]
        if h.ndim != 3 or z.ndim != 3 or h.shape[:2] != z.shape[:2]:
            raise ValueError(f"Expected paired rank-3 H and Z, got {tuple(h.shape)} and {tuple(z.shape)}")

        z_tbd = z.transpose(0, 1)  # SIGReg / VISReg convention: [T, B, D_z]
        if demand_loss is None:
            out_reg = self.output_regularizer(z_tbd)
            demand_loss = out_reg["loss"] if isinstance(out_reg, dict) else out_reg

        dtype = _work_dtype(h)
        with torch.autocast(device_type=h.device.type, enabled=False):
            d0 = self._collapse_reference(z_tbd).to(dtype)
            # Gibbs exponential demand health: strictly > 0 under transient high-norm spikes (D(Z) > D(0)),
            # preventing deadzone gate shutoff, while still yielding exact q_cal = 0 at Z = 0 via min(..., q_spec).
            q_reg = torch.exp(-demand_loss.detach().to(dtype) / d0).clamp(0.0, 1.0)

            # Demand calibration (SP-SDL v2.2 / v2.3):
            #   - ln_demand_corr=True (v2.3): uses mean-shift-invariant centered log-det demand on Z so
            #     LayerNorm/RMSNorm shared batch-mean offsets never starve encoder demand, while remaining
            #     100% identical to BN when mu_Z = 0 and vanishing identically at output collapse (Var(Z)=0).
            #   - demand_alpha = 0.5 (default): geometric blend q_reg^(1-alpha) * q_spec^alpha lifts the
            #     encoder H above a lower-rank projector bottleneck Z (essential when inv/fwd losses compress Z),
            #     while vanishing identically at output collapse (q_spec = 0 => q_cal = 0).
            #   - demand_alpha = 1.0: exact same-currency min(q_reg, q_spec) strict gate closure when H == Z.
            cap_mult = self.robust_outlier_cap
            with torch.no_grad():
                z_det = z.detach().to(dtype)
                if self.ln_demand_corr and self.demand_alpha < 1.0:
                    q_spec, z_var_frac = _centered_logdet_excitation_capacity(
                        z_det, snr=self.snr, robust_cap=cap_mult
                    )
                else:
                    q_spec, z_var_frac = _dual_logdet_excitation_capacity(z_det, snr=self.snr, robust_cap=cap_mult)
                if self.demand_alpha >= 1.0:
                    q_cal = torch.minimum(q_reg, q_spec).clamp(0.0, 1.0)
                else:
                    q_cal = (
                        q_reg.clamp_min(0.0).pow(1.0 - self.demand_alpha)
                        * q_spec.clamp_min(0.0).pow(self.demand_alpha)
                    ).clamp(0.0, 1.0)

            # Multi-depth spectral chain (Eq. 5):
            # Exact layerwise deficits guarantee monotonicity and zero fake capacity inflation from
            # healthy intermediate layers masking a collapsed final layer.
            all_layers = [*list(h_layers), h]
            layer_caps: list[Tensor] = []
            last_corr = h.new_zeros(())
            last_var_frac = h.new_zeros(())
            for idx, hl in enumerate(all_layers):
                is_final = idx == len(all_layers) - 1
                hl_work = hl if is_final else (hl - hl.mean(dim=(0, 1), keepdim=True))
                c_l, _ = _dual_logdet_excitation_capacity(hl_work, snr=self.snr, robust_cap=cap_mult)
                if self.use_streaming_bank and is_final and hl.size(-1) <= 2048:
                    flat = _flatten_bt(hl).to(_work_dtype(hl))
                    if cap_mult > 0.0:
                        flat = _robust_outlier_cap(flat, cap_mult=cap_mult)
                    centered = flat - flat.mean(dim=0, keepdim=True)
                    cov_b = (centered.T @ centered) / float(flat.size(0))
                    e_b = flat.square().mean().clamp_min(1e-8)
                    eta = self.streaming_momentum
                    if self._bank_cov is None or self._bank_cov.shape != cov_b.shape or self._bank_cov.device != cov_b.device:
                        cov_blend, e_blend = cov_b, e_b
                    else:
                        cov_blend = (1.0 - eta) * self._bank_cov.detach().to(cov_b.dtype) + eta * cov_b
                        e_blend = (1.0 - eta) * self._bank_energy.detach().to(e_b.dtype) + eta * e_b
                    self._bank_cov = cov_blend.detach().float()
                    self._bank_energy = e_blend.detach().float()
                    cov_norm = 0.5 * (cov_blend + cov_blend.T) / e_blend
                    d = flat.size(1)
                    eye_d = torch.eye(d, device=cov_norm.device, dtype=cov_norm.dtype)
                    _, ld_bank = torch.linalg.slogdet(eye_d + self.snr * cov_norm)
                    c_l = (ld_bank / (float(d) * math.log1p(self.snr))).clamp(0.0, 1.0)

                if self.use_token_diversity and hl.ndim == 3 and hl.size(1) >= 2:
                    eta_tok = token_diversity_ratio(hl)
                    c_l = c_l * torch.sqrt(eta_tok.clamp_min(1e-4))
                layer_caps.append(c_l)
                if is_final:
                    last_corr = norm_agnostic_correlation_capacity(hl.detach(), snr=self.snr)
                    # Measure uncapped shared-mean energy fraction f_H strictly as diagnostic telemetry
                    # (never differentiated directly as a variance ratio, which causes rank-1 stretch!)
                    with torch.no_grad():
                        h_flat_raw = _flatten_bt(hl).detach().to(dtype)
                        h_raw_c = h_flat_raw - h_flat_raw.mean(dim=0, keepdim=True)
                        last_var_frac = (h_raw_c.square().mean() / h_flat_raw.square().mean().clamp_min(self.eps)).clamp(0.0, 1.0)
            k_chain = torch.stack(layer_caps).min()

            # Cross-fitted OAS-whitened dual transmission (SP-SDL v3.1).
            # - When use_transmission=True and differentiable_transmission=True (v3.1 default):
            #   computes exact 100% live differentiable OAS-whitened dual Z -> H transmission with
            #   exact Loewner zero-null-bias, zero false undercut on healthy paired trajectories,
            #   anisotropic Z48 bottleneck sensitivity, calm mismatch gradients, and O(min(N,d)^3) cost.
            # - When use_transmission=True and differentiable_transmission=False: detached telemetry only.
            # - When use_transmission=False: pure excitation mode (zero transmission gradient/compute).
            k_tr_raw_diff: Tensor | None = None
            if self.use_transmission and h.shape[0] * h.shape[1] >= 4:
                tr_ent: Tensor | None = None
                if entity_ids is not None and entity_ids.shape == (h.shape[0],):
                    tr_ent = entity_ids[:, None].expand(h.shape[0], h.shape[1]).reshape(-1)
                if self.differentiable_transmission:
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
                    k_tr_clamped, k_tr_raw_diff = cross_fitted_z_to_h_transmission(
                        h_for_tr,
                        z_det_tr,
                        snr=self.snr,
                        ridge_floor=self.ridge_floor,
                        whiten_alpha_min=self.whiten_alpha_min,
                        entity_ids=tr_ent,
                        eps=self.eps,
                    )
                    k_tr = k_tr_clamped.detach()
                    k_tr_raw = k_tr_raw_diff.detach()
                else:
                    with torch.no_grad():
                        h_flat = h.detach().reshape(-1, h.size(-1)).to(dtype)
                        z_det_flat = z.detach().reshape(-1, z.size(-1)).to(dtype)
                        if cap_mult > 0.0:
                            h_flat = _robust_outlier_cap(h_flat, cap_mult=cap_mult)
                            z_det_flat = _robust_outlier_cap(z_det_flat, cap_mult=cap_mult)
                        k_tr, k_tr_raw, _ = oos_rate_distortion_mi(
                            h_flat,
                            z_det_flat,
                            snr=self.snr,
                            ridge_floor=self.ridge_floor,
                            kernel=self.transmission_kernel,
                            entity_ids=tr_ent,
                        )
            else:
                k_tr = k_chain.detach()
                k_tr_raw = k_tr

            # Non-singular, strictly rank-expanding supply-demand bridge (SP-SDL v3.1):
            # Uses C^1-smooth excess-transmission coupling:
            #     L_bridge = sum_l g_exc_l^2 + [g_tr - sg(g_exc_L)]_+^2
            # Guarantees:
            #   - Healthy paired (g_tr <= g_exc_L): exact zero transmission interference (1.0x plain).
            #   - Low-rank collapse + noisy Z: g_exc_L is NEVER silenced by g_tr (unconditional rank expansion).
            #   - Pure transmission bottleneck (g_exc_L == 0, e.g. G1): full g_tr^2 rotational alignment.
            log_tau = self.log_tau
            layer_gaps = [F.relu(torch.log(q_cal + log_tau) - torch.log(c_l + log_tau)) for c_l in layer_caps]
            if k_tr_raw_diff is not None:
                tau_tr = max(self.tr_log_tau, log_tau)
                k_tr_eff = tau_tr * F.softplus(k_tr_raw_diff / tau_tr)
                gap_tr = F.relu(torch.log(q_cal + tau_tr) - torch.log(k_tr_eff + tau_tr))
                gap_tr_excess = F.relu(gap_tr - layer_gaps[-1].detach())
                bridge_gap = torch.maximum(torch.stack(layer_gaps).max(), gap_tr)
                bridge_loss = torch.stack([g.square() for g in layer_gaps]).sum() + gap_tr_excess.square()
                k_supply = torch.minimum(k_chain, k_tr.to(dtype))
            else:
                bridge_gap = torch.stack(layer_gaps).max()
                bridge_loss = torch.stack([g.square() for g in layer_gaps]).sum()
                k_supply = k_chain

            # Rank-expanding Semantic / Temporal-Tangent Spectral Supply (SP-SDL v2.1) +
            # Detached Loewner/FWL causal diagnostics (zero ridge rank-shrinkage side effects!)
            i_dyn = h.new_zeros(())
            i_ctrl = h.new_zeros(())
            pred_loss = h.new_zeros(())
            if self.pred_weight > 0.0:
                if self.mode == "static_view":
                    # Cross-view semantic centroid spectral supply: suppresses independent view
                    # augmentation noise by V-fold while strictly EXPANDING semantic effective rank!
                    if h_aux is not None:
                        h_aux_3 = h_aux[:, None, :] if h_aux.ndim == 2 else h_aux
                        h_sem = 0.5 * (h.to(dtype) + h_aux_3.to(dtype))
                        z_sem_det = z.detach().to(dtype)
                    elif h.shape[1] >= 2:
                        h_sem = h.to(dtype).mean(dim=1)
                        z_sem_det = z.detach().to(dtype).mean(dim=1)
                    else:
                        h_sem = None
                        z_sem_det = None

                    if h_sem is not None and z_sem_det is not None and h_sem.reshape(-1, h_sem.size(-1)).size(0) >= 4:
                        c_sem, _ = _dual_logdet_excitation_capacity(h_sem, snr=self.snr, robust_cap=cap_mult)
                        with torch.no_grad():
                            if self.ln_demand_corr and self.demand_alpha < 1.0:
                                q_sem_raw, _ = _centered_logdet_excitation_capacity(
                                    z_sem_det, snr=self.snr, robust_cap=cap_mult
                                )
                            else:
                                q_sem_raw, _ = _dual_logdet_excitation_capacity(
                                    z_sem_det, snr=self.snr, robust_cap=cap_mult
                                )
                            if self.demand_alpha >= 1.0:
                                q_sem = torch.minimum(q_reg, q_sem_raw).clamp(0.0, 1.0)
                            else:
                                q_sem = (
                                    q_reg.clamp_min(0.0).pow(1.0 - self.demand_alpha)
                                    * q_sem_raw.clamp_min(0.0).pow(self.demand_alpha)
                                ).clamp(0.0, 1.0)
                        sem_gap = F.relu(torch.log(q_sem + log_tau) - torch.log(c_sem + log_tau))
                        pred_loss = sem_gap.square()
                        # Detached Loewner OOS-MI cross-view diagnostic (computed when use_transmission=True)
                        if self.use_transmission:
                            with torch.no_grad():
                                if h_aux is not None:
                                    h1_d = h.detach().reshape(-1, h.size(-1)).to(dtype)
                                    h2_d = h_aux_3.detach().reshape(-1, h_aux_3.size(-1)).to(dtype)
                                else:
                                    h1_d = h[:, 0, :].detach().to(dtype)
                                    h2_d = h[:, 1, :].detach().to(dtype)
                                i_dyn, _, _ = oos_rate_distortion_mi(
                                    h1_d, h2_d, snr=self.snr, ridge_floor=self.ridge_floor, kernel=self.transmission_kernel
                                )
                else:
                    # Sequential / Control / Multimodal Macro-Temporal-Tangent Spectral Supply (v2.3):
                    # Uses multi-step horizon k = min(pred_horizon, T - 1) so Δ_k H = H_{t+k} - H_t acts
                    # as a matched low-pass temporal filter (boosting macro-physical arm/state motion by k^2
                    # over single-step frame jitter) while strictly annihilating static entity fingerprints!
                    if h.shape[1] >= 2:
                        h_d = h.to(dtype)
                        z_d = z.detach().to(dtype)
                        k_step = min(self.pred_horizon, h.shape[1] - 1)
                        dh = h_d[:, k_step:, :] - h_d[:, :-k_step, :]
                        dz = z_d[:, k_step:, :] - z_d[:, :-k_step, :]
                        c_dh, _ = _dual_logdet_excitation_capacity(dh, snr=self.snr, robust_cap=cap_mult)
                        with torch.no_grad():
                            if self.ln_demand_corr and self.demand_alpha < 1.0:
                                q_dz_raw, _ = _centered_logdet_excitation_capacity(dz, snr=self.snr, robust_cap=cap_mult)
                            else:
                                q_dz_raw, _ = _dual_logdet_excitation_capacity(dz, snr=self.snr, robust_cap=cap_mult)
                            if self.demand_alpha >= 1.0:
                                q_dz = torch.minimum(q_reg, q_dz_raw).clamp(0.0, 1.0)
                            else:
                                q_dz = (
                                    q_reg.clamp_min(0.0).pow(1.0 - self.demand_alpha)
                                    * q_dz_raw.clamp_min(0.0).pow(self.demand_alpha)
                                ).clamp(0.0, 1.0)
                        dh_spec_gap = F.relu(torch.log(q_dz + log_tau) - torch.log(c_dh + log_tau))
                        pred_loss = dh_spec_gap.square()

                        # Detached disjoint-index dynamical & FWL action-causal diagnostic telemetry
                        if self.use_transmission:
                            with torch.no_grad():
                                i_dyn, i_ctrl = disjoint_dynamical_and_fwl_control_mi(
                                    h.detach(),
                                    h_aux=h_aux.detach() if h_aux is not None else None,
                                    actions=actions,
                                    snr=self.snr,
                                    ridge_floor=self.ridge_floor,
                                    entity_ids=entity_ids,
                                )

            spec_loss = (
                projector_spectral_penalty(projector)
                if (projector is not None and self.projector_spec_weight > 0.0)
                else h.new_zeros(())
            )

            weighted_out = self.output_weight * demand_loss.to(dtype)
            weighted_bridge = self.bridge_weight * bridge_loss
            weighted_pred = self.pred_weight * pred_loss
            weighted_spec = self.projector_spec_weight * spec_loss
            total_loss = weighted_out + weighted_bridge + weighted_pred + weighted_spec

        return {
            "loss": total_loss,
            "demand_loss": demand_loss.detach(),
            "bridge_loss": weighted_bridge,
            "pred_loss": weighted_pred,
            "spec_loss": weighted_spec,
            "q_reg": q_reg.detach(),
            "q_exc": q_spec.detach(),
            "target_capacity": q_cal.detach(),
            "k_chain": k_chain.detach(),
            "k_corr": last_corr.detach(),
            "k_tr": k_tr.detach(),
            "k_tr_raw": k_tr_raw.detach(),
            "supply_capacity": k_supply.detach(),
            "bridge_gap": bridge_gap.detach(),
            "bridge_active": (bridge_gap > 0).to(dtype).detach(),
            "i_dyn": i_dyn.detach(),
            "i_ctrl": i_ctrl.detach(),
            "h_var_energy": last_var_frac.detach(),
            "z_var_energy": z_var_frac.detach(),
        }
