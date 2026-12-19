"""Test-Driven Specification for SP-SDL (Spectral-Predictive Supply-Demand Learning).

Every test encodes a hard mathematical theorem or engineering contract from the SP-SDL Whitepaper:
  1. Same-currency calibrated gate closure (fixing SADL Table 30 p_act=100% lock-in)
  2. Non-singular Square-Root Spectral Capacity (bounded monotonic gradient, no 17,000x cliff)
  3. Cross-fitted OAS-shrunk dual rate-distortion MI (Loewner zero-null-bias at N <= d_H + d_Z)
  4. Nonlinear degree-2 dual kernel detection (Z = H^2 - 1) with zero shuffled false alarm
  5. Disjoint-index static annihilator + Frisch-Waugh-Lovell Action Transfer Entropy (5 regimes)
  6. Norm-agnostic correlation spectrum (LN/RMSNorm 100x outlier invariance) + token diversity
  7. Multi-depth SoftMin chain routing restoring gradients into collapsed intermediate layers
  8. Projector spectral conditioning + zero extra trainable parameters + 3 unified modes
  9. Koopman-Fisher control planning metric suppressing uncontrollable distractor subspaces
"""

from __future__ import annotations

import itertools
import math

import pytest
import torch
from torch import nn

from platonic_jepa._sadl.module import SIGReg
from platonic_jepa.losses.sadl import OfficialSADL
from platonic_jepa.losses.spsdl import (
    SPSDLRegularizer,
    _centered_logdet_excitation_capacity,
    _dual_logdet_excitation_capacity,
    compute_koopman_control_metric,
    cross_fitted_z_to_h_transmission,
    disjoint_dynamical_and_fwl_control_mi,
    finite_batch_capacity_upper_bound,
    loewner_joint_error_loss,
    norm_agnostic_correlation_capacity,
    oos_rate_distortion_mi,
    projector_spectral_penalty,
    sg_loewner_transmission_capacity,
    sqrt_spectral_excitation_capacity,
    token_diversity_ratio,
)


def test_same_currency_calibrated_gate_closes_when_h_matches_z():
    """Fixing SADL Table 30 lock-in: when H matches Z and D(Z) is well-satisfied, SP-SDL gate closes."""
    torch.manual_seed(7)
    b, t, d = 64, 4, 64
    # Anisotropic realistic physical manifold (decaying spectrum, NOT flat isotropic Gaussian)
    scales = torch.linspace(2.0, 0.05, d)
    h = torch.randn(b, t, d) * scales
    # Isometric projection Z = H @ Q so Z and H carry identical spectral capacity
    q_orth, _ = torch.linalg.qr(torch.randn(d, d))
    z = h @ q_orth

    # Compare Official SADL vs SP-SDL using identical SIGReg endpoint
    sadl = OfficialSADL(seed=42, execution="eager", enabled=True)
    # Give OfficialSADL a low demand_loss regime: evaluate directly via SIGReg on standardized z
    out_sadl = sadl(h, z, step=0)

    # Now construct SP-SDL with an explicit well-satisfied demand loss (q_reg = 0.953 as in Table 30)
    endpoint = SIGReg(knots=17, num_proj=256)
    spsdl = SPSDLRegularizer(
        output_regularizer=endpoint,
        mode="static_view",
        bridge_weight=0.01,
        pred_weight=0.0,
        demand_alpha=1.0,
        use_corr_spectrum=False,
        use_transmission=False,
    )
    d0 = spsdl._collapse_reference(z.transpose(0, 1))
    low_demand_loss = (1.0 - 0.953) * d0  # exact Table 30 q_reg = 0.953
    out_sp = spsdl(h, z, demand_loss=low_demand_loss)

    # Under Table 30 regime (q_reg=0.953, H isometric to Z), SP-SDL gate MUST close to machine epsilon!
    assert float(out_sp["bridge_loss"].item()) < 1e-12
    assert float(out_sp["bridge_gap"].item()) < 1e-5
    assert float(out_sp["target_capacity"].item()) <= float(out_sp["supply_capacity"].item()) + 1e-5
    # Sanity: Official SADL on the same anisotropic H=Z with low SIGReg stays active (>0)
    # (check mathematically via geometric mean sqrt(0.953 * k) > k for k < 0.953)
    k_sadl = float(out_sadl["input_capacity"].item())
    assert k_sadl < 0.95
    assert math.sqrt(0.953 * k_sadl) > k_sadl


def test_sqrt_spectral_capacity_bounded_monotonic_gradient_near_collapse():
    """Theorem 1: Square-Root Spectral Capacity + smooth gap avoids 17,000x cliff and epsilon-deadzone."""
    torch.manual_seed(42)
    base = torch.ones(1, 64, dtype=torch.float64)
    q = 0.7
    sigmas = [1e-6, 1e-4, 3e-4, 1e-2, 1e-1, 0.5]
    grad_norms = []
    for sig in sigmas:
        torch.manual_seed(42)
        h = (base + sig * torch.randn(128, 64, dtype=torch.float64)).requires_grad_(True)
        cap, _ = sqrt_spectral_excitation_capacity(h[:, None, :], snr=9.0)
        loss = torch.relu(torch.tensor(q, dtype=torch.float64) - cap).square()
        g = torch.autograd.grad(loss, h)[0]
        assert torch.isfinite(g).all()
        grad_norms.append(float(g.norm().item()))

    # Non-zero even at sigma = 1e-6 (no saddle freeze / epsilon deadzone)
    assert grad_norms[0] > 1e-3
    # Strictly bounded (no 17,000x explosion — dynamic range across 6 orders of magnitude < 50x)
    assert max(grad_norms) < 1.0
    assert max(grad_norms) / min(grad_norms) < 50.0
    # Monotonically non-increasing as representation moves from collapse toward healthy scale
    for earlier, later in itertools.pairwise(grad_norms):
        assert earlier >= later - 1e-5


def test_sqrt_spectral_and_corr_capacity_fp64_finite_diff_gradient():
    """Verify exact PyTorch autograd gradients match centered finite differences in FP64."""
    torch.manual_seed(11)
    h = torch.randn(16, 2, 10, dtype=torch.float64, requires_grad=True)

    def fn_exc(x: torch.Tensor) -> torch.Tensor:
        return sqrt_spectral_excitation_capacity(x, snr=9.0)[0]

    def fn_corr(x: torch.Tensor) -> torch.Tensor:
        return norm_agnostic_correlation_capacity(x, snr=9.0)

    assert torch.autograd.gradcheck(fn_exc, (h,), eps=1e-6, atol=1e-4, rtol=1e-3)
    assert torch.autograd.gradcheck(fn_corr, (h,), eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("n_samples", [256, 512])
def test_oos_rate_distortion_mi_zero_null_bias_high_dim_small_batch(n_samples: int):
    """Theorem 2 (Loewner Monotonicity): at N <= d_H + d_Z, shuffled & independent give exact 0.0."""
    torch.manual_seed(101 + n_samples)
    d_h, d_z = 768, 512
    h = torch.randn(n_samples, d_h)
    z = h[:, :d_z].clone()
    z_shuf = z[torch.randperm(n_samples)]
    z_ind = torch.randn(n_samples, d_z)

    mi_pair, raw_pair, _ = oos_rate_distortion_mi(h, z, snr=9.0, kernel="linear")
    mi_shuf, raw_shuf, _ = oos_rate_distortion_mi(h, z_shuf, snr=9.0, kernel="linear")
    mi_ind, raw_ind, _ = oos_rate_distortion_mi(h, z_ind, snr=9.0, kernel="linear")

    assert float(mi_pair.item()) > 0.03
    assert float(raw_pair.item()) > 0.03
    assert float(mi_shuf.item()) == 0.0
    assert float(raw_shuf.item()) < 0.0
    assert float(mi_ind.item()) == 0.0
    assert float(raw_ind.item()) < 0.0


def test_oos_rate_distortion_mi_nonlinear_poly2_detects_quadratic_channel():
    """Degree-2 dual kernel catches Z = (H^2 - 1)/sqrt(2) where linear CCA is blind, with 0 shuffled alarm."""
    torch.manual_seed(202)
    n, d = 512, 16
    h = torch.randn(n, d)
    z = (h.square() - 1.0) / math.sqrt(2.0)
    z_shuf = z[torch.randperm(n)]

    mi_lin, _, _ = oos_rate_distortion_mi(h, z, snr=9.0, kernel="linear")
    mi_poly_pair, _, _ = oos_rate_distortion_mi(h, z, snr=9.0, kernel="poly2")
    mi_poly_shuf, _, _ = oos_rate_distortion_mi(h, z_shuf, snr=9.0, kernel="poly2")

    assert float(mi_lin.item()) == 0.0
    assert float(mi_poly_pair.item()) > 0.45
    assert float(mi_poly_shuf.item()) == 0.0


def test_oos_rate_distortion_mi_gradients_flow_into_h_not_detached_z():
    """Verify gradients flow cleanly into H when Z is detached, with finite non-zero norm."""
    torch.manual_seed(303)
    n, d = 128, 32
    h = torch.randn(n, d, requires_grad=True)
    w_true = torch.randn(d, d) / math.sqrt(d)
    z = (h.detach() @ w_true + 0.5 * torch.randn(n, d)).requires_grad_(True)

    mi, _, _ = oos_rate_distortion_mi(h, z.detach(), snr=9.0, kernel="linear")
    assert float(mi.item()) > 0.05
    loss = (1.0 - mi).square()
    loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert float(h.grad.norm().item()) > 1e-5
    assert z.grad is None


def test_disjoint_index_dynamical_and_fwl_control_mi_five_regimes():
    """Exact 5-regime test: Collapse, WhiteNoise, StaticID, CALI Distractor all score 0; ONLY physics > 0."""
    torch.manual_seed(404)
    b, t, d, da = 64, 8, 64, 8
    ent_vec = torch.randn(b, 1, d)
    actions = torch.randn(b, t, da)

    # Autonomous uncontrollable distractor (8D oscillators)
    md = torch.zeros(8, 8)
    for k, w in enumerate(torch.linspace(0.6, 2.2, 4)):
        md[2 * k, 2 * k] = -0.02
        md[2 * k + 1, 2 * k + 1] = -0.02
        md[2 * k, 2 * k + 1] = w
        md[2 * k + 1, 2 * k] = -w
    ad = torch.linalg.matrix_exp(md * 0.3)
    sd = [torch.randn(b, 8)]
    for _ in range(t - 1):
        sd.append(sd[-1] @ ad.T + 0.03 * torch.randn(b, 8))
    s_dist = torch.stack(sd, dim=1)

    # Controllable physics (16D oscillators + action drive)
    mc = torch.zeros(16, 16)
    for k, w in enumerate(torch.linspace(0.4, 2.0, 8)):
        mc[2 * k, 2 * k] = -0.05
        mc[2 * k + 1, 2 * k + 1] = -0.05
        mc[2 * k, 2 * k + 1] = w
        mc[2 * k + 1, 2 * k] = -w
    ac = torch.linalg.matrix_exp(mc * 0.25)
    bc = torch.randn(da, 16) * 0.6
    sc = [torch.randn(b, 16)]
    for step in range(t - 1):
        sc.append(sc[-1] @ ac.T + actions[:, step, :] @ bc + 0.03 * torch.randn(b, 16))
    s_ctrl = torch.stack(sc, dim=1)

    q, _ = torch.linalg.qr(torch.randn(d, 24))
    q_ctrl, q_dist = q[:, :16], q[:, 16:24]

    h_collapse = torch.ones(b, t, d) + 1e-5 * torch.randn(b, t, d)
    h_noise = torch.randn(b, t, d)
    h_static = ent_vec.expand(b, t, d) + 1e-4 * torch.randn(b, t, d)
    h_distractor = s_dist @ q_dist.T + 0.3 * ent_vec.expand(b, t, d) + 0.05 * torch.randn(b, t, d)
    h_physics = (
        s_ctrl @ q_ctrl.T + 0.5 * s_dist @ q_dist.T + 0.5 * ent_vec.expand(b, t, d) + 0.05 * torch.randn(b, t, d)
    )

    for h_bad in (h_collapse, h_noise, h_static):
        dyn, ctrl = disjoint_dynamical_and_fwl_control_mi(h_bad, actions=actions, snr=9.0)
        assert float(dyn.item()) == 0.0
        assert float(ctrl.item()) == 0.0

    # Distractor has autonomous dynamics (>0) but ZERO action-causal transfer entropy!
    dyn_dist, ctrl_dist = disjoint_dynamical_and_fwl_control_mi(h_distractor, actions=actions, snr=9.0)
    assert float(dyn_dist.item()) > 0.0
    assert float(ctrl_dist.item()) == 0.0

    # True controllable physics (even contaminated with static ID + distractor) has strictly positive ctrl MI!
    dyn_phys, ctrl_phys = disjoint_dynamical_and_fwl_control_mi(h_physics, actions=actions, snr=9.0)
    assert float(dyn_phys.item()) > 0.01
    assert float(ctrl_phys.item()) > 0.04


def test_norm_agnostic_outlier_invariance_and_token_diversity():
    """LN/RMSNorm resilience: 100x outlier channels leave correlation capacity invariant; oversmoothing caught."""
    torch.manual_seed(505)
    h_clean = torch.randn(128, 1, 64)
    h_outlier = h_clean.clone()
    h_outlier[:, :, :2] *= 100.0

    c_clean = norm_agnostic_correlation_capacity(h_clean, snr=9.0)
    c_outlier = norm_agnostic_correlation_capacity(h_outlier, snr=9.0)
    assert abs(float(c_clean.item()) - float(c_outlier.item())) < 1e-5

    # Token diversity catches ViT rank-1 attention oversmoothing
    tokens_diverse = torch.randn(32, 16, 64)
    tokens_oversmoothed = torch.randn(32, 1, 64).expand(32, 16, 64) + 1e-3 * torch.randn(32, 16, 64)
    eta_div = token_diversity_ratio(tokens_diverse)
    eta_over = token_diversity_ratio(tokens_oversmoothed)
    assert float(eta_div.item()) > 0.85
    assert float(eta_over.item()) < 0.01


def test_multidepth_softmin_routes_gradient_into_collapsed_intermediate_layer():
    """When intermediate layer H^(L/2) undergoes rank collapse while final H^(L) looks healthy,
    SoftMin routes restoring gradient directly into H^(L/2)."""
    torch.manual_seed(606)
    b, t, d = 64, 2, 32
    # Rank-1 dimensional collapse in intermediate layer (e.g., deep ViT internal bottleneck)
    u = torch.randn(b, t, 1)
    v = torch.randn(1, 1, d)
    h_mid = (u @ v + 1e-3 * torch.randn(b, t, d)).requires_grad_(True)
    h_final = torch.randn(b, t, d, requires_grad=True)
    z = torch.randn(b, t, d)

    reg = SPSDLRegularizer(
        output_regularizer=SIGReg(knots=17, num_proj=128),
        mode="static_view",
        bridge_weight=0.05,
        pred_weight=0.0,
        use_transmission=False,
    )
    out = reg(h_final, z, h_layers=[h_mid])
    out["bridge_loss"].backward()

    assert h_mid.grad is not None and torch.isfinite(h_mid.grad).all()
    assert float(h_mid.grad.norm().item()) > 1e-4
    # Intermediate collapsed layer should get strictly larger gradient than already-healthy final layer
    assert float(h_mid.grad.norm().item()) > float(h_final.grad.norm().item())


def test_projector_spectral_penalty_penalizes_ill_conditioned_projector():
    """Bi-Lipschitz projector conditioning penalizes ill-conditioned linear layers."""
    torch.manual_seed(707)
    proj_good = nn.Sequential(nn.Linear(32, 32, bias=False))
    nn.init.orthogonal_(proj_good[0].weight)

    proj_bad = nn.Sequential(nn.Linear(32, 32, bias=False))
    with torch.no_grad():
        proj_bad[0].weight.copy_(proj_good[0].weight)
        proj_bad[0].weight[0] *= 50.0  # singular value spike

    p_good = projector_spectral_penalty(proj_good, power_iters=5)
    p_bad = projector_spectral_penalty(proj_bad, power_iters=5)
    assert float(p_bad.item()) > 10.0 * float(p_good.item())
    p_bad.backward()
    assert proj_bad[0].weight.grad is not None and torch.isfinite(proj_bad[0].weight.grad).all()


def test_spsdl_regularizer_all_three_modes_and_streaming_bank():
    """End-to-end check across static_view, multimodal, and control modes with zero extra trainable params."""
    torch.manual_seed(808)
    for mode in ("static_view", "multimodal", "control"):
        reg = SPSDLRegularizer(
            output_regularizer=SIGReg(knots=17, num_proj=128),
            mode=mode,
            bridge_weight=0.01,
            pred_weight=0.01,
            use_streaming_bank=(mode == "static_view"),
        )
        assert sum(p.numel() for p in reg.parameters()) == 0

        if mode == "static_view":
            h1 = torch.randn(64, 1, 32, requires_grad=True)
            h2 = (h1.detach() + 0.2 * torch.randn(64, 1, 32)).requires_grad_(True)
            z = torch.randn(64, 1, 32, requires_grad=True)
            out = reg(h1, z, h_aux=h2)
        elif mode == "multimodal":
            ha = torch.randn(32, 6, 32, requires_grad=True)
            hb = (ha.detach() + 0.2 * torch.randn(32, 6, 32)).requires_grad_(True)
            z = torch.randn(32, 6, 32, requires_grad=True)
            entity_ids = torch.arange(32)
            out = reg(ha, z, h_aux=hb, entity_ids=entity_ids)
        else:
            h_seq = torch.randn(32, 6, 32, requires_grad=True)
            z_seq = torch.randn(32, 6, 32, requires_grad=True)
            actions = torch.randn(32, 6, 6)
            out = reg(h_seq, z_seq, actions=actions)

        assert torch.isfinite(out["loss"]).all()
        out["loss"].backward()
        if mode == "static_view":
            assert h1.grad is not None and torch.isfinite(h1.grad).all()
            # Run second step to exercise streaming covariance bank
            out2 = reg(h1.detach().requires_grad_(True), z.detach().requires_grad_(True), h_aux=h2.detach())
            assert torch.isfinite(out2["loss"]).all()


def test_koopman_control_metric_suppresses_uncontrollable_distractor():
    """L4 Planning Metric: Koopman-Fisher metric weights controllable subspace >> distractor subspace."""
    torch.manual_seed(909)
    b, t, d, da = 64, 8, 32, 6
    actions = torch.randn(b, t, da)
    # First 8 dims driven by actions; dims 8..16 autonomous distractor; rest noise
    s_ctrl = [torch.randn(b, 8)]
    bc = torch.randn(da, 8) * 0.8
    for step in range(t - 1):
        s_ctrl.append(0.8 * s_ctrl[-1] + actions[:, step, :] @ bc + 0.05 * torch.randn(b, 8))
    s_ctrl_t = torch.stack(s_ctrl, dim=1)
    s_dist_t = torch.randn(b, t, 8)
    h_seq = torch.cat([s_ctrl_t, s_dist_t, 0.1 * torch.randn(b, t, d - 16)], dim=-1)

    metric = compute_koopman_control_metric(h_seq, actions)
    assert metric.shape == (d, d)

    delta_ctrl = torch.zeros(d)
    delta_ctrl[:8] = 1.0 / math.sqrt(8.0)
    delta_dist = torch.zeros(d)
    delta_dist[8:16] = 1.0 / math.sqrt(8.0)

    dist_ctrl = float((delta_ctrl @ metric @ delta_ctrl).item())
    dist_dist = float((delta_dist @ metric @ delta_dist).item())
    assert dist_ctrl > 3.0 * max(dist_dist, 1e-8)


def test_spsdl_rapidly_eliminates_bn_shared_mean_collapse_while_resisting_ln_outliers():
    """Prove-It regression: C_norm = sqrt(f_H)*C_sqrt_corr + bounded smooth-log (tau=0.05) crushes
    f_H=0.001 shared-mean collapse rapidly while keeping 100x zero-mean outlier invariance."""
    torch.manual_seed(1010)
    reg = SPSDLRegularizer(
        output_regularizer=SIGReg(knots=17, num_proj=128),
        mode="static_view",
        bridge_weight=0.02,
        pred_weight=0.0,
        use_corr_spectrum=True,
        use_transmission=False,
    )
    # 1. Zero-mean 100x outlier channels leave robust C_sqrt_exc almost unchanged (vs SADL crashing 13x!)
    h_clean = torch.randn(128, 1, 32)
    h_clean = h_clean - h_clean.mean(dim=0, keepdim=True)
    h_out = h_clean.clone()
    h_out[:, :, :2] *= 100.0
    c1, f1 = sqrt_spectral_excitation_capacity(h_clean, snr=9.0, robust_cap=3.0)
    c2, f2 = sqrt_spectral_excitation_capacity(h_out, snr=9.0, robust_cap=3.0)
    assert abs(float(f1.item()) - 1.0) < 1e-5
    assert abs(float(f2.item()) - 1.0) < 1e-5
    assert float(c2.item()) > 0.85 * float(c1.item())  # resists 100x outlier hijack!

    # 2. Rapidly crushes shared-mean collapse (shared_bias=8.0, f_H ~ 0.001) -> f_H > 0.85
    shared_bias = nn.Parameter(torch.full((32,), 8.0))
    base_var = 0.25 * torch.randn(64, 1, 32)
    z_healthy = torch.randn(64, 1, 32)
    opt = torch.optim.Adam([shared_bias], lr=0.4)
    d0 = reg._collapse_reference(z_healthy.transpose(0, 1))
    for _ in range(80):
        opt.zero_grad()
        h = base_var + shared_bias
        out = reg(h, z_healthy, demand_loss=0.05 * d0)
        out["bridge_loss"].backward()
        opt.step()
    final_fh = float(out["h_var_energy"].item())
    assert final_fh > 0.85


def test_spsdl_v21_expands_effective_rank_without_rank1_collapse():
    """Round 1 -> v2.1 regression: SP-SDL strictly expands RankMe(H) and RankMe(dH) without rank-1 f_H stretch."""
    torch.manual_seed(2028)
    b, t, d = 64, 6, 64
    u = torch.randn(b, t, 8)
    v = torch.randn(8, d)
    h_init = (u @ v) / 3.0 + 1.5 + 0.02 * torch.randn(b, t, d)
    z_target = torch.randn(b, t, d)

    reg = SPSDLRegularizer(
        output_regularizer=SIGReg(knots=17, num_proj=128),
        mode="control",
        bridge_weight=0.05,
        pred_weight=0.05,
        use_transmission=False,
    )
    from platonic_jepa.losses.sadl import rankme_effective_rank

    rank_before = float(rankme_effective_rank(h_init.reshape(-1, d)).item())
    h_param = nn.Parameter(h_init.clone())
    opt = torch.optim.Adam([h_param], lr=0.05)
    d0 = reg._collapse_reference(z_target.transpose(0, 1))
    for _ in range(40):
        opt.zero_grad()
        out = reg(h_param, z_target, demand_loss=0.05 * d0)
        (out["bridge_loss"] + out["pred_loss"]).backward()
        opt.step()

    rank_after = float(rankme_effective_rank(h_param.detach().reshape(-1, d)).item())
    dh_before = (h_init[:, 1:] - h_init[:, :-1]).reshape(-1, d)
    dh_after = (h_param.detach()[:, 1:] - h_param.detach()[:, :-1]).reshape(-1, d)
    assert rank_after > 2.5 * rank_before
    assert float(rankme_effective_rank(dh_after).item()) > 2.5 * float(rankme_effective_rank(dh_before).item())


def test_multidepth_healthy_mid_never_masks_collapsed_final_layer():
    """Regression: healthy intermediate layer must NEVER inflate k_chain or silence gap on collapsed H^(L)."""
    torch.manual_seed(2026)
    b, t, d = 64, 2, 48
    h_mid_healthy = torch.randn(b, t, d, requires_grad=True)
    # Collapsed rank-1 final layer with strong shared bias
    u = torch.randn(b, t, 1)
    v = torch.randn(1, 1, d)
    h_final_collapsed = (6.0 + 0.05 * (u @ v)).requires_grad_(True)
    z = torch.randn(b, t, d)

    reg = SPSDLRegularizer(
        output_regularizer=SIGReg(knots=17, num_proj=128),
        mode="static_view",
        bridge_weight=0.02,
        pred_weight=0.01,
        use_transmission=True,
    )
    out = reg(h_final_collapsed, z, h_layers=[h_mid_healthy])
    assert float(out["bridge_active"].item()) == 1.0
    assert float(out["bridge_gap"].item()) > 0.1
    out["loss"].backward()
    assert h_final_collapsed.grad is not None and float(h_final_collapsed.grad.norm().item()) > 1e-4
    # Healthy mid-layer should NOT receive unnecessary gradient when already above q_cal
    mid_grad = 0.0 if h_mid_healthy.grad is None else float(h_mid_healthy.grad.norm().item())
    assert float(h_final_collapsed.grad.norm().item()) > mid_grad


def test_static_view_native_multiview_tensor_and_same_currency_q_ld():
    """Verify native [B, 2, D] multi-view path in static_view mode runs cleanly without h_aux boilerplate."""
    torch.manual_seed(2027)
    b, d, dz = 64, 64, 48
    sem = torch.randn(b, 16)
    w = torch.randn(16, d)
    h1 = (sem @ w + 0.3 * torch.randn(b, d)).requires_grad_(True)
    h2 = (sem @ w + 0.3 * torch.randn(b, d)).requires_grad_(True)
    z1 = torch.randn(b, dz, requires_grad=True)
    z2 = torch.randn(b, dz, requires_grad=True)

    reg = SPSDLRegularizer(
        output_regularizer=SIGReg(knots=17, num_proj=128),
        mode="static_view",
        bridge_weight=0.02,
        pred_weight=0.01,
        use_transmission=True,
    )
    out = reg(torch.stack([h1, h2], dim=1), torch.stack([z1, z2], dim=1))
    assert torch.isfinite(out["loss"]).all()
    assert float(out["i_dyn"].item()) > 0.05
    out["loss"].backward()
    assert h1.grad is not None and torch.isfinite(h1.grad).all()
    assert h2.grad is not None and torch.isfinite(h2.grad).all()


def test_v23_finite_batch_upper_bound_exact_values():
    """SP-SDL v2.3: verify exact finite-batch capacity ceiling U(N, d) matching PU/Sleep H200 regimes."""
    u_pu = finite_batch_capacity_upper_bound(256, 768, snr=9.0)
    u_sleep = finite_batch_capacity_upper_bound(512, 768, snr=9.0)
    u_full = finite_batch_capacity_upper_bound(769, 768, snr=9.0)
    assert abs(u_pu - 0.4810) < 1e-3
    assert abs(u_sleep - 0.7734) < 1e-3
    assert abs(u_full - 1.0) < 1e-12


def test_v23_ln_centered_demand_invariant_to_mean_shift_and_matches_bn():
    """SP-SDL v2.3: centered Z demand matches BN identically (mu=0), ignores LN mean bias, vanishes at collapse."""
    torch.manual_seed(2301)
    z_raw = torch.randn(128, 64, dtype=torch.float64)
    z_bn = z_raw - z_raw.mean(dim=0, keepdim=True)  # exact BN zero-mean
    z_ln_shift = z_bn + 8.0 * torch.ones(1, 64, dtype=torch.float64)  # strong LN shared mean offset
    z_collapse = 3.5 * torch.ones(128, 64, dtype=torch.float64)

    q_unc_bn, _ = _dual_logdet_excitation_capacity(z_bn, snr=9.0)
    q_cent_bn, _ = _centered_logdet_excitation_capacity(z_bn, snr=9.0)
    q_unc_ln, _ = _dual_logdet_excitation_capacity(z_ln_shift, snr=9.0)
    q_cent_ln, _ = _centered_logdet_excitation_capacity(z_ln_shift, snr=9.0)
    q_cent_col, _ = _centered_logdet_excitation_capacity(z_collapse, snr=9.0)

    # Identical under BN (mu_Z = 0)
    assert abs(float(q_cent_bn.item()) - float(q_unc_bn.item())) < 1e-12
    # Invariant under LN mean shift (whereas uncentered SADL collapses!)
    assert abs(float(q_cent_ln.item()) - float(q_cent_bn.item())) < 1e-12
    assert float(q_unc_ln.item()) < 0.25 * float(q_unc_bn.item())
    # Vanishes identically under exact output collapse
    assert float(q_cent_col.item()) == 0.0


def test_v23_sg_loewner_transmission_zero_null_bias_and_strictly_rank_expanding():
    """SP-SDL v2.3: sg_loewner_transmission has exact 0 null bias at N <= d AND strictly expands rank."""
    torch.manual_seed(2302)
    n, dh, dz = 256, 768, 512
    h = torch.randn(n, dh)
    z_pair = h[:, :dz].clone()
    z_shuf = z_pair[torch.randperm(n)]
    z_ind = torch.randn(n, dz)

    k_pair, raw_pair, oos_pair = sg_loewner_transmission_capacity(h, z_pair, snr=9.0)
    k_shuf, raw_shuf, oos_shuf = sg_loewner_transmission_capacity(h, z_shuf, snr=9.0)
    k_ind, raw_ind, oos_ind = sg_loewner_transmission_capacity(h, z_ind, snr=9.0)

    assert float(oos_pair.item()) > 0.02 and float(raw_pair.item()) > 0.02
    assert abs(float(k_pair.item()) - float(oos_pair.item())) < 1e-6
    assert float(k_shuf.item()) == 0.0 and float(oos_shuf.item()) == 0.0 and float(raw_shuf.item()) < 0.0
    assert float(k_ind.item()) == 0.0 and float(oos_ind.item()) == 0.0 and float(raw_ind.item()) < 0.0

    # Rank-expansion optimization test: differentiating through SPSDLRegularizer(differentiable_transmission=True)
    # on a low-rank H MUST strictly expand effective rank (NEVER shrink like v1.0 differentiable ridge!).
    from platonic_jepa.losses.sadl import rankme_effective_rank

    torch.manual_seed(2303)
    b, t, d = 64, 2, 48
    u = torch.randn(b, t, 4)
    v = torch.randn(4, d)
    h_init = 2.0 + u @ v + 0.02 * torch.randn(b, t, d)
    z_tgt = torch.randn(b, t, d)
    reg = SPSDLRegularizer(
        output_regularizer=SIGReg(knots=17, num_proj=128),
        mode="static_view",
        bridge_weight=0.05,
        pred_weight=0.0,
        differentiable_transmission=True,
        ln_demand_corr=True,
    )
    rank_before = float(rankme_effective_rank(h_init.reshape(-1, d)).item())
    h_param = nn.Parameter(h_init.clone())
    opt = torch.optim.Adam([h_param], lr=0.05)
    d0 = reg._collapse_reference(z_tgt.transpose(0, 1))
    for _ in range(30):
        opt.zero_grad()
        out = reg(h_param, z_tgt, demand_loss=0.05 * d0)
        out["bridge_loss"].backward()
        assert h_param.grad is not None and torch.isfinite(h_param.grad).all()
        opt.step()
    rank_after = float(rankme_effective_rank(h_param.detach().reshape(-1, d)).item())
    assert rank_after > 2.0 * rank_before


def test_v23_macro_horizon_annihilates_static_id_and_suppresses_jitter():
    """SP-SDL v2.3: multi-step macro horizon pred_horizon=3 cancels static entity bias identically."""
    torch.manual_seed(2304)
    b, t, d = 32, 7, 32
    static_id = 10.0 * torch.randn(b, 1, d)
    t_grid = torch.linspace(0.0, 1.0, t)[None, :, None]
    vel = torch.randn(b, 1, d)
    h_base = t_grid * vel
    h_with_id = h_base + static_id
    z = torch.randn(b, t, d)

    reg = SPSDLRegularizer(
        output_regularizer=SIGReg(knots=17, num_proj=128),
        mode="control",
        bridge_weight=0.0,
        pred_weight=0.05,
        pred_horizon=3,
        ln_demand_corr=True,
        use_transmission=False,
    )
    d0 = reg._collapse_reference(z.transpose(0, 1))
    out_clean = reg(h_base, z, demand_loss=0.1 * d0)
    out_id = reg(h_with_id, z, demand_loss=0.1 * d0)
    assert abs(float(out_clean["pred_loss"].item()) - float(out_id["pred_loss"].item())) < 1e-6


def test_v23_loewner_joint_error_loss_fp64_gradcheck_and_coupled_blindspot():
    """SP-SDL v2.3: Loewner joint-error constraint passes FP64 gradcheck and catches coupled blindspots."""
    torch.manual_seed(2305)
    n, d = 64, 4
    c_cov = torch.eye(d, dtype=torch.float64)
    # Baseline error covariance B = I_d
    b_cov = torch.eye(d, dtype=torch.float64)

    # Case 1: E_H <= B (every joint direction beats baseline) -> exact 0.0 loss!
    r_good = 0.5 * torch.randn(n, d, dtype=torch.float64)
    out_good = loewner_joint_error_loss(r_good, b_cov, c_cov)
    assert float(out_good["loss"].item()) == 0.0
    assert float(out_good["n_violated_dirs"].item()) == 0.0

    # Case 2: Coupled blindspot! Marginal MSE of BOTH channels 0 and 1 is 0.90 < 1.00 (beats B marginally!),
    # yet channels 0 & 1 are strongly correlated so along (e_0 + e_1)/sqrt(2), variance = 1.70 > 1.00!
    z_shared = torch.randn(n, 1, dtype=torch.float64)
    z_shared = (z_shared - z_shared.mean()) / z_shared.std(unbiased=False)
    z_ind = torch.randn(n, d, dtype=torch.float64)
    z_ind = (z_ind - z_ind.mean(dim=0, keepdim=True)) / z_ind.std(dim=0, unbiased=False, keepdim=True)
    r_coupled = 0.4 * z_ind
    r_coupled[:, 0:1] = math.sqrt(0.80) * z_shared + math.sqrt(0.10) * z_ind[:, 0:1]
    r_coupled[:, 1:2] = math.sqrt(0.80) * z_shared + math.sqrt(0.10) * z_ind[:, 1:2]
    r_coupled = r_coupled.detach().requires_grad_(True)

    e_h = (r_coupled.T @ r_coupled) / float(n)
    # Confirm EVERY marginal diagonal entry beats baseline B = 1.0
    assert (e_h.diagonal() < 0.99).all()
    out_bad = loewner_joint_error_loss(r_coupled, b_cov, c_cov)
    assert float(out_bad["loss"].item()) > 0.05
    assert float(out_bad["n_violated_dirs"].item()) >= 1.0

    # FP64 finite-difference gradcheck on coupled violating residuals
    r_gc = r_coupled[:16].detach().clone().requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda x: loewner_joint_error_loss(x, b_cov, c_cov)["loss"],
        (r_gc,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )


def test_v30_dual_direction_transmission_recovers_y_and_beats_sadl_in_high_dim():
    """SP-SDL v3.0 Theorem: Dual-Direction I_oos(sg(Z)->H) recovers Y on X=[U,Y], init W=[I,0]
    (fixing v2.2/v2.3 counterexample!), beats OfficialSADL at N < d_H + d_Z, passes FP64 gradcheck,
    and avoids v2.3 ST's 1017x mismatch gradient explosion."""
    # 1. FP64 autograd gradcheck
    torch.manual_seed(3001)
    h_gc = torch.randn(16, 6, dtype=torch.float64, requires_grad=True)
    z_gc = h_gc.detach()[:, :4] @ torch.randn(4, 5, dtype=torch.float64) + 0.2 * torch.randn(16, 5, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda x: cross_fitted_z_to_h_transmission(x, z_gc, snr=9.0)[1],
        (h_gc,),
        eps=1e-6,
        atol=1e-4,
        rtol=1e-3,
    )

    # 2. Toggling use_transmission MUST activate on a real bottleneck (partial channel) while staying
    # calm on lossless paired (no false undercut!) and bounded on mismatch (NO 1017x explosion!)
    torch.manual_seed(3002)
    h_base = torch.randn(256, 2, 64)
    q_m, _ = torch.linalg.qr(torch.randn(64, 64))
    z_pair = h_base @ q_m
    z_partial = torch.randn_like(h_base)
    z_partial[:, :, :32] = h_base[:, :, :32]
    z_partial = z_partial @ q_m
    z_mism = z_pair[torch.randperm(256)]
    ep = SIGReg(knots=17, num_proj=128)
    reg_on = SPSDLRegularizer(ep, mode="control", bridge_weight=0.05, pred_weight=0.0, use_transmission=True)
    reg_off = SPSDLRegularizer(ep, mode="control", bridge_weight=0.05, pred_weight=0.0, use_transmission=False)
    d0 = reg_on._collapse_reference(z_pair.transpose(0, 1))

    h1 = h_base.clone().requires_grad_(True)
    g_on_p = torch.autograd.grad(reg_on(h1, z_pair, demand_loss=0.05 * d0)["bridge_loss"], h1)[0]
    h2 = h_base.clone().requires_grad_(True)
    g_on_b = torch.autograd.grad(reg_on(h2, z_partial, demand_loss=0.05 * d0)["bridge_loss"], h2)[0]
    h2_off = h_base.clone().requires_grad_(True)
    g_off_b = torch.autograd.grad(reg_off(h2_off, z_partial, demand_loss=0.05 * d0)["bridge_loss"], h2_off)[0]
    h3 = h_base.clone().requires_grad_(True)
    g_on_m = torch.autograd.grad(reg_on(h3, z_mism, demand_loss=0.05 * d0)["bridge_loss"], h3)[0]
    # Lossless paired stays calm; partial bottleneck genuinely activates; mismatch stays bounded (< 10x partial!)
    assert float(g_on_p.norm().item()) < float(g_on_b.norm().item())
    assert float((g_on_b - g_off_b).norm().item()) > 1e-4  # genuinely non-degenerate transmission gradient!
    assert float(g_on_m.norm().item()) / max(float(g_on_b.norm().item()), 1e-8) < 10.0  # NO 1017x explosion!

    # 3. High-dim small-batch controlled linear encoder (N=128, d=96 -> N < d_H + d_Z):
    # Official SADL CCA saturates & fails (< 0.0), while SP-SDL v3.0 recovers Y (R^2 > 0.75)!
    def _run_linear(kind: str, *, n_tr: int, d: int, seed: int = 0) -> float:
        torch.manual_seed(seed)
        q_orth, _ = torch.linalg.qr(torch.randn(d, d))
        x_te = torch.cat([torch.randn(384, d), torch.randn(384, d)], dim=1)
        y_te = x_te[:, d:]
        w = torch.zeros(2 * d, d)
        w[:d, :] = torch.eye(d)
        w_param = nn.Parameter(w)
        opt = torch.optim.Adam([w_param], lr=0.05)
        sadl = OfficialSADL(seed=seed, execution="eager", enabled=True)
        spsdl = SPSDLRegularizer(
            SIGReg(knots=17, num_proj=128),
            mode="control",
            bridge_weight=1.0,
            pred_weight=0.0,
            use_transmission=True,
            differentiable_transmission=True,
        )
        d0_ref = spsdl._collapse_reference(torch.randn(1, n_tr, d))
        x_cal = torch.cat([torch.randn(n_tr, d), torch.randn(n_tr, d)], dim=1)
        y_cal = x_cal[:, d:]
        for step in range(120):
            opt.zero_grad()
            u_b = torch.randn(n_tr, d)
            y_b = torch.randn(n_tr, d)
            x_b = torch.cat([u_b, y_b], dim=1)
            z_b = y_b @ q_orth
            h_b = x_b @ w_param
            if kind == "sadl":
                loss = sadl(h_b[:, None, :], z_b.detach()[:, None, :], step=step)["loss"]
            else:
                loss = spsdl(h_b[:, None, :], z_b.detach()[:, None, :], demand_loss=0.05 * d0_ref)["bridge_loss"]
            loss.backward()
            opt.step()
        with torch.no_grad():
            htr = x_cal @ w_param
            hte = x_te @ w_param
            htr_c = htr - htr.mean(0, keepdim=True)
            hte_c = hte - htr.mean(0, keepdim=True)
            ytr_c = y_cal - y_cal.mean(0, keepdim=True)
            yte_c = y_te - y_te.mean(0, keepdim=True)
            beta = torch.linalg.solve(
                htr_c.T @ htr_c / n_tr + 1e-4 * torch.eye(d), htr_c.T @ ytr_c / n_tr
            )
            return float((1.0 - (yte_c - hte_c @ beta).square().sum() / yte_c.square().sum()).item())

    r2_sp_low = _run_linear("spsdl", n_tr=256, d=32, seed=0)
    r2_sadl_high = _run_linear("sadl", n_tr=128, d=96, seed=0)
    r2_sp_high = _run_linear("spsdl", n_tr=128, d=96, seed=0)
    assert r2_sp_low > 0.85
    assert r2_sp_high > 0.75
    assert r2_sp_high > r2_sadl_high + 0.50


def test_v31_oas_whitened_transmission_primal_dual_invariance_and_no_false_undercut():
    """SP-SDL v3.1 G1 Gate Regression:
    1. Exact 1e-12 primal vs Woodbury-dual parity in values and autograd gradients (N > d and N < d).
    2. Exact FP64 gradcheck on anisotropic primal and dual tensors with live OAS whitening.
    3. Exact scale invariance, orthogonal rotation invariance, and zero radial norm drift.
    4. Zero false undercut on healthy paired anisotropic trajectories (k_tr > k_exc, sp_norm == exc_norm, cos = 1.0).
    5. Catches Z48 anisotropic bottleneck while staying strictly calmer than Official SADL on shift mismatch.
    """
    from platonic_jepa._sadl.regularizers import CanonicalCapacityMatching

    # 1 & 2. Primal vs Woodbury-dual exact parity + FP64 gradcheck on anisotropic spectra
    torch.manual_seed(3101)
    for n, dh, dz in ((16, 6, 5), (12, 16, 10)):
        spectrum = torch.linspace(1.0, 0.2, dh, dtype=torch.float64)
        h0 = torch.randn(n, dh, dtype=torch.float64) * spectrum
        z0 = h0[:, : min(dh, dz)] @ torch.randn(min(dh, dz), dz, dtype=torch.float64) + 0.2 * torch.randn(
            n, dz, dtype=torch.float64
        )
        hp = h0.clone().requires_grad_(True)
        hd = h0.clone().requires_grad_(True)
        _, rp = cross_fitted_z_to_h_transmission(hp, z0, snr=9.0, _force_dual=False)
        _, rd = cross_fitted_z_to_h_transmission(hd, z0, snr=9.0, _force_dual=True)
        rp.backward()
        rd.backward()
        assert abs(float(rp.detach().item()) - float(rd.detach().item())) < 1e-12
        assert hp.grad is not None and hd.grad is not None
        assert float((hp.grad - hd.grad).abs().max().item()) < 1e-12
        assert torch.autograd.gradcheck(
            lambda x: cross_fitted_z_to_h_transmission(x, z0, snr=9.0)[1],
            (h0.clone().requires_grad_(True),),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

    # 3. Exact scale invariance, rotation invariance, and zero radial norm drift
    torch.manual_seed(3102)
    h_inv = torch.randn(64, 24, dtype=torch.float64) * torch.exp(-torch.linspace(0.0, 3.0, 24, dtype=torch.float64))
    z_inv = h_inv @ torch.randn(24, 24, dtype=torch.float64) + 0.25 * torch.randn(64, 24, dtype=torch.float64)
    q_rot, _ = torch.linalg.qr(torch.randn(24, 24, dtype=torch.float64))
    h_base = h_inv.clone().requires_grad_(True)
    _, r_base = cross_fitted_z_to_h_transmission(h_base, z_inv, snr=9.0)
    _, r_scaled = cross_fitted_z_to_h_transmission(7.5 * h_inv, z_inv, snr=9.0)
    _, r_rot = cross_fitted_z_to_h_transmission(h_inv @ q_rot, z_inv, snr=9.0)
    r_base.backward()
    assert abs(float(r_base.detach().item()) - float(r_scaled.detach().item())) < 1e-12
    assert abs(float(r_base.detach().item()) - float(r_rot.detach().item())) < 1e-12
    assert h_base.grad is not None
    assert float((h_base * h_base.grad).sum().abs().item()) < 1e-12

    # 4 & 5. Anisotropic TwoRoom-like frozen trajectory audit: healthy paired vs shift vs Z48
    gen = torch.Generator().manual_seed(777)
    b, t, d = 128, 8, 96
    eig_z = torch.exp(-torch.linspace(0.0, 4.5, d))
    eig_h = torch.exp(-torch.linspace(0.0, 7.5, d))
    z_tr = torch.randn(b, t, d, generator=gen) * eig_z
    h_pair = (z_tr / eig_z) * eig_h + 0.50 * torch.randn(b, t, d, generator=gen) * eig_h
    z_sh = torch.roll(z_tr, shifts=1, dims=0)
    z_24 = torch.randn(b, t, d, generator=gen) * eig_z
    z_24[:, :, :24] = z_tr[:, :, :24]

    sig = SIGReg(knots=17, num_proj=256)
    ccm = CanonicalCapacityMatching(
        sig, output_weight=0.015, bridge_weight=0.01, ridge=1e-3, snr=9.0,
        mode="reference_excitation_free_energy", demand_alpha=0.5,
    )
    reg_v31 = SPSDLRegularizer(
        sig, mode="control", output_weight=0.015, bridge_weight=0.01, pred_weight=0.0,
        snr=9.0, demand_alpha=0.5, ln_demand_corr=False,
        use_transmission=True, differentiable_transmission=True,
    )
    reg_plain = SPSDLRegularizer(
        sig, mode="control", output_weight=0.015, bridge_weight=0.01, pred_weight=0.0,
        snr=9.0, demand_alpha=0.5, ln_demand_corr=False,
        use_transmission=False, differentiable_transmission=False,
    )

    torch.manual_seed(42)
    d_pair = sig(z_tr.transpose(0, 1)).detach().float()
    h_p1 = h_pair.clone().requires_grad_(True)
    out_p1 = reg_v31(h_p1, z_tr, demand_loss=d_pair)
    out_p1["bridge_loss"].backward()
    h_p0 = h_pair.clone().requires_grad_(True)
    out_p0 = reg_plain(h_p0, z_tr, demand_loss=d_pair)
    out_p0["bridge_loss"].backward()
    assert float(out_p1["k_tr"].item()) > float(out_p1["k_chain"].item())  # NO false undercut!
    g_p1 = h_p1.grad.reshape(-1)
    g_p0 = h_p0.grad.reshape(-1)
    assert float(g_p1.norm().item()) / max(float(g_p0.norm().item()), 1e-12) == pytest.approx(1.0, rel=1e-3)
    assert float(torch.nn.functional.cosine_similarity(g_p1.unsqueeze(0), g_p0.unsqueeze(0)).item()) > 0.9999

    # Shift mismatch: k_tr_raw <= 0 AND strictly calmer than Official SADL (no 1017x explosion!)
    h_s1 = h_pair.clone().requires_grad_(True)
    out_s1 = reg_v31(h_s1, z_sh, demand_loss=d_pair)
    out_s1["bridge_loss"].backward()
    h_so = h_pair.clone().requires_grad_(True)
    out_so = ccm(h_so, z_sh.transpose(0, 1), output_loss=d_pair)
    out_so["rvp_loss"].backward()
    assert float(out_s1["k_tr_raw"].item()) <= 0.0
    assert float(h_s1.grad.norm().item()) < 0.6 * float(h_so.grad.norm().item())

    # Partial bottleneck Z24: k_tr drops below k_chain and fires transmission gradient
    torch.manual_seed(42)
    d_24 = sig(z_24.transpose(0, 1)).detach().float()
    h_z1 = h_pair.clone().requires_grad_(True)
    out_z1 = reg_v31(h_z1, z_24, demand_loss=d_24)
    out_z1["bridge_loss"].backward()
    h_z0 = h_pair.clone().requires_grad_(True)
    out_z0 = reg_plain(h_z0, z_24, demand_loss=d_24)
    out_z0["bridge_loss"].backward()
    assert float(out_z1["k_tr"].item()) < float(out_z1["k_chain"].item())
    assert float(h_z1.grad.norm().item()) > 2.0 * float(h_z0.grad.norm().item())

    # 6. LN massive-activation 100x outlier in BOTH H and Z: robust_outlier_cap keeps k_tr unhijacked!
    h_ln = h_pair.clone()
    z_ln = z_tr.clone()
    h_ln[:, :, 0] *= 100.0
    z_ln[:, :, 0] *= 100.0
    reg_ln = SPSDLRegularizer(
        sig, mode="control", output_weight=0.015, bridge_weight=0.01, pred_weight=0.0,
        snr=9.0, demand_alpha=0.5, ln_demand_corr=True, robust_outlier_cap=6.0,
        use_transmission=True, differentiable_transmission=True,
    )
    out_ln = reg_ln(h_ln.clone().requires_grad_(True), z_ln, demand_loss=d_pair)
    assert float(out_ln["k_tr"].item()) > 0.35
    assert float(out_ln["k_chain"].item()) > 0.35






