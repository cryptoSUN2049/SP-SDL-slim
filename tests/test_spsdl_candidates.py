"""Mathematical, FP64 gradcheck, and anti-rank-ceiling tests for SP-SDL v3.3 and v3.1-perf."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from platonic_jepa._sadl.module import SIGReg
from platonic_jepa._sadl.regularizers import CanonicalCapacityMatching
from platonic_jepa.losses.spsdl import (
    SPSDLRegularizer,
    cross_fitted_z_to_h_transmission,
)
from platonic_jepa.losses.spsdl_candidates import (
    SPSDLv31PerfRegularizer,
    SPSDLv33ForwardRegularizer,
    _cholesky_nosync,
    _cross_fitted_z_predict_nosync,
    _oas_whitened_logdet_pair_nosync,
    build_spsdl_candidate,
    cross_fitted_forward_h_to_z_transmission,
    cross_fitted_z_to_h_transmission_nosync,
)

WORKTREE = Path(__file__).resolve().parents[1]


def test_freeze_v31_cryptographic_integrity_untouched():
    """Guardrail: v3.3/v3.1-perf must never modify frozen v3.1 or OfficialSADL baseline files."""
    manifest = json.loads((WORKTREE / "docs/sadl-integrity/FREEZE-v3.1.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["sha256"].items():
        actual = hashlib.sha256((WORKTREE / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Frozen file mutated: {rel}"


def test_v31_perf_zero_item_sync_and_exact_parity_with_frozen_v31():
    """v3.1-perf: static AST check proves zero `.item()` syncs AND exact <1e-12 parity with frozen v3.1."""
    for fn in (
        _cross_fitted_z_predict_nosync,
        _oas_whitened_logdet_pair_nosync,
        cross_fitted_z_to_h_transmission_nosync,
    ):
        tree = ast.parse(inspect.getsource(fn))
        item_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "item"
        ]
        assert len(item_calls) == 0, f"Found forbidden .item() sync in {fn.__name__}"

    torch.manual_seed(31001)
    cases = [
        (32, 12, 10, torch.linspace(1.0, 0.15, 12, dtype=torch.float64)),
        (12, 16, 10, torch.linspace(1.0, 0.20, 16, dtype=torch.float64)),
        (64, 16, 16, torch.ones(16, dtype=torch.float64)),
    ]
    for n, dh, dz, spec in cases:
        h0 = torch.randn(n, dh, dtype=torch.float64) * spec
        z0 = h0[:, : min(dh, dz)] @ torch.randn(min(dh, dz), dz, dtype=torch.float64) + 0.25 * torch.randn(
            n, dz, dtype=torch.float64
        )
        h_ref = h0.clone().requires_grad_(True)
        h_new = h0.clone().requires_grad_(True)
        c_ref, r_ref = cross_fitted_z_to_h_transmission(h_ref, z0, snr=9.0)
        c_new, r_new = cross_fitted_z_to_h_transmission_nosync(h_new, z0, snr=9.0)
        r_ref.backward()
        r_new.backward()
        assert abs(float(c_ref.detach()) - float(c_new.detach())) < 1e-12
        assert abs(float(r_ref.detach()) - float(r_new.detach())) < 1e-12
        assert h_ref.grad is not None and h_new.grad is not None
        assert float((h_ref.grad - h_new.grad).abs().max()) < 1e-11

    h_const = torch.full((16, 8), 3.0, dtype=torch.float64, requires_grad=True)
    z_rand = torch.randn(16, 6, dtype=torch.float64)
    c0, r0 = cross_fitted_z_to_h_transmission_nosync(h_const, z_rand)
    r0.backward()
    assert float(c0.detach()) == 0.0 and float(r0.detach()) == 0.0
    assert h_const.grad is not None and torch.isfinite(h_const.grad).all()

    h_rand = torch.randn(16, 8, dtype=torch.float64, requires_grad=True)
    z_const = torch.full((16, 6), 2.0, dtype=torch.float64)
    cz, rz = cross_fitted_z_to_h_transmission_nosync(h_rand, z_const)
    rz.backward()
    assert float(cz.detach()) == 0.0 and abs(float(rz.detach())) < 1e-12
    assert h_rand.grad is not None and torch.isfinite(h_rand.grad).all()

    sig = SIGReg(knots=17, num_proj=128)
    reg_ref = SPSDLRegularizer(sig, mode="control", output_weight=0.015, bridge_weight=0.01, pred_weight=0.0)
    reg_perf = SPSDLv31PerfRegularizer(sig, mode="control", output_weight=0.015, bridge_weight=0.01)
    h3 = torch.randn(16, 4, 24)
    z3 = torch.randn(16, 4, 24)
    d_val = sig(z3.transpose(0, 1)).detach().float()
    h3_a, h3_b = h3.clone().requires_grad_(True), h3.clone().requires_grad_(True)
    o_a = reg_ref(h3_a, z3, demand_loss=d_val)
    o_b = reg_perf(h3_b, z3, demand_loss=d_val)
    o_a["bridge_loss"].backward()
    o_b["bridge_loss"].backward()
    assert abs(float(o_a["bridge_loss"].detach()) - float(o_b["bridge_loss"].detach())) < 1e-6
    assert float((h3_a.grad - h3_b.grad).abs().max()) < 1e-5


def test_build_spsdl_candidate_factory_and_invalid_variant():
    """Factory dispatches public variants cleanly and rejects unknown names."""
    sig = SIGReg(knots=17, num_proj=64)
    expected_map = {
        "v3.1-perf": SPSDLv31PerfRegularizer,
        "spsdl_v31_perf": SPSDLv31PerfRegularizer,
        "v3.3": SPSDLv33ForwardRegularizer,
        "spsdl_v33": SPSDLv33ForwardRegularizer,
        "v3.3-fwd": SPSDLv33ForwardRegularizer,
    }
    for name, cls in expected_map.items():
        inst = build_spsdl_candidate(name, sig, mode="control")
        assert isinstance(inst, cls)
    with pytest.raises(ValueError, match="Unknown SP-SDL"):
        build_spsdl_candidate("v9.9-unknown", sig)


def test_v33_forward_h_to_z_parity_gradcheck_no_bn_wall_and_guards():
    """v3.3: Causal forward H -> sg(Z) passes zero-sync AST audit, primal/dual 1e-12 parity,
    FP64 gradcheck, zero radial drift, O(d_H) x O(d_Z) invariance, Loewner 12-seed null bias,
    eliminates v3.1's BN RankH ceiling, and passes TwoRoom + LN_100x guardrails.
    """
    for fn in (_cholesky_nosync, cross_fitted_forward_h_to_z_transmission):
        tree = ast.parse(inspect.getsource(fn))
        items = sum(
            1 for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "item"
        )
        bools = sum(
            1 for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "bool"
        )
        assert items == 0 and bools == 0

    torch.manual_seed(33001)
    for nn_, dhh, dzz in ((20, 6, 5), (16, 12, 6)):
        h_gc = torch.randn(nn_, dhh, dtype=torch.float64)
        z_gc = h_gc[:, :dzz] @ torch.randn(dzz, dzz, dtype=torch.float64) + 0.2 * torch.randn(
            nn_, dzz, dtype=torch.float64
        )
        _, r_pp = cross_fitted_forward_h_to_z_transmission(h_gc, z_gc, _force_dual_h=False, _force_dual_z=False)
        _, r_dp = cross_fitted_forward_h_to_z_transmission(h_gc, z_gc, _force_dual_h=True, _force_dual_z=False)
        _, r_pd = cross_fitted_forward_h_to_z_transmission(h_gc, z_gc, _force_dual_h=False, _force_dual_z=True)
        _, r_dd = cross_fitted_forward_h_to_z_transmission(h_gc, z_gc, _force_dual_h=True, _force_dual_z=True)
        assert abs(float(r_pp) - float(r_dp)) < 1e-12
        assert abs(float(r_pp) - float(r_pd)) < 1e-12
        assert abs(float(r_pp) - float(r_dd)) < 1e-12

        assert torch.autograd.gradcheck(
            lambda x: cross_fitted_forward_h_to_z_transmission(x, z_gc)[1],
            (h_gc.clone().requires_grad_(True),),
            eps=1e-6,
            atol=1e-4,
            rtol=1e-3,
        )

        h_rad = h_gc.clone().requires_grad_(True)
        _, r0 = cross_fitted_forward_h_to_z_transmission(h_rad, z_gc)
        r0.backward()
        assert abs(float((h_rad.grad * h_rad).sum().item())) < 1e-13
        qh, _ = torch.linalg.qr(torch.randn(dhh, dhh, dtype=torch.float64))
        qz, _ = torch.linalg.qr(torch.randn(dzz, dzz, dtype=torch.float64))
        _, r_rot = cross_fitted_forward_h_to_z_transmission(2.7 * (h_gc @ qh), 0.31 * (z_gc @ qz))
        assert abs(float(r0.detach()) - float(r_rot.detach())) < 1e-12

    z_const = torch.ones(16, 8)
    h_rand = torch.randn(16, 12, requires_grad=True)
    c_zc, r_zc = cross_fitted_forward_h_to_z_transmission(h_rand, z_const)
    assert abs(float(c_zc.detach())) < 1e-12 and abs(float(r_zc.detach())) < 1e-12 and torch.isfinite(r_zc)
    h_const = torch.ones(16, 12, requires_grad=True)
    c_hc, r_hc = cross_fitted_forward_h_to_z_transmission(h_const, torch.randn(16, 8))
    assert abs(float(c_hc.detach())) < 1e-12 and abs(float(r_hc.detach())) < 1e-12 and torch.isfinite(r_hc)

    from platonic_jepa.embodied.losses import EmbodiedLossBundle

    emb_v33 = EmbodiedLossBundle(
        regularizer_kind="spsdl_v33",
        output_weight=0.10,
        bridge_weight=0.08,
        pred_weight=0.0,
        projector_spec_weight=0.0,
        differentiable_transmission=True,
        ln_demand_corr=True,
    )
    h_e = torch.randn(16, 4, 24, requires_grad=True)
    z_e = torch.randn(16, 4, 16)
    a_e = torch.randn(16, 4, 7)
    o_e = emb_v33(h_e, z_e, a_e, step=0)
    o_e["loss"].backward()
    assert torch.isfinite(o_e["loss"]) and h_e.grad is not None and torch.isfinite(h_e.grad).all()

    null_vals = []
    for s in range(12):
        g = torch.Generator().manual_seed(6600 + s)
        _, r_null = cross_fitted_forward_h_to_z_transmission(
            torch.randn(128, 96, generator=g), torch.randn(128, 64, generator=g)
        )
        null_vals.append(float(r_null.detach()))
    assert sum(null_vals) / len(null_vals) <= 0.0
    assert max(null_vals) <= 0.005

    torch.manual_seed(0)
    b_bn, t_bn, dh_bn, dz_bn = 128, 2, 512, 256
    proj_bn = nn.Sequential(
        nn.Linear(dh_bn, 1024, bias=False),
        nn.BatchNorm1d(1024),
        nn.ReLU(inplace=True),
        nn.Linear(1024, dz_bn, bias=False),
        nn.BatchNorm1d(dz_bn, affine=False),
    ).train()
    idx = torch.arange(dh_bn, dtype=torch.float32)
    eigs = torch.exp(-idx / (65.0 / 1.55))
    h_bn = F.relu(torch.randn(b_bn, 1, dh_bn) * eigs + 0.18 * torch.randn(b_bn, t_bn, dh_bn) * eigs + 0.65 * eigs)
    with torch.no_grad():
        z_bn = proj_bn(h_bn.reshape(b_bn * t_bn, dh_bn)).reshape(b_bn, t_bn, dz_bn)

    hr = h_bn.clone().requires_grad_(True)
    flat_hr = hr.reshape(-1, dh_bn)
    s_hr = torch.linalg.svdvals(flat_hr - flat_hr.mean(0, keepdim=True))
    p_hr = s_hr / s_hr.sum().clamp_min(1e-12)
    torch.exp(-(p_hr * torch.log(p_hr.clamp_min(1e-12))).sum()).backward()
    g_rank = hr.grad.reshape(-1) / hr.grad.norm().clamp_min(1e-12)

    sig = SIGReg(knots=17, num_proj=256)
    d_bn = sig(z_bn.transpose(0, 1)).detach().float()
    reg_v33 = SPSDLv33ForwardRegularizer(sig, mode="static_view", output_weight=0.015, bridge_weight=0.01, ln_demand_corr=True)
    h_in = h_bn.clone().requires_grad_(True)
    reg_v33(h_in, z_bn, demand_loss=d_bn)["bridge_loss"].backward()
    assert float((-h_in.grad.reshape(-1) * g_rank).sum().item()) > 0.0

    gen = torch.Generator().manual_seed(777)
    b_tr, t_tr, d_tr = 128, 8, 96
    eig_z = torch.exp(-torch.linspace(0.0, 4.5, d_tr))
    eig_h = torch.exp(-torch.linspace(0.0, 7.5, d_tr))
    z_tr = torch.randn(b_tr, t_tr, d_tr, generator=gen) * eig_z
    h_pair = (z_tr / eig_z) * eig_h + 0.50 * torch.randn(b_tr, t_tr, d_tr, generator=gen) * eig_h
    z_sh = torch.roll(z_tr, shifts=1, dims=0)
    torch.manual_seed(42)
    d_tr_val = sig(z_tr.transpose(0, 1)).detach().float()

    reg_plain = SPSDLRegularizer(
        sig, mode="control", output_weight=0.015, bridge_weight=0.01, pred_weight=0.0, ln_demand_corr=False, use_transmission=False
    )
    ccm = CanonicalCapacityMatching(
        sig, output_weight=0.015, bridge_weight=0.01, ridge=1e-3, snr=9.0, mode="reference_excitation_free_energy", demand_alpha=0.5
    )
    reg_v33_ctrl = SPSDLv33ForwardRegularizer(sig, mode="control", output_weight=0.015, bridge_weight=0.01, ln_demand_corr=False)

    hp0, hp3 = h_pair.clone().requires_grad_(True), h_pair.clone().requires_grad_(True)
    reg_plain(hp0, z_tr, demand_loss=d_tr_val)["bridge_loss"].backward()
    reg_v33_ctrl(hp3, z_tr, demand_loss=d_tr_val)["bridge_loss"].backward()
    gp0, gp3 = hp0.grad.reshape(-1), hp3.grad.reshape(-1)
    assert float(gp3.norm()) / max(float(gp0.norm()), 1e-12) < 1.05
    assert float(F.cosine_similarity(gp0[None], gp3[None])) > 0.999

    hs0, hs3 = h_pair.clone().requires_grad_(True), h_pair.clone().requires_grad_(True)
    ccm(hs0, z_sh.transpose(0, 1), output_loss=d_tr_val)["rvp_loss"].backward()
    reg_v33_ctrl(hs3, z_sh, demand_loss=d_tr_val)["bridge_loss"].backward()
    assert float(hs3.grad.norm()) < 0.25 * float(hs0.grad.norm())

    torch.manual_seed(6060)
    h_out = torch.randn(64, 8, 96)
    z_out = h_out.clone()
    h_out[0, 0, :] *= 100.0
    z_out[0, 0, :] *= 100.0
    out_v33 = reg_v33_ctrl(h_out, z_out, demand_loss=sig(z_out.transpose(0, 1)).detach().float())
    assert float(out_v33["k_tr"].detach()) > 0.65
