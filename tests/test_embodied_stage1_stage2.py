"""Local CPU TDD unit tests for Independent Clean-Room Stage 1 & Stage 2 Embodied World Models."""

from __future__ import annotations

import pytest
import torch

from platonic_jepa.embodied.architecture import (
    PlatonicEmbodiedWorldModel,
    TangentIntentField,
    ZeroSearchMotorHead,
)
from platonic_jepa.embodied.losses import EmbodiedLossBundle, action_chunk_loss, tangent_alignment_loss


def test_tangent_intent_field_exact_odd_symmetry_under_polarity_flip():
    """Verify exact odd symmetry: flipping action-polarity coordinate strictly flips m_hat -> -m_hat."""
    torch.manual_seed(11)
    # Build orthonormal 7D action subspace
    q, _ = torch.linalg.qr(torch.randn(64, 7))
    field = TangentIntentField(
        siglip_dim=64,
        latent_dim=32,
        fiber_rank=8,
        use_memory=True,
        w_lex=q,
        u_act=q,
    )
    z = torch.randn(4, 32)
    z_anc = torch.randn(4, 32)
    mem = torch.randn(4, 32)
    # Construct two embeddings with identical locus component and exact opposite polarity on axis 0
    e_locus = torch.randn(4, 64)
    e_locus = e_locus - (e_locus @ q) @ q.T
    e_pos = e_locus + 0.5 * q[:, 0:1].T
    e_neg = e_locus - 0.5 * q[:, 0:1].T

    m_pos, _, _ = field(z, e_pos, z_anchor=z_anc, mem_state=mem, detach_state=True)
    m_neg, _, _ = field(z, e_neg, z_anchor=z_anc, mem_state=mem, detach_state=True)
    cos = torch.nn.functional.cosine_similarity(m_pos, m_neg, dim=-1)
    assert float(cos.max().item()) < -0.999


@pytest.mark.parametrize(
    ("reg_kind", "norm_kind", "use_memory", "use_stateless_progress", "use_dual_cam_encoders", "use_lang_film"),
    [
        ("sadl", "bn", False, False, False, False),
        ("spsdl", "ln", False, False, False, False),
        ("spsdl", "rmsnorm", True, False, False, True),
        ("spsdl", "ln", False, True, True, False),
    ],
)
def test_stage1_and_stage2_embodied_world_model_forward_backward_and_streaming_act(
    reg_kind: str,
    norm_kind: str,
    use_memory: bool,
    use_stateless_progress: bool,
    use_dual_cam_encoders: bool,
    use_lang_film: bool,
):
    """End-to-end forward/backward + streaming closed-loop inference smoke test without network."""
    pytest.importorskip("timm")
    torch.manual_seed(42)
    b, t = 4, 6
    q, _ = torch.linalg.qr(torch.randn(64, 7))
    model = PlatonicEmbodiedWorldModel(
        proprio_dim=12,
        embed_dim=32,
        chunk_steps=5,
        single_act_dim=7,
        siglip_dim=64,
        fiber_rank=8,
        projector_norm=norm_kind,
        use_memory=use_memory,
        use_stateless_progress=use_stateless_progress,
        use_dual_cam_encoders=use_dual_cam_encoders,
        use_lang_film=use_lang_film,
        max_seq_len=12,
        w_lex=q,
        u_act=q,
        pretrained_backbone=False,
    )
    groups = model.parameter_groups(lr=6e-4, backbone_lr_mult=0.25)
    assert len(groups) == 2
    bundle = EmbodiedLossBundle(regularizer_kind=reg_kind, seed=42, output_weight=0.08, bridge_weight=0.08, pred_weight=0.03)

    av = torch.randint(0, 255, (b, t, 3, 128, 128), dtype=torch.uint8)
    wr = torch.randint(0, 255, (b, t, 3, 128, 128), dtype=torch.uint8)
    pr = torch.randn(b, t, 12)
    act = torch.randn(b, t, 35)
    prev_act = torch.randn(b, t, 35)
    txt = torch.randn(b, 64)

    h_seq, z_seq = model.encode_sequence(av, wr, pr, e_siglip=txt)
    z_pred = model.forward_predict(z_seq, act)
    loss_fwd = (z_pred - z_seq[:, 1:].detach()).square().mean()
    reg = bundle(h_seq, z_seq, act, step=0, projector=model.projector)
    mem_seq = model.rollout_memory(z_seq, prev_act)

    z_curr = z_seq[:, :-1].reshape(b * (t - 1), 32)
    z_next = z_seq[:, 1:].reshape(b * (t - 1), 32)
    if use_stateless_progress:
        dz_prev = torch.zeros_like(z_seq[:, :-1])
        dz_prev[:, 1:] = z_seq[:, 1:-1].detach() - z_seq[:, :-2].detach()
        s_curr = dz_prev.reshape(b * (t - 1), 32)
    else:
        s_curr = mem_seq[:, :-1].reshape(b * (t - 1), 32) if mem_seq is not None else None
    txt_rep = txt[:, None, :].expand(b, t - 1, 64).reshape(b * (t - 1), 64)
    m_hat, v_sem, _ = model.tangent_field(z_curr, txt_rep, z_anchor=z_curr, mem_state=s_curr, detach_state=True)
    t_out = tangent_alignment_loss(m_hat, (z_next - z_curr).detach(), sem_fiber=v_sem)
    mu, ls = model.motor_head(z_curr, m_hat, model.action_emb(prev_act[:, :-1].reshape(b * (t - 1), 35)), mem_state=s_curr)
    loss_act, _ = action_chunk_loss(mu, ls, act[:, :-1].reshape(b * (t - 1), 35))

    total = loss_fwd + reg["loss"] + t_out["loss"] + loss_act
    assert torch.isfinite(total).all()
    total.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # Streaming closed-loop step check (2 steps carrying hidden state / z_prev + z_anchor)
    model.eval()
    chunk1, z0, _, h1 = model.act_step(av[:1, 0], wr[:1, 0], pr[:1, 0], prev_act[:1, 0], txt[:1])
    chunk2, _, _, h2 = model.act_step(av[:1, 1], wr[:1, 1], pr[:1, 1], act[:1, 0], txt[:1], z_anchor=z0, mem_hidden=h1)
    assert chunk1.shape == (1, 5, 7) and chunk2.shape == (1, 5, 7)
    if use_memory or use_stateless_progress:
        assert h1 is not None and h2 is not None


def test_embodied_loss_bundle_v23_and_funnel_aggregator(tmp_path):
    """Verify EmbodiedLossBundle v2.3 options and eval_libero_isolated funnel12 + aggregator."""
    import importlib.util
    import json
    from pathlib import Path

    torch.manual_seed(77)
    bundle = EmbodiedLossBundle(
        regularizer_kind="spsdl",
        seed=42,
        output_weight=0.10,
        bridge_weight=0.08,
        pred_weight=0.015,
        projector_spec_weight=0.0,
        differentiable_transmission=True,
        ln_demand_corr=True,
        pred_horizon=3,
    )
    h_seq = torch.randn(16, 7, 64, requires_grad=True)
    z_seq = torch.randn(16, 7, 32, requires_grad=True)
    act = torch.randn(16, 7, 35)
    out = bundle(h_seq, z_seq, act, step=0)
    assert torch.isfinite(out["loss"]).all()
    out["loss"].backward()
    assert h_seq.grad is not None and torch.isfinite(h_seq.grad).all()
    assert z_seq.grad is not None and torch.isfinite(z_seq.grad).all()

    eval_path = Path(__file__).resolve().parents[1] / "scripts" / "eval_libero_isolated.py"
    spec = importlib.util.spec_from_file_location("eval_libero_isolated", eval_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(mod.FUNNEL12_TASKS) == 12
    assert len(set(mod.FUNNEL12_TASKS)) == 12
    per_dir = tmp_path / "per_task_funnel12"
    per_dir.mkdir()
    (per_dir / "libero_spatial_1.json").write_text(
        json.dumps(
            {
                "suite": "libero_spatial",
                "task_id": 1,
                "variants": {
                    "v3_sadl_ln": {"hits": 2, "hits_strict": 1, "total": 3, "mean_latency_ms": 2.4},
                    "v3_spsdl23_ln": {"hits": 3, "hits_strict": 3, "total": 3, "mean_latency_ms": 2.3},
                },
            }
        ),
        encoding="utf-8",
    )
    summary = mod.aggregate_per_task_results(tmp_path, "funnel12", ["v3_sadl_ln", "v3_spsdl23_ln"])
    assert summary["n_task_files"] == 1
    assert summary["overall"]["v3_sadl_ln"]["sr_strict_pct"] == 33.33
    assert summary["overall"]["v3_spsdl23_ln"]["sr_strict_pct"] == 100.0


def test_odd_symmetric_motor_head_exact_algebra_and_zero_shortcut_conflict():
    """Verify Stage 2B odd-symmetric 6-DoF motor head algebra, zero extra params, and forward-demo expressivity."""
    torch.manual_seed(123)
    d = 32
    base_head = ZeroSearchMotorHead(embed_dim=d, action_dim=35, hidden_dim=128, use_memory=True, odd_symmetric_motion=False)
    odd_head = ZeroSearchMotorHead(embed_dim=d, action_dim=35, hidden_dim=128, use_memory=True, odd_symmetric_motion=True)

    # 1. Zero extra parameters (identical state_dict keys & sizes)
    assert sum(p.numel() for p in base_head.parameters()) == sum(p.numel() for p in odd_head.parameters())
    assert list(base_head.state_dict().keys()) == list(odd_head.state_dict().keys())

    # 2. Exact algebraic antisymmetry on 6-DoF motion, even log_std, origin zero, & stateful gripper
    z = torch.randn(8, d)
    m = torch.randn(8, d)
    prev = torch.randn(8, d)
    mem = torch.randn(8, d)

    ap, lsp = odd_head(z, m, prev, mem_state=mem)
    an, lsn = odd_head(z, -m, prev, mem_state=mem)
    a0, _ = odd_head(z, torch.zeros_like(m), prev, mem_state=mem)

    ap_v, an_v, a0_v = ap.view(8, 5, 7), an.view(8, 5, 7), a0.view(8, 5, 7)
    assert float((ap_v[..., :6] + an_v[..., :6]).abs().max().item()) < 1e-6
    assert float((lsp - lsn).abs().max().item()) < 1e-6
    assert float(a0_v[..., :6].abs().max().item()) < 1e-6
    # Gripper channel (dim 6) stays state-dependent and non-zero at m = 0
    assert float(a0_v[..., 6].abs().mean().item()) > 1e-3

    # 3. Synthetic forward-demo shortcut stress test: z alone predicts a_fwd, yet odd_head fits
    # forward demos cleanly AND delivers 100% counterfactual motor reversal with zero soft loss!
    n = 64
    z_tr = torch.randn(n, d)
    m_tr = torch.randn(n, d)
    prev_tr = torch.zeros(n, d)
    mem_tr = torch.zeros(n, d)
    w_true = torch.randn(d, 35) * 0.15
    # Forward targets correlate with BOTH z (shortcut trap!) and m
    a_tgt = (z_tr @ w_true + m_tr @ w_true).clamp(-1.0, 1.0)

    opt = torch.optim.Adam(odd_head.parameters(), lr=3e-3)
    for _ in range(120):
        opt.zero_grad()
        mu, _ = odd_head(z_tr, m_tr, prev_tr, mem_state=mem_tr)
        loss = torch.nn.functional.mse_loss(mu, a_tgt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mu_pos, _ = odd_head(z_tr, m_tr, prev_tr, mem_state=mem_tr)
        mu_neg, _ = odd_head(z_tr, -m_tr, prev_tr, mem_state=mem_tr)
        fwd_mse = float(torch.nn.functional.mse_loss(mu_pos, a_tgt).item())
        dp = mu_pos.view(n, 5, 7)[:, :, :3].mean(dim=1)
        dn = mu_neg.view(n, 5, 7)[:, :, :3].mean(dim=1)
        rev_rate = float((torch.nn.functional.cosine_similarity(dp, dn, dim=-1) < 0.0).float().mean().item())
        # Verify speed scaling passes through origin cleanly
        mu_fast, _ = odd_head(z_tr, 1.6 * m_tr, prev_tr, mem_state=mem_tr)
        mu_slow, _ = odd_head(z_tr, 0.5 * m_tr, prev_tr, mem_state=mem_tr)
        speed_ratio = float(
            mu_fast.view(n, 5, 7)[:, :, :3].norm(dim=-1).mean().item()
            / max(mu_slow.view(n, 5, 7)[:, :, :3].norm(dim=-1).mean().item(), 1e-6)
        )

    assert fwd_mse < 0.05, f"odd_head failed to fit forward demos cleanly: mse={fwd_mse:.4f}"
    assert rev_rate == 1.0, f"Expected exact 100% counterfactual motor reversal, got {rev_rate:.3f}"
    # Degree-1 positive homogeneity guarantees exact 1.6 / 0.5 = 3.20x speed ratio with zero LayerNorm saturation!
    assert abs(speed_ratio - 3.2) < 1e-2, f"Expected exact 3.20x homogeneous speed ratio, got {speed_ratio:.4f}x"

    # 4. Smooth finite gradients right at the m = 0 origin (no 0/0 NaN in backward)
    m_zero = torch.zeros(4, d, requires_grad=True)
    mu_z, _ = odd_head(z[:4], m_zero, prev[:4], mem_state=mem[:4])
    mu_z.square().sum().backward()
    assert m_zero.grad is not None and torch.isfinite(m_zero.grad).all()


