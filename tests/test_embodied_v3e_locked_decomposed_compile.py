"""Local CPU TDD tests for Locked-Batch Determinism, Feedback-Preserving Decomposed Motor Head,
torch.compile Static Inference Parity/Latency, and FREEZE-v3.1 Integrity.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from torch.utils.data._utils.collate import default_collate

from platonic_jepa.embodied.architecture import PlatonicEmbodiedWorldModel, ZeroSearchMotorHead
from platonic_jepa.embodied.inference import CompiledEmbodiedPolicy, benchmark_policy_latency
from platonic_jepa.embodied.libero_data import (
    SEEN_FAST_PREFIXES,
    SEEN_SLOW_PREFIXES,
    EmbodiedTrajectoryDataset,
    LiberoEpisode,
)


def _make_fake_episodes(n_eps: int = 6, length: int = 50) -> tuple[list[LiberoEpisode], dict[str, torch.Tensor]]:
    rng = np.random.default_rng(1234)
    eps: list[LiberoEpisode] = []
    text_map: dict[str, torch.Tensor] = {}
    for i in range(n_eps):
        ins = f"pick up object {i}"
        if ins not in text_map:
            text_map[ins] = torch.randn(64)
            for pfx in SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES:
                text_map[pfx + ins] = torch.randn(64)
        eps.append(
            LiberoEpisode(
                suite="libero_spatial",
                task_id=i,
                instruction=ins,
                agentview=rng.integers(0, 255, size=(length, 3, 16, 16), dtype=np.uint8),
                wrist=rng.integers(0, 255, size=(length, 3, 16, 16), dtype=np.uint8),
                proprio=rng.standard_normal((length, 12)).astype(np.float32),
                actions=rng.uniform(-0.5, 0.5, size=(length, 7)).astype(np.float32),
            )
        )
    return eps, text_map


def test_locked_batch_determinism_across_arms_and_workers():
    """Verify deterministic_batches=True gives 100% bit-identical batches across arms & DataLoader workers."""
    eps, text_map = _make_fake_episodes()
    ds_a = EmbodiedTrajectoryDataset(
        eps, text_map, window_chunks=6, samples_per_epoch=64, is_val=False, seed=3072, deterministic_batches=True
    )
    ds_b = EmbodiedTrajectoryDataset(
        eps, text_map, window_chunks=6, samples_per_epoch=64, is_val=False, seed=3072, deterministic_batches=True
    )
    ds_other_seed = EmbodiedTrajectoryDataset(
        eps, text_map, window_chunks=6, samples_per_epoch=64, is_val=False, seed=3073, deterministic_batches=True
    )

    fp_a = ds_a.stream_fingerprint(n_samples=64)
    fp_b = ds_b.stream_fingerprint(n_samples=64)
    fp_other = ds_other_seed.stream_fingerprint(n_samples=64)
    assert fp_a == fp_b
    assert fp_a != fp_other

    # Compare sequential DataLoader vs perturbed-RNG DataLoader AND out-of-order multi-threaded fetch
    # (verifies pure stateless __getitem__(idx) without POSIX shm IPC blocked in macOS sandbox).
    np.random.seed(99999)
    torch.manual_seed(99999)
    loader_a = DataLoader(ds_a, batch_size=16, shuffle=False, num_workers=0)
    batches_a = list(loader_a)

    # Simulate another arm doing extra RNG draws inside its loss function
    _ = torch.randn(1024, 1024)
    _ = np.random.random(500)
    loader_b = DataLoader(ds_b, batch_size=16, shuffle=False, num_workers=0)
    batches_b = list(loader_b)

    # Simulate asynchronous multi-worker prefetching with reverse/shuffled index execution order
    shuffled_indices = list(range(len(ds_b)))
    np.random.default_rng(777).shuffle(shuffled_indices)
    with ThreadPoolExecutor(max_workers=4) as pool:
        fetched = dict(zip(shuffled_indices, pool.map(ds_b.__getitem__, shuffled_indices), strict=True))
    batches_async = [
        default_collate([fetched[i] for i in range(start, start + 16)]) for start in range(0, len(ds_b), 16)
    ]

    assert len(batches_a) == len(batches_b) == len(batches_async) == 4
    for ba, bb, bc in zip(batches_a, batches_b, batches_async, strict=True):
        for other in (bb, bc):
            assert torch.equal(ba["episode_idx"], other["episode_idx"])
            assert torch.equal(ba["start_frame"], other["start_frame"])
            assert torch.equal(ba["step_dt"], other["step_dt"])
            assert torch.equal(ba["action"], other["action"])
            assert torch.equal(ba["text_emb"], other["text_emb"])
            assert torch.equal(ba["agentview"], other["agentview"])


def test_deterministic_camera_augmentation_generator_isolation():
    """Verify _augment_traj_cameras with per-step Generator produces identical shifts regardless of global RNG."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_independent_embodied_benchmark.py"
    spec = importlib.util.spec_from_file_location("run_independent_embodied_benchmark", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Confirm new decomposed presets exist with head-matched Official SADL control
    for key in ("v3e_sadl_decomp_ln", "v3e_spsdl33_decomp_ln"):
        assert key in mod.VARIANT_SPECS
        assert mod.VARIANT_SPECS[key]["decomposed_motion_head"] is True
        assert mod.VARIANT_SPECS[key]["odd_symmetric_motion"] is False

    seq = torch.randint(0, 255, (4, 6, 3, 32, 32), dtype=torch.uint8)
    init_img = torch.randint(0, 255, (4, 3, 32, 32), dtype=torch.uint8)
    goal_img = torch.randint(0, 255, (4, 3, 32, 32), dtype=torch.uint8)

    g1 = torch.Generator().manual_seed(3072007)
    out1 = mod._augment_traj_cameras(seq, init_img, goal_img, pad=4, generator=g1)

    # Perturb global torch RNG heavily
    _ = torch.randn(512, 512)
    g2 = torch.Generator().manual_seed(3072007)
    out2 = mod._augment_traj_cameras(seq, init_img, goal_img, pad=4, generator=g2)

    for a, b in zip(out1, out2, strict=True):
        assert torch.equal(a, b)


def test_decomposed_motor_head_algebra_servoing_and_reversal():
    """Verify Feedback-Preserving Even+Odd Decomposed Motor Head:
    1) Exact algebraic odd g_odd & even f_even_eff;
    2) ZERO destructive r_rms shrinkage at realistic small latent tangent norms (||m|| ~ 0.1);
    3) Fits forward demos with genuine nonzero visual-servo f_even(z_t, p) AND guarantees 100% motor reversal!
    """
    torch.manual_seed(2026)
    d = 32
    head = ZeroSearchMotorHead(
        embed_dim=d,
        action_dim=35,
        hidden_dim=128,
        use_memory=True,
        decomposed_motion_head=True,
        even_ratio_cap=0.70,
    )
    # Mutual exclusion check
    with pytest.raises(ValueError, match="mutually exclusive"):
        ZeroSearchMotorHead(embed_dim=d, odd_symmetric_motion=True, decomposed_motion_head=True)

    # 1. Exact decomposition algebra on random non-zero weights
    with torch.no_grad():
        torch.nn.init.normal_(head.even_servo_head[-1].weight, std=0.1)
        torch.nn.init.normal_(head.even_servo_head[-1].bias, std=0.05)

    z = torch.randn(12, d)
    m = torch.randn(12, d) * 0.12  # realistic small latent tangent scale
    prev = torch.randn(12, d)
    mem = torch.randn(12, d)

    ap, lsp = head(z, m, prev, mem_state=mem)
    assert head.last_decomposition is not None
    fe_pos, go_pos = head.last_decomposition

    an, lsn = head(z, -m, prev, mem_state=mem)
    assert head.last_decomposition is not None
    fe_neg, go_neg = head.last_decomposition

    a0, _ = head(z, torch.zeros_like(m), prev, mem_state=mem)
    assert head.last_decomposition is not None
    _, go_zero = head.last_decomposition

    # Exact even/odd parity
    assert float((go_pos + go_neg).abs().max().item()) < 1e-6
    assert float((fe_pos - fe_neg).abs().max().item()) < 1e-6
    assert float(go_zero.abs().max().item()) < 1e-6
    assert float((lsp - lsn).abs().max().item()) < 1e-6
    # Stateful gripper stays nonzero at m = 0
    assert float(a0.view(12, 5, 7)[..., 6].abs().mean().item()) > 1e-3

    # Exact polarity theorem: a_+ . a_- < 0 for EVERY sample on 3D translation!
    dp = ap.view(12, 5, 7)[:, :, :3].mean(dim=1)
    dn = an.view(12, 5, 7)[:, :, :3].mean(dim=1)
    cos = torch.nn.functional.cosine_similarity(dp, dn, dim=-1)
    assert float((cos < 0.0).float().mean().item()) == 1.0

    # 2. Forward-demo + visual-servoing shortcut stress test (strong z-dependent component + m-dependent component)
    torch.manual_seed(7)
    n = 64
    head_tr = ZeroSearchMotorHead(
        embed_dim=d, action_dim=35, hidden_dim=128, use_memory=False, decomposed_motion_head=True, even_ratio_cap=0.70
    )
    z_tr = torch.randn(n, d)
    m_tr = torch.randn(n, d) * 0.12  # realistic small latent tangent (where old r_rms collapsed!)
    prev_tr = torch.zeros(n, d)
    w_z = torch.randn(d, 35) * 0.08
    w_m = torch.randn(d, 35) * 0.80
    a_tgt = (z_tr @ w_z + m_tr @ w_m).clamp(-1.0, 1.0)

    opt = torch.optim.Adam(head_tr.parameters(), lr=3e-3)
    for _ in range(160):
        opt.zero_grad()
        mu, _ = head_tr(z_tr, m_tr, prev_tr)
        loss = torch.nn.functional.mse_loss(mu, a_tgt)
        loss.backward()
        opt.step()

    with torch.no_grad():
        mu_p, _ = head_tr(z_tr, m_tr, prev_tr)
        fe_learned, go_learned = head_tr.last_decomposition
        mu_n, _ = head_tr(z_tr, -m_tr, prev_tr)
        fwd_mse = float(torch.nn.functional.mse_loss(mu_p, a_tgt).item())
        dp_tr = mu_p.view(n, 5, 7)[:, :, :3].mean(dim=1)
        dn_tr = mu_n.view(n, 5, 7)[:, :, :3].mean(dim=1)
        rev_rate = float((torch.nn.functional.cosine_similarity(dp_tr, dn_tr, dim=-1) < 0.0).float().mean().item())
        fe_norm = float(fe_learned.abs().mean().item())
        go_norm = float(go_learned.abs().mean().item())

    assert fwd_mse < 0.03, f"Forward fit degraded: mse={fwd_mse:.4f}"
    assert rev_rate == 1.0, f"Expected 100% counterfactual motor reversal, got {rev_rate:.3f}"
    assert fe_norm > 0.01, f"Visual-servo f_even collapsed instead of learning feedback: {fe_norm:.5f}"
    assert go_norm > 0.05, f"Odd branch collapsed at small ||m||: {go_norm:.5f}"


class _StubDualCamEncoder(torch.nn.Module):
    """Lightweight timm-free visual encoder stub matching MultiViewFiLMVisualEncoder contract for CPU TDD."""

    def __init__(self, proprio_dim: int = 12, embed_dim: int = 32, **_kwargs) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(6 + proprio_dim, embed_dim)

    def forward(
        self,
        agentview: torch.Tensor,
        wrist: torch.Tensor,
        proprio: torch.Tensor,
        *,
        lang_locus: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del lang_locus
        av = agentview.float().div(255.0).mean(dim=(-2, -1))
        wr = wrist.float().div(255.0).mean(dim=(-2, -1))
        return self.proj(torch.cat([av, wr, proprio.float()], dim=-1))


@pytest.mark.parametrize(("use_memory", "use_stateless_progress"), [(False, True), (True, False)])
def test_compiled_embodied_policy_exact_parity_and_benchmark(
    monkeypatch: pytest.MonkeyPatch, use_memory: bool, use_stateless_progress: bool
):
    """Verify StaticActStepModule / CompiledEmbodiedPolicy matches native act_step and runs latency benchmark."""
    import importlib.util as ilu

    if ilu.find_spec("timm") is None:
        import platonic_jepa.embodied.architecture as emb_arch

        monkeypatch.setattr(emb_arch, "MultiViewFiLMVisualEncoder", _StubDualCamEncoder)

    torch.manual_seed(55)
    q, _ = torch.linalg.qr(torch.randn(64, 7))
    model = PlatonicEmbodiedWorldModel(
        proprio_dim=12,
        embed_dim=32,
        chunk_steps=5,
        single_act_dim=7,
        siglip_dim=64,
        fiber_rank=8,
        projector_norm="ln",
        use_memory=use_memory,
        use_stateless_progress=use_stateless_progress,
        use_dual_cam_encoders=True,
        decomposed_motion_head=True,
        even_ratio_cap=0.70,
        w_lex=q,
        u_act=q,
        pretrained_backbone=False,
    ).eval()

    policy = CompiledEmbodiedPolicy(model, mode="eager", dtype="fp32", device="cpu")
    z_anc = None
    h_mem = None
    for step in range(3):
        av = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8)
        wr = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8)
        pr = torch.randn(1, 12)
        pa = torch.randn(1, 35)
        e_txt = torch.randn(1, 64)

        ref_act, ref_z, _, h_mem = model.act_step(av, wr, pr, pa, e_txt, z_anchor=z_anc, mem_hidden=h_mem)
        if z_anc is None:
            z_anc = ref_z
        got_act, got_z = policy.act_step(av, wr, pr, pa, e_txt)
        assert float((got_act - ref_act).abs().max().item()) < 1e-5, f"Mismatch at tick {step}"
        assert float((got_z - ref_z).abs().max().item()) < 1e-5, f"Latent mismatch at tick {step}"

    # Verify benchmark_policy_latency smoke execution (eager + graceful compile on CPU)
    report = benchmark_policy_latency(
        model,
        modes=(("eager", "fp32"), ("compile_default", "fp32")),
        device="cpu",
        warmup=1,
        iters=3,
    )
    assert report["decomposed_motion_head"] is True
    assert "eager_fp32" in report["modes"]
    assert report["modes"]["eager_fp32"]["max_abs_diff_vs_eager_fp32"] < 1e-5
    assert report["modes"]["eager_fp32"]["mean_ms"] > 0.0
    assert "compile_default_fp32" in report["modes"]
    assert report["modes"]["compile_default_fp32"]["max_abs_diff_vs_eager_fp32"] < 1e-4


def test_freeze_v31_sha256_still_intact():
    """Guarantee ZERO edits to any of the 6 frozen spsdl-v3.1-freeze files."""
    wt = Path(__file__).resolve().parents[1]
    manifest = json.loads((wt / "docs/sadl-integrity/FREEZE-v3.1.json").read_text(encoding="utf-8"))
    assert len(manifest["sha256"]) == 6
    for rel, expected in manifest["sha256"].items():
        actual = hashlib.sha256((wt / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Frozen file modified: {rel}"
