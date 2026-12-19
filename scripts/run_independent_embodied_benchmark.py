"""Independent Clean-Room 2-Stage Embodied Benchmark on Official 40-Task LIBERO.

Stage 1 (Independent Reproduction):
  - `stage1_sadl_bn` : Clean-room tangent-space JEPA + OfficialSADL + BatchNorm1d projector
  - `stage1_sadl_ln` : Clean-room tangent-space JEPA + OfficialSADL + LayerNorm projector

Stage 2 (Our Surpassing Edition):
  - `stage2_spsdl_ln`   : Pure 1-for-1 SP-SDL operator swap + LayerNorm projector
  - `stage2_spsdl_full` : Full Surpassing Edition = SP-SDL + RMSNorm/LN + Causal GRU & Episode-Anchor
                          (`z_t - z_0`) Memory Tangent Field + Language-FiLM Spatial Attention +
                          Contrastive Residual Odd-Symmetric Polarity Fiber!

Outputs:
  - Per-arm checkpoints + full forensics (`val_encoder_eff_rank`, `val_projector_eff_rank`,
    `val_temporal_delta_energy_ratio`, BN `running_var` stats, top-5 singular values)
  - Full 40-task live 3D MuJoCo closed-loop leaderboard (`120` held-out rollouts/arm across
    `libero_spatial`, `libero_object`, `libero_goal`, `libero_10` + per-step latency ms)
  - Offline 180-pair zero-shot counterfactual antonym reversal (specifically tracking `Open vs Close`!).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any

os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
tempfile.tempdir = "./.tmp_mujoco"

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from platonic_jepa.embodied.architecture import PlatonicEmbodiedWorldModel
from platonic_jepa.embodied.libero_data import (
    SUITES,
    EmbodiedTrajectoryDataset,
    FrozenSigLIPTextEncoder,
    extract_live_proprio,
    find_libero_hdf5s,
    load_libero_corpus,
)
from platonic_jepa.embodied.losses import (
    EmbodiedLossBundle,
    action_chunk_loss,
    linear_cka,
    tangent_alignment_loss,
)
from platonic_jepa.losses.sadl import rankme_effective_rank, var_energy_ratio

VARIANT_SPECS: dict[str, dict[str, Any]] = {
    "stage1_sadl_bn": {
        "reg": "sadl",
        "norm": "bn",
        "use_memory": False,
        "use_lang_film": False,
        "window_chunks": 6,
        "batch_size": 128,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
    },
    "stage1_sadl_ln": {
        "reg": "sadl",
        "norm": "ln",
        "use_memory": False,
        "use_lang_film": False,
        "window_chunks": 6,
        "batch_size": 128,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
    },
    "stage2_spsdl_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_lang_film": False,
        "window_chunks": 6,
        "batch_size": 128,
        "bridge_weight": 0.02,
        "pred_weight": 0.01,
    },
    "stage2_spsdl_full": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": True,
        "use_lang_film": True,
        "window_chunks": 10,
        "batch_size": 96,
        "bridge_weight": 0.02,
        "pred_weight": 0.01,
    },
    # Round 2 (SP-SDL v2.1 + ResNet-18 layer4 semantics + velocity-rescaled tempo + pure visual encoder):
    "v2_stage1_sadl_bn": {
        "reg": "sadl",
        "norm": "bn",
        "use_memory": False,
        "use_lang_film": False,
        "window_chunks": 6,
        "batch_size": 128,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
    },
    "v2_stage2_spsdl_bn": {
        "reg": "spsdl",
        "norm": "bn",
        "use_memory": False,
        "use_lang_film": False,
        "window_chunks": 6,
        "batch_size": 128,
        "bridge_weight": 0.04,
        "pred_weight": 0.04,
    },
    "v2_stage2_spsdl_mem_bn": {
        "reg": "spsdl",
        "norm": "bn",
        "use_memory": True,
        "use_lang_film": False,
        "window_chunks": 10,
        "batch_size": 96,
        "bridge_weight": 0.04,
        "pred_weight": 0.04,
    },
    "v2_stage2_spsdl_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_lang_film": False,
        "window_chunks": 6,
        "batch_size": 128,
        "bridge_weight": 0.04,
        "pred_weight": 0.04,
    },
    # Stage 3 (Surpassing Edition: independent dual-cam encoders, LayerNorm, ±4px shift aug,
    # backbone 0.25x LR, EMA, drift-free stateless progress, additive SP-SDL v2.2 log_tau=0.003):
    "v3_sadl_ln": {
        "reg": "sadl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    "v3_spsdl_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.03,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    "v3_sadl_bn": {
        "reg": "sadl",
        "norm": "bn",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3b (SP-SDL v2.3: pure 1-line swap vs v3_sadl_ln — zero projector_spec_weight damping,
    # LN mean-shift-invariant centered demand, multi-step macro displacement Δ_3 H, optional sg-Loewner k_tr):
    "v3_spsdl23_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.015,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": False,
        "pred_horizon": 3,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    "v3_spsdl23_dtr_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.015,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3c (SP-SDL v3.0 PURE 1-LINE SWAP vs v3_sadl_ln: exact matched pred_weight=0.0,
    # projector_spec_weight=0.0, Dual-Direction Cross-Fitted Transmission I_oos(sg(Z)->H), LN centered demand):
    "v3_spsdl30_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3c-v33 (SP-SDL v3.3 PURE 1-LINE SWAP vs v3_sadl_ln & v3_spsdl30_ln: ordinary motor head,
    # causal forward cross-fitted H -> sg(Z) transmission, zero-sync):
    "v3_spsdl33_ln": {
        "reg": "spsdl_v33",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "odd_symmetric_motion": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3d (Stage 2B G4 Motor-Reversal Fix: adds exact 3D translation antisymmetry loss on motor_head(z, ±m)):
    "v3b_spsdl30_antisym_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "motor_antisym_weight": 1.0,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3e (Stage 2B G4 Structural Breakthrough: exact algebraic odd-symmetric 6-DoF motion head
    # with ZERO soft-loss conflict and ZERO extra parameters; cleanly separated from pure 1-line swap):
    "v3c_spsdl31_odd_ln": {
        "reg": "spsdl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "odd_symmetric_motion": True,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "motor_antisym_weight": 0.0,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3f (Zero-sync drop-in v3.1-perf + odd-symmetric 6-DoF motion head):
    "v3c_spsdl31_perf_odd_ln": {
        "reg": "spsdl_v31_perf",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "odd_symmetric_motion": True,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "motor_antisym_weight": 0.0,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3f-v33 (Causal forward H -> sg(Z) cross-fitted transmission + zero-sync + odd-symmetric head):
    "v3d_spsdl33_odd_ln": {
        "reg": "spsdl_v33",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "odd_symmetric_motion": True,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "motor_antisym_weight": 0.0,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    # Stage 3h (Feedback-Preserving Even+Odd Decomposed Motor Head):
    "v3e_sadl_decomp_ln": {
        "reg": "sadl",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "odd_symmetric_motion": False,
        "decomposed_motion_head": True,
        "even_ratio_cap": 0.70,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
    "v3e_spsdl33_decomp_ln": {
        "reg": "spsdl_v33",
        "norm": "ln",
        "use_memory": False,
        "use_stateless_progress": True,
        "use_dual_cam_encoders": True,
        "use_lang_film": False,
        "odd_symmetric_motion": False,
        "decomposed_motion_head": True,
        "even_ratio_cap": 0.70,
        "window_chunks": 7,
        "batch_size": 128,
        "output_weight": 0.10,
        "bridge_weight": 0.08,
        "pred_weight": 0.0,
        "projector_spec_weight": 0.0,
        "ln_demand_corr": True,
        "differentiable_transmission": True,
        "pred_horizon": 3,
        "backbone_lr_mult": 0.25,
        "pixel_aug": True,
        "use_ema": True,
        "grad_z_in_tan_act": True,
        "detach_fwd_target": True,
    },
}


def _augment_traj_cameras(
    seq: torch.Tensor,
    init_img: torch.Tensor,
    goal_img: torch.Tensor,
    *,
    pad: int = 4,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync vectorized GPU ±4px trajectory-consistent shift + photometric jitter (preserves exact Δz_t!)."""
    b, t, c, h, w = seq.shape
    device = seq.device
    all_imgs = torch.cat([seq, init_img.unsqueeze(1), goal_img.unsqueeze(1)], dim=1)  # [B, T+2, C, H, W]
    x = all_imgs.float().div(255.0) if all_imgs.dtype == torch.uint8 else all_imgs.float()
    tp2 = t + 2
    padded = F.pad(x.reshape(b * tp2, c, h, w), (pad, pad, pad, pad), mode="replicate")

    # Vectorized exact integer shift via grid_sample(mode="nearest", align_corners=True) — ZERO host syncs!
    dy = torch.randint(-pad, pad + 1, (b,), device=device, dtype=x.dtype, generator=generator)
    dx = torch.randint(-pad, pad + 1, (b,), device=device, dtype=x.dtype, generator=generator)
    ys = torch.arange(pad, pad + h, device=device, dtype=x.dtype)[None, :] + dy[:, None]
    xs = torch.arange(pad, pad + w, device=device, dtype=x.dtype)[None, :] + dx[:, None]
    gy = 2.0 * ys / float(h + 2 * pad - 1) - 1.0
    gx = 2.0 * xs / float(w + 2 * pad - 1) - 1.0
    grid = torch.stack([gx[:, None, :].expand(b, h, w), gy[:, :, None].expand(b, h, w)], dim=-1)
    grid = grid[:, None].expand(b, tp2, h, w, 2).reshape(b * tp2, h, w, 2)
    cropped = F.grid_sample(padded, grid, mode="nearest", padding_mode="border", align_corners=True).reshape(b, tp2, c, h, w)

    gain = 1.0 + (torch.rand((b, 1, 1, 1, 1), device=device, dtype=x.dtype, generator=generator) * 0.16 - 0.08)
    bias = torch.rand((b, 1, 1, 1, 1), device=device, dtype=x.dtype, generator=generator) * 0.08 - 0.04
    cropped = (cropped * gain + bias).clamp(0.0, 1.0)
    return cropped[:, :t], cropped[:, t], cropped[:, t + 1]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(40, int(0.03 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


@torch.no_grad()
def evaluate_offline_and_forensics(
    model: PlatonicEmbodiedWorldModel,
    val_loader: DataLoader,
    siglip: FrozenSigLIPTextEncoder,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    h_list, z_list, m_list, dz_list, mae_list = [], [], [], [], []
    for batch in val_loader:
        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        iav = batch["init_agentview"].to(device, non_blocking=True)
        iwr = batch["init_wrist"].to(device, non_blocking=True)
        ipr = batch["init_proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        txt = batch["text_emb"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h_seq, z_seq = model.encode_sequence(av, wr, pr, e_siglip=txt)
            _, z_anc = model.encode_single(iav, iwr, ipr, e_siglip=txt)

        mem_seq = model.rollout_memory(z_seq, prev_act)
        if model.use_stateless_progress:
            z0 = z_seq[:, 1].float()
            dz0 = (z_seq[:, 2] - z_seq[:, 1]).float()
            s0 = (z_seq[:, 1] - z_seq[:, 0]).float()
            prev_e = model.action_emb(prev_act[:, 1].float())
            act_target = act[:, 1].float()
            h_snap = h_seq[:, 1].float().cpu()
        else:
            z0 = z_seq[:, 0].float()
            dz0 = (z_seq[:, 1] - z_seq[:, 0]).float()
            s0 = mem_seq[:, 0] if mem_seq is not None else None
            prev_e = model.action_emb(prev_act[:, 0].float())
            act_target = act[:, 0].float()
            h_snap = h_seq[:, 0].float().cpu()
        m0, _, _ = model.tangent_field(z0, txt, z_anchor=z_anc.float(), mem_state=s0, detach_state=True)
        pred_a, _ = model.motor_head(z0, m0, prev_e, mem_state=s0)
        mae_list.append(float((pred_a - act_target).abs().mean().item()))

        h_list.append(h_snap)
        z_list.append(z0.cpu())
        m_list.append(m0.float().cpu())
        dz_list.append(dz0.cpu())

    h_all = torch.cat(h_list, dim=0)
    z_all = torch.cat(z_list, dim=0)
    m_all = torch.cat(m_list, dim=0)
    dz_all = torch.cat(dz_list, dim=0)

    valid = dz_all.norm(dim=-1) > 1e-4
    val_cos = float(F.cosine_similarity(m_all[valid], dz_all[valid], dim=-1).mean().item())
    val_cka = float(linear_cka(m_all, dz_all).item())
    dz_energy_ratio = float((dz_all.square().mean() / z_all.square().mean().clamp_min(1e-6)).item())

    # Zero-shot counterfactual antonym reversal check across 6 pairs (specifically testing Open vs Close!)
    antonym_pairs = [
        ("open_close", "open the middle drawer of the cabinet", "close the middle drawer of the cabinet"),
        ("push_pull", "push the plate to the front of the stove", "pull the plate back from the stove"),
        ("put_take", "put the bowl in the basket", "take the bowl out of the basket"),
        ("pick_put", "pick up the black bowl", "put down the black bowl"),
        ("on_off", "turn on the stove", "turn off the stove"),
        ("left_right", "move the mug to the left", "move the mug to the right"),
    ]
    z_probe = z_all[:30].to(device)
    s_probe = torch.zeros_like(z_probe) if model.has_progress_slots else None
    rev_scores: dict[str, float] = {}
    for name, p_txt, n_txt in antonym_pairs:
        ep, en = siglip.encode([p_txt, n_txt]).to(device)
        mp, _, _ = model.tangent_field(z_probe, ep.expand(30, -1), z_anchor=z_probe, mem_state=s_probe, detach_state=True)
        mn, _, _ = model.tangent_field(z_probe, en.expand(30, -1), z_anchor=z_probe, mem_state=s_probe, detach_state=True)
        c = F.cosine_similarity(mp, mn, dim=-1)
        rev_scores[name] = round(float((c < 0.0).float().mean().item()) * 100.0, 1)

    out: dict[str, Any] = {
        "val_action_mae": round(float(np.mean(mae_list)), 5),
        "val_tangent_cos": round(val_cos, 4),
        "val_tangent_cka": round(val_cka, 4),
        "val_encoder_eff_rank": round(float(rankme_effective_rank(h_all).item()), 2),
        "val_projector_eff_rank": round(float(rankme_effective_rank(z_all).item()), 2),
        "val_h_var_energy": round(var_energy_ratio(h_all), 4),
        "val_temporal_delta_energy_ratio": round(dz_energy_ratio, 5),
        "latent_reversal_by_pair_pct": rev_scores,
        "latent_reversal_mean_pct": round(float(np.mean(list(rev_scores.values()))), 1),
    }
    s_w = torch.linalg.svdvals(model.projector.fc1.weight.float().cpu())
    out["projector_weight_top5_svals"] = [round(float(x), 3) for x in s_w[:5]]
    if isinstance(model.projector.norm, nn.BatchNorm1d) and model.projector.norm.running_var is not None:
        rv = model.projector.norm.running_var.float().cpu()
        out["projector_bn_running_var_min_med_max"] = [
            round(float(rv.min().item()), 5),
            round(float(rv.median().item()), 5),
            round(float(rv.max().item()), 5),
        ]
    return out


def train_variant(
    variant: str,
    corpus: dict[str, Any],
    siglip: FrozenSigLIPTextEncoder,
    out_dir: Path,
    *,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device,
    deterministic_batches: bool = False,
) -> tuple[PlatonicEmbodiedWorldModel, dict[str, Any]]:
    spec = VARIANT_SPECS[variant]
    seed_all(seed)

    train_ds = EmbodiedTrajectoryDataset(
        corpus["train_episodes"],
        corpus["text_emb_map"],
        window_chunks=spec["window_chunks"],
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=True,
        samples_per_epoch=steps * spec["batch_size"],
        is_val=False,
        seed=seed,
        deterministic_batches=deterministic_batches,
    )
    batch_stream_sha256 = train_ds.stream_fingerprint(n_samples=1024) if deterministic_batches else None
    val_ds = EmbodiedTrajectoryDataset(
        corpus["val_episodes"],
        corpus["text_emb_map"],
        window_chunks=spec["window_chunks"],
        chunk_steps=5,
        goal_horizon_chunks=5,
        enable_tempo_aug=False,
        is_val=True,
        seed=seed + 100,
    )
    train_loader = DataLoader(train_ds, batch_size=spec["batch_size"], shuffle=False, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    model = PlatonicEmbodiedWorldModel(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        siglip_dim=768,
        fiber_rank=16,
        projector_norm=spec["norm"],
        use_memory=spec["use_memory"],
        use_stateless_progress=spec.get("use_stateless_progress", False),
        use_dual_cam_encoders=spec.get("use_dual_cam_encoders", False),
        use_lang_film=spec["use_lang_film"],
        odd_symmetric_motion=spec.get("odd_symmetric_motion", False),
        decomposed_motion_head=spec.get("decomposed_motion_head", False),
        even_ratio_cap=spec.get("even_ratio_cap", 0.70),
        max_seq_len=max(16, spec["window_chunks"] + 2),
        w_lex=corpus["w_lex"],
        u_act=corpus["u_act"],
        pretrained_backbone=True,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    reg_bundle = EmbodiedLossBundle(
        regularizer_kind=spec["reg"],
        seed=seed,
        output_weight=spec.get("output_weight", 0.08),
        bridge_weight=spec["bridge_weight"],
        pred_weight=spec["pred_weight"],
        projector_spec_weight=spec.get("projector_spec_weight", 0.005),
        differentiable_transmission=spec.get("differentiable_transmission", False),
        ln_demand_corr=spec.get("ln_demand_corr", False),
        pred_horizon=spec.get("pred_horizon", 1),
        ctrl_weight=spec.get("ctrl_weight", 0.0),
        ctrl_horizon=spec.get("ctrl_horizon", 1),
        ctrl_target_ratio=spec.get("ctrl_target_ratio", 0.50),
        loewner_err_weight=spec.get("loewner_err_weight", 0.0),
    ).to(device)

    bb_mult = float(spec.get("backbone_lr_mult", 1.0))
    opt = torch.optim.AdamW(model.parameter_groups(lr, backbone_lr_mult=bb_mult), lr=lr, weight_decay=1e-3)
    use_ema = bool(spec.get("use_ema", False))
    ema_model = copy.deepcopy(model).eval() if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)
    history: list[dict[str, Any]] = []
    t0 = time.time()
    model.train()
    it = iter(train_loader)

    for step in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)

        cur_lr = cosine_lr(step, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))

        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        iav = batch["init_agentview"].to(device, non_blocking=True)
        iwr = batch["init_wrist"].to(device, non_blocking=True)
        ipr = batch["init_proprio"].to(device, non_blocking=True)
        gav = batch["goal_agentview"].to(device, non_blocking=True)
        gwr = batch["goal_wrist"].to(device, non_blocking=True)
        gpr = batch["goal_proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        rev_act = batch["rev_action"].to(device, non_blocking=True)
        txt = batch["text_emb"].to(device, non_blocking=True)

        step_gen: torch.Generator | None = None
        if deterministic_batches:
            step_gen = torch.Generator(device=device).manual_seed((seed * 100_003 + step * 31 + 7) & 0x7FFFFFFF)

        if spec.get("pixel_aug", False):
            av, iav, gav = _augment_traj_cameras(av, iav, gav, pad=4, generator=step_gen)
            wr, iwr, gwr = _augment_traj_cameras(wr, iwr, gwr, pad=4, generator=step_gen)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            h_seq, z_seq = model.encode_sequence(av, wr, pr, e_siglip=txt)
            _, z_anc = model.encode_single(iav, iwr, ipr, e_siglip=txt)
            _, z_goal = model.encode_single(gav, gwr, gpr, e_siglip=txt)
            z_pred = model.forward_predict(z_seq, act)
            z_fwd_tgt = z_seq[:, 1:].detach().float() if spec.get("detach_fwd_target", False) else z_seq[:, 1:].float()
            loss_fwd = (z_pred.float() - z_fwd_tgt).square().mean()

            reg_dict = reg_bundle(h_seq, z_seq, act, step=step, projector=model.projector)
            loss_reg = reg_dict["loss"]

            mem_seq = model.rollout_memory(z_seq, prev_act)

            b_sz, t_len, d_dim = z_seq.shape
            tm1 = t_len - 1
            z_curr = z_seq[:, :-1].reshape(b_sz * tm1, d_dim).float()
            z_next = z_seq[:, 1:].reshape(b_sz * tm1, d_dim).float()
            a_curr = act[:, :-1].reshape(b_sz * tm1, -1).float()
            a_prev = prev_act[:, :-1].reshape(b_sz * tm1, -1).float()
            a_rev = rev_act[:, :-1].reshape(b_sz * tm1, -1).float()
            prev_e = model.action_emb(a_prev)
            curr_e = model.action_emb(a_curr)
            if model.use_stateless_progress:
                # Exact drift-free 1-step velocity (z_t - z_{t-1}) with 0 at t=0 matching rollout start!
                dz_prev = torch.zeros_like(z_seq[:, :-1], dtype=torch.float32)
                dz_prev[:, 1:] = z_seq[:, 1:-1].detach().float() - z_seq[:, :-2].detach().float()
                drop_p = torch.rand((), device=device, generator=step_gen) if step_gen is not None else torch.rand(())
                if drop_p < 0.15:
                    dz_prev = torch.zeros_like(dz_prev)
                s_curr: torch.Tensor | None = dz_prev.reshape(b_sz * tm1, d_dim)
            else:
                s_curr = mem_seq[:, :-1].reshape(b_sz * tm1, d_dim) if mem_seq is not None else None
            z_anc_rep = z_anc.detach().float()[:, None, :].expand(b_sz, tm1, d_dim).reshape(b_sz * tm1, d_dim)
            drop_a = torch.rand((), device=device, generator=step_gen) if step_gen is not None else torch.rand(())
            if model.use_stateless_progress and drop_a < 0.15:
                # Mild anchor dropout ensures policy generalizes cleanly across all episode phases
                z_anc_rep = z_curr.detach()

            m_local = z_next - z_curr
            m_goal = (z_goal.detach().float()[:, None, :].expand(b_sz, tm1, d_dim).reshape(b_sz * tm1, d_dim) - z_curr) / 5.0
            m_rev = z_curr.detach() - z_next.detach()

            mu_loc, ls_loc = model.motor_head(z_curr, m_local, prev_e, mem_state=s_curr)
            loss_loc, mae_loc = action_chunk_loss(mu_loc, ls_loc, a_curr)
            mu_gl, ls_gl = model.motor_head(z_curr, m_goal, prev_e, mem_state=s_curr)
            loss_gl, _ = action_chunk_loss(mu_gl, ls_gl, a_curr)
            mu_rv, ls_rv = model.motor_head(z_next.detach(), m_rev, curr_e, mem_state=s_curr.detach() if s_curr is not None else None)
            loss_rv, _ = action_chunk_loss(mu_rv, ls_rv, a_rev)

            txt_rep = txt[:, None, :].expand(b_sz, tm1, -1).reshape(b_sz * tm1, -1)
            m_hat, v_sem, _ = model.tangent_field(z_curr, txt_rep, z_anchor=z_anc_rep, mem_state=s_curr, detach_state=True)
            t_dict = tangent_alignment_loss(m_hat, m_local.detach(), sem_fiber=v_sem)
            # In Stage 3, allowing gradients through pure-visual z_curr into motor_head forces the visual
            # encoder to preserve fine-grained cluttered object identity/coordinates for LIBERO-Object!
            z_for_tan = z_curr if spec.get("grad_z_in_tan_act", False) else z_curr.detach()
            mu_tan, ls_tan = model.motor_head(z_for_tan, m_hat, prev_e, mem_state=s_curr)
            loss_tan_act, mae_tan = action_chunk_loss(mu_tan, ls_tan, a_curr)

            w_antisym = float(spec.get("motor_antisym_weight", 0.0))
            if w_antisym > 0.0:
                mu_neg, _ = model.motor_head(
                    z_curr.detach(),
                    -m_hat.detach(),
                    prev_e.detach(),
                    mem_state=s_curr.detach() if s_curr is not None else None,
                )
                dp_pos = mu_tan.float().view(-1, 5, 7)[:, :, :3]
                dp_neg = mu_neg.float().view(-1, 5, 7)[:, :, :3]
                loss_antisym = F.smooth_l1_loss(dp_pos + dp_neg, torch.zeros_like(dp_pos), beta=0.02)
            else:
                loss_antisym = loss_tan_act.new_zeros(())

            loss = (
                loss_fwd
                + loss_reg
                + 1.0 * loss_loc
                + 0.6 * loss_gl
                + 0.4 * loss_rv
                + 1.0 * t_dict["loss"]
                + 1.0 * loss_tan_act
                + w_antisym * loss_antisym
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if ema_model is not None:
            decay = 0.995 if step >= 100 else 0.9
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters(), strict=True):
                    pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                for be, bm in zip(ema_model.buffers(), model.buffers(), strict=True):
                    be.copy_(bm)

        if step == 0 or (step + 1) % 250 == 0 or step == steps - 1:
            el = round(time.time() - t0, 1)
            gate = float(reg_dict["bridge_active"].item()) if "bridge_active" in reg_dict else 0.0
            ictrl = float(reg_dict["i_ctrl"].item()) if "i_ctrl" in reg_dict else 0.0
            rec = {
                "step": step + 1,
                "loss": round(float(loss.detach().item()), 4),
                "loss_fwd": round(float(loss_fwd.detach().item()), 4),
                "loss_reg": round(float(loss_reg.detach().item()), 4),
                "mae_loc": round(float(mae_loc.item()), 4),
                "mae_tan": round(float(mae_tan.item()), 4),
                "cos": round(float(t_dict["cos"].item()), 4),
                "cka": round(float(t_dict["cka"].item()), 4),
                "gate": gate,
                "i_ctrl": round(ictrl, 4),
                "elapsed_sec": el,
            }
            history.append(rec)
            print(
                f"[{variant:18s}] step {step+1:4d}/{steps} | fwd={rec['loss_fwd']:.4f} reg={rec['loss_reg']:.4f} "
                f"mae={rec['mae_tan']:.4f} cos={rec['cos']:.3f} cka={rec['cka']:.3f} gate={gate:.0f} ictrl={ictrl:.3f} ({el:.1f}s)",
                flush=True,
            )

    eval_model = ema_model if ema_model is not None else model
    forensics = evaluate_offline_and_forensics(eval_model, val_loader, siglip, device)
    forensics["params_m"] = round(n_params / 1e6, 2)
    forensics["train_time_sec"] = round(time.time() - t0, 1)
    forensics["deterministic_batches"] = bool(deterministic_batches)
    if batch_stream_sha256 is not None:
        forensics["batch_stream_sha256"] = batch_stream_sha256
    print(f"[{variant:18s}] FORENSICS: {json.dumps(forensics)}", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "variant": variant,
        "spec": spec,
        "model_state": eval_model.state_dict(),
        "raw_model_state": model.state_dict() if ema_model is not None else None,
        "proprio_mean": corpus["proprio_mean"],
        "proprio_std": corpus["proprio_std"],
        "w_lex": corpus["w_lex"],
        "u_act": corpus["u_act"],
        "forensics": forensics,
        "history": history,
    }
    torch.save(payload, out_dir / f"{variant}.pt")
    return eval_model, payload


@torch.no_grad()
def evaluate_40_task_libero_mujoco(
    models_map: dict[str, tuple[PlatonicEmbodiedWorldModel, dict[str, Any]]],
    data_root: Path,
    siglip: FrozenSigLIPTextEncoder,
    *,
    episodes_per_task: int,
    device: torch.device,
) -> dict[str, Any]:
    """Live 40-task 3D LIBERO MuJoCo closed-loop benchmark (held-out demos 20..22)."""
    import h5py
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    by_suite_files = find_libero_hdf5s(data_root)
    results: dict[str, Any] = {v: {"suites": {}, "per_task": []} for v in models_map}

    def reset_done(w_env: Any) -> None:
        cur = w_env
        for _ in range(6):
            if hasattr(cur, "timestep"):
                cur.timestep = 0
            if hasattr(cur, "done"):
                cur.done = False
            if hasattr(cur, "env"):
                cur = cur.env
            else:
                break

    def match_file(task: Any, files: list[str]) -> str:
        exp = f"{task.name}_demo.hdf5"
        for f in files:
            if os.path.basename(f) == exp:
                return f
        tl = task.language.strip().lower()
        for f in files:
            with h5py.File(f, "r") as hf:
                ins = json.loads(hf["data"].attrs["problem_info"])["language_instruction"].strip().lower()
                if ins == tl:
                    return f
        raise FileNotFoundError(f"Missing HDF5 for {task.name}")

    for suite in SUITES:
        bm = benchmark.get_benchmark_dict()[suite]()
        max_steps = 450 if suite == "libero_10" else 280
        hits_by_v = {v: [] for v in models_map}
        lat_by_v = {v: [] for v in models_map}

        for tid in range(bm.get_num_tasks()):
            task = bm.get_task(tid)
            hdf = match_file(task, by_suite_files[suite])
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
            env.seed(0)
            env.reset()
            e_task = siglip.encode([task.language.strip()]).to(device)

            init_states = []
            with h5py.File(hdf, "r") as hf:
                keys = sorted(hf["data"].keys(), key=lambda s: int(s.split("_")[-1]))
                for dk in keys[20 : 20 + episodes_per_task]:
                    init_states.append(hf["data"][dk]["states"][0])

            for v, (model, payload) in models_map.items():
                model.eval()
                p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]
                task_hits = []
                for istate in init_states:
                    env.reset()
                    reset_done(env)
                    obs = env.set_init_state(istate)
                    reset_done(env)
                    for _ in range(3):
                        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

                    executed: list[np.ndarray] = []
                    prev_chunk = np.zeros((1, 35), dtype=np.float32)
                    z_anchor: torch.Tensor | None = None
                    mem_hidden: torch.Tensor | None = None
                    cur_plan = np.zeros((5, 7), dtype=np.float32)
                    ok = False

                    for st in range(max_steps):
                        if st % 5 == 0:
                            av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
                            wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
                            pr = ((extract_live_proprio(obs) - p_mean) / p_std)[None]
                            if executed:
                                rec_a = np.stack(executed[-5:], axis=0)
                                pc = np.zeros((5, 7), dtype=np.float32)
                                pc[-len(rec_a) :] = rec_a
                                prev_chunk = pc.reshape(1, 35)

                            t_inf = time.perf_counter()
                            act_chunk, z_t, _, mem_hidden = model.act_step(
                                torch.from_numpy(av).to(device),
                                torch.from_numpy(wr).to(device),
                                torch.from_numpy(pr).to(device),
                                torch.from_numpy(prev_chunk).to(device),
                                e_task,
                                z_anchor=z_anchor,
                                mem_hidden=mem_hidden,
                            )
                            if device.type == "cuda":
                                torch.cuda.synchronize(device)
                            lat_by_v[v].append((time.perf_counter() - t_inf) * 1000.0)
                            if z_anchor is None:
                                z_anchor = z_t
                            cur_plan = act_chunk[0].cpu().numpy()

                        a = cur_plan[st % 5].astype(np.float64)
                        executed.append(a.astype(np.float32))
                        reset_done(env)
                        obs, _, _, _ = env.step(a)
                        if env.check_success():
                            ok = True
                            break
                    task_hits.append(1.0 if ok else 0.0)

                sr = float(np.mean(task_hits))
                hits_by_v[v].extend(task_hits)
                results[v]["per_task"].append({"suite": suite, "task_id": tid, "language": task.language, "sr": sr})

            env.close()
            print(
                f"[{suite:14s} {tid+1:2d}/10] "
                + " | ".join(f"{v}: {results[v]['per_task'][-1]['sr']*100:3.0f}%" for v in models_map),
                flush=True,
            )

        for v in models_map:
            results[v]["suites"][suite] = {
                "sr": round(float(np.mean(hits_by_v[v])), 4),
                "hits": int(sum(hits_by_v[v])),
                "total": len(hits_by_v[v]),
                "mean_latency_ms": round(float(np.mean(lat_by_v[v])), 3),
            }

    for v in models_map:
        results[v]["macro_avg_sr"] = round(float(np.mean([results[v]["suites"][s]["sr"] for s in SUITES])), 4)
        results[v]["total_hits"] = sum(results[v]["suites"][s]["hits"] for s in SUITES)
        results[v]["total_episodes"] = sum(results[v]["suites"][s]["total"] for s in SUITES)
        results[v]["mean_latency_ms"] = round(
            float(np.mean([results[v]["suites"][s]["mean_latency_ms"] for s in SUITES])), 3
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent 2-Stage Embodied LIBERO Benchmark (Stage 1 Repro -> Stage 2 SP-SDL)")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["stage1_sadl_bn", "stage1_sadl_ln", "stage2_spsdl_ln", "stage2_spsdl_full"],
    )
    parser.add_argument("--train-demos", type=int, default=20)
    parser.add_argument("--val-demos", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--episodes-per-task", type=int, default=3)
    parser.add_argument("--train-only", action="store_true", help="Train and save checkpoints only (use isolated subprocess eval)")
    parser.add_argument("--resume", action="store_true", help="Reuse existing variant .pt checkpoints in out-dir")
    parser.add_argument(
        "--deterministic-batches",
        action="store_true",
        help="Lock per-step batch stream, camera augmentations, and dropout RNG across arms for pure attribution",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/workspace/outputs/independent_libero_stage1_stage2"))
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Independent 2-Stage Embodied LIBERO Benchmark on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)

    siglip = FrozenSigLIPTextEncoder(device=str(device))
    corpus = load_libero_corpus(
        args.data_root.resolve(),
        siglip,
        train_demos_per_task=args.train_demos,
        val_demos_per_task=args.val_demos,
        enhanced_contrastive=True,
    )

    models_map: dict[str, tuple[PlatonicEmbodiedWorldModel, dict[str, Any]]] = {}
    forensics_all: dict[str, Any] = {}
    for variant in args.variants:
        ckpt_path = out_dir / f"{variant}.pt"
        if args.resume and ckpt_path.exists():
            print(f"[{variant:18s}] RESUMING existing checkpoint: {ckpt_path}", flush=True)
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            spec = payload["spec"]
            model = PlatonicEmbodiedWorldModel(
                proprio_dim=12,
                embed_dim=256,
                chunk_steps=5,
                single_act_dim=7,
                siglip_dim=768,
                fiber_rank=16,
                projector_norm=spec["norm"],
                use_memory=spec["use_memory"],
                use_stateless_progress=spec.get("use_stateless_progress", False),
                use_dual_cam_encoders=spec.get("use_dual_cam_encoders", False),
                use_lang_film=spec["use_lang_film"],
                odd_symmetric_motion=spec.get("odd_symmetric_motion", False),
                decomposed_motion_head=spec.get("decomposed_motion_head", False),
                even_ratio_cap=spec.get("even_ratio_cap", 0.70),
                max_seq_len=max(16, spec["window_chunks"] + 2),
                w_lex=payload["w_lex"],
                u_act=payload["u_act"],
                pretrained_backbone=False,
            )
            model.load_state_dict(payload["model_state"])
            models_map[variant] = (model.cpu(), payload)
            forensics_all[variant] = payload["forensics"]
            (out_dir / "forensics_summary.json").write_text(json.dumps(forensics_all, indent=2), encoding="utf-8")
            continue
        model, payload = train_variant(
            variant,
            corpus,
            siglip,
            out_dir,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
            device=device,
            deterministic_batches=args.deterministic_batches,
        )
        models_map[variant] = (model.cpu(), payload)
        forensics_all[variant] = payload["forensics"]
        torch.cuda.empty_cache()
        (out_dir / "forensics_summary.json").write_text(json.dumps(forensics_all, indent=2), encoding="utf-8")

    if args.train_only:
        print("Training complete (--train-only set; run isolated subprocess MuJoCo evaluator next).", flush=True)
        return

    for m, _ in models_map.values():
        m.to(device)
    mujoco_res = evaluate_40_task_libero_mujoco(
        models_map,
        args.data_root.resolve(),
        siglip,
        episodes_per_task=args.episodes_per_task,
        device=device,
    )

    report = {
        "protocol": {
            "train_demos": args.train_demos,
            "steps": args.steps,
            "lr": args.lr,
            "seed": args.seed,
            "episodes_per_task": args.episodes_per_task,
            "variants": args.variants,
        },
        "forensics": forensics_all,
        "mujoco_closed_loop": mujoco_res,
    }
    report_path = out_dir / "independent_libero_40_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n============== INDEPENDENT STAGE 1 -> STAGE 2 LIBERO SUMMARY ==============", flush=True)
    for v in args.variants:
        f = forensics_all[v]
        m = mujoco_res[v]
        print(
            f"{v:18s} | MacroSR={m['macro_avg_sr']*100:5.1f}% ({m['total_hits']}/{m['total_episodes']}) "
            f"| Spatial={m['suites']['libero_spatial']['sr']*100:4.1f}% "
            f"Obj={m['suites']['libero_object']['sr']*100:4.1f}% "
            f"Goal={m['suites']['libero_goal']['sr']*100:4.1f}% "
            f"L10={m['suites']['libero_10']['sr']*100:4.1f}% "
            f"| RankH={f['val_encoder_eff_rank']:5.1f} RankZ={f['val_projector_eff_rank']:5.1f} "
            f"| dZ_E={f['val_temporal_delta_energy_ratio']:.4f} "
            f"| OpenCloseRev={f['latent_reversal_by_pair_pct']['open_close']:5.1f}% "
            f"| Lat={m['mean_latency_ms']:.2f}ms",
            flush=True,
        )
    print(f"Saved report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
