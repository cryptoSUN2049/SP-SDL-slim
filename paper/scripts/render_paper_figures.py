#!/usr/bin/env python3
"""Render clean, publication-grade figures for the SP-SDL arXiv paper (v2.0).

Design standards:
  - Academic naming only: Official SADL, SP-SDL-Rev (reverse Z->H), SP-SDL (causal forward H->sg(Z))
  - Zero internal dev-log paths, folder names, or commercial branding
  - Zero misleading truncated-axis bar charts (explicit mean +/- std lollipop/range plots for close metrics)
  - 300 DPI crisp vector-sharp typography
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic color palette (colorblind-friendly, crisp print & screen contrast)
C_OFF = "#64748B"      # Slate gray (Official SADL)
C_OFF_RED = "#DC2626"  # Failure / collapse red
C_REV = "#2563EB"      # Royal blue (SP-SDL-Rev / v3.1)
C_MAIN = "#059669"     # Emerald green (SP-SDL / v3.3)
C_WARN = "#D97706"     # Amber accent
C_INK = "#0F172A"
C_MUTED = "#475569"
C_LINE = "#E2E8F0"
C_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
})


def _box(ax, x, y, w, h, title, body="", fc="#FFFFFF", ec="#CBD5E1", title_color=C_INK, lw=1.4, fontsize=9.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.29, body, ha="center", va="center",
                fontsize=fontsize - 1.3, color=C_MUTED, zorder=3, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=3)


def _arrow(ax, x0, y0, x1, y1, color=C_INK, lw=1.6, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=4
    )
    ax.add_patch(arr)


def render_fig1_method() -> None:
    """Figure 1: Architectural & geometric comparison (Official SADL vs SP-SDL-Rev vs SP-SDL)."""
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), dpi=300)
    fig.patch.set_facecolor("white")

    panels = [
        ("(a) Official SADL (In-Sample CCA)", "#FEF2F2", "#FCA5A5", C_OFF_RED),
        ("(b) SP-SDL-Rev (Reverse Z -> H)", "#EFF6FF", "#93C5FD", C_REV),
        ("(c) SP-SDL (Causal Forward H -> sg(Z))", "#ECFDF5", "#6EE7B7", C_MAIN),
    ]

    for ax, (title, bg, border, accent) in zip(axes, panels):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        outer = FancyBboxPatch(
            (0.015, 0.02), 0.97, 0.96,
            boxstyle="round,pad=0.01,rounding_size=0.025",
            facecolor=bg, edgecolor=border, linewidth=1.3, zorder=0
        )
        ax.add_patch(outer)
        ax.text(0.50, 0.925, title, ha="center", va="center",
                fontsize=10.3, fontweight="bold", color=accent, zorder=3)

    # Panel (a): Official SADL
    ax = axes[0]
    _box(ax, 0.06, 0.69, 0.34, 0.16, "Encoder H", "N x d_H (live)", fc="white", ec=C_OFF)
    _box(ax, 0.60, 0.69, 0.34, 0.16, "Projector Z", "g_phi(H), N x d_Z", fc="white", ec=C_OFF)
    _arrow(ax, 0.40, 0.77, 0.60, 0.77, color=C_INK)
    _box(ax, 0.11, 0.42, 0.78, 0.18, "Same-Batch Ridge CCA (H, Z)",
         "col(H_c) & col(Z_c) intersect when N <= d_H + d_Z", fc="#FFFFFF", ec=C_OFF_RED, title_color=C_OFF_RED)
    _arrow(ax, 0.26, 0.69, 0.32, 0.60, color=C_OFF_RED)
    _arrow(ax, 0.74, 0.69, 0.68, 0.60, color=C_OFF_RED)
    _box(ax, 0.08, 0.08, 0.84, 0.24, "Two Failure Modes",
         "1. N <= d_H+d_Z: rho_hat -> 1, R^2 = -1.20 (Thm 1)\n"
         "2. LayerNorm: mean shift & 100x outliers -> PushT 13%",
         fc="#FEE2E2", ec=C_OFF_RED, title_color=C_OFF_RED, fontsize=8.8)
    _arrow(ax, 0.50, 0.42, 0.50, 0.32, color=C_OFF_RED, ls="--")

    # Panel (b): SP-SDL-Rev (v3.1)
    ax = axes[1]
    _box(ax, 0.06, 0.69, 0.34, 0.16, "Fold 1 / 2: H", "live OAS-whitened H_w", fc="white", ec=C_REV)
    _box(ax, 0.60, 0.69, 0.34, 0.16, "Fold 1 / 2: sg(Z)", "detached predictor", fc="white", ec=C_REV)
    _arrow(ax, 0.60, 0.77, 0.40, 0.77, color=C_REV)
    ax.text(0.50, 0.82, "reverse", ha="center", va="center", fontsize=7.6, color=C_REV, fontweight="bold")
    _box(ax, 0.09, 0.41, 0.82, 0.20, "Cross-Fit sg(Z) -> H  (2-Fold)",
         "k_tr = 1 - ld(R_w) / ld(H_w)   [live denominator!]",
         fc="#FFFFFF", ec=C_REV, title_color=C_REV)
    _arrow(ax, 0.26, 0.69, 0.34, 0.61, color=C_REV)
    _arrow(ax, 0.74, 0.69, 0.66, 0.61, color=C_REV)
    _box(ax, 0.08, 0.08, 0.84, 0.24, "Cures Collapse, Leaves Rank Ceiling",
         "+ High-dim R^2 +0.95 & PushT-LN 66.0% (5.08x)\n"
         "- Live ld(H_w) penalizes H_perp outside span(Z)\n"
         "- CIFAR-BN RankH capped (58.1); syncs -> 74% speed",
         fc="#DBEAFE", ec=C_REV, title_color=C_REV, fontsize=8.6)
    _arrow(ax, 0.50, 0.41, 0.50, 0.32, color=C_REV, ls="--")

    # Panel (c): SP-SDL (v3.3 flagship)
    ax = axes[2]
    _box(ax, 0.06, 0.69, 0.34, 0.16, "Fold 1 / 2: H", "live OAS ridge (scale-inv)", fc="white", ec=C_MAIN)
    _box(ax, 0.60, 0.69, 0.34, 0.16, "Fold 1 / 2: sg(Z_w)", "detached OAS-whitened", fc="white", ec=C_MAIN)
    _arrow(ax, 0.40, 0.77, 0.60, 0.77, color=C_MAIN, lw=2.0)
    ax.text(0.50, 0.82, "causal", ha="center", va="center", fontsize=7.6, color=C_MAIN, fontweight="bold")
    _box(ax, 0.08, 0.40, 0.84, 0.21, "Forward Cross-Fit H -> sg(Z_w)",
         "k_tr = 1 - ld(R_w) / ld(Z_w)   [constant denom]\n"
         "+ Gibbs & centered LN demand + cholesky_ex",
         fc="#FFFFFF", ec=C_MAIN, title_color=C_MAIN)
    _arrow(ax, 0.26, 0.69, 0.34, 0.61, color=C_MAIN)
    _arrow(ax, 0.74, 0.69, 0.66, 0.61, color=C_MAIN)
    _box(ax, 0.08, 0.08, 0.84, 0.24, "Zero-Param, Faster & Rank-Free",
         "+ Exact Loewner <= 0 & Woodbury dual (Thm 2-3)\n"
         "+ Zero radial drift & zero RankH ceiling (Thm 4)\n"
         "+ 105.9%-110.6% throughput vs Official SADL",
         fc="#D1FAE5", ec=C_MAIN, title_color=C_MAIN, fontsize=8.6)
    _arrow(ax, 0.50, 0.40, 0.50, 0.32, color=C_MAIN)

    plt.tight_layout(pad=0.6)
    fig.savefig(OUT_DIR / "fig1_method_overview.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_fig2_highdim() -> None:
    """Figure 2: G1 High-Dimensional Small-Batch Collapse (24 Seeds)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=300)
    fig.patch.set_facecolor("white")

    labels = ["Official SADL\n(In-Sample CCA)", "SP-SDL-Rev\n(Cross-Fit Z->H)", "SP-SDL\n(Forward H->sg(Z))"]
    x = np.arange(len(labels))
    width = 0.52

    # Left panel: N=128, d=96
    vals1 = [-1.1959, 0.9471, 0.9692]
    colors1 = [C_OFF_RED, C_REV, C_MAIN]
    bars1 = ax1.bar(x, vals1, width=width, color=colors1, edgecolor="none", zorder=3)
    ax1.axhline(0.0, color=C_INK, linewidth=0.9, zorder=4)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.set_ylim(-1.45, 1.62)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.0)
    ax1.set_ylabel("Held-Out Transmission $R^2$ (24 Seeds)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) Online High-Dim ($N=128, d=96$; $N < d_H + d_Z$)", fontsize=10.2, fontweight="bold", pad=10)
    for bar, v in zip(bars1, vals1):
        dy = 0.05 if v >= 0 else -0.07
        va = "bottom" if v >= 0 else "top"
        ax1.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.4f}",
                 ha="center", va=va, fontsize=9.3, fontweight="bold",
                 color=C_OFF_RED if v < 0 else C_INK)
    ax1.text(0.97, 0.96, "+2.17 $R^2$ vs. Official\n(6/6 Regimes Won)",
             transform=ax1.transAxes, ha="right", va="top", fontsize=8.6, fontweight="bold",
             color=C_MAIN, bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec="#6EE7B7", lw=1.0))

    # Right panel: N=256, d=192
    vals2 = [0.2332, 0.4470, 0.5188]
    colors2 = [C_OFF, C_REV, C_MAIN]
    bars2 = ax2.bar(x, vals2, width=width, color=colors2, edgecolor="none", zorder=3)
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.set_ylim(0.0, 0.68)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.0)
    ax2.set_ylabel("Held-Out Transmission $R^2$ (24 Seeds)", fontsize=9.5, fontweight="bold")
    ax2.set_title("(b) Fixed Single-Batch High-Dim ($N=256, d=192$)", fontsize=10.2, fontweight="bold", pad=10)
    for bar, v in zip(bars2, vals2):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.4f}",
                 ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=C_INK)
    ax2.text(0.97, 0.93, "SP-SDL beats SP-SDL-Rev\non 24 / 24 seeds",
             transform=ax2.transAxes, ha="right", va="top", fontsize=8.6, fontweight="bold",
             color=C_REV, bbox=dict(boxstyle="round,pad=0.35", fc="#EFF6FF", ec="#93C5FD", lw=1.0))

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "fig2_highdim_collapse.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_fig3_control() -> None:
    """Figure 3: G2 Official zju3dv/SADL Control Suite (Zero Upstream Edits)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300, gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.patch.set_facecolor("white")

    # Left panel: 4-Task LeWM CEM (seed=3072, 1,200 ep/arm)
    tasks = ["PushT", "Cube", "Reacher", "TwoRoom", "4T Macro"]
    off_4t = [55.00, 58.33, 30.33, 94.33, 59.50]
    sp_4t = [71.33, 59.33, 79.67, 93.00, 75.83]
    x = np.arange(len(tasks))
    w = 0.36

    b1 = ax1.bar(x - w / 2, off_4t, width=w, color=C_OFF, label="Official SADL (59.50%)", zorder=3)
    b2 = ax1.bar(x + w / 2, sp_4t, width=w, color=C_MAIN, label="SP-SDL (75.83%)", zorder=3)
    ax1.axhline(66.33, color=C_WARN, linestyle="--", linewidth=1.4, label="Official paper 3-seed mean (66.33%)", zorder=4)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.set_ylim(0, 112)
    ax1.set_xticks(x)
    ax1.set_xticklabels(tasks, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Closed-Loop Success Rate (%)", fontsize=9.5, fontweight="bold")
    ax1.set_title("(a) 4-Task LeWM CEM Planning (4xH200 DDP, 1,200 ep/arm)", fontsize=10.0, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor=C_LINE)

    for bar, v in zip(b1, off_4t):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, color=C_MUTED, fontweight="bold")
    for bar, v in zip(b2, sp_4t):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8.0, color=C_MAIN, fontweight="bold")

    deltas = ["+16.3", "+1.0", "+49.3", "-1.3", "+16.3 pp"]
    for i, d in enumerate(deltas):
        col = C_MAIN if d.startswith("+") else C_OFF_RED
        ax1.text(x[i], -12.5, d, ha="center", va="top", fontsize=7.9, fontweight="bold", color=col)

    # Right panel: Single-task BN/LN + Honest INTACT 4T-BN
    groups = ["TwoRoom\nBN", "PushT\nBN", "PushT\nLN", "INTACT 4T\nBN*"]
    x2 = np.arange(len(groups))
    w2 = 0.25

    off_s = [99.67, 81.33, 13.00, 95.08]
    rev_s = [100.0, 83.67, 66.00, np.nan]
    sp_s = [100.0, 86.00, 60.33, 93.00]

    # Plot first 3 groups with 3 bars, 4th group with 2 bars centered
    for i in range(3):
        ax2.bar(x2[i] - w2, off_s[i], width=w2, color=C_OFF, label="Official SADL" if i == 0 else "", zorder=3)
        ax2.bar(x2[i], rev_s[i], width=w2, color=C_REV, label="SP-SDL-Rev" if i == 0 else "", zorder=3)
        ax2.bar(x2[i] + w2, sp_s[i], width=w2, color=C_MAIN, label="SP-SDL" if i == 0 else "", zorder=3)
        ax2.text(x2[i] - w2, off_s[i] + 1.5, f"{off_s[i]:.1f}" if off_s[i] < 100 else "100", ha="center", va="bottom", fontsize=7.4, color=C_MUTED, fontweight="bold")
        ax2.text(x2[i], rev_s[i] + 1.5, f"{rev_s[i]:.1f}" if rev_s[i] < 100 else "100", ha="center", va="bottom", fontsize=7.4, color=C_REV, fontweight="bold")
        ax2.text(x2[i] + w2, sp_s[i] + 1.5, f"{sp_s[i]:.1f}" if sp_s[i] < 100 else "100", ha="center", va="bottom", fontsize=7.4, color=C_MAIN, fontweight="bold")

    # 4th group: INTACT 4T BN*
    i = 3
    ax2.bar(x2[i] - w2 * 0.55, off_s[i], width=w2 * 1.05, color=C_OFF, zorder=3)
    ax2.bar(x2[i] + w2 * 0.55, sp_s[i], width=w2 * 1.05, color=C_MAIN, zorder=3)
    ax2.text(x2[i] - w2 * 0.55, off_s[i] + 1.5, "95.1", ha="center", va="bottom", fontsize=7.8, color=C_MUTED, fontweight="bold")
    ax2.text(x2[i] + w2 * 0.55, sp_s[i] + 1.5, "93.0", ha="center", va="bottom", fontsize=7.8, color=C_MAIN, fontweight="bold")

    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.set_ylim(0, 114)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(groups, fontsize=8.8, fontweight="bold")
    ax2.set_title("(b) Single-Task BN/LN (300 ep) & Supervised INTACT 4T*", fontsize=10.0, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=7.8, frameon=True, facecolor="white", edgecolor=C_LINE)

    notes2 = ["+0.33 pp", "+4.67 pp", "5.08x / 4.64x", "-2.08 pp*"]
    cols2 = [C_MAIN, C_MAIN, C_MAIN, C_WARN]
    for i, (nt, cl) in enumerate(zip(notes2, cols2)):
        ax2.text(x2[i], -14.0, nt, ha="center", va="top", fontsize=7.8, fontweight="bold", color=cl)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(
        0.50, -0.04,
        "*INTACT 4T-BN (supervised Direct policy head) shows an honest -2.08 pp tradeoff with +5.9% faster training. "
        "Unnormalized TwoRoom-LN boundary condition is analyzed in Section 7.",
        ha="center", va="top", fontsize=8.0, color=C_MUTED, style="italic"
    )
    plt.tight_layout(pad=1.2)
    fig.savefig(OUT_DIR / "fig3_control_4task.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_fig4_vision_throughput() -> None:
    """Figure 4: G3 Vision SSL (mean +/- std range plot, no misleading truncated bars) + H200 Throughput + Shared Inference Speed."""
    fig = plt.figure(figsize=(12.6, 4.7), dpi=300)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.18, 1.0], height_ratios=[1.05, 0.95], hspace=0.45, wspace=0.28)

    ax_vis = fig.add_subplot(gs[:, 0])
    ax_thr = fig.add_subplot(gs[0, 1])
    ax_lat = fig.add_subplot(gs[1, 1])

    # Left: Mean +/- Std dot-and-interval plot (zero truncated-bar distortion!)
    # Plus exact Δ vs Official annotated cleanly
    benches = [
        "CIFAR-10 LN\n(Rep. A, 3 seeds)",
        "CIFAR-10 LN\n(Rep. B, paired)",
        "CIFAR-10 BN\n(Rep. A, 3 seeds)",
        "CIFAR-10 BN\n(Rep. B, 3 seeds)",
        "Imagenette-96 LN\n(3 seeds)",
        "Imagenette-96 BN\n(3 seeds)",
    ]
    off_m = [79.34, 79.38, 81.38, 81.57, 75.11, 77.13]
    off_s = [0.17,  0.00,  0.07,  0.00,  0.44,  0.38]
    rev_m = [79.57, 80.06, 80.75, 80.84, 74.88, 76.93]
    rev_s = [0.13,  0.00,  0.18,  0.00,  0.08,  0.38]
    sp_m  = [79.72, 80.08, 81.29, 81.53, 75.20, 76.66]
    sp_s  = [0.19,  0.00,  0.07,  0.00,  0.08,  0.10]

    y = np.arange(len(benches))[::-1]
    dy = 0.20

    ax_vis.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_vis.errorbar(off_m, y + dy, xerr=off_s, fmt="s", color=C_OFF, markersize=6.2, capsize=3, lw=1.3, label="Official SADL", zorder=4)
    ax_vis.errorbar(rev_m, y,      xerr=rev_s, fmt="^", color=C_REV, markersize=6.6, capsize=3, lw=1.3, label="SP-SDL-Rev (Z->H)", zorder=4)
    ax_vis.errorbar(sp_m,  y - dy, xerr=sp_s,  fmt="o", color=C_MAIN, markersize=6.8, capsize=3, lw=1.5, label="SP-SDL (H->sg(Z))", zorder=5)

    for yi, om, sm in zip(y, off_m, sp_m):
        ax_vis.plot([om, sm], [yi + dy, yi - dy], color="#CBD5E1", lw=0.8, zorder=2)

    notes = [
        "+0.38 pp (1.74x RankH)",
        "+0.70 pp (+26.5 RankH)",
        "-0.09 pp (+20.9 vs Rev)",
        "-0.04 pp (+20.8 vs Rev)",
        "+0.09 pp (5.2x std down)",
        "-0.47 pp (3.7x std down)",
    ]
    for yi, sm, nt in zip(y, sp_m, notes):
        col = C_MAIN if nt.startswith("+") else C_MUTED
        ax_vis.text(82.15, yi, nt, ha="left", va="center", fontsize=7.6, fontweight="bold", color=col)

    ax_vis.set_xlim(74.2, 85.4)
    ax_vis.set_ylim(-0.6, 5.75)
    ax_vis.set_yticks(y)
    ax_vis.set_yticklabels(benches, fontsize=8.4, fontweight="bold")
    ax_vis.set_xlabel("Linear Probe Top-1 Accuracy (%, Mean +/- Std)", fontsize=9.0, fontweight="bold")
    ax_vis.set_title("(a) Vision SSL (100 Epochs, Pure 1-Line Drop-In)", fontsize=10.0, fontweight="bold", pad=26)
    ax_vis.legend(loc="upper center", bbox_to_anchor=(0.48, 1.075), ncol=3, fontsize=7.6, frameon=True, facecolor="white", edgecolor=C_LINE, columnspacing=0.9, handletextpad=0.4)
    ax_vis.spines["top"].set_visible(False)
    ax_vis.spines["right"].set_visible(False)

    # Top-right: End-to-End H200 Training Throughput (% vs Official)
    t_labels = ["SP-SDL-Rev\n(pre-nosync)", "Official SADL\n(baseline)", "INTACT 4T\n(4xH200)", "CIFAR-10 BN\n(1xH200)", "CIFAR-10 LN\n(1xH200)"]
    t_vals = [74.0, 100.0, 105.9, 107.9, 110.6]
    t_cols = [C_REV, C_OFF, C_MAIN, C_MAIN, C_MAIN]
    yt = np.arange(len(t_labels))
    ax_thr.barh(yt, t_vals, height=0.58, color=t_cols, zorder=3)
    ax_thr.axvline(100.0, color=C_INK, linestyle="--", lw=1.0, zorder=4)
    ax_thr.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_thr.set_xlim(0, 130)
    ax_thr.set_yticks(yt)
    ax_thr.set_yticklabels(t_labels, fontsize=7.9, fontweight="bold")
    ax_thr.set_title("(b) End-to-End Training Throughput (% vs. Official)", fontsize=9.6, fontweight="bold", pad=7)
    for yi, v in zip(yt, t_vals):
        ax_thr.text(v + 1.8, yi, f"{v:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold",
                    color=C_MAIN if v > 100 else (C_REV if v < 100 else C_INK))
    ax_thr.spines["top"].set_visible(False)
    ax_thr.spines["right"].set_visible(False)

    # Bottom-right: Shared-Architecture Compiled Embodied Inference Latency
    l_labels = ["Compiled BF16\n(CUDA Graph)", "Real-Time Target\n(500 Hz)", "Eager FP32\n(25.03M policy)"]
    l_vals = [0.842, 2.000, 3.073]
    l_cols = [C_MAIN, C_WARN, C_OFF]
    yl = np.arange(len(l_labels))
    ax_lat.barh(yl, l_vals, height=0.56, color=l_cols, zorder=3)
    ax_lat.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax_lat.set_xlim(0, 4.15)
    ax_lat.set_yticks(yl)
    ax_lat.set_yticklabels(l_labels, fontsize=7.9, fontweight="bold")
    ax_lat.set_xlabel("Single-Step Policy Latency (ms, lower is better)", fontsize=8.4, fontweight="bold")
    ax_lat.set_title("(c) Shared 25M LIBERO-40 Policy Latency (Training-Free)", fontsize=9.6, fontweight="bold", pad=7)
    l_txt = ["0.842 ms (1,187 Hz, 3.65x)", "2.000 ms (500 Hz)", "3.073 ms (325 Hz)"]
    for yi, v, txt in zip(yl, l_vals, l_txt):
        ax_lat.text(v + 0.08, yi, txt, va="center", ha="left", fontsize=7.8, fontweight="bold",
                    color=C_MAIN if yi == 0 else C_INK)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)

    fig.savefig(OUT_DIR / "fig4_vision_throughput.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_fig5_libero40() -> None:
    """Figure 5: Clean-Room LIBERO-40 3,600-Episode Benchmark (Dual-Node + 10-Model 2,400-Ep Ablation)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.25]})
    fig.patch.set_facecolor("white")

    # Left panel: Dual-node R=2 vs R=5 and Latent Reversal (Official SADL vs SP-SDL)
    metrics = ["Rep. A\nR=2 SR", "Rep. B\nR=2 SR", "Rep. A\nR=5 SR*", "Rep. B\nR=5 SR*", "Rep. A\nLat. Rev.", "Rep. B\nLat. Rev."]
    off_v = [52.50, 45.83, 52.50, 47.50, 91.7, 92.8]
    sp_v  = [55.83, 47.50, 46.67, 43.33, 94.5, 96.7]
    x = np.arange(len(metrics))
    w = 0.36

    b1 = ax1.bar(x - w / 2, off_v, width=w, color=C_OFF, label="Official SADL", zorder=3)
    b2 = ax1.bar(x + w / 2, sp_v, width=w, color=C_MAIN, label="SP-SDL (v3.3)", zorder=3)
    ax1.axvline(3.5, color="#CBD5E1", linestyle="--", lw=1.1, zorder=2)
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Strict Success / Reversal Rate (%)", fontsize=9.0, fontweight="bold")
    ax1.set_title("(a) Dual-Node LIBERO-40 (1,200 Ep) & 180-Pair Probes", fontsize=9.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True, facecolor="white", edgecolor=C_LINE)

    for bar, v in zip(b1, off_v):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color=C_MUTED, fontweight="bold")
    for bar, v in zip(b2, sp_v):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, color=C_MAIN, fontweight="bold")

    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: 10-Model x 2,400-Episode Systematic Ablation (R=5 vs R=2 strict SR)
    models = [
        "SP-SDL-Rev (v3.1)",
        "SP-SDL-Phys (v4.0)",
        "SP-SDL-Bal (v3.2)",
        "Official SADL",
        "SP-SDL-Perf",
        "Phys-Shift (ctrl)",
        "SP-SDL-Kernel",
        "SP-SDL-LOO",
        "Odd-Sym (v4.0)",
        "Odd-Sym (Perf)",
    ][::-1]
    r5 = [53.33, 50.83, 48.33, 45.83, 44.17, 44.17, 37.50, 33.33, 2.50, 0.83][::-1]
    r2 = [45.00, 55.00, 47.50, 60.00, 56.67, 49.17, 43.33, 50.00, 0.00, 0.00][::-1]
    y = np.arange(len(models))
    h = 0.36

    ax2.barh(y + h / 2, r5, height=h, color=C_MAIN, label="Strict R=5 (120 ep/model)", zorder=3)
    ax2.barh(y - h / 2, r2, height=h, color=C_REV, alpha=0.82, label="Strict R=2 (120 ep/model)", zorder=3)
    ax2.axvline(45.83, color=C_OFF, linestyle=":", lw=1.2, zorder=4)
    ax2.grid(axis="x", linestyle="--", alpha=0.45, color="#CBD5E1", zorder=0)
    ax2.set_xlim(0, 72)
    ax2.set_yticks(y)
    ax2.set_yticklabels(models, fontsize=8.0, fontweight="bold")
    ax2.set_xlabel("Strict 40-Task Closed-Loop Success Rate (%)", fontsize=9.0, fontweight="bold")
    ax2.set_title("(b) 10-Model Systematic Ablation (2,400 Closed-Loop Ep)", fontsize=9.8, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=C_LINE)

    for yi, v5, v2 in zip(y, r5, r2):
        ax2.text(v5 + 0.9, yi + h / 2, f"{v5:.1f}%", va="center", ha="left", fontsize=7.0, color=C_MAIN, fontweight="bold")
        ax2.text(v2 + 0.9, yi - h / 2, f"{v2:.1f}%", va="center", ha="left", fontsize=7.0, color=C_REV, fontweight="bold")

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.50, -0.03,
        "*Dual-node R=5 open-loop chunking and paired 40-task sign-test p-values (p > 0.05) are reported transparently in Table 6; "
        "hard odd-symmetric heads collapse to 0-2.5% (p < 1e-8).",
        ha="center", va="top", fontsize=7.9, color=C_MUTED, style="italic"
    )
    plt.tight_layout(pad=1.1)
    fig.savefig(OUT_DIR / "fig5_libero40_comprehensive.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    render_fig1_method()
    render_fig2_highdim()
    render_fig3_control()
    render_fig4_vision_throughput()
    render_fig5_libero40()
    print("Rendered 5 publication figures to", OUT_DIR)
