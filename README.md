# SP-SDL: A Faster 1-Line Upgrade to SADL + Unreleased 3D Embodied Arm Reproduction (LIBERO-40)

<p align="center">
  <a href="paper/SP-SDL_preprint.pdf"><img src="https://img.shields.io/badge/Preprint-20%20Pages%20PDF-b31b1b.svg" alt="Preprint"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-FP64%20Gradcheck%20Pass-059669.svg" alt="Tests"></a>
  <a href="https://orcid.org/0009-0005-8905-9723"><img src="https://img.shields.io/badge/Author-Yipeng%20Cheng%20(ORCID)-a6ce39.svg" alt="ORCID"></a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a>
</p>

> **Two Core Contributions** — **(1) Better & Faster Algorithm**: **SADL** ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596)) breaks on LayerNorm & high-dim small batches ($N \le d_H + d_Z$); **SP-SDL** fixes and **surpasses unmodified `zju3dv/SADL` in 1 line** with **0 extra parameters** and **`105.9%–110.6%` faster training** (**`+16.33 pp`** 4-task planning, **`5.08×`** PushT-LN, **`+2.17 R²`** high-dim). **(2) Open 3D Embodied Arm**: First complete clean-room open-source reproduction & evaluation of the **unreleased 3D language-conditioned `LIBERO-40` robotic manipulation world model** (**`55.83%`** $R=2$, **`96.7%`** antonym reversal, **`1.96×`** speed control, **`0.842 ms / 1,187 Hz`**).

---

## 1-Line Drop-In & 3-Second CPU Proof

```bash
git clone https://github.com/cryptoSUN2049/SP-SDL-slim.git && cd SP-SDL-slim
pip install -e ".[dev]"

# Reproduce High-Dim Collapse (-1.20 -> +0.97 R²) & FP64 Theorems (< 1e-16) in ~3s on CPU
python3 scripts/reproduce_g1_60s.py
```

```python
# PyTorch 1-line drop-in (0 extra params, zero CUDA stream syncs)
from platonic_jepa._sadl.module import SIGReg
from spsdl import SPSDL

reg = SPSDL(output_regularizer=SIGReg(knots=17, num_proj=1024), output_weight=0.015, bridge_weight=0.01)
loss = reg(H, Z)["loss"]
```

```python
# Zero-modification plugin for official zju3dv/SADL
from scripts.spsdl_v33_upstream_plugin import patch_upstream_sadl_candidate
patch_upstream_sadl_candidate("sadl.regularizers", variant="spsdl_v33")
```

---

## Headline Results at a Glance

| Benchmark | Official SADL | **SP-SDL (`v3.3`)** | Headline Gain |
| :--- | :---: | :---: | :--- |
| **High-Dim Small Batch** ($128\times 96$, 24 seeds) | `-1.1959 R²` | **`+0.9692 R²`** | **`+2.17 R²`** (wins 6/6 regimes) |
| **Official `LeWM 4T-BN`** (4×H200, 1,200 ep, 0 edits) | `59.50%` | **`75.83%`** | **`+16.33 pp`** (+196 wins, $p<10^{-15}$) |
| **Official `PushT-LN`** (300 ep, 0 edits) | `13.00%` | **`66.00%` / `60.33%`** | **`5.08×` / `4.64×` rescue** (`v3.1` / `v3.3`) |
| **Official `PushT-BN`** (300 ep, 0 edits) | `81.33%` | **`86.00%`** | **`+4.67 pp`** (3/3 seeds, $2\times$ lower std) |
| **Vision `CIFAR-10 LN` & Speed** (100 ep, 1-line swap) | `79.38%` (`100%`) | **`80.08%` (`110.6%`)** | **`+0.70 pp`, `1.74× RankH`, `+10.6%` faster** |
| **Unreleased 3D `LIBERO-40`** (25.03M, Open-Sourced) | *Not Released* | **`55.83%` $R=2$ · `96.7%` rev.** | **Open clean-room · `1.96×` speed · `0.842 ms`** |

---

## 1. Why SADL Breaks — and the 1-Flip Math Fix

In modern Transformer batches ($N \le d_H + d_Z$), Official SADL's in-sample ridge CCA saturates to `0.0000` discriminability and collapses to **`-1.1959 R²`**, while LayerNorm mean shifts and $100\times$ outlier channels cut capacity by **`-92.4%`**. **SP-SDL** flips transmission to causal forward cross-fitting **$H \to \operatorname{sg}(Z)$** with a detached OAS-whitened constant denominator $\operatorname{ld}(Z_w)$, LN demand calibration, and branchless `cholesky_ex` — eliminating collapse and BN rank ceilings with **zero extra parameters** and exact FP64 primal/Woodbury parity ($\le 1.87\times 10^{-16}$).

![High-Dimensional Small-Batch Collapse vs SP-SDL](paper/figures/fig2_highdim_collapse.png)

---

## 2. Official `zju3dv/SADL` Control Home Turf (Zero Upstream Edits)

Plugged into unmodified `zju3dv/SADL@dc19e236` on the full 260 GB four-task corpus (`PushT`, `Cube`, `Reacher`, `TwoRoom`):
- **4-Task `LeWM` CEM Planning**: **`75.83%`** vs. Official `59.50%` (**`+16.33 pp`**, PushT `71.3%` vs `55.0%`, Reacher `79.7%` vs `30.3%`).
- **Single-Task Rescue**: **`PushT-LN`** jumps **`13.0% → 66.0% / 60.3%` (`5.08× / 4.64×`)**, **`PushT-BN`** rises **`81.3% → 86.0%` (`+4.67 pp`)**, **`TwoRoom-BN`** hits **`100.0%` (`300/300`)**.
- **Vision & Speed**: Wins both `CIFAR-10 LN` (`1.74× RankH`) and `Imagenette-96 LN` (`5.2×` lower std) while training **`105.9%–110.6%` faster** than Official SADL on H200.

![Official zju3dv/SADL Control Suite Results](paper/figures/fig3_control_4task.png)

---

## 3. Open Clean-Room 3D `LIBERO-40` Robot Manipulation Suite

Because `zju3dv/SADL` did **not** open-source its language-conditioned 3D `LIBERO-40` robotics pipeline, we release a complete **25.03M** dual-camera JEPA world model (`src/platonic_jepa/embodied/`):
- **Closed-Loop & Emergent Probes**: Dual-node $R=2$ **`55.83%` vs. `52.50%`** (`+3.33 pp`), 180-pair antonym latent reversal **`94.5%–96.7%`** (vs. `91.7%–92.8%`), and zero-shot unseen-adverb speed modulation **`1.96×`** (vs. `1.76×`).
- **Sub-Millisecond Zero-Search Deployment**: Shared 25.03M policy compiled with `torch.compile(reduce-overhead)` CUDA Graphs + BF16 runs in **`0.842 ms` (`1,187 Hz`, `3.65×` speedup)** — zero inference overhead from SP-SDL.

![Open Clean-Room 3D LIBERO-40 Evaluation](paper/figures/fig5_libero40_comprehensive.png)

---

## Scope, Full Tables & Verification

- **Honest Boundaries**: Official SADL keeps a slight edge on near-saturated supervised BN heads (`INTACT 4T-BN`: `95.08%` vs. `93.00%`, while SP-SDL is `+5.9%` faster) and unnormalized LN predictors (`TwoRoom-LN`); LIBERO-40 $R=5$ favors Official (`52.5%` vs `46.7%`, paired $p>0.05$) and our legacy loader audit (`14.9%` adjacent transitions shared identically across arms) is transparently disclosed.
- **Full Details**: See [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) (5-defect matrix, all L1–L4 tables, architecture & throughput figures) and the [**20-page Preprint PDF**](paper/SP-SDL_preprint.pdf).
- **Local Verification**: Run `python3 scripts/verify_integrity.py && pytest -q`.

```text
SP-SDL-slim/
├── src/spsdl/                       # Clean 1-line public API (SPSDL, SPSDLRev, OfficialSADL)
├── src/platonic_jepa/               # Core SP-SDL v3.3, frozen v3.1 ref, & 25.03M LIBERO-40 model
├── scripts/                         # 3s CPU repro, zero-edit zju3dv/SADL plugin, L1-L4 benchmarks
├── docs/BENCHMARKS.md               # Full L1-L4 tables, 5-defect proof matrix & honest boundaries
├── paper/                           # 20-page Preprint PDF & 300-DPI figures
└── receipts/                        # FREEZE-v3.1 SHA-256 lock & structured BENCHMARK_SUMMARY.json
```

## Citation

```bibtex
@article{cheng2026spsdl,
  title   = {SP-SDL: Cross-Fitted Forward Spectral Supply-Demand Regularization for High-Dimensional and LayerNorm World Models},
  author  = {Cheng, Yipeng},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/cryptoSUN2049/SP-SDL-slim}
}
```
