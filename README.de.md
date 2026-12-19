# SP-SDL: Schnelleres 1-Zeilen-Upgrade über SADL + Open-Source-Reproduktion des unveröffentlichten 3D-Roboterarms (LIBERO-40)

<p align="center">
  <a href="paper/SP-SDL_preprint.pdf"><img src="https://img.shields.io/badge/Preprint-20%20Pages%20PDF-b31b1b.svg" alt="Preprint PDF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0 Lizenz"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-FP64%20Gradcheck%20Pass-059669.svg" alt="Tests bestanden"></a>
  <a href="https://orcid.org/0009-0005-8905-9723"><img src="https://img.shields.io/badge/Author-Yipeng%20Cheng%20(ORCID)-a6ce39.svg" alt="ORCID"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.fr.md">Français</a> ·
  <b>Deutsch</b>
</p>

> **Zwei Kernbeiträge** — **(1) Besserer & schnellerer Algorithmus**: **SADL** ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596)) versagt bei LayerNorm und hochdimensionalen Kleinbatches ($N \le d_H + d_Z$); **SP-SDL** übertrifft unverändertes `zju3dv/SADL` **in 1 Zeile Code** mit **0 Zusatzparametern** und **`105.9%–110.6%` schnellerem Training** (**`+16.33 pp`** 4-Task-Planung, **`5.08×`** PushT-LN, **`+2.17 R²`** Hochdim.). **(2) Offener 3D-Roboterarm**: Erste vollständige Open-Source-Reproduktion & Evaluation des **unveröffentlichten sprachkonditionierten 3D-`LIBERO-40`-Roboter-Weltmodells** (**`55.83%`** $R=2$, **`96.7%`** Antonym-Umkehr, **`1.96×`** Tempo, **`0.842 ms / 1,187 Hz`**).

---

## 1-Zeilen-Integration & 3-Sekunden-CPU-Beweis

```bash
git clone https://github.com/cryptoSUN2049/SP-SDL-slim.git && cd SP-SDL-slim
pip install -e ".[dev]"

# Hochdimensions-Kollaps (-1.20 -> +0.97 R²) & FP64-Sätze (< 1e-16) in ~3s auf CPU reproduzieren
python3 scripts/reproduce_g1_60s.py
```

```python
# PyTorch 1-Zeilen-Drop-In (0 Zusatzparameter, null CUDA-Stream-Syncs)
from platonic_jepa._sadl.module import SIGReg
from spsdl import SPSDL

reg = SPSDL(output_regularizer=SIGReg(knots=17, num_proj=1024), output_weight=0.015, bridge_weight=0.01)
loss = reg(H, Z)["loss"]
```

```python
# Zero-Modification-Plugin für offizielles zju3dv/SADL
from scripts.spsdl_v33_upstream_plugin import patch_upstream_sadl_candidate
patch_upstream_sadl_candidate("sadl.regularizers", variant="spsdl_v33")
```

---

## Wichtigste Ergebnisse auf einen Blick

| Benchmark | Offizielles SADL | **SP-SDL (`v3.3`)** | Wichtigster Gewinn |
| :--- | :---: | :---: | :--- |
| **Hochdim. Kleinbatch** ($128\times 96$, 24 Seeds) | `-1.1959 R²` | **`+0.9692 R²`** | **`+2.17 R²`** (siegt in 6/6 Regimes) |
| **Offiziell `LeWM 4T-BN`** (4×H200, 1.200 Ep., 0 Edits) | `59.50%` | **`75.83%`** | **`+16.33 pp`** (+196 Siege, $p<10^{-15}$) |
| **Offiziell `PushT-LN`** (300 Ep., 0 Edits) | `13.00%` | **`66.00%` / `60.33%`** | **`5.08×` / `4.64×` Rettung** (`v3.1` / `v3.3`) |
| **Offiziell `PushT-BN`** (300 Ep., 0 Edits) | `81.33%` | **`86.00%`** | **`+4.67 pp`** (3/3 Seeds, halbierte Std.) |
| **Vision `CIFAR-10 LN` & Tempo** (100 Ep., 1 Zeile) | `79.38%` (`100%`) | **`80.08%` (`110.6%`)** | **`+0.70 pp`, `1.74× RankH`, `+10.6%` schneller** |
| **Unveröff. 3D `LIBERO-40`** (25.03M, Open Source) | *Nicht veröffentlicht* | **`55.83%` $R=2$ · `96.7%` Umkehr** | **Open Clean-Room · `1.96×` Tempo · `0.842 ms`** |

---

## 1. Warum SADL versagt — und welcher mathematische Flip es löst

In modernen Transformer-Batches ($N \le d_H + d_Z$) sättigt SADLs In-Sample-CCA auf `0.0000` Trennleistung und kollabiert auf **`-1.1959 R²`**, während LayerNorm-Mittelwertshifts und $100\times$-Ausreißer die Kapazität um **`-92.4%`** reduzieren. **SP-SDL** kehrt das Cross-Fitting in die kausale Richtung **$H \to \operatorname{sg}(Z)$** mit entkoppeltem OAS-geweißtem Konstantnenner $\operatorname{ld}(Z_w)$, LN-Kalibrierung und verzweigungsfreiem `cholesky_ex` um — und beseitigt Kollaps sowie BN-Rangdecken mit **0 Zusatzparametern** und FP64-Parität $\le 1.87\times 10^{-16}$.

![Hochdimensionaler Kleinbatch-Kollaps vs. SP-SDL](paper/figures/fig2_highdim_collapse.png)

---

## 2. Überlegenheit auf dem offiziellen `zju3dv/SADL`-Heimfeld (0 Codeänderungen)

Ohne eine einzige Änderung am Upstream-Code `zju3dv/SADL@dc19e236` auf dem vollständigen 260-GB-4-Task-Korpus (`PushT`, `Cube`, `Reacher`, `TwoRoom`):
- **4-Task `LeWM` CEM-Planung**: **`75.83%`** vs. Offiziell `59.50%` (**`+16.33 pp`**, PushT `71.3%` vs. `55.0%`, Reacher `79.7%` vs. `30.3%`).
- **Einzelaufgaben-Rettung**: **`PushT-LN`** steigt **`13.0% → 66.0% / 60.3%` (`5.08× / 4.64×`)**, **`PushT-BN`** steigt **`81.3% → 86.0%` (`+4.67 pp`)**, **`TwoRoom-BN`** erreicht **`100.0%` (`300/300`)**.
- **Vision & Durchsatz**: Gewinnt `CIFAR-10 LN` (`1.74× RankH`) und `Imagenette-96 LN` (`5.2×` kleinere Std.) bei **`105.9%–110.6%` höherem Trainingstempo** auf H200.

![Offizielle zju3dv/SADL Steuerungs-Suite](paper/figures/fig3_control_4task.png)

---

## 3. Offene Clean-Room-Suite für 3D-`LIBERO-40`-Robotermanipulation

Da `zju3dv/SADL` seine sprachkonditionierte 3D-`LIBERO-40`-Robotikpipeline **nicht** veröffentlicht hat, stellen wir ein vollständiges **25.03M** Dual-Kamera-JEPA-Weltmodell (`src/platonic_jepa/embodied/`) quelloffen bereit:
- **Closed-Loop & emergente Sonden**: Dual-Node $R=2$ **`55.83%` vs. `52.50%`** (`+3.33 pp`), 180-Paare latente Antonym-Umkehr **`94.5%–96.7%`** (vs. `91.7%–92.8%`), Zero-Shot-Tempoanpassung **`1.96×`** (vs. `1.76×`).
- **Sub-Millisekunden-Inferenz ohne Suche**: Geteilte 25.03M-Policy mit `torch.compile(reduce-overhead)` CUDA Graphs + BF16 in **`0.842 ms` (`1,187 Hz`, `3.65×` schneller)** — null Inferenz-Overhead durch SP-SDL.

![Offene Clean-Room 3D LIBERO-40 Evaluation](paper/figures/fig5_libero40_comprehensive.png)

---

## Grenzen, vollständige Tabellen & Verifikation

- **Ehrliche Grenzen**: Offizielles SADL behält leichte Vorteile bei fast gesättigten überwachten BN-Köpfen (`INTACT 4T-BN`: `95.08%` vs. `93.00%`, SP-SDL trainiert `+5.9%` schneller) und unnormalisierten LN-Prädiktoren (`TwoRoom-LN`); LIBERO-40 $R=5$ (`52.5%` vs. `46.7%`, gepaart $p>0.05$) sowie unser Legacy-Loader-Audit (`14.9%` benachbarte Übergänge, identisch über alle Arme geteilt) werden transparent offengelegt.
- **Vollständige Details**: Siehe [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) (5-Defekte-Matrix, alle L1–L4-Tabellen & Abbildungen) und den [**20-seitigen Preprint (PDF)**](paper/SP-SDL_preprint.pdf).
- **Lokale Prüfung**: `python3 scripts/verify_integrity.py && pytest -q`

```text
SP-SDL-slim/
├── src/spsdl/                       # 1-Zeilen-Public-API (SPSDL, SPSDLRev, OfficialSADL)
├── src/platonic_jepa/               # SP-SDL v3.3 Kern, eingefrorene v3.1-Ref. & 25.03M LIBERO-40
├── scripts/                         # 3s-CPU-Repro, Zero-Edit-Plugin, L1–L4-Benchmarks
├── docs/BENCHMARKS.md               # Alle L1–L4-Tabellen, 5-Defekte-Beweismatrix & Grenzen
├── paper/                           # 20-seitiger Preprint (PDF) & 300-DPI-Abbildungen
└── receipts/                        # FREEZE-v3.1 SHA-256-Lock & BENCHMARK_SUMMARY.json
```

## Zitierung

```bibtex
@article{cheng2026spsdl,
  title   = {SP-SDL: Cross-Fitted Forward Spectral Supply-Demand Regularization for High-Dimensional and LayerNorm World Models},
  author  = {Cheng, Yipeng},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/cryptoSUN2049/SP-SDL-slim}
}
```
