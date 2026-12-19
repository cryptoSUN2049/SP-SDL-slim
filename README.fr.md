# SP-SDL : Mise à niveau rapide en 1 ligne surpassant SADL + Reproduction open-source du bras robotique 3D non publié (LIBERO-40)

<p align="center">
  <a href="paper/SP-SDL_preprint.pdf"><img src="https://img.shields.io/badge/Preprint-20%20Pages%20PDF-b31b1b.svg" alt="Prépublication PDF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Licence Apache 2.0"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-FP64%20Gradcheck%20Pass-059669.svg" alt="Tests réussis"></a>
  <a href="https://orcid.org/0009-0005-8905-9723"><img src="https://img.shields.io/badge/Author-Yipeng%20Cheng%20(ORCID)-a6ce39.svg" alt="ORCID"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <b>Français</b> ·
  <a href="README.de.md">Deutsch</a>
</p>

> **Deux contributions clés** — **(1) Algorithme supérieur et plus rapide** : **SADL** ([arXiv:2611.21596](https://arxiv.org/abs/2611.21596)) échoue sous LayerNorm et petits lots haute dimension ($N \le d_H + d_Z$) ; **SP-SDL** le corrige et **surpasse `zju3dv/SADL` non modifié en 1 ligne**, avec **0 paramètre ajouté** et **un entraînement `105.9%–110.6%` plus rapide** (**`+16.33 pp`** planification 4 tâches, **`5.08×`** PushT-LN, **`+2.17 R²`** haute dim.). **(2) Bras robotique 3D ouvert** : Première reproduction complète en open source du **modèle du monde robotique 3D `LIBERO-40` conditionné par le langage (non publié par SADL)** (**`55.83%`** $R=2$, **`96.7%`** inversion d'antonymes, **`1.96×`** tempo, **`0.842 ms / 1,187 Hz`**).

---

## Intégration en 1 ligne & Preuve CPU en 3 secondes

```bash
git clone https://github.com/cryptoSUN2049/SP-SDL-slim.git && cd SP-SDL-slim
pip install -e ".[dev]"

# Reproduire l'effondrement haute dim. (-1.20 -> +0.97 R²) & les théorèmes FP64 (< 1e-16) en ~3s CPU
python3 scripts/reproduce_g1_60s.py
```

```python
# Remplacement PyTorch en 1 ligne (0 paramètre ajouté, 0 synchronisation CUDA)
from platonic_jepa._sadl.module import SIGReg
from spsdl import SPSDL

reg = SPSDL(output_regularizer=SIGReg(knots=17, num_proj=1024), output_weight=0.015, bridge_weight=0.01)
loss = reg(H, Z)["loss"]
```

```python
# Plugin sans aucune modification du dépôt officiel zju3dv/SADL
from scripts.spsdl_v33_upstream_plugin import patch_upstream_sadl_candidate
patch_upstream_sadl_candidate("sadl.regularizers", variant="spsdl_v33")
```

---

## Résultats clés en un coup d'œil

| Benchmark | SADL officiel | **SP-SDL (`v3.3`)** | Gain principal |
| :--- | :---: | :---: | :--- |
| **Haute dim. petit lot** ($128\times 96$, 24 graines) | `-1.1959 R²` | **`+0.9692 R²`** | **`+2.17 R²`** (gagne 6/6 régimes) |
| **Officiel `LeWM 4T-BN`** (4×H200, 1 200 ép., 0 modif.) | `59.50%` | **`75.83%`** | **`+16.33 pp`** (+196 victoires, $p<10^{-15}$) |
| **Officiel `PushT-LN`** (300 ép., 0 modif.) | `13.00%` | **`66.00%` / `60.33%`** | **Sauvetage `5.08×` / `4.64×`** (`v3.1` / `v3.3`) |
| **Officiel `PushT-BN`** (300 ép., 0 modif.) | `81.33%` | **`86.00%`** | **`+4.67 pp`** (3/3 graines, std divisée par 2) |
| **Vision `CIFAR-10 LN` & Vitesse** (100 ép., 1 ligne) | `79.38%` (`100%`) | **`80.08%` (`110.6%`)** | **`+0.70 pp`, `1.74× RankH`, `+10.6%` plus rapide** |
| **`LIBERO-40` 3D non publié** (25.03M, Open Source) | *Non publié* | **`55.83%` $R=2$ · `96.7%` inv.** | **Open clean-room · `1.96×` tempo · `0.842 ms`** |

---

## 1. Pourquoi SADL échoue — et le retournement mathématique qui règle tout

Dans les lots Transformer modernes ($N \le d_H + d_Z$), la CCA ridge dans l'échantillon de SADL sature à une discriminabilité de `0.0000` et chute à **`-1.1959 R²`**, tandis que les décalages LayerNorm et les valeurs aberrantes $100\times$ amputent la capacité de **`-92.4%`**. **SP-SDL** inverse l'ajustement croisé dans le sens causal **$H \to \operatorname{sg}(Z)$** avec un dénominateur constant blanchi OAS détaché $\operatorname{ld}(Z_w)$, une calibration LN et `cholesky_ex` sans branchement — supprimant l'effondrement et le plafond de rang BN avec **0 paramètre supplémentaire** et une parité FP64 $\le 1.87\times 10^{-16}$.

![Effondrement haute dimension petit lot vs SP-SDL](paper/figures/fig2_highdim_collapse.png)

---

## 2. Dépassement sur le terrain officiel `zju3dv/SADL` (zéro modification)

Branché sans aucune édition sur `zju3dv/SADL@dc19e236` et le corpus complet 4 tâches de 260 Go (`PushT`, `Cube`, `Reacher`, `TwoRoom`) :
- **Planification `LeWM` CEM 4 tâches** : **`75.83%`** vs Officiel `59.50%` (**`+16.33 pp`**, PushT `71.3%` vs `55.0%`, Reacher `79.7%` vs `30.3%`).
- **Sauvetage mono-tâche** : **`PushT-LN`** passe de **`13.0% → 66.0% / 60.3%` (`5.08× / 4.64×`)**, **`PushT-BN`** monte de **`81.3% → 86.0%` (`+4.67 pp`)**, **`TwoRoom-BN`** atteint **`100.0%` (`300/300`)**.
- **Vision & Débit** : Remporte `CIFAR-10 LN` (`1.74× RankH`) et `Imagenette-96 LN` (écart-type `5.2×` plus bas) tout en entraînant **`105.9%–110.6%` plus vite** que SADL sur H200.

![Suite de contrôle officielle zju3dv/SADL](paper/figures/fig3_control_4task.png)

---

## 3. Suite robotique 3D `LIBERO-40` ouverte en salle blanche

`zju3dv/SADL` n'ayant **pas** ouvert son pipeline de manipulation robotique 3D `LIBERO-40` conditionné par le langage, nous publions un modèle du monde JEPA bicaméra de **25.03M** (`src/platonic_jepa/embodied/`) :
- **Boucle fermée & sondes émergentes** : Double-nœud $R=2$ **`55.83%` vs `52.50%`** (`+3.33 pp`), inversion latente sur 180 paires d'antonymes **`94.5%–96.7%`** (vs `91.7%–92.8%`), modulation de vitesse zéro-shot **`1.96×`** (vs `1.76×`).
- **Inférence sous-milliseconde sans recherche** : Politique partagée 25.03M compilée via `torch.compile(reduce-overhead)` CUDA Graphs + BF16 à **`0.842 ms` (`1,187 Hz`, `3.65×` plus rapide)** — surcoût d'inférence nul pour SP-SDL.

![Évaluation 3D LIBERO-40 en salle blanche](paper/figures/fig5_libero40_comprehensive.png)

---

## Limites, tableaux complets et vérification

- **Frontières honnêtes** : SADL officiel garde un léger avantage sur les têtes supervisées proches de la saturation BN (`INTACT 4T-BN` : `95.08%` vs `93.00%`, SP-SDL étant `+5.9%` plus rapide) et les prédicteurs LN sans normalisation (`TwoRoom-LN`) ; `LIBERO-40` $R=5$ (`52.5%` vs `46.7%`, $p>0.05$) et l'audit du chargeur historique (`14.9%` de transitions adjacentes partagées à l'identique entre bras) sont divulgués en toute transparence.
- **Détails complets** : Voir [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) (matrice des 5 défauts, tableaux L1–L4 complets, figures) et la [**prépublication PDF de 20 pages**](paper/SP-SDL_preprint.pdf).
- **Vérification locale** : `python3 scripts/verify_integrity.py && pytest -q`

```text
SP-SDL-slim/
├── src/spsdl/                       # API publique 1 ligne (SPSDL, SPSDLRev, OfficialSADL)
├── src/platonic_jepa/               # Cœur SP-SDL v3.3, réf. v3.1 gelée & modèle LIBERO-40 (25.03M)
├── scripts/                         # Repro CPU 3s, plugin zju3dv/SADL sans modif., bancs L1–L4
├── docs/BENCHMARKS.md               # Tableaux L1–L4 complets, matrice 5 défauts & limites honnêtes
├── paper/                           # Prépublication PDF (20 pages) & figures 300-DPI
└── receipts/                        # Verrou SHA-256 FREEZE-v3.1 & BENCHMARK_SUMMARY.json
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
