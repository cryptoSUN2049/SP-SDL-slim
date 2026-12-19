# SP-SDL：1 行で SADL を凌駕する高速アップグレード + 未公開 3D ロボットアーム（LIBERO-40）完全再現・公開

<p align="center">
  <a href="paper/SP-SDL_preprint.pdf"><img src="https://img.shields.io/badge/Preprint-20%20Pages%20PDF-b31b1b.svg" alt="プレプリント PDF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-FP64%20Gradcheck%20Pass-059669.svg" alt="テスト合格"></a>
  <a href="https://orcid.org/0009-0005-8905-9723"><img src="https://img.shields.io/badge/Author-Yipeng%20Cheng%20(ORCID)-a6ce39.svg" alt="ORCID"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <b>日本語</b> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a>
</p>

> **2 つの核心成果** — **① より優れた高速アルゴリズム**：公式 **SADL**（[arXiv:2611.21596](https://arxiv.org/abs/2611.21596)）は LayerNorm と高次元小バッチ（$N \le d_H + d_Z$）で破綻します。**SP-SDL** は **1 行のコード・追加パラメータ 0・`105.9%–110.6%` の高速学習**で無改変 `zju3dv/SADL` を凌駕（4 タスク計画 **`+16.33 pp`**、PushT-LN **`5.08×`**、高次元 **`+2.17 R²`**）。**② 未公開 3D ロボットアームの完全再現・公開**：SADL が未公開の **3D 言語条件付き `LIBERO-40` ロボット操作世界モデルと評価結果**を完全クリーンルーム公開（$R=2$ **`55.83%`**、反意語反転 **`96.7%`**、速度制御 **`1.96×`**、推論 **`0.842 ms / 1,187 Hz`**）。

---

## 1 行導入 & 3 秒 CPU 再現

```bash
git clone https://github.com/cryptoSUN2049/SP-SDL-slim.git && cd SP-SDL-slim
pip install -e ".[dev]"

# 高次元崩壊の修復（-1.20 -> +0.97 R²）と FP64 定理（< 1e-16）を CPU で約 3 秒再現
python3 scripts/reproduce_g1_60s.py
```

```python
# PyTorch 1 行ドロップイン（追加パラメータ 0・CUDA 同期ゼロ）
from platonic_jepa._sadl.module import SIGReg
from spsdl import SPSDL

reg = SPSDL(output_regularizer=SIGReg(knots=17, num_proj=1024), output_weight=0.015, bridge_weight=0.01)
loss = reg(H, Z)["loss"]
```

```python
# 公式 zju3dv/SADL を 1 行も改変せず適用するプラグイン
from scripts.spsdl_v33_upstream_plugin import patch_upstream_sadl_candidate
patch_upstream_sadl_candidate("sadl.regularizers", variant="spsdl_v33")
```

---

## 主要ベンチマーク一覧

| ベンチマーク | 公式 SADL | **SP-SDL (`v3.3`)** | 主な改善 |
| :--- | :---: | :---: | :--- |
| **高次元小バッチ**（$128\times 96$、24 シード） | `-1.1959 R²` | **`+0.9692 R²`** | **`+2.17 R²`**（6/6 全領域勝利） |
| **公式 `LeWM 4T-BN`**（4×H200、1,200 ep、無改変） | `59.50%` | **`75.83%`** | **`+16.33 pp`**（+196 勝、$p<10^{-15}$） |
| **公式 `PushT-LN`**（300 ep、無改変） | `13.00%` | **`66.00%` / `60.33%`** | **`5.08×` / `4.64×` 回復**（`v3.1` / `v3.3`） |
| **公式 `PushT-BN`**（300 ep、無改変） | `81.33%` | **`86.00%`** | **`+4.67 pp`**（3/3 勝利、標準偏差半減） |
| **視覚 `CIFAR-10 LN` & 速度**（100 ep、1 行交換） | `79.38%` (`100%`) | **`80.08%` (`110.6%`)** | **`+0.70 pp`、`1.74× RankH`、`+10.6%` 高速** |
| **未公開 3D `LIBERO-40`**（25.03M、公開） | *非公開* | **`55.83%` $R=2$ · `96.7%` 反転** | **完全公開 · `1.96×` 調速 · `0.842 ms`** |

---

## 1. なぜ SADL は破綻し、1 回の反転で直るのか

現代の Transformer バッチ（$N \le d_H + d_Z$）では、公式 SADL のインサンプル CCA が識別力 `0.0000` に飽和し **`-1.1959 R²`** へ崩壊、LayerNorm の平均シフトと $100\times$ 外れ値チャネルは容量を **`-92.4%`** 削ります。**SP-SDL** はクロスフィットを因果順方向 **$H \to \operatorname{sg}(Z)$** へ反転し、勾配遮断した定数分母 $\operatorname{ld}(Z_w)$・LN 需要校正・分岐レス `cholesky_ex` を採用することで、**追加パラメータ 0** かつ FP64 誤差 $\le 1.87\times 10^{-16}$ で崩壊と BN ランク上限を同時に解消します。

![高次元小バッチ崩壊 vs SP-SDL](paper/figures/fig2_highdim_collapse.png)

---

## 2. 公式 `zju3dv/SADL` 制御ホームグラウンドでの凌駕（無改変）

無改変の `zju3dv/SADL@dc19e236` 上で 260 GB の 4 タスク公式コーパス（`PushT` / `Cube` / `Reacher` / `TwoRoom`）を評価：
- **4 タスク `LeWM` CEM 計画**：**`75.83%`** vs 公式 `59.50%`（**`+16.33 pp`**、PushT `71.3%` vs `55.0%`、Reacher `79.7%` vs `30.3%`）。
- **単一タスク回復**：**`PushT-LN`** が **`13.0% → 66.0% / 60.3%`（`5.08× / 4.64×`）**、**`PushT-BN`** が **`81.3% → 86.0%`（`+4.67 pp`）**、**`TwoRoom-BN`** が **`100.0%`（`300/300`）**。
- **視覚とスループット**：`CIFAR-10 LN`（`1.74× RankH`）と `Imagenette-96 LN`（標準偏差 `5.2×` 低減）の双方で勝利しつつ、H200 上で公式比 **`105.9%–110.6%` 高速**に学習。

![公式 zju3dv/SADL 制御ベンチマーク](paper/figures/fig3_control_4task.png)

---

## 3. 未公開 3D `LIBERO-40` ロボット操作クリーンルーム公開

`zju3dv/SADL` が非公開としている 3D 言語条件付き `LIBERO-40` 操作パイプラインに対し、完全な **25.03M** デュアルカメラ JEPA 世界モデル（`src/platonic_jepa/embodied/`）を公開しました：
- **クローズドループと創発プローブ**：2 ノード高頻度 $R=2$ **`55.83%` vs `52.50%`**（`+3.33 pp`）、180 ペア反意語潜在反転 **`94.5%–96.7%`**（公式 `91.7%–92.8%`）、未知副詞ゼロショット速度制御 **`1.96×`**（公式 `1.76×`）。
- **サブミリ秒・探索不要推論**：共有 25.03M ポリシーを `torch.compile(reduce-overhead)` CUDA Graphs + BF16 で **`0.842 ms`（`1,187 Hz`、`3.65×` 高速化）**（SP-SDL による推論オーバーヘッドはゼロ）。

![クリーンルーム 3D LIBERO-40 評価](paper/figures/fig5_libero40_comprehensive.png)

---

## 適用範囲・全データ・検証

- **誠実な限界**：BN 飽和近傍の教師ありポリシー（`INTACT 4T-BN`：`95.08%` vs `93.00%`、SP-SDL は `+5.9%` 高速）および非正規化 LN 予測器（`TwoRoom-LN`）では公式が優位です。LIBERO-40 $R=5$（`52.5%` vs `46.7%`、対応 $p>0.05$）と旧ローダー監査（全手法共通の `14.9%` 隣接遷移）も透明に開示しています。
- **詳細資料**：[**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md)（5 欠陥対照表・L1–L4 全表・全図）および [**20 頁プレプリント PDF**](paper/SP-SDL_preprint.pdf) をご覧ください。
- **ローカル検証**：`python3 scripts/verify_integrity.py && pytest -q`

```text
SP-SDL-slim/
├── src/spsdl/                       # 1 行公開 API（SPSDL, SPSDLRev, OfficialSADL）
├── src/platonic_jepa/               # SP-SDL v3.3 中核・凍結 v3.1 参照・25.03M LIBERO-40 モデル
├── scripts/                         # 3 秒 CPU 再現・無改変公式プラグイン・L1–L4 ベンチマーク
├── docs/BENCHMARKS.md               # L1–L4 全表・5 欠陥証明マトリクス・誠実な限界
├── paper/                           # 20 頁プレプリント PDF & 300-DPI 図
└── receipts/                        # FREEZE-v3.1 SHA-256 ロック & BENCHMARK_SUMMARY.json
```

## 引用

```bibtex
@article{cheng2026spsdl,
  title   = {SP-SDL: Cross-Fitted Forward Spectral Supply-Demand Regularization for High-Dimensional and LayerNorm World Models},
  author  = {Cheng, Yipeng},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/cryptoSUN2049/SP-SDL-slim}
}
```
