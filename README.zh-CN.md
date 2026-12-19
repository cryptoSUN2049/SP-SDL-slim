# SP-SDL：1 行代码反超 SADL + 未开源 3D 具身机械臂（LIBERO-40）完整复现开源

<p align="center">
  <a href="paper/SP-SDL_preprint.pdf"><img src="https://img.shields.io/badge/Preprint-20%20Pages%20PDF-b31b1b.svg" alt="20页预印本 PDF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-FP64%20Gradcheck%20Pass-059669.svg" alt="单测通过"></a>
  <a href="https://orcid.org/0009-0005-8905-9723"><img src="https://img.shields.io/badge/Author-Yipeng%20Cheng%20(ORCID)-a6ce39.svg" alt="ORCID"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <b>简体中文</b> ·
  <a href="README.ja.md">日本語</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a>
</p>

> **两大核心成果** —— **① 更优更快的新一代算法**：官方 **SADL**（[arXiv:2611.21596](https://arxiv.org/abs/2611.21596)）在 LayerNorm 与高维小批次（$N \le d_H + d_Z$）下数学崩盘；**SP-SDL** 以 **1 行代码、0 额外参数、更快训练速度（`105.9%–110.6%`）** 正面反超未改一行的 `zju3dv/SADL`（四任务规划 **`+16.33 pp`**、PushT-LN **`5.08×`**、高维 **`+2.17 R²`**）。**② 未开源 3D 具身机械臂完整复现开源**：首次洁净室完整复现并开源原论文未公开的 **3D 语言条件 `LIBERO-40` 具身机械臂世界模型与闭环评测结果**（$R=2$ **`55.83%`**、反义词反转 **`96.7%`**、零样本调速 **`1.96×`**、编译推理 **`0.842 ms / 1,187 Hz`**）。

---

## 1 行即插即用 & 3 秒 CPU 现场复现

```bash
git clone https://github.com/cryptoSUN2049/SP-SDL-slim.git && cd SP-SDL-slim
pip install -e ".[dev]"

# 普通 CPU 约 3 秒复现高维坍缩反杀（-1.20 -> +0.97 R²）与 FP64 定理（误差 < 1e-16）
python3 scripts/reproduce_g1_60s.py
```

```python
# PyTorch 1 行直接替换（0 额外参数，零 CUDA 流同步）
from platonic_jepa._sadl.module import SIGReg
from spsdl import SPSDL

reg = SPSDL(output_regularizer=SIGReg(knots=17, num_proj=1024), output_weight=0.015, bridge_weight=0.01)
loss = reg(H, Z)["loss"]
```

```python
# 零修改官方 zju3dv/SADL 源码，1 行无损注入插件
from scripts.spsdl_v33_upstream_plugin import patch_upstream_sadl_candidate
patch_upstream_sadl_candidate("sadl.regularizers", variant="spsdl_v33")
```

---

## 核心战绩一览

| 核心战场 | 官方 SADL | **SP-SDL（`v3.3`）** | 关键突破 |
| :--- | :---: | :---: | :--- |
| **高维小批次坍缩**（$128\times 96$，24 种子） | `-1.1959 R²` | **`+0.9692 R²`** | **`+2.17 R²`**（6/6 区间全胜） |
| **官方 `LeWM 4T-BN`**（4×H200，1,200 局，0 改源码） | `59.50%` | **`75.83%`** | **`+16.33 pp`**（+196 胜，$p<10^{-15}$） |
| **官方 `PushT-LN`**（300 局，0 改源码） | `13.00%` | **`66.00%` / `60.33%`** | **`5.08×` / `4.64×` 暴力救回**（`v3.1` / `v3.3`） |
| **官方 `PushT-BN`**（300 局，0 改源码） | `81.33%` | **`86.00%`** | **`+4.67 pp`**（3/3 种子全胜，方差减半） |
| **视觉 `CIFAR-10 LN` 与吞吐**（100 ep，1 行替换） | `79.38%` (`100%`) | **`80.08%` (`110.6%`)** | **`+0.70 pp`、`1.74× RankH`、提速 `+10.6%`** |
| **未开源 3D `LIBERO-40`**（25.03M，完整开源） | *官方未开源* | **`55.83%` $R=2$ · `96.7%` 反转** | **洁净室开源 · `1.96×` 调速 · `0.842 ms`** |

---

## 1. 为什么官方 SADL 会崩，以及 1 次数学翻转如何根治

当批次不再远大于特征维数（$N \le d_H + d_Z$）时，官方 SADL 的样本内岭 CCA 分辨力归零并坍缩至 **`-1.1959 R²`**；而 LayerNorm 均值漂移与 $100\times$ 离群通道会吞噬 **`-92.4%`** 有效容量。**SP-SDL** 将跨折传输翻转为因果正向 **$H \to \operatorname{sg}(Z)$**，配合脱钩 OAS 白化常量分母 $\operatorname{ld}(Z_w)$、LN 需求校准与无分支 `cholesky_ex`——以 **0 额外参数**同时根治高维坍缩与 BN 秩天花板，并通过 FP64 原/对偶精确等价校验（$\le 1.87\times 10^{-16}$）。

![高维小批次坍缩与 SP-SDL 对比柱状图](paper/figures/fig2_highdim_collapse.png)

---

## 2. 官方 `zju3dv/SADL` 控制主场正面反超（零改动源码）

不修改一行 `zju3dv/SADL@dc19e236` 源码，在完整 260 GB 四任务官方数据集（`PushT` / `Cube` / `Reacher` / `TwoRoom`）上直接运行：
- **四任务 `LeWM` CEM 世界模型规划**：**`75.83%`** vs 官方 `59.50%`（**`+16.33 pp`**；PushT `71.3% vs 55.0%`，Reacher `79.7% vs 30.3%`）。
- **单任务全面拉升**：**`PushT-LN`** 从崩盘 **`13.0%` 拉回 `66.0% / 60.3%`（`5.08× / 4.64×`）**，**`PushT-BN`** 从 `81.3%` 升至 **`86.0%`（`+4.67 pp`）**，**`TwoRoom-BN`** 满分 **`100.0%`（`300/300`）**。
- **视觉与速度双赢**：`CIFAR-10 LN` 编码器有效秩 **`1.74× RankH`**，`Imagenette-96 LN` 标准差降低 **`5.2×`**，且 H200 端到端训练速度反超官方至 **`105.9%–110.6%`**。

![官方 zju3dv/SADL 控制主场柱状对比图](paper/figures/fig3_control_4task.png)

---

## 3. 填补未开源空白：3D 语言条件 `LIBERO-40` 洁净室开源

由于官方 `zju3dv/SADL` **并未开源**其 3D 语言条件 `LIBERO-40` 具身机械臂代码，本仓完整开源一套 **25.03M** 双摄 JEPA 世界模型（`src/platonic_jepa/embodied/`）：
- **闭环控制与原生涌现能力**：双节点高频重规划 $R=2$ 达 **`55.83%` vs `52.50%`**（`+3.33 pp`），180 对反义词潜向量方向反转 **`94.5%–96.7%`**（官方 `91.7%–92.8%`），未见副词零样本调速 **`1.96×`**（官方 `1.76×`）。
- **亚毫秒零搜索推理部署**：共享 25.03M 策略经 `torch.compile(reduce-overhead)` CUDA Graphs + BF16 编译压缩至 **`0.842 ms`（`1,187 Hz`，提速 `3.65×`）**，训练期正则带来 **0 推理开销**。

![洁净室 3D LIBERO-40 综合实测对比图](paper/figures/fig5_libero40_comprehensive.png)

---

## 诚实边界、完整大表与本地校验

- **诚实适用边界**：在接近 BN 饱和的有监督策略头（`INTACT 4T-BN`：`95.08%` vs `93.00%`，但 SP-SDL 提速 `+5.9%`）及无归一化 LN 预测器（`TwoRoom-LN`）上官方仍占优；LIBERO-40 $R=5$ 官方占优（`52.5%` vs `46.7%`，配对 $p>0.05$），且旧版加载器 `14.9%` 相邻转移边界（各对比臂严格同流）均已公开披露。
- **完整数据与证明**：查看 [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md)（五大缺陷对照表、L1–L4 全量数据、架构与吞吐图）与 [**20 页预印本 PDF**](paper/SP-SDL_preprint.pdf)。
- **本地验证**：运行 `python3 scripts/verify_integrity.py && pytest -q`。

```text
SP-SDL-slim/
├── src/spsdl/                       # 1 行公共 API（SPSDL、SPSDLRev、OfficialSADL）
├── src/platonic_jepa/               # SP-SDL v3.3 核心、冻结 v3.1 参照、25.03M LIBERO-40 模型
├── scripts/                         # 3 秒 CPU 复现、零改动官方插件、L1–L4 基准脚本
├── docs/BENCHMARKS.md               # L1–L4 全量表格、5 缺陷证伪修复表与诚实边界
├── paper/                           # 20 页预印本 PDF 与 300-DPI 高清论文图
└── receipts/                        # FREEZE-v3.1 SHA-256 锁与结构化 BENCHMARK_SUMMARY.json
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
