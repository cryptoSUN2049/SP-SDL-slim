# SP-SDL Full Benchmarks, Defect Analysis & Honest Boundaries

> This companion sheet collects the complete L1–L4 tables, five diagnosed SADL defects, architecture & throughput figures, and full negative-result disclosures referenced by the [main README](../README.md) and the [20-page Preprint PDF](../paper/SP-SDL_preprint.pdf). Structured JSON numbers are also archived in [`receipts/BENCHMARK_SUMMARY.json`](../receipts/BENCHMARK_SUMMARY.json).

---

## 1. Five Diagnosed Defects in Official SADL (`arXiv:2611.21596`) & Remedies

![Conceptual Comparison of Official SADL, SP-SDL-Rev, and SP-SDL](../paper/figures/fig1_method_overview.png)

| # | Defect in Official SADL | Quantified Failure Evidence | SP-SDL (`v3.3`) Mathematical Remedy | Verified Post-Fix Result |
| :-: | :--- | :--- | :--- | :--- |
| **D1** | **In-sample CCA saturation ($N \le d_H + d_Z$)** | At $d_H=768, d_Z=512$, $N\in\{256,512\}$ gives `0.0000` paired-vs-shuffled discriminability; online $128\times 96$ collapses to **`-1.1959 R²`** | Entity/trajectory-intact 2-fold forward cross-fitting **$H \to \operatorname{sg}(Z_w)$** + detached OAS whitening + Woodbury dual (Thm. 2–3) | Exact $\mathbb{E}[\kappa_{\mathrm{tr}}^{\mathrm{raw}}] \le 0$ for all $(N,d_H,d_Z)$; online $128\times 96$ jumps to **`+0.9692 R²` (`+2.17 R²`)** |
| **D2** | **LayerNorm mean shifts, spike deadzones & $100\times$ outliers** | $2/256$ $100\times$ outlier channels cut capacity **`-92.4%`** (`0.9009 → 0.0687`); CIFAR-10 LN RankH halves (`81.9 → 33.9`); **PushT-LN** collapses to **`13.00%`** | One-sided downward outlier cap + **Gibbs exponential demand** $e^{-D(Z)/D(0)}$ + **mean-shift-invariant centered LN demand** $q_{\mathrm{spec}}$ | Holds $\kappa_{\mathrm{tr}}=0.430$ under $100\times$ outliers; **PushT-LN** rescued **`5.08× / 4.64×`** (`66.0% / 60.3%`); CIFAR-10 LN **`1.74× RankH`** |
| **D3** | **Cross-currency gate lock-in & $17,000\times$ gradient cliff** | SADL Table 30 locks gate at `100%` even when $k_{\mathrm{exc}} > q_{\mathrm{exc}}$; $\mathcal{O}(\log(q/\sigma^2)/\sigma)$ collision triggers `17,000×` gradient spike | Smooth softplus $\kappa_{\mathrm{tr}}^{\mathrm{eff}} = \tau_{\mathrm{tr}}\operatorname{softplus}(\kappa_{\mathrm{tr}}^{\mathrm{raw}}/\tau_{\mathrm{tr}})$ ($\tau_{\mathrm{tr}}=0.08$) + decoupled bridge | Bounded smooth gradients across collapse boundary; $5\times$ calmer mismatch gradients vs. Official |
| **D4** | **Sample-permutation invariance (static volume bias)** | $\mathcal{L}_{\mathrm{SADL}}(\Pi H, \Pi Z) \equiv \mathcal{L}_{\mathrm{SADL}}(H, Z)$ scores white noise (`0.976`) & static fingerprints (`0.773`) above action dynamics (`0.484`) | Trajectory-intact cross-fit folds preserving episode boundaries | Eliminates cross-episode leakage in world-model control & embodied sequences |
| **D5** | **Reverse cross-fit BN rank ceiling (`v3.1`) & CUDA sync overhead** | Reverse $Z \to H$ live denominator $\operatorname{ld}(H_w)$ caps CIFAR-10 BN RankH at `58.1` (vs. `81.9`); `.item()` syncs drop H200 speed to `74%` | Detached constant denominator **$\operatorname{ld}(Z_w)$** (Thm. 4) + branchless **`cholesky_ex`** | CIFAR-10 BN RankH restored **`58.1 → 79.0` (`+20.9`)**; H200 end-to-end speed **`105.9%–110.6%`** |

---

## 2. L1 · Complete 6-Regime × 24-Seed High-Dimensional Matrix

| Regime (Batch $N \times$ Dim $d$, 24 Seeds) | Official SADL | SP-SDL-Rev (`v3.1`) | **SP-SDL (`v3.3`)** | SP-SDL vs. Official |
| :--- | :---: | :---: | :---: | :---: |
| Fixed batch, large ($2048 \times 192$) | `0.8221` | **`0.9063`** | `0.8525` | `+0.0304` |
| **Fixed batch, high-dim ($256 \times 192$)** | `0.2332` | `0.4470` | **`0.5188`** | **`+0.2856`** (24/24 > `v3.1`) |
| **Online high-dim ($128 \times 96$, $N < d_H+d_Z$)** | **`-1.1959`** | `+0.9471` | **`+0.9692`** | **`+2.1651` (`+2.17 R²`)** |
| Online low-dim ($256 \times 32$) | `0.9210` | **`0.9787`** | `0.9322` | `+0.0112` |
| Online small-batch ($128 \times 32$) | `0.8849` | **`0.9994`** | `0.9799` | `+0.0950` |
| Online mid-high-dim ($256 \times 96$) | `0.7982` | **`0.9981`** | `0.9870` | `+0.1888` |

FP64 Theorem Checks (`python3 scripts/reproduce_g1_60s.py`, ~3s CPU): Primal/Woodbury dual parity **$\le 1.87\times 10^{-16}$** · Scale & $O(d_H)\times O(d_Z)$ rotation error **$2.36\times 10^{-16}$** · Euler radial drift **$1.65\times 10^{-17}$** · 12-seed independent null mean **$-0.0214 \le 0$**.

---

## 3. L2 · Complete Official `zju3dv/SADL` Control Results (Zero Upstream Edits)

| Official Control Benchmark | PushT | Cube | Reacher | TwoRoom | **Macro / SR** | Speed (s/s) | $\Delta$ vs. Official |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **LeWM 4T-BN** · Official SADL (4×H200, 1,200 ep) | `55.00%` | `58.33%` | `30.33%` | **`94.33%`** | `59.50%` | `1,550.8` | paper 3-seed mean: `66.33%` |
| **LeWM 4T-BN** · **SP-SDL (`v3.3`)** (4×H200, 1,200 ep) | **`71.33%`** | **`59.33%`** | **`79.67%`** | `93.00%` | **`75.83%`** | `1,542.5` | **`+16.33 pp`** (+196 wins, $p<10^{-15}$) |
| **INTACT 4T-BN** · Official SADL (Direct, 1,200 ep) | **`86.33%`** | **`100.0%`** | **`94.00%`** | **`100.0%`** | **`95.08%`** | `1,458.7` | reference |
| **INTACT 4T-BN** · SP-SDL (`v3.3`) (Direct, 1,200 ep) | `82.00%` | **`100.0%`** | `91.00%` | `99.00%` | `93.00%` | **`1,545.4`** | Honest **`-2.08 pp`** (**`+5.9%` faster**) |
| **TwoRoom-BN** (Off. / `v3.1` / `v3.3`, 300 ep) | — | — | — | `99.7 / 100 / 100` | **`100.0%`** | — | **`+0.33 pp`** (`300/300`) |
| **PushT-BN** (Off. / `v3.1` / `v3.3`, 300 ep) | `81.3 / 83.7 /` **`86.0`** | — | — | — | **`86.00%`** | — | **`+4.67 pp`** (3/3 seeds, $2\times$ lower std) |
| **PushT-LN** (Off. / `v3.1` / `v3.3`, 300 ep) | `13.0 /` **`66.0`** `/ 60.3` | — | — | — | **`66.00%`** | — | **`5.08×` / `4.64×` rescue** |
| **TwoRoom-LN** (`pred_proj_norm=none`, 300 ep) | — | — | — | **`48.0`** `/ 31.0 / 27.7` | `27.67%` | — | Honest boundary (see Section 6) |

---

## 4. L3 · Complete Vision SSL (`CIFAR-10` / `Imagenette-96`) & Training Throughput

![L3 Vision SSL, H200 Training Throughput, and Shared Policy Latency](../paper/figures/fig4_vision_throughput.png)

| Dataset / Replication (100 Epochs, Pure 1-Line Swap) | No-SADL | Official SADL | SP-SDL-Rev (`v3.1`) | **SP-SDL (`v3.3`)** | Key Gain |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CIFAR-10 LN** (Rep. A, 3 seeds) | `78.84 ± 0.18%` | `79.34 ± 0.17%` *(33.9)* | `79.57 ± 0.13%` *(51.2)* | **`79.72 ± 0.19%` *(59.1)*** | **`+0.38 pp`, `1.74× RankH`** |
| **CIFAR-10 LN** (Rep. B, paired H200) | — | `79.38%` | `80.06%` | **`80.08%`** *(+26.5 RankH)* | **`+0.70 pp`, `110.6%` speed** |
| **CIFAR-10 BN** (Rep. A, 3 seeds) | `80.70 ± 0.25%` | **`81.38 ± 0.07%`** *(81.9)* | `80.75 ± 0.18%` *(58.1)* | `81.29 ± 0.07%` *(79.0)* | **`+20.9 RankH` vs. `v3.1`** |
| **CIFAR-10 BN** (Rep. B, 3 seeds) | — | **`81.57%`** *(81.3)* | `80.84%` *(57.2)* | `81.53%` *(78.0, 3/3 > `v3.1`)* | **`107.9%` speed** |
| **Imagenette-96 LN** (3 seeds) | `73.07 ± 0.29%` | `75.11 ± 0.44%` | `74.88 ± 0.08%` | **`75.20 ± 0.08%`** | **Wins + `5.2×` lower std** |
| **Imagenette-96 BN** (3 seeds) | `75.86 ± 0.21%` | **`77.13 ± 0.38%`** | `76.93 ± 0.38%` | `76.66 ± 0.10%` | Honest `-0.47 pp`, `3.7×` lower std |

*(Italics indicate encoder effective rank `RankH`.)*

---

## 5. L4 · Clean-Room 3D `LIBERO-40` Dual-Node Study (1,200 Strict Episodes)

| Metric (40 Tasks × 3 Held-Out Initial States = 120 Strict Ep) | Official SADL | SP-SDL-Rev (`v3.1`) | **SP-SDL (`v3.3`)** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Rep. A · High-Freq $R=2$** (strict / 120) | `63 (52.50%)` | `64 (53.33%)` | **`67 (55.83%)`** | `+3.33 pp` *(paired $p=0.704$)* |
| **Rep. B · High-Freq $R=2$** (strict / 120) | `55 (45.83%)` | — | **`57 (47.50%)`** | `+1.67 pp` *(paired $p=0.907$)* |
| **Rep. A · Chunked $R=5$** (strict / 120) | **`63 (52.50%)`** | `50 (41.67%)` | `56 (46.67%)` | Honest $R=5$ gap *(paired $p=0.291$)* |
| **Rep. B · Chunked $R=5$** (strict / 120) | **`57 (47.50%)`** | — | `52 (43.33%)` | Honest $R=5$ gap *(paired $p=0.598$)* |
| **180-Pair Latent Direction Reversal** (Rep. A / Rep. B) | `91.7% / 92.8%` | `93.9%` / — | **`94.5% / 96.7%`** | SP-SDL #1 on 2/2 (`open_close` `100%`) |
| **180-Pair Motor-Head Action Reversal** (Rep. A / Rep. B) | `37.8% / 36.7%` | **`43.9%`** / — | `28.3% / 40.0%` | Shared L4 motor-head bottleneck |
| **Zero-Shot Unseen-Adverb Speed Ratio** (Rep. A / Rep. B) | `1.76× / 1.62×` | `1.70×` / — | **`1.96× / 1.67×`** | SP-SDL #1 on 2/2 |
| **Shared 25.03M Policy Latency** (FP32 $\to$ Compile BF16) | `3.073 → 0.842 ms` | `3.073 → 0.842 ms` | **`3.073 → 0.842 ms`** | `1,187 Hz` ($p_{95}=0.850$ ms; training-only reg.) |

---

## 6. Complete Honest Limitations & Negative Results

1. **Supervised policy heads near BN saturation (`INTACT 4T-BN`)**: Official SADL keeps a `+2.08 pp` edge (`95.08%` vs. `93.00%`, consistent with `-0.47 pp` on `Imagenette-96 BN`), while SP-SDL trains `+5.9%` faster and strongly wins pure world-model planning (`LeWM CEM +16.33 pp`).
2. **Unnormalized LN predictors (`pred_proj_norm=none`)**: `TwoRoom-LN` (`48.0%` vs. `27.7%`) and 4-task `LeWM-LN PushT` (`9.33%`, though `TwoRoom 93.3%`, `Cube 58.7%`, `Reacher 44.3%`) remain open boundaries when predictors have no normalization.
3. **Single training seed on 4-task DDP**: `LeWM`/`INTACT` 4-task runs use official default `seed=3072` (1,200 eval episodes/arm); multi-seed sweeps (`3073/3074`) are queued for camera-ready release.
4. **LIBERO-40 L1 plateau, paired $p$-values & falsified heads**: Pure L1 regularizers plateau at `43%–60%` on 20-shot LIBERO-40; individual 120-episode differences do not reach $p < 0.05$; hard odd-symmetric (`0–2.5%`) and trust-region decomposed (`7.5%–15.0%`) motor heads failed closed-loop validation and were rolled back.
5. **LIBERO legacy loader audit disclosure**: Auditing our legacy LIBERO loader revealed `458,142 / 3,072,000` (`14.9%`) adjacent transitions included current action in `prev_action`. Official SADL and every SP-SDL variant within each study shared the exact same loader and batch stream (preserving A/B fairness); clean-slate absolute SR after patching this boundary index is flagged for future retraining.
