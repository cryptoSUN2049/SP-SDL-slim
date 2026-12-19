# SP-SDL: 1줄 코드로 SADL을 능가하는 고속 업그레이드 + 미공개 3D 로봇 팔(LIBERO-40) 완전 재현 오픈소스

<p align="center">
  <a href="paper/SP-SDL_preprint.pdf"><img src="https://img.shields.io/badge/Preprint-20%20Pages%20PDF-b31b1b.svg" alt="프리프린트 PDF"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="Apache 2.0"></a>
  <a href="tests/"><img src="https://img.shields.io/badge/Tests-FP64%20Gradcheck%20Pass-059669.svg" alt="테스트 통과"></a>
  <a href="https://orcid.org/0009-0005-8905-9723"><img src="https://img.shields.io/badge/Author-Yipeng%20Cheng%20(ORCID)-a6ce39.svg" alt="ORCID"></a>
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.zh-CN.md">简体中文</a> ·
  <a href="README.ja.md">日本語</a> ·
  <b>한국어</b> ·
  <a href="README.fr.md">Français</a> ·
  <a href="README.de.md">Deutsch</a>
</p>

> **2대 핵심 성과** — **① 더 우수하고 빠른 알고리즘**: 공식 **SADL**([arXiv:2611.21596](https://arxiv.org/abs/2611.21596))은 LayerNorm 및 고차원 소배치($N \le d_H + d_Z$)에서 붕괴하지만, **SP-SDL**은 **1줄 코드·추가 파라미터 0개·`105.9%–110.6%` 더 빠른 학습**으로 무수정 `zju3dv/SADL`을 능가합니다(4태스크 플래닝 **`+16.33 pp`**, PushT-LN **`5.08×`**, 고차원 **`+2.17 R²`**). **② 미공개 3D 로봇 팔 완전 재현 오픈소스**: SADL이 공개하지 않은 **3D 언어 조건부 `LIBERO-40` 로봇 조작 월드 모델 및 폐루프 검증 결과**를 최초로 완전 클린룸 공개합니다($R=2$ **`55.83%`**, 반의어 반전 **`96.7%`**, 속도 조절 **`1.96×`**, 추론 **`0.842 ms / 1,187 Hz`**).

---

## 1줄 적용 & 3초 CPU 즉시 재현

```bash
git clone https://github.com/cryptoSUN2049/SP-SDL-slim.git && cd SP-SDL-slim
pip install -e ".[dev]"

# CPU에서 약 3초 만에 고차원 붕괴 해결(-1.20 -> +0.97 R²) 및 FP64 정리(< 1e-16) 재현
python3 scripts/reproduce_g1_60s.py
```

```python
# PyTorch 1줄 교체 (추가 파라미터 0개, CUDA 동기화 0회)
from platonic_jepa._sadl.module import SIGReg
from spsdl import SPSDL

reg = SPSDL(output_regularizer=SIGReg(knots=17, num_proj=1024), output_weight=0.015, bridge_weight=0.01)
loss = reg(H, Z)["loss"]
```

```python
# 공식 zju3dv/SADL 코드 무수정 1줄 플러그인
from scripts.spsdl_v33_upstream_plugin import patch_upstream_sadl_candidate
patch_upstream_sadl_candidate("sadl.regularizers", variant="spsdl_v33")
```

---

## 핵심 벤치마크 한눈에 보기

| 벤치마크 | 공식 SADL | **SP-SDL (`v3.3`)** | 핵심 성과 |
| :--- | :---: | :---: | :--- |
| **고차원 소배치** ($128\times 96$, 24 시드) | `-1.1959 R²` | **`+0.9692 R²`** | **`+2.17 R²`** (6/6 전 구간 승리) |
| **공식 `LeWM 4T-BN`** (4×H200, 1,200 ep, 무수정) | `59.50%` | **`75.83%`** | **`+16.33 pp`** (+196승, $p<10^{-15}$) |
| **공식 `PushT-LN`** (300 ep, 무수정) | `13.00%` | **`66.00%` / `60.33%`** | **`5.08×` / `4.64×` 복구** (`v3.1` / `v3.3`) |
| **공식 `PushT-BN`** (300 ep, 무수정) | `81.33%` | **`86.00%`** | **`+4.67 pp`** (3/3 시드, 표준편차 절반) |
| **비전 `CIFAR-10 LN` & 속도** (100 ep, 1줄 교체) | `79.38%` (`100%`) | **`80.08%` (`110.6%`)** | **`+0.70 pp`, `1.74× RankH`, `+10.6%` 빠름** |
| **미공개 3D `LIBERO-40`** (25.03M, 오픈소스) | *미공개* | **`55.83%` $R=2$ · `96.7%` 반전** | **클린룸 공개 · `1.96×` 속도 · `0.842 ms`** |

---

## 1. SADL이 붕괴하는 이유와 단 한 번의 수학적 반전

현대 Transformer 배치($N \le d_H + d_Z$)에서 공식 SADL의 표본 내 릿지 CCA는 판별력 `0.0000`으로 포화되어 **`-1.1959 R²`**로 무너지며, LayerNorm 평균 이동과 $100\times$ 이상치 채널은 유효 용량을 **`-92.4%`** 감소시킵니다. **SP-SDL**은 교차적합 방향을 인과 순방향 **$H \to \operatorname{sg}(Z)$**로 전환하고 분리된 상수 분모 $\operatorname{ld}(Z_w)$, LN 수요 보정, 무분기 `cholesky_ex`를 결합하여 **추가 파라미터 0개** 및 FP64 오차 $\le 1.87\times 10^{-16}$으로 붕괴와 BN 랭크 천장을 동시에 제거합니다.

![고차원 소배치 붕괴 vs SP-SDL](paper/figures/fig2_highdim_collapse.png)

---

## 2. 공식 `zju3dv/SADL` 제어 홈그라운드 압도 (코드 무수정)

원본 `zju3dv/SADL@dc19e236`을 단 한 줄도 수정하지 않고 전체 260 GB 4태스크 데이터셋(`PushT` / `Cube` / `Reacher` / `TwoRoom`)에서 평가:
- **4태스크 `LeWM` CEM 플래닝**: **`75.83%`** vs 공식 `59.50%` (**`+16.33 pp`**, PushT `71.3%` vs `55.0%`, Reacher `79.7%` vs `30.3%`).
- **단일 태스크 돌파**: **`PushT-LN`** **`13.0% → 66.0% / 60.3%` (`5.08× / 4.64×`)**, **`PushT-BN`** **`81.3% → 86.0%` (`+4.67 pp`)**, **`TwoRoom-BN`** **`100.0%` (`300/300`)**.
- **비전 & 학습 속도**: `CIFAR-10 LN` (`1.74× RankH`)과 `Imagenette-96 LN` (표준편차 `5.2×` 감소) 모두 승리하며 H200에서 공식 대비 **`105.9%–110.6%` 빠르게** 학습합니다.

![공식 zju3dv/SADL 제어 벤치마크 결과](paper/figures/fig3_control_4task.png)

---

## 3. 미공개 3D `LIBERO-40` 로봇 조작 클린룸 오픈소스 공개

`zju3dv/SADL`이 공개하지 않은 언어 조건부 3D `LIBERO-40` 로봇 조작 파이프라인을 **25.03M** 듀얼 카메라 JEPA 월드 모델(`src/platonic_jepa/embodied/`)로 완전 오픈소스화했습니다:
- **폐루프 제어 & 창발 프로브**: 듀얼 노드 $R=2$ **`55.83%` vs `52.50%`** (`+3.33 pp`), 180쌍 반의어 잠재 방향 반전 **`94.5%–96.7%`** (공식 `91.7%–92.8%`), 미학습 부사 제로샷 속도 조절 **`1.96×`** (공식 `1.76×`).
- **서브밀리초 무탐색 추론**: 공유 25.03M 정책을 `torch.compile(reduce-overhead)` CUDA Graphs + BF16으로 **`0.842 ms` (`1,187 Hz`, `3.65×` 가속)** — SP-SDL은 학습 시에만 적용되어 추론 오버헤드 0.

![클린룸 3D LIBERO-40 평가 결과](paper/figures/fig5_libero40_comprehensive.png)

---

## 한계, 전체 벤치마크 및 검증

- **정직한 적용 범위**: BN 포화 근방 지도 헤드(`INTACT 4T-BN`: `95.08%` vs `93.00%`, SP-SDL은 `+5.9%` 빠름)와 비정규화 LN 예측기(`TwoRoom-LN`)에서는 공식이 우위입니다. LIBERO-40 $R=5$(`52.5%` vs `46.7%`, 대응 $p>0.05$) 및 레거시 로더 감사(전 비교군 공통 `14.9%` 인접 전이)도 투명하게 공개합니다.
- **전체 상세 데이터**: [**`docs/BENCHMARKS.md`**](docs/BENCHMARKS.md) (5대 결함 분석표, L1–L4 전체 표 및 그림)와 [**20페이지 프리프린트 PDF**](paper/SP-SDL_preprint.pdf)를 참고하세요.
- **로컬 검증**: `python3 scripts/verify_integrity.py && pytest -q`

```text
SP-SDL-slim/
├── src/spsdl/                       # 1줄 공개 API (SPSDL, SPSDLRev, OfficialSADL)
├── src/platonic_jepa/               # SP-SDL v3.3 핵심, 동결 v3.1 참조, 25.03M LIBERO-40 모델
├── scripts/                         # 3초 CPU 재현, 무수정 공식 플러그인, L1–L4 벤치마크
├── docs/BENCHMARKS.md               # L1–L4 전체 표, 5대 결함 증명표 및 한계 공개
├── paper/                           # 20페이지 프리프린트 PDF 및 300-DPI 그림
└── receipts/                        # FREEZE-v3.1 SHA-256 잠금 및 BENCHMARK_SUMMARY.json
```

## 인용

```bibtex
@article{cheng2026spsdl,
  title   = {SP-SDL: Cross-Fitted Forward Spectral Supply-Demand Regularization for High-Dimensional and LayerNorm World Models},
  author  = {Cheng, Yipeng},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/cryptoSUN2049/SP-SDL-slim}
}
```
