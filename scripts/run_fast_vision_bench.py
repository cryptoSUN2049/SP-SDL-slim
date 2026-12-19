"""Ultra-fast GPU-resident + BF16 AMP Visual SSL Benchmark (SADL Table 38 vs SP-SDL v2.3).

Eliminates CPU DataLoader worker IPC completely by preloading uint8 [N, C, H, W] tensors into GPU
VRAM (or pinned CPU memory when exceeding `--vram-budget-mb`) and executing 100% vectorized,
zero-host-sync augmentations directly on device via `F.grid_sample` + batched tensor ops.

Datasets:
  - cifar10    : torchvision CIFAR-10 (32x32, 10 classes)
  - imagenette : ImageFolder train/val directory (10 classes)
  - galaxy10   : HDF5 (.h5/.hdf5), .npz, or ImageFolder (10 classes)
  - synthetic  : Pure-PyTorch multi-class uint8 scenes for fast local smoke tests

Arms (strict 1-line regularizer swap, identical init/aug/batch/optimizer/LR/seeds):
  - baseline       : SIGReg only (D-only)
  - sadl_raw_views : OfficialSADL on raw augmented views
  - spsdl_v23      : SP-SDL v2.3 (ln_demand_corr=True, pred_horizon=2)
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Ensure src/ is importable when executed directly as `python scripts/run_fast_vision_bench.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from platonic_jepa._sadl.module import SIGReg
from platonic_jepa.losses.sadl import OfficialSADL, rankme_effective_rank, var_energy_ratio
from platonic_jepa.losses.spsdl import SPSDLRegularizer
from platonic_jepa.losses.spsdl_candidates import build_spsdl_candidate

_CANDIDATE_PURE_ARMS: frozenset[str] = frozenset({"spsdl_v31_perf", "spsdl_v33"})

_SPSDL_V23_OPTIONAL_KWARGS: frozenset[str] = frozenset(
    {"differentiable_transmission", "ln_demand_corr", "pred_horizon"}
)
_DATASET_DEFAULTS: dict[str, dict[str, Any]] = {
    "cifar10": {
        "img_size": 32,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
    "imagenette": {
        "img_size": 128,
        "mean": (0.4850, 0.4560, 0.4060),
        "std": (0.2290, 0.2240, 0.2250),
    },
    "galaxy10": {
        "img_size": 64,
        "mean": (0.4850, 0.4560, 0.4060),
        "std": (0.2290, 0.2240, 0.2250),
    },
    "synthetic": {
        "img_size": 32,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
}
_SUMMARY_METRICS: tuple[str, ...] = (
    "acc_h",
    "acc_z",
    "rank_h",
    "rank_z",
    "f_h",
    "f_z",
    "gate_p_act",
    "avg_imgs_per_sec",
)
_DELTA_METRICS: tuple[str, ...] = ("acc_h", "acc_z", "rank_h", "rank_z", "f_h", "gate_p_act")


# ---------------------------------------------------------------------------
# Vectorized zero-sync GPU/CPU augmentations (ZERO per-sample Python loops)
# ---------------------------------------------------------------------------


def batched_random_resized_crop(
    x: Tensor,
    out_size: tuple[int, int] | None = None,
    *,
    scale: tuple[float, float] = (0.2, 1.0),
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    generator: torch.Generator | None = None,
) -> Tensor:
    """Zero-sync batched random resized/shifted crop via `F.affine_grid` + `F.grid_sample`."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D [B, C, H, W] tensor, got {tuple(x.shape)}")
    b, c, h, w = x.shape
    out_h, out_w = (h, w) if out_size is None else out_size
    dev = x.device
    dtype = x.dtype

    area = torch.empty(b, device=dev, dtype=dtype).uniform_(scale[0], scale[1], generator=generator)
    log_ratio = torch.empty(b, device=dev, dtype=dtype).uniform_(
        math.log(ratio[0]), math.log(ratio[1]), generator=generator
    )
    aspect = log_ratio.exp()
    crop_w = torch.sqrt(area * aspect).clamp(min=0.05, max=1.0)
    crop_h = torch.sqrt(area / aspect).clamp(min=0.05, max=1.0)

    max_tx = (1.0 - crop_w).clamp_min(0.0)
    max_ty = (1.0 - crop_h).clamp_min(0.0)
    tx = (torch.rand(b, device=dev, dtype=dtype, generator=generator) * 2.0 - 1.0) * max_tx
    ty = (torch.rand(b, device=dev, dtype=dtype, generator=generator) * 2.0 - 1.0) * max_ty

    theta = torch.zeros(b, 2, 3, device=dev, dtype=dtype)
    theta[:, 0, 0] = crop_w
    theta[:, 1, 1] = crop_h
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, size=(b, c, out_h, out_w), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)


def batched_horizontal_flip(
    x: Tensor,
    *,
    p: float = 0.5,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Zero-sync batched random horizontal flip."""
    mask = torch.rand(x.size(0), 1, 1, 1, device=x.device, generator=generator) < p
    return torch.where(mask, x.flip(-1), x)


def batched_color_jitter(
    x: Tensor,
    *,
    brightness: float = 0.4,
    contrast: float = 0.4,
    saturation: float = 0.4,
    hue: float = 0.1,
    p: float = 0.8,
    generator: torch.Generator | None = None,
    _hue_basis: tuple[Tensor, Tensor, Tensor] | None = None,
) -> Tensor:
    """Zero-sync batched brightness/contrast/saturation/hue jitter on RGB `[B, 3, H, W]` in `[0, 1]`."""
    b = x.size(0)
    dev = x.device
    dtype = x.dtype
    apply_mask = torch.rand(b, 1, 1, 1, device=dev, generator=generator) < p
    xj = x

    if brightness > 0.0:
        b_f = torch.empty(b, 1, 1, 1, device=dev, dtype=dtype).uniform_(
            max(0.0, 1.0 - brightness), 1.0 + brightness, generator=generator
        )
        xj = (xj * b_f).clamp(0.0, 1.0)

    if contrast > 0.0:
        c_f = torch.empty(b, 1, 1, 1, device=dev, dtype=dtype).uniform_(
            max(0.0, 1.0 - contrast), 1.0 + contrast, generator=generator
        )
        luma = (0.2989 * xj[:, 0:1] + 0.5870 * xj[:, 1:2] + 0.1140 * xj[:, 2:3]).mean(
            dim=(-2, -1), keepdim=True
        )
        xj = (xj * c_f + luma * (1.0 - c_f)).clamp(0.0, 1.0)

    if saturation > 0.0:
        s_f = torch.empty(b, 1, 1, 1, device=dev, dtype=dtype).uniform_(
            max(0.0, 1.0 - saturation), 1.0 + saturation, generator=generator
        )
        gray = 0.2989 * xj[:, 0:1] + 0.5870 * xj[:, 1:2] + 0.1140 * xj[:, 2:3]
        xj = (xj * s_f + gray * (1.0 - s_f)).clamp(0.0, 1.0)

    if hue > 0.0:
        # Exact branchless Rodrigues rotation around RGB luminance axis (1, 1, 1) / sqrt(3)
        angle = torch.empty(b, device=dev, dtype=dtype).uniform_(-hue, hue, generator=generator) * (
            2.0 * math.pi
        )
        cos_a = angle.cos()[:, None, None]
        sin_a = angle.sin()[:, None, None]
        if _hue_basis is not None:
            eye, u_outer, k_skew = _hue_basis
        else:
            eye = torch.eye(3, device=dev, dtype=dtype).unsqueeze(0)
            u_outer = torch.full((1, 3, 3), 1.0 / 3.0, device=dev, dtype=dtype)
            k_skew = (
                torch.tensor(
                    [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]],
                    device=dev,
                    dtype=dtype,
                ).unsqueeze(0)
                / math.sqrt(3.0)
            )
        rot = cos_a * eye + sin_a * k_skew + (1.0 - cos_a) * u_outer
        xj = torch.einsum("bij,bjhw->bihw", rot, xj).clamp(0.0, 1.0)

    return torch.where(apply_mask, xj, x)


def batched_grayscale(
    x: Tensor,
    *,
    p: float = 0.2,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Zero-sync batched random grayscale conversion."""
    g_mask = torch.rand(x.size(0), 1, 1, 1, device=x.device, generator=generator) < p
    gray = (0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]).expand_as(x)
    return torch.where(g_mask, gray, x)


class VectorizedSSLAugment(nn.Module):
    """Zero-sync vectorized SSL augmentation pipeline operating on uint8 or float32 `[B, 3, H, W]`."""

    def __init__(
        self,
        *,
        out_size: tuple[int, int] | None = None,
        mean: Sequence[float] = (0.4914, 0.4822, 0.4465),
        std: Sequence[float] = (0.2470, 0.2435, 0.2616),
        crop_scale: tuple[float, float] = (0.2, 1.0),
        crop_ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        hflip_p: float = 0.5,
        color_jitter_p: float = 0.8,
        brightness: float = 0.4,
        contrast: float = 0.4,
        saturation: float = 0.4,
        hue: float = 0.1,
        gray_p: float = 0.2,
    ) -> None:
        super().__init__()
        self.out_size = out_size
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.hflip_p = float(hflip_p)
        self.color_jitter_p = float(color_jitter_p)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        self.gray_p = float(gray_p)
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("_hue_eye", torch.eye(3, dtype=torch.float32).unsqueeze(0), persistent=False)
        self.register_buffer(
            "_hue_outer", torch.full((1, 3, 3), 1.0 / 3.0, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "_hue_skew",
            torch.tensor(
                [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], dtype=torch.float32
            ).unsqueeze(0)
            / math.sqrt(3.0),
            persistent=False,
        )

    def _to_unit_float(self, x: Tensor) -> Tensor:
        if x.dtype == torch.uint8:
            return x.to(dtype=torch.float32).mul_(1.0 / 255.0)
        return x.to(dtype=torch.float32)

    def normalize(self, x: Tensor) -> Tensor:
        xf = self._to_unit_float(x)
        if self.out_size is not None and (xf.shape[-2], xf.shape[-1]) != self.out_size:
            xf = F.interpolate(xf, size=self.out_size, mode="bilinear", align_corners=False)
        return (xf - self.mean) / self.std

    def forward(self, x: Tensor, *, generator: torch.Generator | None = None) -> Tensor:
        xf = self._to_unit_float(x)
        xf = batched_random_resized_crop(
            xf,
            out_size=self.out_size,
            scale=self.crop_scale,
            ratio=self.crop_ratio,
            generator=generator,
        )
        xf = batched_horizontal_flip(xf, p=self.hflip_p, generator=generator)
        xf = batched_color_jitter(
            xf,
            brightness=self.brightness,
            contrast=self.contrast,
            saturation=self.saturation,
            hue=self.hue,
            p=self.color_jitter_p,
            generator=generator,
            _hue_basis=(self._hue_eye, self._hue_outer, self._hue_skew),
        )
        xf = batched_grayscale(xf, p=self.gray_p, generator=generator)
        return (xf - self.mean) / self.std

    def two_views(self, x: Tensor, *, generator: torch.Generator | None = None) -> tuple[Tensor, Tensor]:
        return self.forward(x, generator=generator), self.forward(x, generator=generator)


# ---------------------------------------------------------------------------
# GPU-resident / pinned-CPU uint8 Tensor Bank + Dataset Loaders
# ---------------------------------------------------------------------------


class TensorImageBank:
    """Holds uint8 `[N, 3, H, W]` images directly in GPU VRAM or pinned CPU memory."""

    def __init__(
        self,
        images_u8: Tensor,
        labels: Tensor,
        *,
        device: torch.device,
        resident: str,
    ) -> None:
        if images_u8.dtype != torch.uint8 or images_u8.ndim != 4:
            raise ValueError(
                f"TensorImageBank expects uint8 [N, C, H, W], got {images_u8.dtype} {tuple(images_u8.shape)}"
            )
        if labels.ndim != 1 or labels.size(0) != images_u8.size(0):
            raise ValueError(f"Label shape {tuple(labels.shape)} does not match N={images_u8.size(0)}")
        self.images = images_u8
        self.labels = labels.to(dtype=torch.long)
        self.device = device
        self.resident = resident

    @property
    def num_samples(self) -> int:
        return int(self.images.size(0))

    @property
    def nbytes(self) -> int:
        return int(self.images.numel() * self.images.element_size())

    def get_batch(self, indices: Tensor) -> tuple[Tensor, Tensor]:
        if self.resident == "gpu_vram":
            return self.images.index_select(0, indices), self.labels.index_select(0, indices)
        imgs = self.images.index_select(0, indices)
        lbls = self.labels.index_select(0, indices)
        if self.device.type == "cuda":
            return imgs.to(self.device, non_blocking=True), lbls.to(self.device, non_blocking=True)
        return imgs, lbls


def _place_banks(
    x_tr: Tensor,
    y_tr: Tensor,
    x_te: Tensor,
    y_te: Tensor,
    *,
    device: torch.device,
    vram_budget_mb: float,
) -> tuple[TensorImageBank, TensorImageBank, str]:
    total_bytes = x_tr.numel() + x_te.numel()
    budget_bytes = int(vram_budget_mb * 1024 * 1024)
    if device.type == "cuda":
        if total_bytes <= budget_bytes:
            resident = "gpu_vram"
            x_tr_p, y_tr_p = x_tr.to(device), y_tr.to(device)
            x_te_p, y_te_p = x_te.to(device), y_te.to(device)
        else:
            resident = "pinned_cpu"
            x_tr_p, y_tr_p = x_tr.pin_memory(), y_tr.pin_memory()
            x_te_p, y_te_p = x_te.pin_memory(), y_te.pin_memory()
    else:
        resident = "cpu"
        x_tr_p, y_tr_p = x_tr, y_tr
        x_te_p, y_te_p = x_te, y_te

    return (
        TensorImageBank(x_tr_p, y_tr_p, device=device, resident=resident),
        TensorImageBank(x_te_p, y_te_p, device=device, resident=resident),
        resident,
    )


def _resize_u8_nchw(images_u8: Tensor, img_size: int, chunk_size: int = 1024) -> Tensor:
    if images_u8.shape[-2] == img_size and images_u8.shape[-1] == img_size:
        return images_u8.contiguous()
    chunks: list[Tensor] = []
    for start in range(0, images_u8.size(0), chunk_size):
        batch = images_u8[start : start + chunk_size].to(dtype=torch.float32)
        resized = F.interpolate(batch, size=(img_size, img_size), mode="bilinear", align_corners=False)
        chunks.append(resized.round().clamp(0.0, 255.0).to(dtype=torch.uint8))
    return torch.cat(chunks, dim=0).contiguous()


def _to_u8_nchw(arr: np.ndarray) -> Tensor:
    if arr.ndim == 3:
        # Grayscale [N, H, W] -> repeat 3 channels
        arr = np.repeat(arr[:, None, :, :], 3, axis=1)
    elif arr.ndim == 4:
        if arr.shape[1] in (1, 3):
            if arr.shape[1] == 1:
                arr = np.repeat(arr, 3, axis=1)
        elif arr.shape[-1] in (1, 3):
            arr = np.transpose(arr, (0, 3, 1, 2))
            if arr.shape[1] == 1:
                arr = np.repeat(arr, 3, axis=1)
        else:
            raise ValueError(f"Ambiguous 4D image tensor shape: {arr.shape}")
    else:
        raise ValueError(f"Expected 3D or 4D image array, got shape {arr.shape}")

    if arr.dtype != np.uint8:
        max_val = float(arr.max()) if arr.size > 0 else 1.0
        scale = 255.0 if max_val <= 1.0 + 1e-4 else 1.0
        arr = np.clip(np.rint(arr.astype(np.float32) * scale), 0.0, 255.0).astype(np.uint8)
    return torch.from_numpy(np.ascontiguousarray(arr))


def _stratified_split_indices(labels: np.ndarray, test_ratio: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx: list[np.ndarray] = []
    te_idx: list[np.ndarray] = []
    for cls in np.unique(labels):
        cls_pos = np.flatnonzero(labels == cls)
        rng.shuffle(cls_pos)
        n_te = max(1, round(len(cls_pos) * test_ratio)) if len(cls_pos) > 1 else 0
        te_idx.append(cls_pos[:n_te])
        tr_idx.append(cls_pos[n_te:])
    train_indices = np.concatenate(tr_idx)
    test_indices = np.concatenate(te_idx)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


def _load_imagefolder_u8(folder: Path, img_size: int) -> tuple[Tensor, Tensor, int]:
    """Load an ImageFolder directory directly into uint8 `[N, 3, img_size, img_size]`."""
    from PIL import Image

    class_dirs = sorted([d for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".")])
    if not class_dirs:
        raise FileNotFoundError(f"No class subdirectories found under {folder}")

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths_labels: list[tuple[Path, int]] = []
    for cls_idx, cls_dir in enumerate(class_dirs):
        for img_path in sorted(cls_dir.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in exts:
                paths_labels.append((img_path, cls_idx))
    if not paths_labels:
        raise FileNotFoundError(f"No image files found under {folder}")

    n = len(paths_labels)
    buf = np.empty((n, 3, img_size, img_size), dtype=np.uint8)
    labels = np.empty((n,), dtype=np.int64)
    resample = getattr(Image, "Resampling", Image).BILINEAR
    for idx, (img_path, cls_idx) in enumerate(paths_labels):
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if rgb.size != (img_size, img_size):
                rgb = rgb.resize((img_size, img_size), resample=resample)
            arr = np.asarray(rgb, dtype=np.uint8)
            buf[idx] = np.transpose(arr, (2, 0, 1))
        labels[idx] = cls_idx
    return torch.from_numpy(buf), torch.from_numpy(labels), len(class_dirs)


def generate_synthetic_image_dataset(
    *,
    n_train: int = 256,
    n_test: int = 128,
    n_classes: int = 10,
    img_size: int = 32,
    seed: int = 0,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    """Generate structured multi-class uint8 RGB images `[N, 3, H, W]` with zero external deps."""
    gen = torch.Generator().manual_seed(seed)
    # Build smooth spatial frequency basis so class templates survive random crops & flips
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, img_size),
        torch.linspace(-1.0, 1.0, img_size),
        indexing="ij",
    )
    freqs = torch.stack(
        [
            torch.ones_like(xx),
            torch.sin(math.pi * xx),
            torch.cos(math.pi * yy),
            torch.sin(math.pi * (xx + yy)),
            torch.cos(math.pi * (xx - yy)),
            torch.sin(2.0 * math.pi * xx) * torch.cos(2.0 * math.pi * yy),
        ],
        dim=0,
    )  # [6, H, W]
    # Class templates [C_cls, 3, 6]
    proto = torch.randn(n_classes, 3, freqs.size(0), generator=gen) * 0.45

    def _sample(n: int) -> tuple[Tensor, Tensor]:
        labels = torch.randint(0, n_classes, (n,), generator=gen, dtype=torch.long)
        coeffs = proto[labels] + 0.18 * torch.randn(n, 3, freqs.size(0), generator=gen)
        imgs = torch.einsum("nck,khw->nchw", coeffs, freqs)
        imgs = imgs + 0.12 * torch.randn(n, 3, img_size, img_size, generator=gen)
        imgs = torch.sigmoid(imgs)
        imgs_u8 = (imgs * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8).contiguous()
        return imgs_u8, labels

    x_tr, y_tr = _sample(n_train)
    x_te, y_te = _sample(n_test)
    return x_tr, y_tr, x_te, y_te, n_classes


def load_dataset_tensors(
    dataset: str,
    data_dir: Path,
    *,
    img_size: int | None = None,
    synthetic_train: int = 256,
    synthetic_test: int = 128,
    synthetic_classes: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Load dataset into uint8 `[N, 3, H, W]` tensors + metadata (zero DataLoader overhead)."""
    if dataset not in _DATASET_DEFAULTS:
        raise ValueError(f"Unknown dataset {dataset!r}; choose from {sorted(_DATASET_DEFAULTS)}")

    defaults = _DATASET_DEFAULTS[dataset]
    target_size = int(defaults["img_size"] if img_size is None else img_size)
    mean = tuple(defaults["mean"])
    std = tuple(defaults["std"])

    if dataset == "synthetic":
        x_tr, y_tr, x_te, y_te, n_classes = generate_synthetic_image_dataset(
            n_train=synthetic_train,
            n_test=synthetic_test,
            n_classes=synthetic_classes,
            img_size=target_size,
            seed=seed,
        )
    elif dataset == "cifar10":
        from torchvision import datasets

        ds_tr = datasets.CIFAR10(str(data_dir), train=True, download=True)
        ds_te = datasets.CIFAR10(str(data_dir), train=False, download=True)
        x_tr = _resize_u8_nchw(_to_u8_nchw(np.asarray(ds_tr.data)), target_size)
        y_tr = torch.tensor(ds_tr.targets, dtype=torch.long)
        x_te = _resize_u8_nchw(_to_u8_nchw(np.asarray(ds_te.data)), target_size)
        y_te = torch.tensor(ds_te.targets, dtype=torch.long)
        n_classes = 10
    elif dataset == "imagenette":
        root = data_dir
        for candidate in (root, root / "imagenette2-320", root / "imagenette2-160", root / "imagenette2"):
            if (candidate / "train").is_dir():
                root = candidate
                break
        train_dir = root / "train"
        val_dir = root / "val" if (root / "val").is_dir() else root / "test"
        if not train_dir.is_dir() or not val_dir.is_dir():
            raise FileNotFoundError(
                f"Imagenette ImageFolder expects train/ and val/ under {data_dir}"
            )
        x_tr, y_tr, n_classes = _load_imagefolder_u8(train_dir, target_size)
        x_te, y_te, _ = _load_imagefolder_u8(val_dir, target_size)
    else:  # galaxy10: supports HDF5 (.h5/.hdf5), .npz, or ImageFolder
        h5_path: Path | None = None
        npz_path: Path | None = None
        if data_dir.is_file():
            if data_dir.suffix.lower() in {".h5", ".hdf5"}:
                h5_path = data_dir
            elif data_dir.suffix.lower() == ".npz":
                npz_path = data_dir
        elif data_dir.is_dir():
            h5_hits = sorted(list(data_dir.glob("*.h5")) + list(data_dir.glob("*.hdf5")))
            npz_hits = sorted(data_dir.glob("*.npz"))
            if h5_hits:
                h5_path = h5_hits[0]
            elif npz_hits:
                npz_path = npz_hits[0]

        if h5_path is not None:
            import h5py

            with h5py.File(h5_path, "r") as handle:
                img_key = "images" if "images" in handle else "x"
                lbl_key = "ans" if "ans" in handle else ("labels" if "labels" in handle else "y")
                images_np = np.asarray(handle[img_key][:])
                labels_np = np.asarray(handle[lbl_key][:], dtype=np.int64).reshape(-1)
            all_x = _resize_u8_nchw(_to_u8_nchw(images_np), target_size)
            tr_idx, te_idx = _stratified_split_indices(labels_np, test_ratio=0.2, seed=0)
            x_tr, y_tr = all_x[tr_idx].contiguous(), torch.from_numpy(labels_np[tr_idx])
            x_te, y_te = all_x[te_idx].contiguous(), torch.from_numpy(labels_np[te_idx])
            n_classes = int(labels_np.max()) + 1
        elif npz_path is not None:
            with np.load(npz_path) as data:
                keys = set(data.files)
                if {"x_train", "y_train", "x_test", "y_test"}.issubset(keys):
                    x_tr = _resize_u8_nchw(_to_u8_nchw(data["x_train"]), target_size)
                    y_tr = torch.from_numpy(np.asarray(data["y_train"], dtype=np.int64).reshape(-1))
                    x_te = _resize_u8_nchw(_to_u8_nchw(data["x_test"]), target_size)
                    y_te = torch.from_numpy(np.asarray(data["y_test"], dtype=np.int64).reshape(-1))
                    n_classes = int(max(int(y_tr.max().item()), int(y_te.max().item()))) + 1
                else:
                    img_key = "images" if "images" in keys else "x"
                    lbl_key = "ans" if "ans" in keys else ("labels" if "labels" in keys else "y")
                    images_np = np.asarray(data[img_key])
                    labels_np = np.asarray(data[lbl_key], dtype=np.int64).reshape(-1)
                    all_x = _resize_u8_nchw(_to_u8_nchw(images_np), target_size)
                    tr_idx, te_idx = _stratified_split_indices(labels_np, test_ratio=0.2, seed=0)
                    x_tr, y_tr = all_x[tr_idx].contiguous(), torch.from_numpy(labels_np[tr_idx])
                    x_te, y_te = all_x[te_idx].contiguous(), torch.from_numpy(labels_np[te_idx])
                    n_classes = int(labels_np.max()) + 1
        elif data_dir.is_dir():
            if (data_dir / "train").is_dir() and ((data_dir / "val").is_dir() or (data_dir / "test").is_dir()):
                val_dir = data_dir / "val" if (data_dir / "val").is_dir() else data_dir / "test"
                x_tr, y_tr, n_classes = _load_imagefolder_u8(data_dir / "train", target_size)
                x_te, y_te, _ = _load_imagefolder_u8(val_dir, target_size)
            else:
                all_x, all_y, n_classes = _load_imagefolder_u8(data_dir, target_size)
                tr_idx, te_idx = _stratified_split_indices(all_y.numpy(), test_ratio=0.2, seed=0)
                x_tr, y_tr = all_x[tr_idx].contiguous(), all_y[tr_idx].contiguous()
                x_te, y_te = all_x[te_idx].contiguous(), all_y[te_idx].contiguous()
        else:
            raise FileNotFoundError(
                f"Galaxy10 expects a .h5/.hdf5 file, .npz file, or ImageFolder directory at {data_dir}"
            )

    return {
        "x_train": x_tr,
        "y_train": y_tr,
        "x_test": x_te,
        "y_test": y_te,
        "num_classes": n_classes,
        "img_size": target_size,
        "mean": mean,
        "std": std,
    }


# ---------------------------------------------------------------------------
# Pure-PyTorch SADL Table 38 ResNet-18 + 2-layer MLP Projector (BN / LN)
# ---------------------------------------------------------------------------


class _ResNetBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample: nn.Module | None = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class FastResNet18SSL(nn.Module):
    """Exact SADL Table 38 ResNet-18 backbone + 2-layer MLP projector (BN / LN / RMSNorm)."""

    def __init__(
        self,
        *,
        proj_dim: int = 256,
        proj_hidden: int = 2048,
        projector_norm: str = "bn",
        stem_mode: str = "cifar",
        base_width: int = 64,
    ) -> None:
        super().__init__()
        self.in_planes = base_width
        if stem_mode == "cifar":
            conv1 = nn.Conv2d(3, base_width, kernel_size=3, stride=1, padding=1, bias=False)
            maxpool: nn.Module = nn.Identity()
        elif stem_mode == "imagenet":
            conv1 = nn.Conv2d(3, base_width, kernel_size=7, stride=2, padding=3, bias=False)
            maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:
            raise ValueError(f"Unknown stem_mode: {stem_mode!r}")

        bn1 = nn.BatchNorm2d(base_width)
        relu = nn.ReLU(inplace=True)
        layer1 = self._make_layer(base_width, blocks=2, stride=1)
        layer2 = self._make_layer(base_width * 2, blocks=2, stride=2)
        layer3 = self._make_layer(base_width * 4, blocks=2, stride=2)
        layer4 = self._make_layer(base_width * 8, blocks=2, stride=2)

        self.stem = nn.Sequential(conv1, bn1, relu, maxpool, layer1, layer2)
        self.head = nn.Sequential(layer3, layer4, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())

        embed_dim = base_width * 8
        if projector_norm == "bn":
            norm_layer: nn.Module = nn.BatchNorm1d(proj_hidden)
        elif projector_norm == "ln":
            norm_layer = nn.LayerNorm(proj_hidden)
        elif projector_norm == "rmsnorm":
            norm_layer = nn.RMSNorm(proj_hidden)
        else:
            raise ValueError(f"Unknown projector_norm: {projector_norm!r}")

        self.projector = nn.Sequential(
            nn.Linear(embed_dim, proj_hidden, bias=True),
            norm_layer,
            nn.GELU(),
            nn.Linear(proj_hidden, proj_dim, bias=True),
        )
        self._init_weights()

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_ResNetBasicBlock(self.in_planes, planes, stride=stride)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(_ResNetBasicBlock(self.in_planes, planes, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Conv2d):
                nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(mod, nn.BatchNorm2d):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        feat_mid = self.stem(x)
        h_mid = feat_mid.mean(dim=(-2, -1))
        h = self.head(feat_mid)
        z = self.projector(h)
        return h_mid, h, z


# ---------------------------------------------------------------------------
# Strict 1-line Regularizer Swap Factory & Evaluation
# ---------------------------------------------------------------------------


def build_vision_regularizer(
    arm: str,
    *,
    seed: int,
    sigreg_num_proj: int = 1024,
    differentiable_transmission: bool = False,
    ln_demand_corr: bool = True,
    pred_horizon: int = 2,
) -> tuple[nn.Module, dict[str, Any]]:
    """Strict 1-line regularizer factory for baseline | sadl_raw_views | sadl_image_mean | spsdl_v23."""
    if arm == "baseline":
        return OfficialSADL(seed=seed, execution="eager", enabled=False), {}
    if arm in ("sadl_raw_views", "sadl_image_mean"):
        return OfficialSADL(seed=seed, execution="eager", enabled=True), {}
    if arm == "spsdl_v30_pure":
        # 100% single-variable pure loss swap vs OfficialSADL: identical bridge_weight=0.01,
        # pred_weight=0.0, zero extra mid-layers, v3.0 differentiable cross-fitted Z->H transmission + LN demand.
        return (
            SPSDLRegularizer(
                SIGReg(knots=17, num_proj=sigreg_num_proj),
                mode="static_view",
                output_weight=0.015,
                bridge_weight=0.01,
                pred_weight=0.0,
                log_tau=0.003,
                tr_log_tau=0.08,
                use_transmission=True,
                differentiable_transmission=True,
                ln_demand_corr=True,
            ),
            {"differentiable_transmission": True, "ln_demand_corr": True, "pure_loss_swap": True},
        )
    if arm in _CANDIDATE_PURE_ARMS:
        # Isolated SP-SDL candidate arm (v3.1-perf / v3.2-*): identical pure-swap weights to spsdl_v30_pure,
        # never mutating frozen SPSDLRegularizer.
        return (
            build_spsdl_candidate(
                arm,
                SIGReg(knots=17, num_proj=sigreg_num_proj),
                mode="static_view",
                output_weight=0.015,
                bridge_weight=0.01,
                pred_weight=0.0,
                log_tau=0.003,
                tr_log_tau=0.08,
                use_transmission=True,
                differentiable_transmission=True,
                ln_demand_corr=True,
            ),
            {
                "candidate_arm": arm,
                "differentiable_transmission": True,
                "ln_demand_corr": True,
                "pure_loss_swap": True,
            },
        )
    if arm == "spsdl_v23":
        supported = set(inspect.signature(SPSDLRegularizer.__init__).parameters.keys())
        desired: dict[str, Any] = {
            "mode": "static_view",
            "output_weight": 0.015,
            "bridge_weight": 0.015,
            "pred_weight": 0.015,
            "log_tau": 0.003,
            "use_transmission": False,
            "differentiable_transmission": bool(differentiable_transmission),
            "ln_demand_corr": bool(ln_demand_corr),
            "pred_horizon": int(pred_horizon),
        }
        filtered: dict[str, Any] = {}
        v23_active: dict[str, Any] = {}
        for key, val in desired.items():
            if key in supported:
                filtered[key] = val
                if key in _SPSDL_V23_OPTIONAL_KWARGS:
                    v23_active[key] = val
            elif key in _SPSDL_V23_OPTIONAL_KWARGS:
                continue
            else:
                raise TypeError(f"Unexpected SPSDLRegularizer kwarg: {key!r}")
        return SPSDLRegularizer(SIGReg(knots=17, num_proj=sigreg_num_proj), **filtered), v23_active
    raise ValueError(f"Unknown arm: {arm!r}")


@torch.no_grad()
def eval_frozen_linear_probe(
    model: FastResNet18SSL,
    train_bank: TensorImageBank,
    test_bank: TensorImageBank,
    aug: VectorizedSSLAugment,
    *,
    num_classes: int,
    eval_batch_size: int = 512,
    use_bf16: bool = False,
) -> dict[str, float]:
    """Exact held-out ridge linear probe on frozen H & Z + RankMe + f_H + f_Z."""
    model.eval()
    device = train_bank.device

    def _extract(bank: TensorImageBank) -> tuple[Tensor, Tensor, np.ndarray]:
        hs: list[Tensor] = []
        zs: list[Tensor] = []
        ys: list[Tensor] = []
        n = bank.num_samples
        idx_dev = device if bank.resident == "gpu_vram" else torch.device("cpu")
        for start in range(0, n, eval_batch_size):
            end = min(start + eval_batch_size, n)
            idx = torch.arange(start, end, device=idx_dev, dtype=torch.long)
            x_u8, y = bank.get_batch(idx)
            x = aug.normalize(x_u8)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                _, h, z = model(x)
            hs.append(h.float().cpu())
            zs.append(z.float().cpu())
            ys.append(y.cpu())
        return torch.cat(hs, dim=0), torch.cat(zs, dim=0), torch.cat(ys, dim=0).numpy()

    h_tr, z_tr, y_tr = _extract(train_bank)
    h_te, z_te, y_te = _extract(test_bank)

    def _fit_ridge_acc(x1: np.ndarray, x2: np.ndarray) -> float:
        x1_64 = x1.astype(np.float64, copy=False)
        x2_64 = x2.astype(np.float64, copy=False)
        mx = x1_64.mean(axis=0, keepdims=True)
        xc1, xc2 = x1_64 - mx, x2_64 - mx
        y_oh = np.eye(num_classes, dtype=np.float64)[y_tr]
        my = y_oh.mean(axis=0, keepdims=True)
        cov = (xc1.T @ xc1) / max(1, len(xc1))
        lam = 1e-2 * max(float(np.trace(cov) / cov.shape[0]), 1e-6)
        w = np.linalg.solve(cov + lam * np.eye(cov.shape[0]), (xc1.T @ (y_oh - my)) / max(1, len(xc1)))
        preds = np.argmax(xc2 @ w + my, axis=1)
        return float(np.mean(preds == y_te)) * 100.0

    rank_slice = min(2048, h_te.size(0))
    return {
        "acc_h": round(_fit_ridge_acc(h_tr.numpy(), h_te.numpy()), 2),
        "acc_z": round(_fit_ridge_acc(z_tr.numpy(), z_te.numpy()), 2),
        "rank_h": round(float(rankme_effective_rank(h_te[:rank_slice]).item()), 2),
        "rank_z": round(float(rankme_effective_rank(z_te[:rank_slice]).item()), 2),
        "f_h": round(var_energy_ratio(h_te[:rank_slice]), 4),
        "f_z": round(var_energy_ratio(z_te[:rank_slice]), 4),
    }


def aggregate_benchmark_results(runs: list[dict[str, Any]], arms: Sequence[str]) -> dict[str, Any]:
    """Compute per-arm mean +/- std across seeds plus paired deltas vs `sadl_raw_views`."""
    by_arm: dict[str, dict[str, Any]] = {}
    indexed: dict[tuple[str, int], dict[str, Any]] = {}

    for run in runs:
        indexed[(str(run["arm"]), int(run["seed"]))] = run

    for arm in arms:
        arm_runs = [r for r in runs if r["arm"] == arm]
        if not arm_runs:
            continue
        stats: dict[str, Any] = {"n_seeds": len(arm_runs), "seeds": [int(r["seed"]) for r in arm_runs]}
        for metric in _SUMMARY_METRICS:
            vals = [
                float(r["final"][metric])
                if metric in r["final"]
                else float(r.get(metric, 0.0))
                for r in arm_runs
            ]
            stats[metric] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=0)), 4),
            }
        by_arm[arm] = stats

    paired_deltas: dict[str, dict[str, Any]] = {}
    ref_arm = "sadl_raw_views"
    ref_seeds = sorted({int(r["seed"]) for r in runs if r["arm"] == ref_arm})
    if ref_seeds:
        for arm in arms:
            if arm == ref_arm:
                continue
            shared_seeds = [s for s in ref_seeds if (arm, s) in indexed and (ref_arm, s) in indexed]
            if not shared_seeds:
                continue
            delta_entry: dict[str, Any] = {"seeds": shared_seeds}
            for metric in _DELTA_METRICS:
                diffs = [
                    float(indexed[(arm, s)]["final"][metric])
                    - float(indexed[(ref_arm, s)]["final"][metric])
                    for s in shared_seeds
                ]
                delta_entry[metric] = {
                    "per_seed": {str(s): round(d, 4) for s, d in zip(shared_seeds, diffs, strict=True)},
                    "mean": round(float(np.mean(diffs)), 4),
                    "std": round(float(np.std(diffs, ddof=0)), 4),
                }
            paired_deltas[f"{arm}_minus_{ref_arm}"] = delta_entry

    return {
        "by_arm": by_arm,
        "paired_deltas_vs_sadl_raw_views": paired_deltas,
    }


def run_benchmark(
    *,
    dataset: str = "cifar10",
    data_dir: Path = Path("./datasets/cifar10"),
    epochs: int = 100,
    eval_epochs: Sequence[int] = (1, 10, 50, 100),
    batch_size: int = 256,
    eval_batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seeds: Sequence[int] = (0, 42, 3072),
    projector_norm: str = "bn",
    arms: Sequence[str] = ("baseline", "sadl_raw_views", "spsdl_v23"),
    img_size: int | None = None,
    stem_mode: str = "auto",
    proj_hidden: int = 2048,
    proj_dim: int = 256,
    base_width: int = 64,
    bf16: bool | None = None,
    vram_budget_mb: float = 2048.0,
    sigreg_num_proj: int = 1024,
    synthetic_train: int = 256,
    synthetic_test: int = 128,
    out: Path | None = None,
    device: torch.device | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full GPU-resident + BF16 visual SSL benchmark across seeds and arms."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if bf16 is None:
        use_bf16 = bool(dev.type == "cuda" and torch.cuda.is_bf16_supported())
    else:
        use_bf16 = bool(bf16)

    ds_payload = load_dataset_tensors(
        dataset,
        data_dir,
        img_size=img_size,
        synthetic_train=synthetic_train,
        synthetic_test=synthetic_test,
        seed=int(seeds[0]) if seeds else 0,
    )
    resolved_img_size = int(ds_payload["img_size"])
    resolved_stem = ("cifar" if resolved_img_size <= 32 else "imagenet") if stem_mode == "auto" else stem_mode
    num_classes = int(ds_payload["num_classes"])

    train_bank, test_bank, resident_mode = _place_banks(
        ds_payload["x_train"],
        ds_payload["y_train"],
        ds_payload["x_test"],
        ds_payload["y_test"],
        device=dev,
        vram_budget_mb=vram_budget_mb,
    )

    aug = VectorizedSSLAugment(
        out_size=(resolved_img_size, resolved_img_size),
        mean=ds_payload["mean"],
        std=ds_payload["std"],
    ).to(dev)

    eff_batch_size = min(int(batch_size), train_bank.num_samples)
    steps_per_epoch = max(1, train_bank.num_samples // eff_batch_size)
    eval_epoch_set = {int(e) for e in eval_epochs} | {int(epochs)}

    runs: list[dict[str, Any]] = []
    v23_active_record: dict[str, Any] = {}
    results: dict[str, Any] = {
        "protocol": {
            "dataset": dataset,
            "data_dir": str(data_dir),
            "img_size": resolved_img_size,
            "num_classes": num_classes,
            "n_train": train_bank.num_samples,
            "n_test": test_bank.num_samples,
            "stem_mode": resolved_stem,
            "projector_norm": projector_norm,
            "proj_hidden": proj_hidden,
            "proj_dim": proj_dim,
            "base_width": base_width,
            "epochs": epochs,
            "eval_epochs": sorted(eval_epoch_set),
            "batch_size": eff_batch_size,
            "steps_per_epoch": steps_per_epoch,
            "lr": lr,
            "weight_decay": weight_decay,
            "seeds": [int(s) for s in seeds],
            "arms": list(arms),
            "device": str(dev),
            "bf16_enabled": use_bf16,
            "resident_mode": resident_mode,
            "train_bank_mb": round(train_bank.nbytes / (1024 * 1024), 2),
            "vram_budget_mb": vram_budget_mb,
            "sigreg_num_proj": sigreg_num_proj,
            "spsdl_v23_active_kwargs": v23_active_record,
        },
        "runs": runs,
        "summary": {},
    }

    perm_device = dev if resident_mode == "gpu_vram" else torch.device("cpu")

    for seed in seeds:
        seed_i = int(seed)
        torch.manual_seed(seed_i)
        np.random.seed(seed_i)
        init_model = FastResNet18SSL(
            proj_dim=proj_dim,
            proj_hidden=proj_hidden,
            projector_norm=projector_norm,
            stem_mode=resolved_stem,
            base_width=base_width,
        )
        init_state = copy.deepcopy(init_model.state_dict())

        for arm in arms:
            torch.manual_seed(seed_i)
            np.random.seed(seed_i)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(seed_i)

            perm_gen = torch.Generator(device=perm_device).manual_seed(seed_i + 31)
            aug_gen = torch.Generator(device=dev).manual_seed(seed_i + 17)

            model = FastResNet18SSL(
                proj_dim=proj_dim,
                proj_hidden=proj_hidden,
                projector_norm=projector_norm,
                stem_mode=resolved_stem,
                base_width=base_width,
            ).to(dev)
            model.load_state_dict(copy.deepcopy(init_state))

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * steps_per_epoch))

            # Strict 1-line regularizer swap
            reg_mod, v23_active = build_vision_regularizer(
                arm, seed=seed_i, sigreg_num_proj=sigreg_num_proj
            )
            reg_mod = reg_mod.to(dev)
            if v23_active:
                v23_active_record.update(v23_active)

            history: list[dict[str, Any]] = []
            step = 0
            total_train_imgs = 0
            train_time_s = 0.0
            t_run_start = time.perf_counter()

            for ep in range(1, epochs + 1):
                model.train()
                t_ep_start = time.perf_counter()
                perm = torch.randperm(train_bank.num_samples, generator=perm_gen, device=perm_device)
                n_used = steps_per_epoch * eff_batch_size
                batch_indices = perm[:n_used].view(steps_per_epoch, eff_batch_size)

                ep_gate_sum = torch.zeros((), device=dev, dtype=torch.float32)
                for b_idx in range(steps_per_epoch):
                    x_u8, _ = train_bank.get_batch(batch_indices[b_idx])
                    x1, x2 = aug.two_views(x_u8, generator=aug_gen)

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_bf16):
                        h_mid1, h1, z1 = model(x1)
                        _, h2, z2 = model(x2)

                    # Keep invariance loss and regularizers strictly in FP32
                    h1_f, h2_f = h1.float(), h2.float()
                    z1_f, z2_f = z1.float(), z2.float()
                    inv_loss = F.mse_loss(z1_f, z2_f)

                    if arm == "spsdl_v23":
                        reg = reg_mod(
                            torch.stack([h1_f, h2_f], dim=1),
                            torch.stack([z1_f, z2_f], dim=1),
                            h_layers=[h_mid1.float()[:, None, :]],
                        )
                    elif arm == "spsdl_v30_pure" or arm in _CANDIDATE_PURE_ARMS:
                        reg = reg_mod(
                            torch.stack([h1_f, h2_f], dim=1),
                            torch.stack([z1_f, z2_f], dim=1),
                        )
                    elif arm == "sadl_image_mean":
                        reg = reg_mod(0.5 * (h1_f + h2_f), 0.5 * (z1_f + z2_f), step=step)
                    else:
                        reg = reg_mod(
                            torch.stack([h1_f, h2_f], dim=1),
                            torch.stack([z1_f, z2_f], dim=1),
                            step=step,
                        )

                    loss = inv_loss + reg["loss"]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()

                    ep_gate_sum.add_(reg["bridge_active"].detach().float())
                    step += 1

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                ep_s = max(time.perf_counter() - t_ep_start, 1e-6)
                train_time_s += ep_s
                total_train_imgs += n_used
                ep_imgs_per_sec = n_used / ep_s

                if ep in eval_epoch_set:
                    metrics = eval_frozen_linear_probe(
                        model,
                        train_bank,
                        test_bank,
                        aug,
                        num_classes=num_classes,
                        eval_batch_size=eval_batch_size,
                        use_bf16=use_bf16,
                    )
                    metrics["epoch"] = ep
                    metrics["gate_p_act"] = round((float(ep_gate_sum.item()) / steps_per_epoch) * 100.0, 1)
                    metrics["epoch_s"] = round(ep_s, 3)
                    metrics["imgs_per_sec"] = round(ep_imgs_per_sec, 1)
                    metrics["elapsed_s"] = round(time.perf_counter() - t_run_start, 2)
                    history.append(metrics)
                    if verbose:
                        print(
                            f"[{dataset} | norm={projector_norm} | seed={seed_i} | {arm:14s} | ep={ep:3d}] "
                            f"AccH={metrics['acc_h']:.2f}% AccZ={metrics['acc_z']:.2f}% "
                            f"RankH={metrics['rank_h']:.1f} fH={metrics['f_h']:.3f} "
                            f"Gate={metrics['gate_p_act']:.1f}% ({metrics['imgs_per_sec']:.0f} img/s)",
                            flush=True,
                        )

            avg_imgs_per_sec = round(total_train_imgs / max(train_time_s, 1e-6), 1)
            final_entry = dict(history[-1])
            final_entry["avg_imgs_per_sec"] = avg_imgs_per_sec
            runs.append(
                {
                    "seed": seed_i,
                    "arm": arm,
                    "final": final_entry,
                    "history": history,
                    "elapsed_s": round(time.perf_counter() - t_run_start, 2),
                    "avg_imgs_per_sec": avg_imgs_per_sec,
                }
            )
            results["summary"] = aggregate_benchmark_results(runs, arms)
            if out is not None:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ultra-fast GPU-resident + BF16 AMP Visual SSL Benchmark (SADL Table 38 vs SP-SDL v2.3)."
    )
    parser.add_argument(
        "--dataset",
        choices=["cifar10", "imagenette", "galaxy10", "synthetic"],
        default="cifar10",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("./datasets/cifar10"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--eval-epochs", type=int, nargs="+", default=[1, 10, 50, 100])
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 42, 3072])
    parser.add_argument("--projector-norm", choices=["bn", "ln", "rmsnorm"], default="bn")
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=[
            "baseline",
            "sadl_raw_views",
            "sadl_image_mean",
            "spsdl_v23",
            "spsdl_v30_pure",
            "spsdl_v31_perf",
            "spsdl_v33",
        ],
        default=["baseline", "sadl_raw_views", "spsdl_v23"],
    )
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--stem-mode", choices=["auto", "cifar", "imagenet"], default="auto")
    parser.add_argument("--proj-hidden", type=int, default=2048)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--base-width", type=int, default=64)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--vram-budget-mb", type=float, default=2048.0)
    parser.add_argument("--sigreg-num-proj", type=int, default=1024)
    parser.add_argument("--synthetic-train", type=int, default=256)
    parser.add_argument("--synthetic-test", type=int, default=128)
    parser.add_argument("--out", type=Path, default=Path("outputs/fast_vision_sadl_vs_spsdl.json"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    results = run_benchmark(
        dataset=args.dataset,
        data_dir=args.data_dir,
        epochs=args.epochs,
        eval_epochs=args.eval_epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seeds=args.seeds,
        projector_norm=args.projector_norm,
        arms=args.arms,
        img_size=args.img_size,
        stem_mode=args.stem_mode,
        proj_hidden=args.proj_hidden,
        proj_dim=args.proj_dim,
        base_width=args.base_width,
        bf16=args.bf16,
        vram_budget_mb=args.vram_budget_mb,
        sigreg_num_proj=args.sigreg_num_proj,
        synthetic_train=args.synthetic_train,
        synthetic_test=args.synthetic_test,
        out=args.out,
    )
    print("\n=== Summary (mean +/- std) ===")
    print(json.dumps(results["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
