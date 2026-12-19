"""Fast CPU tests for `scripts/run_fast_vision_bench.py`."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

WORKTREE = Path(__file__).resolve().parents[1]


def _load_bench():
    path = WORKTREE / "scripts" / "run_fast_vision_bench.py"
    spec = importlib.util.spec_from_file_location("run_fast_vision_bench", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vectorized_augmentations_zero_sync_shapes_and_determinism():
    bench = _load_bench()
    source = (WORKTREE / "scripts" / "run_fast_vision_bench.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Verify ZERO `.item()` calls inside all vectorized augmentation functions / class
    aug_symbols = {
        "batched_random_resized_crop",
        "batched_horizontal_flip",
        "batched_color_jitter",
        "batched_grayscale",
        "VectorizedSSLAugment",
    }
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in aug_symbols:
            for sub in ast.walk(node):
                if isinstance(sub, ast.Attribute) and sub.attr == "item":
                    raise AssertionError(f"Found forbidden `.item()` host-sync in {node.name}")

    x_u8 = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    aug = bench.VectorizedSSLAugment(out_size=(32, 32))

    g1 = torch.Generator().manual_seed(1234)
    v1_a, v2_a = aug.two_views(x_u8, generator=g1)
    g2 = torch.Generator().manual_seed(1234)
    v1_b, v2_b = aug.two_views(x_u8, generator=g2)

    assert v1_a.shape == (16, 3, 32, 32)
    assert v2_a.shape == (16, 3, 32, 32)
    assert v1_a.dtype == torch.float32
    assert torch.isfinite(v1_a).all() and torch.isfinite(v2_a).all()
    assert torch.equal(v1_a, v1_b)
    assert torch.equal(v2_a, v2_b)
    assert not torch.equal(v1_a, v2_a)

    # Also test resize crop to a different output spatial resolution
    xf = x_u8.float() / 255.0
    cropped = bench.batched_random_resized_crop(
        xf, out_size=(24, 24), generator=torch.Generator().manual_seed(7)
    )
    assert cropped.shape == (16, 3, 24, 24)
    assert torch.isfinite(cropped).all()

    # Eval normalize preserves exact shape and is deterministic
    normed = aug.normalize(x_u8)
    assert normed.shape == (16, 3, 32, 32)
    assert torch.isfinite(normed).all()


def test_galaxy10_npz_loader_and_resnet18_table38_shapes(tmp_path: Path):
    bench = _load_bench()
    rng = np.random.default_rng(0)
    npz_path = tmp_path / "galaxy10_mock.npz"
    # NHWC uint8 images + integer class labels
    images = rng.integers(0, 256, size=(40, 64, 64, 3), dtype=np.uint8)
    ans = np.repeat(np.arange(10, dtype=np.int64), 4)
    np.savez(npz_path, images=images, ans=ans)

    payload = bench.load_dataset_tensors("galaxy10", npz_path, img_size=32)
    assert payload["x_train"].dtype == torch.uint8
    assert payload["x_train"].shape[1:] == (3, 32, 32)
    assert payload["x_test"].shape[1:] == (3, 32, 32)
    assert payload["x_train"].size(0) + payload["x_test"].size(0) == 40
    assert payload["num_classes"] == 10

    # Verify exact SADL Table 38 ResNet-18 default architecture dimensions (512 -> 2048 -> 256)
    for norm in ("bn", "ln"):
        model = bench.FastResNet18SSL(projector_norm=norm, stem_mode="cifar")
        x = torch.randn(4, 3, 32, 32)
        h_mid, h, z = model(x)
        assert h_mid.shape == (4, 128)
        assert h.shape == (4, 512)
        assert z.shape == (4, 256)
        assert torch.isfinite(z).all()


@pytest.mark.parametrize("projector_norm", ["bn", "ln"])
def test_synthetic_two_epoch_all_arms_and_json_schema(tmp_path: Path, projector_norm: str):
    bench = _load_bench()
    out_path = tmp_path / f"fast_vision_{projector_norm}.json"

    rc = bench.main(
        [
            "--dataset",
            "synthetic",
            "--epochs",
            "2",
            "--eval-epochs",
            "1",
            "2",
            "--batch-size",
            "16",
            "--eval-batch-size",
            "32",
            "--seeds",
            "0",
            "42",
            "--projector-norm",
            projector_norm,
            "--arms",
            "baseline",
            "sadl_raw_views",
            "spsdl_v23",
            "--base-width",
            "16",
            "--proj-hidden",
            "64",
            "--proj-dim",
            "32",
            "--sigreg-num-proj",
            "64",
            "--synthetic-train",
            "32",
            "--synthetic-test",
            "20",
            "--no-bf16",
            "--out",
            str(out_path),
        ]
    )
    assert rc == 0
    assert out_path.is_file()

    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(data.keys()) == {"protocol", "runs", "summary"}
    assert data["protocol"]["dataset"] == "synthetic"
    assert data["protocol"]["projector_norm"] == projector_norm
    assert data["protocol"]["resident_mode"] == ("gpu_vram" if torch.cuda.is_available() else "cpu")
    assert data["protocol"]["bf16_enabled"] is False
    assert data["protocol"]["arms"] == ["baseline", "sadl_raw_views", "spsdl_v23"]
    assert data["protocol"]["seeds"] == [0, 42]

    # 2 seeds x 3 arms = 6 runs
    assert len(data["runs"]) == 6
    for run in data["runs"]:
        assert len(run["history"]) == 2
        assert run["avg_imgs_per_sec"] > 0.0
        for ep_entry in run["history"]:
            for key in ("acc_h", "acc_z", "rank_h", "rank_z", "f_h", "f_z", "gate_p_act"):
                assert key in ep_entry
                assert np.isfinite(ep_entry[key])

    by_arm = data["summary"]["by_arm"]
    assert set(by_arm.keys()) == {"baseline", "sadl_raw_views", "spsdl_v23"}
    for arm in ("baseline", "sadl_raw_views", "spsdl_v23"):
        assert by_arm[arm]["n_seeds"] == 2
        for metric in ("acc_h", "acc_z", "rank_h", "rank_z", "f_h", "gate_p_act"):
            assert set(by_arm[arm][metric].keys()) == {"mean", "std"}
            assert np.isfinite(by_arm[arm][metric]["mean"])
            assert np.isfinite(by_arm[arm][metric]["std"])

    deltas = data["summary"]["paired_deltas_vs_sadl_raw_views"]
    assert "spsdl_v23_minus_sadl_raw_views" in deltas
    assert "baseline_minus_sadl_raw_views" in deltas
    spsdl_delta = deltas["spsdl_v23_minus_sadl_raw_views"]
    assert spsdl_delta["seeds"] == [0, 42]
    assert set(spsdl_delta["acc_h"]["per_seed"].keys()) == {"0", "42"}
    assert np.isfinite(spsdl_delta["acc_h"]["mean"])
    assert np.isfinite(spsdl_delta["acc_h"]["std"])


def test_bf16_autocast_with_fp32_regularizer_smoke(tmp_path: Path):
    bench = _load_bench()
    out_path = tmp_path / "bf16_smoke.json"
    res = bench.run_benchmark(
        dataset="synthetic",
        epochs=1,
        eval_epochs=[1],
        batch_size=16,
        eval_batch_size=16,
        seeds=[0],
        projector_norm="ln",
        arms=["sadl_raw_views", "spsdl_v23"],
        base_width=16,
        proj_hidden=64,
        proj_dim=32,
        sigreg_num_proj=64,
        synthetic_train=32,
        synthetic_test=16,
        bf16=True,
        out=out_path,
        verbose=False,
    )
    assert out_path.is_file()
    assert res["protocol"]["bf16_enabled"] is True
    assert res["protocol"]["spsdl_v23_active_kwargs"]["ln_demand_corr"] is True
    assert res["protocol"]["spsdl_v23_active_kwargs"]["pred_horizon"] == 2
    assert len(res["runs"]) == 2
    for run in res["runs"]:
        assert np.isfinite(run["final"]["acc_h"])
        assert np.isfinite(run["final"]["rank_h"])

