"""Unit tests for isolated SP-SDL v3.3 upstream zju3dv/SADL plugin & runner."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

import spsdl_v33_upstream_plugin as v33_plugin
from platonic_jepa._sadl.module import SIGReg
from platonic_jepa._sadl.regularizers import CanonicalCapacityMatching
from platonic_jepa.losses.spsdl_candidates import SPSDLv31PerfRegularizer, SPSDLv33ForwardRegularizer


def test_freeze_v31_manifest_intact() -> None:
    manifest = json.loads((_ROOT / "docs/sadl-integrity/FREEZE-v3.1.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["sha256"].items():
        actual = hashlib.sha256((_ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Frozen file modified: {rel}"


def test_patch_and_forward_spsdl_v33_upstream_parity(tmp_path: Path) -> None:
    mock_mod = types.ModuleType("mock_upstream_sadl_v33")
    mock_mod.CanonicalCapacityMatching = CanonicalCapacityMatching  # type: ignore[attr-defined]

    manifest_file = tmp_path / "manifest_v33.json"
    manifest = v33_plugin.patch_upstream_sadl_candidate(
        mock_mod,
        variant="spsdl_v33",
        pred_weight=0.0,
        z_layout="tbd",
        manifest_path=manifest_file,
    )
    assert manifest["variant"] == "spsdl_v33"
    assert manifest["parity_contract"]["freeze_v31_untouched"] is True
    assert manifest_file.is_file()

    # Instantiate with exact upstream zju3dv/SADL engine.py call signature!
    reg = mock_mod.CanonicalCapacityMatching(
        SIGReg(knots=17, num_proj=64),
        output_weight=0.015,
        bridge_weight=0.01,
        ridge=1e-3,
        snr=9.0,
        mode="reference_excitation_free_energy",
        demand_alpha=0.5,
    )
    assert isinstance(reg.core, SPSDLv33ForwardRegularizer)
    assert reg.core.ridge_floor == 1e-3
    assert reg.core.whiten_alpha_min == 0.35
    assert reg.output_weight == 0.015
    assert reg.bridge_weight == 0.01
    assert reg.output_regularizer is reg.core.output_regularizer

    # Test full-batch AND incomplete tail-batch (verifies D(0) shape-keyed cache!)
    torch.manual_seed(3072)
    for b_sz in (16, 16, 7):
        h = (torch.randn(b_sz, 8, 192) + 3.0).requires_grad_(True)
        z_btd = F.layer_norm(h @ torch.randn(192, 192) * 0.1, (192,))
        out = reg(h, z_btd.transpose(0, 1))
        required_keys = {
            "loss",
            "output_loss",
            "bridge_loss",
            "pred_loss",
            "spec_loss",
            "rvp_loss",
            "sigreg_loss",
            "sigreg_potential",
            "joint_health",
            "canonical_capacity",
            "capacity_gap",
            "bridge_active",
            "output_excitation_capacity",
            "input_capacity",
            "input_centered_energy_fraction",
            "output_centered_energy_fraction",
            "mincut_capacity",
            "supply_capacity",
            "target_capacity",
            "external_demand",
            "attainable_demand",
            "output_regularizer_loss",
            "demand_loss",
            "vis_loss",
            "spectral_penalty",
            "capacity_bregman_free_energy",
        }
        assert required_keys.issubset(out.keys())
        for k in required_keys:
            assert torch.isfinite(out[k]).all(), f"Non-finite output for {k}"
        out["loss"].backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()
        assert h.grad.norm() > 0

    # Verify v3.1-perf and restore work cleanly too
    v33_plugin.patch_upstream_sadl_candidate(mock_mod, variant="spsdl_v31_perf", z_layout="tbd")
    reg_perf = mock_mod.CanonicalCapacityMatching(SIGReg(knots=17, num_proj=64))
    assert isinstance(reg_perf.core, SPSDLv31PerfRegularizer)
    assert reg_perf.core.ridge_floor == 1e-2
    assert reg_perf.core.whiten_alpha_min == 0.10

    v33_plugin.unpatch_upstream_sadl_candidate(mock_mod)
    assert mock_mod.CanonicalCapacityMatching is CanonicalCapacityMatching
