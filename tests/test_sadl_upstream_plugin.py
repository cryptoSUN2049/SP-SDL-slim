"""Fast CPU tests for `scripts/sadl_upstream_plugin.py`."""

from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest
import torch

WORKTREE = Path(__file__).resolve().parents[1]


def _load_plugin():
    path = WORKTREE / "scripts" / "sadl_upstream_plugin.py"
    spec = importlib.util.spec_from_file_location("sadl_upstream_plugin", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_spsdl_upstream_adapter_rank3_and_rank2_interfaces():
    plugin = _load_plugin()
    from platonic_jepa._sadl.module import SIGReg

    torch.manual_seed(7)
    adapter = plugin.SPSDLUpstreamAdapter(
        SIGReg(knots=17, num_proj=64),
        mode="control",
        output_weight=0.015,
        bridge_weight=0.01,
        pred_weight=0.01,
        differentiable_transmission=False,
        ln_demand_corr=True,
        pred_horizon=2,
    )

    # 1. Rank-3 [B, T, D] matching layout
    b, t, dh, dz = 16, 6, 48, 32
    h3 = torch.randn(b, t, dh, requires_grad=True)
    z3 = torch.randn(b, t, dz, requires_grad=True)
    actions = torch.randn(b, t, 4)

    out3 = adapter(h3, z3, actions=actions)
    assert isinstance(out3, dict)
    assert isinstance(out3, plugin.SADLOutput)
    assert torch.equal(out3.loss, out3["loss"])
    assert torch.equal(out3.output_loss, out3["output_loss"])
    assert torch.equal(out3.bridge_loss, out3["bridge_loss"])
    assert torch.allclose(out3.loss, out3.output_loss + out3.bridge_loss, atol=1e-5)

    t_loss, t_out, t_bridge = out3.as_tuple()
    assert torch.equal(t_loss, out3.loss)
    assert torch.equal(t_out, out3.output_loss)
    assert torch.equal(t_bridge, out3.bridge_loss)

    out3.loss.backward()
    assert h3.grad is not None and torch.isfinite(h3.grad).all()
    assert z3.grad is not None and torch.isfinite(z3.grad).all()

    # 2. Upstream [T, B, Dz] auto-transposed layout + return_tuple=True
    h3_b = torch.randn(b, t, dh, requires_grad=True)
    z3_tbd = torch.randn(t, b, dz, requires_grad=True)
    loss_t, out_t, bridge_t = adapter(h3_b, z3_tbd, return_tuple=True)
    assert torch.isfinite(loss_t) and torch.isfinite(out_t) and torch.isfinite(bridge_t)
    (out_t + bridge_t).backward()
    assert h3_b.grad is not None and torch.isfinite(h3_b.grad).all()
    assert z3_tbd.grad is not None and torch.isfinite(z3_tbd.grad).all()

    # 3. Rank-2 [B, D] pooled layout + return_tuple="pair" + positional step
    h2 = torch.randn(b, dh, requires_grad=True)
    z2 = torch.randn(b, dz, requires_grad=True)
    loss_p, out_p = adapter(h2, z2, 5, return_tuple="pair")
    assert isinstance(out_p, plugin.SADLOutput)
    assert torch.equal(loss_p, out_p.loss)
    loss_p.backward()
    assert h2.grad is not None and torch.isfinite(h2.grad).all()
    assert z2.grad is not None and torch.isfinite(z2.grad).all()


def test_patch_zju3dv_sadl_module_swap_manifest_and_restore(tmp_path: Path):
    plugin = _load_plugin()
    from platonic_jepa._sadl.module import SIGReg
    from platonic_jepa._sadl.regularizers import CanonicalCapacityMatching

    # Build a mock upstream module exposing both CanonicalCapacityMatching and SADLWrapper
    class DummySADLWrapper(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.kwargs = kwargs

    mock_mod = types.ModuleType("mock_upstream_sadl_mod")
    mock_mod.CanonicalCapacityMatching = CanonicalCapacityMatching  # type: ignore[attr-defined]
    mock_mod.SADLWrapper = DummySADLWrapper  # type: ignore[attr-defined]

    manifest_file = tmp_path / "parity" / "swap_manifest.json"
    manifest = plugin.patch_zju3dv_sadl_module(
        mock_mod,
        variant="spsdl_v23",
        manifest_path=manifest_file,
        pred_weight=0.015,
    )

    assert manifest_file.is_file()
    saved = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest == saved
    assert saved["variant"] == "spsdl_v23"
    assert saved["parity_contract"]["swap_type"] == "1-line-regularizer-only"
    assert saved["parity_contract"]["cem_planner_untouched"] is True
    swapped_syms = {entry["symbol"] for entry in saved["swapped_symbols"]}
    assert swapped_syms == {"CanonicalCapacityMatching", "SADLWrapper"}
    assert saved["spsdl_kwargs"]["ln_demand_corr"] is True
    assert saved["spsdl_kwargs"]["pred_horizon"] == 2
    assert saved["spsdl_kwargs"]["pred_weight"] == 0.015

    # Instantiating the swapped CanonicalCapacityMatching with exact upstream kwargs must work
    inst = mock_mod.CanonicalCapacityMatching(
        SIGReg(knots=17, num_proj=64),
        output_weight=0.015,
        bridge_weight=0.01,
        ridge=1e-3,
        snr=9.0,
        mode="reference_excitation_free_energy",
        demand_alpha=0.5,
    )
    assert isinstance(inst, plugin.SPSDLUpstreamAdapter)
    assert inst.z_layout == "tbd"
    h = torch.randn(12, 5, 32, requires_grad=True)
    z_tbd = torch.randn(5, 12, 24, requires_grad=True)
    out = inst(h, z_tbd)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()

    # Switching back to "official" restores exact original classes cleanly
    manifest_off = plugin.patch_zju3dv_sadl_module(mock_mod, variant="official")
    assert manifest_off["variant"] == "official"
    assert mock_mod.CanonicalCapacityMatching is CanonicalCapacityMatching
    assert mock_mod.SADLWrapper is DummySADLWrapper

    # Re-patch then unpatch cleanly
    plugin.patch_zju3dv_sadl_module(mock_mod, variant="spsdl_v23")
    restored = plugin.unpatch_zju3dv_sadl_module(mock_mod)
    assert set(restored) == {"CanonicalCapacityMatching", "SADLWrapper"}
    assert mock_mod.CanonicalCapacityMatching is CanonicalCapacityMatching
    assert mock_mod.SADLWrapper is DummySADLWrapper


def test_patch_zju3dv_sadl_module_rejects_missing_symbols():
    plugin = _load_plugin()
    empty_mod = types.ModuleType("empty_mod")
    with pytest.raises(AttributeError):
        plugin.patch_zju3dv_sadl_module(empty_mod, variant="spsdl_v23")


def test_check_upstream_dir_cli_and_command_generation(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    plugin = _load_plugin()
    fake_repo = tmp_path / "SADL"
    reg_file = fake_repo / "src" / "model" / "regularizers.py"
    reg_file.parent.mkdir(parents=True)
    reg_file.write_text("class CanonicalCapacityMatching:\n    pass\n", encoding="utf-8")
    (fake_repo / "train.py").write_text("# mock upstream train entrypoint\n", encoding="utf-8")

    out_json = tmp_path / "upstream_inspection.json"
    rc = plugin.main(
        ["--check-upstream-dir", str(fake_repo), "--manifest-out", str(out_json)]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "LeWM 4-task" in captured
    assert "INTACT 4-task" in captured
    assert "DavidSunok/SADL" in captured

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["exists"] is True
    assert report["recommended_patch_module"] == "src.model.regularizers"
    assert len(report["commands"]["lewm_4task_3seed"]) == 2 * 4 * 3
    assert len(report["commands"]["intact_4task_bn_ln_3seed"]) == 2 * 2 * 2 * 4


def test_self_test_cli_parity(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    plugin = _load_plugin()
    manifest_out = tmp_path / "self_test_manifest.json"
    rc = plugin.main(
        [
            "--self-test",
            "--steps",
            "4",
            "--batch-size",
            "12",
            "--seq-len",
            "5",
            "--seed",
            "11",
            "--manifest-out",
            str(manifest_out),
        ]
    )
    assert rc == 0
    assert manifest_out.is_file()

    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["parity_verified"] is True
    assert payload["rank2_and_unpack_ok"] is True
    assert payload["restore_ok"] is True
    assert payload["arms"]["official"]["all_finite"] is True
    assert payload["arms"]["official"]["nan_or_inf_events"] == 0
    assert 0.0 <= payload["arms"]["official"]["bridge_active_rate"] <= 1.0
    assert payload["arms"]["spsdl_v23"]["all_finite"] is True
    assert payload["arms"]["spsdl_v23"]["nan_or_inf_events"] == 0
    assert payload["arms"]["spsdl_v23"]["bridge_active_rate"] > 0.0
    assert payload["arms"]["official"]["regularizer_class"] == "CanonicalCapacityMatching"
    assert "spsdl_v23" in payload["arms"]["spsdl_v23"]["regularizer_class"]


def test_upstream_trainer_top_level_attributes_and_legacy_wrapper_ridge():
    """Audit contract: BOTH SPSDLUpstreamAdapter & UpstreamSADLCompatibleSPSDL expose output_regularizer,
    output_weight, bridge_weight at top level and accept upstream ridge/energy_temperature kwargs."""
    plugin = _load_plugin()
    for cls in (plugin.SPSDLUpstreamAdapter, plugin.UpstreamSADLCompatibleSPSDL):
        reg = cls(output_weight=0.02, bridge_weight=0.03, ridge=1e-3, energy_temperature=1.0)
        assert reg.output_regularizer is reg.core.output_regularizer
        assert reg.output_weight == pytest.approx(0.02)
        assert reg.bridge_weight == pytest.approx(0.03)
        reg.output_weight = 0.05
        reg.bridge_weight = 0.07
        assert reg.core.output_weight == pytest.approx(0.05)
        assert reg.core.bridge_weight == pytest.approx(0.07)
        h = torch.randn(12, 4, 32, requires_grad=True)
        z = torch.randn(4, 12, 24, requires_grad=True)
        out = reg(h, z, step=0)
        assert torch.isfinite(out.loss).all()
        out.loss.backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()


def test_patch_zju3dv_sadl_module_spsdl_v31_enables_differentiable_transmission(tmp_path: Path):
    """Verify variant='spsdl_v31' activates differentiable OAS-whitened transmission in 1-line swap."""
    plugin = _load_plugin()
    from platonic_jepa._sadl.module import SIGReg
    from platonic_jepa._sadl.regularizers import CanonicalCapacityMatching

    mock_mod = types.ModuleType("mock_upstream_sadl_v31")
    mock_mod.CanonicalCapacityMatching = CanonicalCapacityMatching  # type: ignore[attr-defined]
    manifest = plugin.patch_zju3dv_sadl_module(mock_mod, variant="spsdl_v31")
    assert manifest["variant"] == "spsdl_v31"
    assert manifest["spsdl_kwargs"]["differentiable_transmission"] is True
    assert manifest["spsdl_kwargs"]["whiten_alpha_min"] == pytest.approx(0.10)
    assert manifest["spsdl_kwargs"]["tr_log_tau"] == pytest.approx(0.08)

    reg = mock_mod.CanonicalCapacityMatching(
        SIGReg(knots=17, num_proj=64),
        output_weight=0.015,
        bridge_weight=0.01,
        ridge=1e-3,
        snr=9.0,
        mode="reference_excitation_free_energy",
        demand_alpha=0.5,
    )
    assert reg.core.differentiable_transmission is True
    assert reg.core.whiten_alpha_min == pytest.approx(0.10)
    h = torch.randn(12, 5, 32, requires_grad=True)
    z_tbd = torch.randn(5, 12, 24, requires_grad=True)
    out = reg(h, z_tbd)
    assert torch.isfinite(out.loss).all()
    out.loss.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    plugin.unpatch_zju3dv_sadl_module(mock_mod)
    assert mock_mod.CanonicalCapacityMatching is CanonicalCapacityMatching


