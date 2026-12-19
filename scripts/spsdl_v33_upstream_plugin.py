"""Isolated zero-invasion 1-line upstream plugin for SP-SDL v3.3 (and v3.1-perf) on zju3dv/SADL.

Strictly additive companion to frozen `scripts/sadl_upstream_plugin.py` (NEVER mutates any file in
`docs/sadl-integrity/FREEZE-v3.1.json`). Enables apples-to-apples 1-line swap parity on unmodified
upstream `zju3dv/SADL` (both `INTACT 4-task` BN/LN and `LeWM 4-task + CEM`) for:
  - `official`       (restores / keeps upstream `CanonicalCapacityMatching`)
  - `spsdl_v31`      (delegates directly to frozen `sadl_upstream_plugin.py`)
  - `spsdl_v31_perf` (zero-sync exact `SPSDLv31PerfRegularizer`)
  - `spsdl_v33`      (causal forward `H -> sg(Z)` `SPSDLv33ForwardRegularizer`, 0 CUDA syncs)
"""

from __future__ import annotations

import importlib
import json
import sys
import types
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sadl_upstream_plugin as frozen_plugin
from platonic_jepa._sadl.module import SIGReg
from platonic_jepa.losses.spsdl_candidates import build_spsdl_candidate
from sadl_upstream_plugin import SADLOutput

_UPSTREAM_SYMBOL_CANDIDATES: tuple[str, ...] = (
    "CanonicalCapacityMatching",
    "SADLRegularizer",
    "SADLWrapper",
    "OfficialSADL",
)
_SPSDL_MODES: frozenset[str] = frozenset({"static_view", "multimodal", "control"})
_CANDIDATE_VARIANTS: frozenset[str] = frozenset({"spsdl_v33", "spsdl_v31_perf"})


class SPSDLv33UpstreamAdapter(nn.Module):
    """Drop-in `zju3dv/SADL` `CanonicalCapacityMatching` adapter backed by isolated `spsdl_candidates`.

    Preserves 100% upstream contract:
      - Accepts `(h [B, T, Dh], z [T, B, Dz])` (with `z_layout='tbd'` / `'auto'`) and rank-2 `[B, D]`.
      - Exposes `.output_regularizer`, `.output_weight`, `.bridge_weight`, `.pred_weight` properties
        (required by `zju3dv/SADL` `engine.py` streaming SIGReg hook & `train_mixed.py` metadata).
      - Returns `SADLOutput` containing all upstream diagnostic keys without any `.item()` or
        `bool(tensor)` CUDA host syncs in steady state.
    """

    def __init__(
        self,
        output_regularizer: nn.Module | None = None,
        *,
        candidate_variant: str = "spsdl_v33",
        mode: str = "control",
        spsdl_mode: str | None = None,
        output_weight: float = 0.015,
        bridge_weight: float = 0.01,
        pred_weight: float = 0.0,
        projector_spec_weight: float = 0.0,
        snr: float = 9.0,
        ridge_floor: float | None = None,
        demand_alpha: float = 0.5,
        log_tau: float = 0.003,
        tr_log_tau: float = 0.08,
        whiten_alpha_min: float | None = None,
        robust_outlier_cap: float = 0.0,
        use_corr_spectrum: bool = True,
        use_transmission: bool = True,
        differentiable_transmission: bool = True,
        ln_demand_corr: bool = True,
        pred_horizon: int = 2,
        use_token_diversity: bool = False,
        use_streaming_bank: bool = False,
        eps: float = 1e-6,
        enabled: bool = True,
        z_layout: str = "tbd",
        return_tuple: bool | str = False,
        # Upstream CanonicalCapacityMatching compatibility kwargs (accepted, never clobber v3.3 calibration)
        energy_temperature: float = 1.0,
        ridge: float = 1e-3,
        seed: int | None = None,
        execution: str | None = None,
    ) -> None:
        super().__init__()
        if z_layout not in {"auto", "btd", "tbd"}:
            raise ValueError(f"Unknown z_layout: {z_layout!r}")
        if return_tuple not in {False, True, "losses", "pair"}:
            raise ValueError(f"Unknown return_tuple option: {return_tuple!r}")

        resolved_mode = spsdl_mode if spsdl_mode is not None else (mode if mode in _SPSDL_MODES else "control")
        endpoint = output_regularizer if output_regularizer is not None else SIGReg(knots=17, num_proj=1024)
        eff_bridge = float(bridge_weight) if enabled else 0.0
        eff_pred = float(pred_weight) if enabled else 0.0

        cand_kwargs: dict[str, Any] = {
            "mode": resolved_mode,
            "output_weight": float(output_weight),
            "bridge_weight": eff_bridge,
            "pred_weight": eff_pred,
            "projector_spec_weight": float(projector_spec_weight),
            "snr": float(snr),
            "demand_alpha": float(demand_alpha),
            "log_tau": float(log_tau),
            "tr_log_tau": float(tr_log_tau),
            "robust_outlier_cap": float(robust_outlier_cap),
            "use_corr_spectrum": bool(use_corr_spectrum),
            "use_transmission": bool(use_transmission),
            "differentiable_transmission": bool(differentiable_transmission),
            "ln_demand_corr": bool(ln_demand_corr),
            "pred_horizon": int(pred_horizon),
            "use_token_diversity": bool(use_token_diversity),
            "use_streaming_bank": bool(use_streaming_bank),
            "eps": float(eps),
        }
        # Only forward ridge_floor / whiten_alpha_min when explicitly overridden, preserving v3.3's
        # calibrated defaults (ridge_floor=1e-3, whiten_alpha_min=0.35) vs v3.1-perf (1e-2, 0.10).
        if ridge_floor is not None:
            cand_kwargs["ridge_floor"] = float(ridge_floor)
        if whiten_alpha_min is not None:
            cand_kwargs["whiten_alpha_min"] = float(whiten_alpha_min)

        self.candidate_variant = candidate_variant
        self.core = build_spsdl_candidate(candidate_variant, endpoint, **cand_kwargs)
        self.upstream_mode = mode
        self.spsdl_mode = resolved_mode
        self.enabled = bool(enabled)
        self.z_layout = z_layout
        self.return_tuple = return_tuple
        self.energy_temperature = float(energy_temperature)
        self.ridge = float(ridge)
        self.seed = seed
        self.execution = execution

    @property
    def output_regularizer(self) -> nn.Module:
        return self.core.output_regularizer

    @output_regularizer.setter
    def output_regularizer(self, module: nn.Module) -> None:
        self.core.output_regularizer = module
        # Invalidate cached D(0) cleanly if upstream swaps/wraps output_regularizer
        self.core._d0_valid = False

    @property
    def output_weight(self) -> float:
        return self.core.output_weight

    @output_weight.setter
    def output_weight(self, value: float) -> None:
        self.core.output_weight = float(value)

    @property
    def bridge_weight(self) -> float:
        return self.core.bridge_weight

    @bridge_weight.setter
    def bridge_weight(self, value: float) -> None:
        self.core.bridge_weight = float(value)

    @property
    def pred_weight(self) -> float:
        return self.core.pred_weight

    @pred_weight.setter
    def pred_weight(self, value: float) -> None:
        self.core.pred_weight = float(value)

    def _align_inputs(self, h: Tensor, z: Tensor) -> tuple[Tensor, Tensor]:
        if h.ndim == 2 and z.ndim == 2:
            if h.shape[0] != z.shape[0]:
                raise ValueError(f"Batch size mismatch for rank-2 H and Z: {tuple(h.shape)} vs {tuple(z.shape)}")
            return h[:, None, :], z[:, None, :]

        if h.ndim == 3 and z.ndim == 3:
            if self.z_layout == "tbd":
                z_btd = z.transpose(0, 1)
            elif self.z_layout == "btd":
                z_btd = z
            else:
                if h.shape[:2] == z.shape[:2]:
                    z_btd = z
                elif h.shape[0] == z.shape[1] and h.shape[1] == z.shape[0]:
                    z_btd = z.transpose(0, 1)
                else:
                    raise ValueError(
                        f"Incompatible rank-3 shapes for H {tuple(h.shape)} and Z {tuple(z.shape)}"
                    )
            if h.shape[:2] != z_btd.shape[:2]:
                raise ValueError(
                    f"Aligned H {tuple(h.shape)} and Z {tuple(z_btd.shape)} must share (B, T) axes"
                )
            return h, z_btd

        raise ValueError(f"Expected paired rank-2 or rank-3 H and Z, got {tuple(h.shape)} and {tuple(z.shape)}")

    def forward(
        self,
        h: Tensor,
        z: Tensor,
        step: int | None = None,
        *,
        output_loss: Tensor | None = None,
        demand_loss: Tensor | None = None,
        actions: Tensor | None = None,
        h_aux: Tensor | None = None,
        h_layers: Sequence[Tensor] = (),
        entity_ids: Tensor | None = None,
        projector: nn.Module | None = None,
        return_tuple: bool | str | None = None,
    ) -> SADLOutput | tuple[Tensor, Tensor, Tensor] | tuple[Tensor, SADLOutput]:
        del step  # Parity with OfficialSADL.forward(h, z, step)
        h_btd, z_btd = self._align_inputs(h, z)

        raw_out_loss = output_loss if output_loss is not None else demand_loss
        if raw_out_loss is None:
            z_tbd = z_btd.transpose(0, 1)
            out_reg = self.core.output_regularizer(z_tbd)
            raw_out_loss = out_reg["loss"] if isinstance(out_reg, dict) else out_reg

        core_out = self.core(
            h_btd,
            z_btd,
            h_layers=h_layers,
            h_aux=h_aux,
            actions=actions,
            entity_ids=entity_ids,
            projector=projector,
            demand_loss=raw_out_loss,
        )

        work_dtype = core_out["loss"].dtype
        weighted_output = self.core.output_weight * raw_out_loss.to(work_dtype)
        weighted_bridge = core_out["bridge_loss"]
        zero = core_out["loss"].detach().new_zeros(())

        # Sync-free input centered energy diagnostic matching upstream telemetry key
        with torch.no_grad():
            h_flat = h_btd.detach().reshape(-1, h_btd.size(-1)).to(work_dtype)
            h_c = h_flat - h_flat.mean(dim=0, keepdim=True)
            h_var_energy = (h_c.square().mean() / h_flat.square().mean().clamp_min(self.core.eps)).clamp(0.0, 1.0)

        result = SADLOutput(
            {
                # Core upstream + wrapper attributes
                "loss": core_out["loss"],
                "output_loss": weighted_output,
                "bridge_loss": weighted_bridge,
                "pred_loss": zero,
                "spec_loss": zero,
                # Upstream CanonicalCapacityMatching diagnostic keys
                "rvp_loss": weighted_bridge,
                "sigreg_loss": raw_out_loss,
                "sigreg_potential": weighted_output,
                "joint_health": (-core_out["loss"].detach()).exp(),
                "canonical_capacity": core_out["k_tr"],
                "capacity_gap": core_out["bridge_gap"],
                "bridge_active": core_out["bridge_active"],
                "output_excitation_capacity": core_out["q_exc"],
                "input_capacity": core_out["k_chain"],
                "input_centered_energy_fraction": h_var_energy,
                "output_centered_energy_fraction": core_out["z_var_energy"],
                "mincut_capacity": core_out["supply_capacity"],
                "supply_capacity": core_out["supply_capacity"],
                "target_capacity": core_out["target_capacity"],
                "external_demand": core_out["q_reg"],
                "attainable_demand": core_out["q_exc"],
                "output_regularizer_loss": core_out["demand_loss"],
                "demand_loss": core_out["demand_loss"],
                "vis_loss": core_out["demand_loss"],
                "spectral_penalty": weighted_bridge.detach(),
                "capacity_bregman_free_energy": zero,
                # SP-SDL v3.3 telemetry keys
                "spsdl_k_tr_raw": core_out["k_tr_raw"],
                "spsdl_k_ctrl": core_out.get("k_ctrl", zero),
                "spsdl_pred_loss": zero,
            }
        )

        unpack_mode = self.return_tuple if return_tuple is None else return_tuple
        if unpack_mode is True or unpack_mode == "losses":
            return result.as_tuple()
        if unpack_mode == "pair":
            return (result["loss"], result)
        return result


def _resolve_target_module(target_module: types.ModuleType | str) -> types.ModuleType:
    if isinstance(target_module, str):
        return importlib.import_module(target_module)
    if isinstance(target_module, types.ModuleType):
        return target_module
    raise TypeError(f"target_module must be a module or dotted module name, got {type(target_module)!r}")


def _make_candidate_patched_subclass(
    symbol: str,
    variant: str,
    defaults: dict[str, Any],
) -> type[SPSDLv33UpstreamAdapter]:
    default_z_layout = "tbd" if symbol == "CanonicalCapacityMatching" else "auto"

    class _PatchedSPSDLv33Regularizer(SPSDLv33UpstreamAdapter):
        _sadl_plugin_variant = variant
        _sadl_plugin_symbol = symbol

        def __init__(self, *args: Any, **call_kwargs: Any) -> None:
            merged: dict[str, Any] = {
                "candidate_variant": variant,
                "z_layout": default_z_layout,
                **defaults,
            }
            merged.update(call_kwargs)
            if args:
                first = args[0]
                if isinstance(first, nn.Module) or first is None:
                    merged.setdefault("output_regularizer", first)
                elif isinstance(first, int):
                    merged.setdefault("seed", first)
                else:
                    raise TypeError(f"Unsupported positional arg[0] for {symbol}: {type(first)!r}")
                if len(args) > 1:
                    raise TypeError(f"Unexpected extra positional arguments for {symbol}: {args[1:]!r}")
            super().__init__(**merged)

    _PatchedSPSDLv33Regularizer.__name__ = f"{symbol}_{variant}"
    _PatchedSPSDLv33Regularizer.__qualname__ = f"{symbol}_{variant}"
    return _PatchedSPSDLv33Regularizer


def patch_upstream_sadl_candidate(
    target_module: types.ModuleType | str,
    *,
    variant: str = "spsdl_v33",
    target_attr: str | Sequence[str] | None = None,
    manifest_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Patch upstream `zju3dv/SADL` regularizer module for `official`, `spsdl_v31`, `spsdl_v31_perf`, or `spsdl_v33`."""
    if variant in {"official", "restore", "spsdl_v31", "spsdl_v23", "spsdl_v22"}:
        return frozen_plugin.patch_zju3dv_sadl_module(
            target_module,
            variant=variant,
            target_attr=target_attr,
            manifest_path=manifest_path,
            **kwargs,
        )
    if variant not in _CANDIDATE_VARIANTS:
        raise ValueError(
            f"Unknown variant {variant!r}; expected 'official', 'spsdl_v31', 'spsdl_v31_perf', or 'spsdl_v33'"
        )

    mod = _resolve_target_module(target_module)
    if target_attr is None:
        symbols = [name for name in _UPSTREAM_SYMBOL_CANDIDATES if hasattr(mod, name)]
    elif isinstance(target_attr, str):
        symbols = [target_attr]
    else:
        symbols = list(target_attr)

    if not symbols:
        raise AttributeError(
            f"Module {mod.__name__!r} does not define any known SADL regularizer class "
            f"(searched: {', '.join(_UPSTREAM_SYMBOL_CANDIDATES)})"
        )
    for sym in symbols:
        if not hasattr(mod, sym):
            raise AttributeError(f"Module {mod.__name__!r} has no attribute {sym!r}")

    originals: dict[str, Any] = getattr(mod, "_sadl_plugin_originals", {})
    if not originals:
        originals = {}
        mod._sadl_plugin_originals = originals

    defaults: dict[str, Any] = {
        "differentiable_transmission": True,
        "ln_demand_corr": True,
        "pred_weight": 0.0,
        "tr_log_tau": 0.08,
    }
    if variant == "spsdl_v33":
        defaults.update({"ridge_floor": 1e-3, "whiten_alpha_min": 0.35})
    else:
        defaults.update({"ridge_floor": 1e-2, "whiten_alpha_min": 0.10})
    merged_kwargs = {**defaults, **kwargs}

    swapped_records: list[dict[str, Any]] = []
    for sym in symbols:
        if sym not in originals:
            originals[sym] = getattr(mod, sym)
        orig_cls = originals[sym]
        orig_name = f"{getattr(orig_cls, '__module__', '')}.{getattr(orig_cls, '__qualname__', repr(orig_cls))}"
        patched_cls = _make_candidate_patched_subclass(sym, variant, merged_kwargs)
        setattr(mod, sym, patched_cls)
        swapped_records.append(
            {
                "symbol": sym,
                "original_class": orig_name,
                "replacement_class": f"{patched_cls.__module__}.{patched_cls.__qualname__}",
                "swapped": True,
                "z_layout": "tbd" if sym == "CanonicalCapacityMatching" else "auto",
            }
        )

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "target_module": mod.__name__,
        "target_file": getattr(mod, "__file__", None),
        "variant": variant,
        "plugin_module": __name__,
        "swapped_symbols": swapped_records,
        "spsdl_kwargs": {k: str(v) if isinstance(v, Path) else v for k, v in merged_kwargs.items()},
        "parity_contract": {
            "swap_type": "1-line-regularizer-only",
            "freeze_v31_untouched": True,
            "data_untouched": True,
            "model_untouched": True,
            "optimizer_untouched": True,
            "cem_planner_untouched": True,
            "epochs_untouched": True,
            "seeds_untouched": True,
        },
    }
    mod._sadl_plugin_manifest = manifest
    if manifest_path is not None:
        out_path = Path(manifest_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def unpatch_upstream_sadl_candidate(target_module: types.ModuleType | str) -> list[str]:
    """Restore any symbols swapped by `patch_upstream_sadl_candidate`."""
    return frozen_plugin.unpatch_zju3dv_sadl_module(target_module)
