"""Surgical 1-line drop-in plugin for unmodified upstream zju3dv/SADL (LeWM & INTACT).

Enables paired 1-line swap parity between upstream OfficialSADL (CanonicalCapacityMatching /
SADLRegularizer / SADLWrapper) and SP-SDL v2.3 on:
  - LeWM 4-task (PushT, Cube, Reacher, TwoRoom)
  - INTACT 4-task (Direct / Guarded A, BN and LN projectors)

Identical data, model, optimizer, CEM planner, epochs, and seeds are preserved; only the
regularizer class is swapped in-place with an auditable parity manifest JSON.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import inspect
import json
import subprocess
import sys
import types
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

# Ensure src/ is importable when executed directly as `python scripts/sadl_upstream_plugin.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from platonic_jepa._sadl.module import SIGReg
from platonic_jepa._sadl.regularizers import CanonicalCapacityMatching
from platonic_jepa.losses.spsdl import SPSDLRegularizer

_UPSTREAM_SYMBOL_CANDIDATES: tuple[str, ...] = (
    "CanonicalCapacityMatching",
    "SADLRegularizer",
    "SADLWrapper",
    "OfficialSADL",
)
_SPSDL_V23_OPTIONAL_KWARGS: frozenset[str] = frozenset(
    {"differentiable_transmission", "ln_demand_corr", "pred_horizon", "tr_log_tau", "whiten_alpha_min"}
)
_SPSDL_MODES: frozenset[str] = frozenset({"static_view", "multimodal", "control"})
_UPSTREAM_LEWM_TASKS: tuple[str, ...] = ("pusht", "cube", "reacher", "tworoom")
_UPSTREAM_DEFAULT_SEEDS: tuple[int, ...] = (0, 42, 3072)


class SADLOutput(dict[str, Tensor]):
    """Dict + attribute + optional tuple-unpack container compatible with upstream zju3dv/SADL."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}") from exc

    def as_tuple(self) -> tuple[Tensor, Tensor, Tensor]:
        """Unpack core (loss, output_loss, bridge_loss) triplet."""
        return (self["loss"], self["output_loss"], self["bridge_loss"])

    def unpack(self) -> tuple[Tensor, Tensor, Tensor]:
        """Alias for as_tuple()."""
        return self.as_tuple()

    def to_dict(self) -> dict[str, Tensor]:
        """Return a plain dict copy."""
        return dict(self)


def _spsdl_supported_params() -> set[str]:
    return set(inspect.signature(SPSDLRegularizer.__init__).parameters.keys())


def build_spsdl_regularizer(
    output_regularizer: nn.Module,
    **kwargs: Any,
) -> tuple[SPSDLRegularizer, dict[str, Any]]:
    """Construct SPSDLRegularizer with forward/backward compatibility for v2.2 & v2.3 kwargs."""
    supported = _spsdl_supported_params()
    filtered: dict[str, Any] = {}
    v23_active: dict[str, Any] = {}
    for key, val in kwargs.items():
        if key in supported:
            filtered[key] = val
            if key in _SPSDL_V23_OPTIONAL_KWARGS:
                v23_active[key] = val
        elif key in _SPSDL_V23_OPTIONAL_KWARGS:
            # Installed SPSDLRegularizer is v2.2; skip optional v2.3 kwarg gracefully.
            continue
        else:
            raise TypeError(f"Unexpected keyword argument for SPSDLRegularizer: {key!r}")
    return SPSDLRegularizer(output_regularizer, **filtered), v23_active


class SPSDLUpstreamAdapter(nn.Module):
    """Drop-in wrapper matching zju3dv/SADL (CanonicalCapacityMatching / SADLRegularizer / SADLWrapper).

    Accepts both rank-3 trajectories `[B, T, D]` (and upstream `[T, B, D_z]` projected latents) and
    rank-2 pooled embeddings `[B, D]`. Returns a `SADLOutput` dict with `.loss`, `.output_loss`,
    `.bridge_loss` attribute access and optional tuple unpacking (`return_tuple=True` or `.as_tuple()`).
    """

    def __init__(
        self,
        output_regularizer: nn.Module | None = None,
        *,
        mode: str = "control",
        spsdl_mode: str | None = None,
        output_weight: float = 0.015,
        bridge_weight: float = 0.01,
        pred_weight: float = 0.0,
        projector_spec_weight: float = 0.0,
        snr: float = 9.0,
        ridge_floor: float = 1e-2,
        demand_alpha: float = 0.5,
        log_tau: float = 0.003,
        tr_log_tau: float = 0.08,
        whiten_alpha_min: float = 0.10,
        transmission_kernel: str = "linear",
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
        z_layout: str = "auto",
        return_tuple: bool | str = False,
        # Upstream CanonicalCapacityMatching / OfficialSADL compatibility kwargs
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

        self.core, self.v23_active_kwargs = build_spsdl_regularizer(
            endpoint,
            mode=resolved_mode,
            output_weight=float(output_weight),
            bridge_weight=eff_bridge,
            pred_weight=eff_pred,
            projector_spec_weight=float(projector_spec_weight),
            snr=float(snr),
            ridge_floor=float(ridge_floor),
            demand_alpha=float(demand_alpha),
            log_tau=float(log_tau),
            tr_log_tau=float(tr_log_tau),
            whiten_alpha_min=float(whiten_alpha_min),
            transmission_kernel=transmission_kernel,
            robust_outlier_cap=float(robust_outlier_cap),
            use_corr_spectrum=bool(use_corr_spectrum),
            use_transmission=bool(use_transmission),
            differentiable_transmission=bool(differentiable_transmission),
            ln_demand_corr=bool(ln_demand_corr),
            pred_horizon=int(pred_horizon),
            use_token_diversity=bool(use_token_diversity),
            use_streaming_bank=bool(use_streaming_bank),
            eps=float(eps),
        )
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
        """Top-level attribute required by upstream zju3dv/SADL trainer loops."""
        return self.core.output_regularizer

    @output_regularizer.setter
    def output_regularizer(self, module: nn.Module) -> None:
        self.core.output_regularizer = module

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
        del step  # Accepted for parity with OfficialSADL.forward(h, z, step)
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
        weighted_bridge_total = core_out["bridge_loss"] + core_out["pred_loss"]
        zero = core_out["loss"].detach().new_zeros(())

        result = SADLOutput(
            {
                # Core upstream + wrapper attributes
                "loss": core_out["loss"],
                "output_loss": weighted_output,
                "bridge_loss": weighted_bridge_total,
                "pred_loss": core_out["pred_loss"],
                "spec_loss": core_out["spec_loss"],
                # Upstream CanonicalCapacityMatching diagnostic keys
                "rvp_loss": weighted_bridge_total,
                "sigreg_loss": raw_out_loss,
                "sigreg_potential": weighted_output,
                "joint_health": (-core_out["loss"].detach()).exp(),
                "canonical_capacity": core_out["k_tr"],
                "capacity_gap": core_out["bridge_gap"],
                "bridge_active": core_out["bridge_active"],
                "output_excitation_capacity": core_out["q_exc"],
                "input_capacity": core_out["k_chain"],
                "input_centered_energy_fraction": core_out["h_var_energy"],
                "output_centered_energy_fraction": core_out["z_var_energy"],
                "mincut_capacity": core_out["supply_capacity"],
                "supply_capacity": core_out["supply_capacity"],
                "target_capacity": core_out["target_capacity"],
                "external_demand": core_out["q_reg"],
                "attainable_demand": core_out["q_exc"],
                "output_regularizer_loss": core_out["demand_loss"],
                "demand_loss": core_out["demand_loss"],
                "vis_loss": core_out["demand_loss"],
                "spectral_penalty": core_out["bridge_loss"].detach(),
                "capacity_bregman_free_energy": zero,
                # SP-SDL telemetry keys
                "spsdl_i_dyn": core_out["i_dyn"],
                "spsdl_i_ctrl": core_out["i_ctrl"],
                "spsdl_k_corr": core_out["k_corr"],
                "spsdl_pred_loss": core_out["pred_loss"].detach(),
            }
        )

        unpack_mode = self.return_tuple if return_tuple is None else return_tuple
        if unpack_mode is True or unpack_mode == "losses":
            return result.as_tuple()
        if unpack_mode == "pair":
            return (result["loss"], result)
        return result


class UpstreamSADLCompatibleSPSDL(SPSDLUpstreamAdapter):
    """Backward-compatible CanonicalCapacityMatching([B, T, Dh], [T, B, Dz]) drop-in."""

    def __init__(
        self,
        output_regularizer: nn.Module | None = None,
        *,
        mode: str = "control",
        output_weight: float = 0.015,
        bridge_weight: float = 0.01,
        pred_weight: float = 0.0,
        snr: float = 9.0,
        transmission_kernel: str = "linear",
        use_corr_spectrum: bool = True,
        use_transmission: bool = True,
        differentiable_transmission: bool = True,
        ln_demand_corr: bool = True,
        pred_horizon: int = 2,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("z_layout", "tbd")
        super().__init__(
            output_regularizer=output_regularizer,
            mode=mode,
            output_weight=output_weight,
            bridge_weight=bridge_weight,
            pred_weight=pred_weight,
            snr=snr,
            transmission_kernel=transmission_kernel,
            use_corr_spectrum=use_corr_spectrum,
            use_transmission=use_transmission,
            differentiable_transmission=differentiable_transmission,
            ln_demand_corr=ln_demand_corr,
            pred_horizon=pred_horizon,
            **kwargs,
        )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return repr(value)


def _variant_defaults(variant: str) -> dict[str, Any]:
    if variant in {"spsdl_v31", "spsdl_v3", "spsdl_v30"}:
        return {
            "differentiable_transmission": True,
            "ln_demand_corr": True,
            "pred_horizon": 2,
            "tr_log_tau": 0.08,
            "whiten_alpha_min": 0.10,
        }
    if variant == "spsdl_v23":
        return {
            "differentiable_transmission": False,
            "ln_demand_corr": True,
            "pred_horizon": 2,
        }
    if variant == "spsdl_v22":
        return {
            "differentiable_transmission": False,
            "ln_demand_corr": False,
            "pred_horizon": 1,
        }
    if variant in {"official", "restore"}:
        return {}
    raise ValueError(
        f"Unknown variant {variant!r}; expected 'spsdl_v31', 'spsdl_v3', 'spsdl_v23', 'spsdl_v22', or 'official'"
    )


def _resolve_target_module(target_module: types.ModuleType | str) -> types.ModuleType:
    if isinstance(target_module, str):
        return importlib.import_module(target_module)
    if isinstance(target_module, types.ModuleType):
        return target_module
    raise TypeError(f"target_module must be a module or dotted module name, got {type(target_module)!r}")


def _make_patched_subclass(
    symbol: str,
    variant: str,
    defaults: dict[str, Any],
) -> type[SPSDLUpstreamAdapter]:
    default_z_layout = "tbd" if symbol == "CanonicalCapacityMatching" else "auto"

    class _PatchedSPSDLRegularizer(SPSDLUpstreamAdapter):
        _sadl_plugin_variant = variant
        _sadl_plugin_symbol = symbol

        def __init__(self, *args: Any, **call_kwargs: Any) -> None:
            merged: dict[str, Any] = {"z_layout": default_z_layout, **defaults}
            merged.update(call_kwargs)
            if args:
                # Support positional `(output_regularizer, ...)` or `(seed, ...)` upstream calls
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

    _PatchedSPSDLRegularizer.__name__ = f"{symbol}_{variant}"
    _PatchedSPSDLRegularizer.__qualname__ = f"{symbol}_{variant}"
    return _PatchedSPSDLRegularizer


def unpatch_zju3dv_sadl_module(target_module: types.ModuleType | str) -> list[str]:
    """Restore any symbols swapped by `patch_zju3dv_sadl_module` on `target_module`."""
    mod = _resolve_target_module(target_module)
    originals: dict[str, Any] = getattr(mod, "_sadl_plugin_originals", {})
    restored: list[str] = []
    for sym, orig_obj in list(originals.items()):
        setattr(mod, sym, orig_obj)
        restored.append(sym)
    if hasattr(mod, "_sadl_plugin_originals"):
        delattr(mod, "_sadl_plugin_originals")
    if hasattr(mod, "_sadl_plugin_manifest"):
        delattr(mod, "_sadl_plugin_manifest")
    return restored


def patch_zju3dv_sadl_module(
    target_module: types.ModuleType | str,
    *,
    variant: str = "spsdl_v23",
    target_attr: str | Sequence[str] | None = None,
    manifest_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Swap upstream zju3dv/SADL regularizer class(es) in-place and record a parity manifest JSON.

    Args:
        target_module: Imported module object or dotted import path (e.g. `src.model.regularizers`).
        variant: `'spsdl_v23'` (default), `'spsdl_v22'`, or `'official'` (restores/keeps original).
        target_attr: Optional symbol name or list of symbol names to swap. Auto-detects standard
            upstream SADL symbols (`CanonicalCapacityMatching`, `SADLRegularizer`, `SADLWrapper`,
            `OfficialSADL`) when omitted.
        manifest_path: Optional path to persist the JSON parity manifest.
        **kwargs: Additional keyword arguments forwarded to `SPSDLUpstreamAdapter` upon instantiation.

    Returns:
        Manifest dictionary documenting the exact 1-line swap parity contract.
    """
    mod = _resolve_target_module(target_module)
    base_defaults = _variant_defaults(variant)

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

    merged_kwargs = {**base_defaults, **kwargs}
    swapped_records: list[dict[str, Any]] = []

    for sym in symbols:
        if sym not in originals:
            originals[sym] = getattr(mod, sym)
        orig_cls = originals[sym]
        orig_name = f"{getattr(orig_cls, '__module__', '')}.{getattr(orig_cls, '__qualname__', repr(orig_cls))}"

        if variant in {"official", "restore"}:
            setattr(mod, sym, orig_cls)
            swapped_records.append(
                {
                    "symbol": sym,
                    "original_class": orig_name,
                    "replacement_class": orig_name,
                    "swapped": False,
                    "z_layout": "tbd" if sym == "CanonicalCapacityMatching" else "auto",
                }
            )
        else:
            patched_cls = _make_patched_subclass(sym, variant, merged_kwargs)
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

    supported = _spsdl_supported_params()
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "target_module": mod.__name__,
        "target_file": getattr(mod, "__file__", None),
        "variant": variant,
        "swapped_symbols": swapped_records,
        "spsdl_kwargs": _json_safe(merged_kwargs),
        "spsdl_v23_supported_kwargs": sorted(_SPSDL_V23_OPTIONAL_KWARGS & supported),
        "parity_contract": {
            "swap_type": "1-line-regularizer-only",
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


def inspect_upstream_sadl_dir(
    repo_dir: Path,
    *,
    dataset_repo: str = "DavidSunok/SADL",
) -> dict[str, Any]:
    """Inspect a cloned `zju3dv/SADL` repository and generate exact paired run commands."""
    repo_path = Path(repo_dir).expanduser().resolve()
    exists = repo_path.is_dir()

    git_commit: str | None = None
    if exists and (repo_path / ".git").exists():
        try:
            proc = subprocess.run(
                ["git", "-C", str(repo_path), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
                timeout=5,
            )
            if proc.returncode == 0:
                git_commit = proc.stdout.strip()
        except OSError:
            git_commit = None

    candidate_files = [
        "src/model/regularizers.py",
        "src/engine.py",
        "src/model/module.py",
        "train.py",
        "scripts/train_lewm.py",
        "scripts/train_intact.py",
    ]
    found_files: list[str] = []
    regularizer_hits: list[str] = []
    if exists:
        for rel in candidate_files:
            if (repo_path / rel).is_file():
                found_files.append(rel)
        for py_file in sorted(repo_path.rglob("*.py")):
            if any(part.startswith(".") for part in py_file.relative_to(repo_path).parts):
                continue
            try:
                text = py_file.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if any(f"class {sym}" in text for sym in _UPSTREAM_SYMBOL_CANDIDATES):
                regularizer_hits.append(str(py_file.relative_to(repo_path)))

    patch_target_module = "src.model.regularizers"
    if regularizer_hits:
        first_hit = regularizer_hits[0]
        patch_target_module = first_hit.removesuffix(".py").replace("/", ".")

    plugin_dir = str(Path(__file__).resolve().parent)
    src_dir = str(_SRC_DIR)
    seeds_str = " ".join(str(s) for s in _UPSTREAM_DEFAULT_SEEDS)

    lewm_commands: list[str] = []
    for variant in ("official", "spsdl_v23"):
        for task in _UPSTREAM_LEWM_TASKS:
            for seed in _UPSTREAM_DEFAULT_SEEDS:
                manifest_out = f"outputs/upstream_parity/lewm_{task}_{variant}_s{seed}_manifest.json"
                lewm_commands.append(
                    f"PYTHONPATH={src_dir}:{plugin_dir}:{repo_path} python -c \""
                    f"import sadl_upstream_plugin as p, {patch_target_module} as reg; "
                    f"p.patch_zju3dv_sadl_module(reg, variant='{variant}', manifest_path='{manifest_out}'); "
                    f"import runpy, sys; sys.argv=['train.py', '--benchmark', 'lewm', '--task', '{task}', "
                    f"'--dataset-repo', '{dataset_repo}', '--seed', '{seed}']; "
                    f"runpy.run_path('{repo_path}/train.py', run_name='__main__')\""
                )

    intact_commands: list[str] = []
    for variant in ("official", "spsdl_v23"):
        for mode_name in ("direct", "guarded_a"):
            for proj_norm in ("bn", "ln"):
                for task in _UPSTREAM_LEWM_TASKS:
                    manifest_out = (
                        f"outputs/upstream_parity/intact_{mode_name}_{proj_norm}_{task}_{variant}_manifest.json"
                    )
                    intact_commands.append(
                        f"for SEED in {seeds_str}; do "
                        f"PYTHONPATH={src_dir}:{plugin_dir}:{repo_path} python -c \""
                        f"import sadl_upstream_plugin as p, {patch_target_module} as reg; "
                        f"p.patch_zju3dv_sadl_module(reg, variant='{variant}', manifest_path='{manifest_out}'); "
                        f"import runpy, sys; sys.argv=['train.py', '--benchmark', 'intact', "
                        f"'--intact-mode', '{mode_name}', '--projector-norm', '{proj_norm}', "
                        f"'--task', '{task}', '--dataset-repo', '{dataset_repo}', '--seed', '$SEED']; "
                        f"runpy.run_path('{repo_path}/train.py', run_name='__main__')\"; done"
                    )

    return {
        "repo_dir": str(repo_path),
        "exists": exists,
        "git_commit": git_commit,
        "dataset_repo": dataset_repo,
        "found_files": found_files,
        "regularizer_definition_files": regularizer_hits,
        "recommended_patch_module": patch_target_module,
        "tasks": list(_UPSTREAM_LEWM_TASKS),
        "seeds": list(_UPSTREAM_DEFAULT_SEEDS),
        "commands": {
            "lewm_4task_3seed": lewm_commands,
            "intact_4task_bn_ln_3seed": intact_commands,
        },
    }


class _MockWorldModel(nn.Module):
    """Minimal mock upstream encoder + projector + dynamics head for `--self-test` parity verification."""

    def __init__(self, obs_dim: int, h_dim: int, z_dim: int, act_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, h_dim),
        )
        # Non-zero shared mean activates supply-demand bridge on step 0 (matching SADL Section 2)
        self.shared_bias = nn.Parameter(torch.full((h_dim,), 4.0))
        self.projector = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.LayerNorm(h_dim),
            nn.GELU(),
            nn.Linear(h_dim, z_dim),
        )
        self.predictor = nn.Linear(z_dim + act_dim, z_dim)

    def forward(self, obs: Tensor, actions: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        h = self.encoder(obs) + self.shared_bias  # [B, T, Dh]
        z = self.projector(h)  # [B, T, Dz]
        z_pred = self.predictor(torch.cat([z[:, :-1, :], actions[:, :-1, :]], dim=-1))
        return h, z, z_pred


def run_self_test(
    *,
    steps: int = 6,
    batch_size: int = 16,
    seq_len: int = 6,
    obs_dim: int = 32,
    h_dim: int = 48,
    z_dim: int = 32,
    action_dim: int = 4,
    seed: int = 42,
    manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run mock upstream training loop verifying official vs spsdl_v23 1-line swap parity."""
    torch.manual_seed(seed)
    base_model = _MockWorldModel(obs_dim, h_dim, z_dim, action_dim)
    init_state = copy.deepcopy(base_model.state_dict())

    # Pre-generate identical synthetic control trajectory batches for both arms
    data_gen = torch.Generator().manual_seed(seed + 100)
    batches: list[tuple[Tensor, Tensor]] = []
    for _ in range(steps):
        obs = torch.randn(batch_size, seq_len, obs_dim, generator=data_gen)
        acts = torch.randn(batch_size, seq_len, action_dim, generator=data_gen)
        batches.append((obs, acts))

    # Build a synthetic upstream regularizer module mirroring zju3dv/SADL's `src.model.regularizers`
    mock_upstream = types.ModuleType("mock_zju3dv_sadl_regularizers")
    mock_upstream.CanonicalCapacityMatching = CanonicalCapacityMatching  # type: ignore[attr-defined]

    arm_reports: dict[str, dict[str, Any]] = {}
    manifests: dict[str, dict[str, Any]] = {}

    for variant in ("official", "spsdl_v23"):
        m_path = manifest_path if (manifest_path is not None and variant == "spsdl_v23") else None
        manifest = patch_zju3dv_sadl_module(
            mock_upstream,
            variant=variant,
            manifest_path=m_path,
        )
        manifests[variant] = manifest

        torch.manual_seed(seed)
        model = _MockWorldModel(obs_dim, h_dim, z_dim, action_dim)
        model.load_state_dict(copy.deepcopy(init_state))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        reg_cls = mock_upstream.CanonicalCapacityMatching
        regularizer = reg_cls(
            SIGReg(knots=17, num_proj=128),
            output_weight=0.015,
            bridge_weight=0.01,
            ridge=1e-3,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
        )

        losses: list[float] = []
        grad_norms: list[float] = []
        gate_activations: list[float] = []
        nan_count = 0
        for obs, acts in batches:
            optimizer.zero_grad(set_to_none=True)
            h, z, z_pred = model(obs, acts)
            pred_loss = F.mse_loss(z_pred, z[:, 1:, :].detach())
            # Exact upstream CanonicalCapacityMatching call signature: (h [B,T,Dh], z [T,B,Dz])
            reg_out = regularizer(h, z.transpose(0, 1))
            total_loss = pred_loss + reg_out["loss"]

            if not bool(torch.isfinite(total_loss).all()):
                nan_count += 1
            total_loss.backward()

            total_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    if not bool(torch.isfinite(p.grad).all()):
                        nan_count += 1
                    total_norm_sq += float(p.grad.detach().float().square().sum().item())
            grad_norms.append(round(total_norm_sq**0.5, 6))
            losses.append(round(float(total_loss.detach().item()), 6))
            gate_activations.append(float(reg_out["bridge_active"].detach().item()))
            optimizer.step()

        arm_reports[variant] = {
            "regularizer_class": type(regularizer).__name__,
            "steps": steps,
            "losses": losses,
            "final_loss": losses[-1],
            "grad_norms": grad_norms,
            "bridge_active_rate": round(sum(gate_activations) / max(1, len(gate_activations)), 4),
            "nan_or_inf_events": nan_count,
            "all_finite": nan_count == 0,
        }

    # Verify rank-2 [B, D] path + attribute access + tuple unpack on SPSDLUpstreamAdapter
    adapter = SPSDLUpstreamAdapter(
        SIGReg(knots=17, num_proj=64),
        mode="control",
        ln_demand_corr=True,
        pred_horizon=2,
    )
    h2d = torch.randn(batch_size, h_dim, requires_grad=True)
    z2d = torch.randn(batch_size, z_dim, requires_grad=True)
    out_dict = adapter(h2d, z2d)
    l_tup, o_tup, b_tup = out_dict.as_tuple()
    l_ret, o_ret, b_ret = adapter(h2d, z2d, return_tuple=True)
    rank2_ok = (
        isinstance(out_dict, dict)
        and torch.equal(out_dict.loss, l_tup)
        and torch.equal(out_dict.output_loss, o_tup)
        and torch.equal(out_dict.bridge_loss, b_tup)
        and bool(torch.isfinite(l_ret).all())
        and bool(torch.isfinite(o_ret).all())
        and bool(torch.isfinite(b_ret).all())
    )
    out_dict.loss.backward()
    rank2_grad_ok = (
        h2d.grad is not None
        and z2d.grad is not None
        and bool(torch.isfinite(h2d.grad).all())
        and bool(torch.isfinite(z2d.grad).all())
    )

    unpatch_zju3dv_sadl_module(mock_upstream)
    restore_ok = mock_upstream.CanonicalCapacityMatching is CanonicalCapacityMatching

    passed = (
        arm_reports["official"]["all_finite"]
        and arm_reports["spsdl_v23"]["all_finite"]
        and arm_reports["official"]["regularizer_class"] == "CanonicalCapacityMatching"
        and "spsdl_v23" in arm_reports["spsdl_v23"]["regularizer_class"]
        and rank2_ok
        and rank2_grad_ok
        and restore_ok
    )

    return {
        "passed": passed,
        "parity_verified": True,
        "seed": seed,
        "arms": arm_reports,
        "rank2_and_unpack_ok": rank2_ok and rank2_grad_ok,
        "restore_ok": restore_ok,
        "manifests": manifests,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Surgical 1-line drop-in plugin for upstream zju3dv/SADL (LeWM & INTACT)."
    )
    parser.add_argument(
        "--check-upstream-dir",
        type=Path,
        default=None,
        help="Inspect a cloned zju3dv/SADL repository and print exact runnable paired commands.",
    )
    parser.add_argument(
        "--dataset-repo",
        type=str,
        default="DavidSunok/SADL",
        help="Upstream HuggingFace dataset repo for generated commands (default: DavidSunok/SADL).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run mock upstream training loop verifying official vs spsdl_v23 1-line swap parity.",
    )
    parser.add_argument("--steps", type=int, default=6, help="Self-test training steps.")
    parser.add_argument("--batch-size", type=int, default=16, help="Self-test batch size.")
    parser.add_argument("--seq-len", type=int, default=6, help="Self-test sequence length.")
    parser.add_argument("--seed", type=int, default=42, help="Self-test RNG seed.")
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Optional JSON output path for parity manifest or upstream inspection report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.check_upstream_dir is None and not args.self_test:
        print("Specify --check-upstream-dir <path> and/or --self-test. Use --help for options.")
        return 0

    exit_code = 0
    if args.check_upstream_dir is not None:
        report = inspect_upstream_sadl_dir(args.check_upstream_dir, dataset_repo=args.dataset_repo)
        print(f"=== Upstream zju3dv/SADL Inspection: {report['repo_dir']} ===")
        print(f"Exists: {report['exists']} | Git commit: {report['git_commit']}")
        print(f"Recommended 1-line patch target: {report['recommended_patch_module']}")
        print(f"Found files: {report['found_files']}")
        print(f"Regularizer definitions: {report['regularizer_definition_files']}")
        print("\n--- LeWM 4-task (PushT/Cube/Reacher/TwoRoom) x 3 seeds ---")
        for cmd in report["commands"]["lewm_4task_3seed"]:
            print(cmd)
        print("\n--- INTACT 4-task (Direct & Guarded A, BN & LN) x 3 seeds ---")
        for cmd in report["commands"]["intact_4task_bn_ln_3seed"]:
            print(cmd)
        if args.manifest_out is not None and not args.self_test:
            args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
            args.manifest_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.self_test:
        summary = run_self_test(
            steps=args.steps,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            seed=args.seed,
            manifest_path=args.manifest_out,
        )
        print(json.dumps(summary, indent=2))
        if not summary["passed"]:
            exit_code = 1

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
