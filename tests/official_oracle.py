"""Explicit CPU audit against an independent zju3dv/SADL checkout.

SADL_REFERENCE_ROOT=/path/to/sadl PYTHONPATH=src python -m pytest tests/official_oracle.py
Set SADL_PARITY_REPORT to save the successful checks as JSON.
"""

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from platonic_jepa.losses.sadl import OfficialSADL

SHA = "45dc31a0c7019231932fe28dce28d49037a8cdda"
FILES = {
    "engine.py": "9a435c181196381d8098b73bf21ad2ba10d48cb1303d6514c4f6f1f7b50fec7c",
    "normalization.py": "4a4861108972ff393dcc334ffc2c5498a37021ab9a350bd12061e197dffc2319",
    "model/module.py": "aaae604d9d66159543c1c141dc3e3f95e9dabfb3d81ec3245aa734d66752b436",
    "model/collapse_study/regularizers.py": "bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e",
    "kernels/sadl_execution.py": "f78c529c4338f4df634ac2e2ba85c584615c826ecb5689e52b5e2cceefe1ae5e",
}


def _load_upstream(patch):
    root = os.environ.get("SADL_REFERENCE_ROOT")
    if not root:
        pytest.fail(f"Set SADL_REFERENCE_ROOT to an independent checkout of {SHA}")
    src = Path(root).resolve() / "src"
    for name, digest in FILES.items():
        assert hashlib.sha256((src / name).read_bytes()).hexdigest() == digest, name

    def load(name):
        spec = importlib.util.spec_from_file_location("_ref_" + Path(name).stem, src / name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    # The official engine modifies sys.path and imports these top-level names.
    patch.setattr(sys, "path", sys.path.copy())
    norm = load("normalization.py")
    model = load("model/module.py")
    patch.setitem(sys.modules, "normalization", norm)
    patch.setitem(sys.modules, "module", model)
    return SimpleNamespace(
        norm=norm,
        model=model,
        engine=load("engine.py"),
        stream=load("kernels/sadl_execution.py"),
        reg=load("model/collapse_study/regularizers.py"),
    )


def _upstream_loss(up, seed, execution):
    sigreg = up.model.SIGReg(knots=17, num_proj=1024)
    if execution == "streaming":
        up.stream.configure_streaming_sigreg(sigreg, compile_kernels=False)
    owner = SimpleNamespace(
        contract={"seed": seed},
        regularizer=up.reg.CanonicalCapacityMatching(
            sigreg,
            output_weight=0.015,
            bridge_weight=0.01,
            ridge=1e-3,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
        ),
    )

    def run(h, z, step):
        return up.engine.MixedModel._regularize_group(owner, h, z, step)

    return run


def _identical(a, b, label):
    assert a.requires_grad == b.requires_grad, label
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), label
    torch.testing.assert_close(a, b, rtol=0, atol=0, msg=lambda msg: f"{label}: {msg}")

    # Distinguish positive and negative zero and reject dtype changes.
    def raw(x):
        return x.detach().contiguous().reshape(-1).view(torch.uint8)

    assert torch.equal(raw(a), raw(b)), f"bit mismatch in {label}"


def _all_fields(local, ref):
    assert len(ref) == 40 and local.keys() == ref.keys()
    for key in ref:
        _identical(local[key], ref[key], key)
    return max((local[k].detach() - ref[k].detach()).abs().item() for k in ref)


def _inputs():
    # Deliberately reuse one loss object for same shape, tail and recovery.
    h = torch.randn(13, 3, 8)
    z = torch.randn(13, 3, 5)
    yield "normal", h, z
    yield "v2-fused", h[:, :1], z[:, :1]
    yield "next-step", h, z
    yield "shuffled-z", h, z.roll(1, dims=0)
    yield "strided", h.transpose(0, 1), z.transpose(0, 1)
    yield "tail", h[:3], z[:3]
    yield "one-window", h[:1], z[:1]
    yield "recovery", h, z
    yield "low-rank", h[..., :2] @ torch.randn(2, 8), z
    yield "joint-zero", torch.zeros_like(h), torch.zeros_like(z)
    yield "constant-h", torch.ones_like(h), z
    yield "zero-z", h, torch.zeros_like(z)
    yield "bf16-input", h.bfloat16(), z.bfloat16()
    eye = torch.eye(32)
    axis = torch.stack((eye, -eye), 1).reshape(64, 1, 32)
    yield "repeated-spectrum", axis, axis.clone()
    yield "shared-bias", (100 + axis) / 128, axis
    yield "aligned", h, h.clone()
    yield "wider-z", z, h
    yield "published-width", torch.randn(32, 8, 192), torch.randn(32, 8, 192)


def _check_leaves(candidate, reference):
    records = []
    for step, (name, h, z) in enumerate(_inputs()):
        h, z = h.detach().requires_grad_(), z.detach().requires_grad_()
        hc = h.detach().clone().requires_grad_()
        zc = z.detach().clone().requires_grad_()
        rng = torch.get_rng_state()
        ref = reference(h, z, step)
        _identical(torch.get_rng_state(), rng, "upstream RNG")
        local = (
            candidate(hc[:, 0], zc[:, 0], step=step) if name == "v2-fused" else candidate(hc, zc, step=step)
        )
        _identical(torch.get_rng_state(), rng, "local RNG")
        error = _all_fields(local, ref)
        for key in ("rvp_loss", "loss"):

            def gradients(output, leaves):
                return torch.autograd.grad(output[key], leaves, retain_graph=key != "loss", allow_unused=True)

            dh, dz = gradients(local, (hc, zc))
            rh, rz = gradients(ref, (h, z))
            _identical(dh, rh, "dH " + key)
            error = max(error, (dh - rh).abs().max().item())
            if key == "rvp_loss":
                assert rz is None and dz is None
            else:
                _identical(dz, rz, "dZ " + key)
                error = max(error, (dz - rz).abs().max().item())
        records.append(
            {
                "case": name,
                "max_abs_error": error,
                "step": step,
                "h": list(h.shape),
                "z": list(z.shape),
                "d0": ref["output_collapse_reference"].item(),
                "supply_loss": ref["spectral_penalty"].item(),
                "q": ref["target_capacity"].item(),
                "k": ref["mincut_capacity"].item(),
            }
        )
    return records


def _check_parameter_gradients(candidate, reference):
    # A common differentiable input map isolates the chain rule upstream of
    # the regularizer, independent of either repository's projector topology.
    x = torch.randn(21, 6)
    wh, wz = torch.randn(6, 8), torch.randn(6, 5)

    def gradients(loss, paired):
        a, b = wh.clone().requires_grad_(), wz.clone().requires_grad_()
        h, z = x @ a + 20, x @ b
        if paired:
            h, z = h[:, None], z[:, None]
        return torch.autograd.grad(loss(h, z, 37)["loss"], (a, b))

    expected = gradients(reference, True)
    actual = gradients(candidate, False)
    for label, value, ref in zip(("dWh", "dWz"), actual, expected, strict=True):
        assert torch.count_nonzero(ref)
        _identical(value, ref, label)


def test_official_cpu_parity(monkeypatch):
    report = {
        "commit": SHA,
        "torch": str(torch.__version__),
        "device": "cpu",
        "compile_kernels": False,
        "fields_per_case": 40,
        "paths": {},
    }
    with torch.random.fork_rng(devices=[]):
        for execution in ("eager", "streaming"):
            # Explicitly restore the original module names before calling candidate.
            with monkeypatch.context() as patch:
                up = _load_upstream(patch)
                reference = _upstream_loss(up, 3072, execution)
            torch.manual_seed(102)
            candidate = OfficialSADL(seed=3072, execution=execution, enabled=True)
            cases = _check_leaves(candidate, reference)
            _check_parameter_gradients(candidate, reference)
            report["paths"][execution] = {
                "parameter_gradients_bitwise_identical": True,
                "cases": cases,
                "max_abs_error": max(c["max_abs_error"] for c in cases),
                "bitwise_identical": True,
            }
    target = os.getenv("SADL_PARITY_REPORT")
    if target:
        path = Path(target)
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
