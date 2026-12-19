"""Static-shape torch.compile inference wrapper and latency/parity benchmarking for embodied policies.

Designed to eliminate Python kernel-dispatch overhead (~2.5 ms on H200) via static-shape
`torch.compile(..., mode="reduce-overhead")` (CUDA Graphs + Triton fusion) while strictly
verifying numerical parity against eager FP32 execution.
"""

from __future__ import annotations

import statistics
import time
from typing import Any

import torch
from torch import Tensor, nn

from platonic_jepa.embodied.architecture import PlatonicEmbodiedWorldModel


class StaticActStepModule(nn.Module):
    """Branch-free static-tensor single-step wrapper suitable for CUDA-Graph `torch.compile`.

    Avoids Python `None` control-flow branches inside the compiled region by taking explicit
    fixed-shape tensors `(z_anchor, prev_z, has_anchor, has_prev)` and an optional `mem_hidden`.
    """

    def __init__(self, model: PlatonicEmbodiedWorldModel) -> None:
        super().__init__()
        self.model = model
        self.use_memory = bool(model.use_memory)
        self.use_stateless_progress = bool(model.use_stateless_progress)
        self.chunk_steps = int(model.chunk_steps)
        self.single_act_dim = int(model.single_act_dim)

    def forward(
        self,
        agentview: Tensor,
        wrist: Tensor,
        proprio: Tensor,
        prev_action: Tensor,
        e_siglip: Tensor,
        z_anchor: Tensor,
        prev_z: Tensor,
        has_anchor: Tensor,
        has_prev: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        _, z_t = self.model.encode_single(agentview, wrist, proprio, e_siglip=e_siglip)
        z_f = z_t.float()
        prev_emb = self.model.action_emb(prev_action.float())

        eff_anchor = torch.where(has_anchor > 0.5, z_anchor, z_f)
        if self.use_stateless_progress:
            mem_state: Tensor | None = torch.where(has_prev > 0.5, z_f - prev_z, torch.zeros_like(z_f))
        elif self.use_memory and self.model.memory_gru is not None:
            gru_in = torch.cat([z_f, prev_emb], dim=-1).unsqueeze(1)
            h_in = torch.where(has_prev > 0.5, prev_z, torch.zeros_like(z_f)).unsqueeze(0)
            mem_out, next_h = self.model.memory_gru(gru_in, h_in)
            mem_state = mem_out[:, 0]
            z_out_state = next_h[0]
            m_t, _, _ = self.model.tangent_field(
                z_f,
                e_siglip,
                z_anchor=eff_anchor,
                mem_state=mem_state,
                detach_state=True,
            )
            mean, _ = self.model.motor_head(z_f, m_t, prev_emb, mem_state=mem_state)
            act_chunk = mean.view(-1, self.chunk_steps, self.single_act_dim).clamp(-1.0, 1.0)
            return act_chunk, z_f, z_out_state
        else:
            mem_state = None

        m_t, _, _ = self.model.tangent_field(
            z_f,
            e_siglip,
            z_anchor=eff_anchor,
            mem_state=mem_state,
            detach_state=True,
        )
        mean, _ = self.model.motor_head(z_f, m_t, prev_emb, mem_state=mem_state)
        act_chunk = mean.view(-1, self.chunk_steps, self.single_act_dim).clamp(-1.0, 1.0)
        return act_chunk, z_f, z_f


class CompiledEmbodiedPolicy:
    """Drop-in stateful runner supporting eager/bf16/torch.compile with graceful fallback."""

    def __init__(
        self,
        model: PlatonicEmbodiedWorldModel,
        *,
        mode: str = "eager",
        dtype: str = "fp32",
        device: torch.device | str = "cpu",
    ) -> None:
        if mode not in {"eager", "compile_default", "compile_reduce_overhead"}:
            raise ValueError(f"Unsupported mode: {mode}")
        if dtype not in {"fp32", "bf16"}:
            raise ValueError(f"Unsupported dtype: {dtype}")
        self.device = torch.device(device)
        self.mode = mode
        self.dtype_name = dtype
        self.use_bf16 = dtype == "bf16" and self.device.type == "cuda"
        self.model = model.to(self.device).eval()
        self.embed_dim = int(model.embed_dim)
        self.wrapper = StaticActStepModule(self.model).to(self.device).eval()

        self.compiled_ok = False
        self.fallback_reason: str | None = None
        self._step_fn: Any = self.wrapper

        if mode != "eager":
            compile_mode = "reduce-overhead" if mode == "compile_reduce_overhead" else "default"
            if not hasattr(torch, "compile"):
                self.fallback_reason = "torch.compile unavailable"
            else:
                try:
                    self._step_fn = torch.compile(self.wrapper, mode=compile_mode, fullgraph=False)
                    self.compiled_ok = True
                except Exception as exc:  # pragma: no cover - defensive runtime fallback
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"
                    self._step_fn = self.wrapper

        self._zero_state = torch.zeros((1, self.embed_dim), device=self.device, dtype=torch.float32)
        self._flag_zero = torch.zeros((1, 1), device=self.device, dtype=torch.float32)
        self._flag_one = torch.ones((1, 1), device=self.device, dtype=torch.float32)
        self.z_anchor: Tensor | None = None
        self.prev_state: Tensor | None = None

    def reset(self) -> None:
        self.z_anchor = None
        self.prev_state = None

    @torch.inference_mode()
    def act_step(
        self,
        agentview: Tensor,
        wrist: Tensor,
        proprio: Tensor,
        prev_action: Tensor,
        e_siglip: Tensor,
    ) -> tuple[Tensor, Tensor]:
        z_anc = self._zero_state if self.z_anchor is None else self.z_anchor
        prev_s = self._zero_state if self.prev_state is None else self.prev_state
        f_anc = self._flag_zero if self.z_anchor is None else self._flag_one
        f_prev = self._flag_zero if self.prev_state is None else self._flag_one

        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            try:
                if (
                    self.compiled_ok
                    and self.mode == "compile_reduce_overhead"
                    and hasattr(torch, "compiler")
                    and hasattr(torch.compiler, "cudagraph_mark_step_begin")
                ):
                    torch.compiler.cudagraph_mark_step_begin()
                act_chunk, z_t, next_state = self._step_fn(
                    agentview, wrist, proprio, prev_action, e_siglip, z_anc, prev_s, f_anc, f_prev
                )
            except Exception as exc:
                # Graceful fallback if inductor/triton backend fails on local CPU/macOS
                self.compiled_ok = False
                self.fallback_reason = f"{type(exc).__name__}: {exc}"
                self._step_fn = self.wrapper
                act_chunk, z_t, next_state = self.wrapper(
                    agentview, wrist, proprio, prev_action, e_siglip, z_anc, prev_s, f_anc, f_prev
                )

        # Clone outputs so CUDA-graph static buffer reuse never aliases across ticks
        act_out = act_chunk.detach().clone()
        z_out = z_t.detach().clone()
        state_out = next_state.detach().clone()
        if self.z_anchor is None:
            self.z_anchor = z_out
        self.prev_state = state_out
        return act_out, z_out


@torch.inference_mode()
def benchmark_policy_latency(
    model: PlatonicEmbodiedWorldModel,
    *,
    modes: tuple[tuple[str, str], ...] = (
        ("eager", "fp32"),
        ("eager", "bf16"),
        ("compile_default", "bf16"),
        ("compile_reduce_overhead", "bf16"),
    ),
    device: torch.device | str = "cpu",
    warmup: int = 15,
    iters: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Benchmark steady-state single-step policy latency + exact numerical parity vs eager FP32."""
    dev = torch.device(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    av = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, generator=g).to(dev)
    wr = torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, generator=g).to(dev)
    pr = torch.randn((1, 12), generator=g).to(dev)
    prev_act = torch.randn((1, model.action_dim), generator=g).to(dev)
    e_siglip = torch.randn((1, model.tangent_field.siglip_dim), generator=g).to(dev)

    # Reference output from native model.act_step (2 ticks: tick0 + tick1)
    model = model.to(dev).eval()
    ref_c0, ref_z0, _, ref_h0 = model.act_step(av, wr, pr, prev_act, e_siglip)
    ref_c1, _, _, _ = model.act_step(av, wr, pr, prev_act, e_siglip, z_anchor=ref_z0, mem_hidden=ref_h0)

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "decomposed_motion_head": bool(model.decomposed_motion_head),
        "odd_symmetric_motion": bool(model.odd_symmetric_motion),
        "warmup": int(warmup),
        "iters": int(iters),
        "modes": {},
    }

    for mode, dtype in modes:
        key = f"{mode}_{dtype}"
        policy = CompiledEmbodiedPolicy(model, mode=mode, dtype=dtype, device=dev)

        # Numerical parity on 2-step sequence (covers initial anchor + stateful progress step)
        policy.reset()
        c0, _ = policy.act_step(av, wr, pr, prev_act, e_siglip)
        c1, _ = policy.act_step(av, wr, pr, prev_act, e_siglip)
        diff0 = float((c0.float() - ref_c0.float()).abs().max().item())
        diff1 = float((c1.float() - ref_c1.float()).abs().max().item())
        max_diff = max(diff0, diff1)

        # Warmup
        for _ in range(max(1, int(warmup))):
            policy.act_step(av, wr, pr, prev_act, e_siglip)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        # Timed steady-state loop
        times_ms: list[float] = []
        for _ in range(max(1, int(iters))):
            t0 = time.perf_counter()
            policy.act_step(av, wr, pr, prev_act, e_siglip)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

        times_sorted = sorted(times_ms)
        p50 = statistics.median(times_sorted)
        p95 = times_sorted[min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))]
        mean_ms = float(sum(times_sorted) / len(times_sorted))
        results["modes"][key] = {
            "mode": mode,
            "dtype": dtype,
            "compiled_ok": bool(policy.compiled_ok),
            "fallback_reason": policy.fallback_reason,
            "max_abs_diff_vs_eager_fp32": round(max_diff, 6),
            "mean_ms": round(mean_ms, 3),
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "hz_mean": round(1000.0 / max(mean_ms, 1e-4), 1),
        }

    return results
