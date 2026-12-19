"""Standalone torch.compile inference latency & numerical parity benchmark for embodied world models.

Benchmarks `eager_fp32`, `eager_bf16`, `compile_default_bf16`, and `compile_reduce_overhead_bf16`
on a saved LIBERO `.pt` checkpoint (or `--smoke` synthetic model) to verify the ~2 ms real-time target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from platonic_jepa.embodied.architecture import PlatonicEmbodiedWorldModel
from platonic_jepa.embodied.inference import benchmark_policy_latency


def _build_model_from_ckpt(ckpt_path: Path) -> PlatonicEmbodiedWorldModel:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = payload["spec"]
    model = PlatonicEmbodiedWorldModel(
        proprio_dim=12,
        embed_dim=256,
        chunk_steps=5,
        single_act_dim=7,
        siglip_dim=768,
        fiber_rank=16,
        projector_norm=spec["norm"],
        use_memory=spec["use_memory"],
        use_stateless_progress=spec.get("use_stateless_progress", False),
        use_dual_cam_encoders=spec.get("use_dual_cam_encoders", False),
        use_lang_film=spec["use_lang_film"],
        odd_symmetric_motion=spec.get("odd_symmetric_motion", False),
        decomposed_motion_head=spec.get("decomposed_motion_head", False),
        even_ratio_cap=spec.get("even_ratio_cap", 0.70),
        max_seq_len=max(16, spec["window_chunks"] + 2),
        w_lex=payload["w_lex"],
        u_act=payload["u_act"],
        pretrained_backbone=False,
    )
    model.load_state_dict(payload["model_state"])
    return model.eval()


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark torch.compile latency & parity on embodied world models")
    p.add_argument("--ckpt", type=Path, default=None, help="Path to saved variant .pt checkpoint")
    p.add_argument("--smoke", action="store_true", help="Use freshly initialized synthetic model")
    p.add_argument("--decomposed-head", action="store_true", help="Enable decomposed motor head in --smoke mode")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--out", type=Path, default=None, help="Optional JSON output receipt path")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.ckpt is not None:
        model = _build_model_from_ckpt(args.ckpt)
        source = str(args.ckpt)
    elif args.smoke:
        q, _ = torch.linalg.qr(torch.randn(768, 7))
        model = PlatonicEmbodiedWorldModel(
            proprio_dim=12,
            embed_dim=256,
            chunk_steps=5,
            single_act_dim=7,
            siglip_dim=768,
            fiber_rank=16,
            projector_norm="ln",
            use_memory=False,
            use_stateless_progress=True,
            use_dual_cam_encoders=True,
            use_lang_film=False,
            decomposed_motion_head=args.decomposed_head,
            w_lex=q,
            u_act=q,
            pretrained_backbone=False,
        ).eval()
        source = "smoke_synthetic"
    else:
        raise SystemExit("Provide --ckpt <path> or --smoke")

    modes = (
        (("eager", "fp32"), ("eager", "bf16"), ("compile_default", "bf16"), ("compile_reduce_overhead", "bf16"))
        if device.type == "cuda"
        else (("eager", "fp32"), ("compile_default", "fp32"))
    )
    report: dict[str, Any] = benchmark_policy_latency(
        model,
        modes=modes,
        device=device,
        warmup=args.warmup,
        iters=args.iters,
    )
    report["source"] = source
    print(json.dumps(report, indent=2), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
