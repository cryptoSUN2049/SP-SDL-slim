"""Zero-invasion 1-line upstream control runner for zju3dv/SADL (INTACT 4-task & LeWM 4-task + CEM).

Supports apples-to-apples 1-GPU (exact `global_batch=256`, `micro_batch=256`, `accumulation=1`)
or multi-GPU execution of unmodified `zju3dv/SADL` with:
  - `--variant official`       (upstream `CanonicalCapacityMatching` untouched)
  - `--variant spsdl_v31`      (frozen `FREEZE-v3.1.json` plugin)
  - `--variant spsdl_v31_perf` (isolated zero-sync `v3.1-perf` plugin)
  - `--variant spsdl_v33`      (isolated causal forward `H -> sg(Z)` `v3.3` plugin, 0 CUDA syncs)
  - `--proj-norm bn | ln`      (official BatchNorm1d track or runtime LayerNorm projector track)
  - `--max-steps N`            (optional L5 smoke cap, e.g. 200 steps)
  - `--run-eval`               (automatically runs upstream `evaluate.py` on all exported tasks)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def make_single_gpu_matrix(
    src_matrix: Path,
    dst_matrix: Path,
    *,
    workers: int = 6,
    execution: str = "native",
    max_steps: int | None = None,
) -> Path:
    """Adapt upstream 4-GPU `matrix.json` to exact 1-GPU global_batch=256 parity without editing upstream."""
    data = json.loads(src_matrix.read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for key, cell in data.items():
        c = dict(cell)
        c["world_size"] = 1
        c["micro_batch"] = int(c["global_batch"])
        c["accumulation"] = 1
        c["execution"] = execution
        c["workers"] = int(workers)
        if max_steps is not None and max_steps > 0:
            c["_max_steps_smoke"] = int(max_steps)
        out[key] = c
    dst_matrix.parent.mkdir(parents=True, exist_ok=True)
    dst_matrix.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return dst_matrix


def run_upstream_eval(
    *,
    sadl_root: Path,
    run_dir: Path,
    tasks: list[str],
    data_dir: Path,
    planners: list[str],
    seeds: list[int],
    episodes: int,
) -> dict[str, Any]:
    """Run unmodified upstream `zju3dv/SADL/evaluate.py` on every exported task and summarize Macro SR."""
    summary: dict[str, Any] = {"run_dir": str(run_dir), "planners": {}}
    for planner in planners:
        per_task: dict[str, Any] = {}
        rates: list[float] = []
        for task in tasks:
            ckpt = run_dir / "exports" / task
            if not ckpt.is_dir():
                raise FileNotFoundError(f"Missing exported checkpoint directory: {ckpt}")
            out_json = run_dir / f"eval_{task}_{planner}.json"
            out_log = run_dir / f"eval_{task}_{planner}.log"
            cmd = [
                sys.executable,
                "-u",
                str(sadl_root / "evaluate.py"),
                "--checkpoint",
                str(ckpt),
                "--task",
                task,
                "--data-dir",
                str(data_dir),
                "--planner",
                planner,
                "--seeds",
                *(str(s) for s in seeds),
                "--episodes",
                str(episodes),
                "--output",
                str(out_json),
            ]
            print(f"[EVAL {planner}:{task}] {' '.join(cmd)}", flush=True)
            with out_log.open("w", encoding="utf-8") as logf:
                proc = subprocess.run(
                    cmd,
                    cwd=str(sadl_root),
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if proc.returncode != 0:
                tail = out_log.read_text(encoding="utf-8", errors="ignore").splitlines()[-25:]
                raise RuntimeError(
                    f"evaluate.py failed for {task}/{planner} (rc={proc.returncode}):\n" + "\n".join(tail)
                )
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            sr = float(payload["success_rate"])
            per_task[task] = {
                "success_rate": sr,
                "seeds": payload.get("seeds", []),
                "output_json": str(out_json),
            }
            rates.append(sr)
            print(f"[EVAL DONE {planner}:{task}] success_rate={sr:.2f}%", flush=True)
        macro = sum(rates) / max(len(rates), 1)
        summary["planners"][planner] = {"macro_success_rate": round(macro, 4), "tasks": per_task}
        print(f"[EVAL MACRO {planner}] {macro:.2f}% over {len(rates)} tasks", flush=True)

    (run_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-invasion upstream zju3dv/SADL runner for SP-SDL v3.3")
    parser.add_argument("--sadl-root", type=Path, required=True, help="Path to unmodified zju3dv/SADL clone")
    parser.add_argument("--spsdl-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cell", required=True, help="Cell key in zju3dv/SADL src/matrix.json")
    parser.add_argument(
        "--variant",
        choices=["official", "spsdl_v31", "spsdl_v31_perf", "spsdl_v33"],
        required=True,
    )
    parser.add_argument("--proj-norm", choices=["bn", "ln"], default="bn")
    parser.add_argument("--datasets", type=Path, required=True, help="Path to datasets.json manifest")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for this run")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--execution", choices=["native", "sadl_portable", "sadl_fast"], default="native")
    parser.add_argument("--max-steps", type=int, default=0, help="If >0, run L5 smoke capped at N steps")
    parser.add_argument("--resume", action="store_true", help="Resume from last.ckpt if present")
    parser.add_argument("--run-eval", action="store_true", help="Run upstream evaluate.py after training")
    parser.add_argument("--eval-data-dir", type=Path, default=None, help="Directory containing *.h5 for evaluate.py")
    parser.add_argument("--eval-planners", nargs="*", default=None, help="Override planners (default auto by cell)")
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[0, 1, 42])
    parser.add_argument("--eval-episodes", type=int, default=100)
    args = parser.parse_args()

    sadl_root = args.sadl_root.resolve()
    spsdl_root = args.spsdl_root.resolve()
    for p in (spsdl_root / "src", spsdl_root / "scripts", sadl_root / "src", sadl_root / "src" / "model"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    os.environ.setdefault("INTACT_HDF5_STRIDED_READ", "1")
    os.environ.setdefault("INTACT_SKIP_UNUSED_PATCH_MEAN", "1")
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    args.output.mkdir(parents=True, exist_ok=True)

    # 1. Patch upstream CanonicalCapacityMatching in-memory (zero edits to zju3dv/SADL or FREEZE-v3.1)
    if args.variant != "official":
        import collapse_study
        import collapse_study.regularizers as cs_reg
        import spsdl_v33_upstream_plugin as v33_plugin

        manifest_path = args.output / f"plugin_manifest_{args.variant}.json"
        v33_plugin.patch_upstream_sadl_candidate(
            cs_reg,
            variant=args.variant,
            pred_weight=0.0,
            z_layout="tbd",
            manifest_path=manifest_path,
        )
        collapse_study.CanonicalCapacityMatching = cs_reg.CanonicalCapacityMatching
        print(
            f"[PLUGIN OK] Patched collapse_study.CanonicalCapacityMatching -> {args.variant} "
            f"(z_layout=tbd, pred_weight=0.0, manifest={manifest_path})",
            flush=True,
        )

    import torch
    import train_mixed

    # 2. Optional LayerNorm projector track (runtime override, zero edits to upstream files)
    if args.proj_norm == "ln":
        def configure_ln(c: dict[str, Any], paths: dict[str, Any], out: Path, rank: int):
            del rank
            import hydra
            from engine import RUNTIME
            from hydra import compose, initialize_config_dir
            from omegaconf import OmegaConf, open_dict
            from protocol import FOUR
            from sampling import IndexedSubset, save_split
            from train import build_dataset

            c_ln = dict(c)
            c_ln["pred_proj_norm"] = "none"
            cfgs, datasets, identities = [], [], []
            for task in c_ln["tasks"]:
                path = Path(paths[task]["train"]).resolve(strict=True)
                with initialize_config_dir(version_base=None, config_dir=str(RUNTIME / "config/train")):
                    cfg = compose(config_name="intact_goal", overrides=[f"data=cotrain_{task}"])
                with open_dict(cfg):
                    cfg.data.dataset.name = str(path)
                    cfg.data.dataset.keys_to_load = ["pixels", "action"]
                    cfg.data.dataset.keys_to_cache = ["action"]
                    cfg.seed = c_ln["seed"]
                    cfg.num_frames, cfg.img_size = c_ln["frames"], c_ln["image_size"]
                    cfg.history_size, cfg.embed_dim = c_ln["history_size"], c_ln["latent_dim"]
                    cfg.data.dataset.frameskip = c_ln["frameskip"]
                    cfg.model.encoder_sdpa_layers = c_ln["encoder_sdpa"]
                    cfg.model.predictor_sdpa_backend = c_ln["predictor_sdpa"]
                    cfg.model.projector.norm_fn = {"_target_": "torch.nn.LayerNorm", "_partial_": True}
                    cfg.model.pred_proj.norm_fn = None
                    cfg.loss.sigreg.weight = c_ln["sigreg_weight"]
                    if c_ln["objective"] == "lewm":
                        cfg.loss.intent.local_weight = 0.0
                        cfg.loss.intent.goal_weight = 0.0
                    cfg.optimizer.lr, cfg.optimizer.weight_decay = c_ln["lr"], c_ln["weight_decay"]
                    cfg.loader.num_workers = c_ln["workers"]
                    cfg.loader.batch_size = c_ln["micro_batch"]
                dataset = build_dataset(cfg)
                split_seed = c_ln["seed"] + 100 * FOUR.index(task)
                save_split(out / "splits", task, len(dataset), c_ln["train_fraction"], split_seed)
                train_file = out / "splits" / f"{task}_train.npy"
                subset = IndexedSubset(dataset, train_file)
                identities.append(
                    dict(
                        task=task,
                        path=str(path),
                        size=path.stat().st_size,
                        mtime_ns=path.stat().st_mtime_ns,
                        total_windows=len(dataset),
                        train_windows=len(subset),
                        split_seed=split_seed,
                    )
                )
                train_mixed.atomic_json(
                    out / "action_stats" / f"{task}.json",
                    dict(
                        mean=dataset.action_mean.flatten().tolist(),
                        std=dataset.action_std.flatten().tolist(),
                        ddof=1,
                    ),
                )
                OmegaConf.save(cfg, out / f"{task}_resolved.yaml", resolve=True)
                cfgs.append(cfg)
                datasets.append(subset)

            torch.manual_seed(c_ln["seed"])
            maximum = max(int(cfg.model.intent_actor.action_dim) for cfg in cfgs)
            for cfg in cfgs:
                with open_dict(cfg):
                    task_dim = int(cfg.model.intent_actor.action_dim)
                    cfg.model._target_ = "shared_model.SharedJEPA"
                    cfg.model.action_encoder.input_dim = maximum
                    cfg.model.intent_actor.action_dim = maximum
                    cfg.model.task_action_dim = task_dim
                    for key in ("downstream", "core_depth", "core_heads", "actor_hidden", "actor_experts"):
                        cfg.model[key] = c_ln[key]
            shared_cfg = copy.deepcopy(cfgs[0].model)
            shared_cfg.task_action_dim = 0
            models = [hydra.utils.instantiate(shared_cfg)]
            for task, cfg in zip(c_ln["tasks"], cfgs):
                OmegaConf.save(cfg, out / f"{task}_resolved.yaml", resolve=True)
            print("[LN TRACK OK] Visual projector uses LayerNorm (pred_proj_norm=none)", flush=True)
            return cfgs, datasets, identities, models

        train_mixed.configure = configure_ln

    # 3. Materialize 1-GPU matrix copy with exact global_batch=256
    matrix_path = args.output / "matrix_1gpu.json"
    make_single_gpu_matrix(
        sadl_root / "src" / "matrix.json",
        matrix_path,
        workers=args.workers,
        execution=args.execution,
        max_steps=args.max_steps if args.max_steps > 0 else None,
    )
    matrix_data = json.loads(matrix_path.read_text(encoding="utf-8"))
    if args.cell not in matrix_data:
        raise KeyError(f"Cell {args.cell!r} not found in {sadl_root / 'src' / 'matrix.json'}")
    if args.proj_norm == "ln":
        matrix_data[args.cell]["pred_proj_norm"] = "none"
        matrix_path.write_text(json.dumps(matrix_data, indent=2) + "\n", encoding="utf-8")

    # 4. Optional L5 capped smoke run (zero edits to upstream train_mixed)
    if args.max_steps > 0:
        from engine import MixedModel
        from sampling import MixedDataset, MixedSampler

        c = dict(matrix_data[args.cell])
        paths = json.loads(args.datasets.read_text(encoding="utf-8"))
        out = args.output
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfgs, datasets, _identities, models = train_mixed.configure(c, paths, out, 0)
        dataset = MixedDataset(datasets, c["tasks"])
        sampler = MixedSampler(dataset, c["seed"], c["global_batch"], 1, 0, c["sampling"])
        total_steps = min(int(args.max_steps), int(sampler.steps))
        model = MixedModel(models, cfgs, c).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
        loader = train_mixed.make_loader(dataset, sampler, c)
        prefetcher = train_mixed.CudaPrefetcher(iter(loader), c, device)

        rows: list[dict[str, Any]] = []
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        model.train()
        for step in range(total_steps):
            opt.zero_grad(set_to_none=True)
            valid = min(sampler.global_batch, len(sampler.order) - step * sampler.global_batch)
            train_mixed.STEP_LAYOUT.update(
                valid_windows=valid,
                rank_windows=[valid],
                group_windows=[valid],
                regularizer_windows=[valid],
            )
            for pg in opt.param_groups:
                pg["lr"] = train_mixed.learning_rate(c, step, sampler.steps)
            metrics = train_mixed.backward_step(model, [next(prefetcher)], step)
            train_mixed.sum_gradients(model.parameters())
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            opt.step()
            if (step + 1) % 25 == 0 or step == 0 or step + 1 == total_steps:
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - t0
                row = {
                    "step": step + 1,
                    "steps": total_steps,
                    "elapsed_s": round(elapsed, 2),
                    "ms_per_step": round(1000.0 * elapsed / (step + 1), 2),
                    "grad_norm": round(float(gn), 4),
                    "peak_gib": round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
                    **{k: round(float(v), 5) for k, v in metrics.items() if torch.is_tensor(v) and v.numel() == 1},
                }
                rows.append(row)
                print(f"[L5 SMOKE {args.cell} {args.variant}:{args.proj_norm}] {json.dumps(row)}", flush=True)

        summary = {
            "cell": args.cell,
            "variant": args.variant,
            "proj_norm": args.proj_norm,
            "steps": total_steps,
            "full_epoch_steps": int(sampler.steps),
            "total_sec": round(time.perf_counter() - t0, 2),
            "ms_per_step": rows[-1]["ms_per_step"],
            "peak_gib": rows[-1]["peak_gib"],
            "last": rows[-1],
            "rows": rows,
        }
        (out / "l5_smoke_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"L5_SMOKE_DONE {args.cell} {args.variant} {args.proj_norm} "
            f"ms/step={rows[-1]['ms_per_step']} peak={rows[-1]['peak_gib']}GiB",
            flush=True,
        )
        return

    # 5. Full official 1-epoch training via unmodified upstream `train_mixed.run()`
    ns = argparse.Namespace(
        cell=args.cell,
        matrix=matrix_path,
        datasets=args.datasets,
        output=args.output,
        resume=bool(args.resume),
        restart_unstarted=not bool(args.resume),
        temporal_causal_bn=False,
    )
    train_mixed.run(ns)

    # 6. Optional upstream evaluation across all tasks in the cell
    if args.run_eval:
        cell_cfg = matrix_data[args.cell]
        tasks = list(cell_cfg["tasks"])
        if args.eval_planners:
            planners = list(args.eval_planners)
        elif cell_cfg.get("objective") == "lewm":
            planners = ["cem"]
        else:
            planners = ["direct", "guarded_a"]
        if args.eval_data_dir is not None:
            eval_data_dir = args.eval_data_dir.resolve()
        else:
            ds_map = json.loads(args.datasets.read_text(encoding="utf-8"))
            eval_data_dir = Path(ds_map[tasks[0]]["evaluation"]).resolve().parent
        run_upstream_eval(
            sadl_root=sadl_root,
            run_dir=args.output.resolve(),
            tasks=tasks,
            data_dir=eval_data_dir,
            planners=planners,
            seeds=list(args.eval_seeds),
            episodes=int(args.eval_episodes),
        )


if __name__ == "__main__":
    main()
