"""Isolated single-task LIBERO 3D MuJoCo closed-loop evaluator (zero EGL context reuse deadlock).

Records exact `success_step` per episode so both strict (`230/320`) and extended (`280/450`)
completion horizons are reported from one rollout with zero extra MuJoCo overhead.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/workspace/.libero_cfg")

import numpy as np

# 12 high-discrimination LIBERO tasks (3 per suite) for 3-4 minute ablation funnel screening
FUNNEL12_TASKS: list[tuple[str, int]] = [
    ("libero_spatial", 1),
    ("libero_spatial", 2),
    ("libero_spatial", 4),
    ("libero_object", 3),
    ("libero_object", 4),
    ("libero_object", 5),
    ("libero_goal", 3),
    ("libero_goal", 5),
    ("libero_goal", 6),
    ("libero_10", 2),
    ("libero_10", 3),
    ("libero_10", 4),
]

ALL_SUITES: tuple[str, ...] = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def aggregate_per_task_results(out_dir: Path, tag: str, variants: list[str]) -> dict[str, Any]:
    """Aggregate per_task_{tag}/*.json into suite-level and overall strict/extended success rates."""
    task_dir = out_dir / f"per_task_{tag}"
    files = sorted(task_dir.glob("*.json")) if task_dir.exists() else []
    by_suite: dict[str, dict[str, dict[str, float]]] = {}
    overall: dict[str, dict[str, float]] = {
        v: {"hits": 0, "hits_strict": 0, "total": 0, "lat_sum": 0.0, "n_tasks": 0} for v in variants
    }
    for fp in files:
        rec = json.loads(fp.read_text(encoding="utf-8"))
        suite = rec["suite"]
        by_suite.setdefault(
            suite,
            {v: {"hits": 0, "hits_strict": 0, "total": 0, "lat_sum": 0.0, "n_tasks": 0} for v in variants},
        )
        for v in variants:
            if v not in rec.get("variants", {}):
                continue
            vd = rec["variants"][v]
            for bucket in (by_suite[suite][v], overall[v]):
                bucket["hits"] += int(vd["hits"])
                bucket["hits_strict"] += int(vd["hits_strict"])
                bucket["total"] += int(vd["total"])
                bucket["lat_sum"] += float(vd["mean_latency_ms"])
                bucket["n_tasks"] += 1

    summary: dict[str, Any] = {"tag": tag, "n_task_files": len(files), "suites": {}, "overall": {}}
    for suite, vmap in sorted(by_suite.items()):
        summary["suites"][suite] = {}
        for v, b in vmap.items():
            tot = max(1, int(b["total"]))
            summary["suites"][suite][v] = {
                "sr_pct": round(100.0 * b["hits"] / tot, 2),
                "sr_strict_pct": round(100.0 * b["hits_strict"] / tot, 2),
                "hits": int(b["hits"]),
                "hits_strict": int(b["hits_strict"]),
                "total": int(b["total"]),
                "mean_latency_ms": round(b["lat_sum"] / max(1, int(b["n_tasks"])), 3),
            }
    for v, b in overall.items():
        tot = max(1, int(b["total"]))
        summary["overall"][v] = {
            "sr_pct": round(100.0 * b["hits"] / tot, 2),
            "sr_strict_pct": round(100.0 * b["hits_strict"] / tot, 2),
            "hits": int(b["hits"]),
            "hits_strict": int(b["hits_strict"]),
            "total": int(b["total"]),
            "mean_latency_ms": round(b["lat_sum"] / max(1, int(b["n_tasks"])), 3),
        }
    return summary


def run_parallel_orchestrator(args: argparse.Namespace) -> None:
    """Launch isolated 1-task-per-subprocess MuJoCo workers in parallel (8-12 workers, auto-retry once)."""
    tasks = (
        list(FUNNEL12_TASKS)
        if args.mode == "funnel12"
        else [(s, tid) for s in ALL_SUITES for tid in range(10)]
    )
    script_path = Path(__file__).resolve()
    t0 = time.time()

    def _run_one(item: tuple[str, int]) -> tuple[str, int, int]:
        suite, tid = item
        cmd = [
            sys.executable,
            "-u",
            str(script_path),
            "--mode",
            "single",
            "--suite",
            suite,
            "--tid",
            str(tid),
            "--out-dir",
            str(args.out_dir),
            "--data-root",
            str(args.data_root),
            "--variants",
            *args.variants,
            "--episodes-per-task",
            str(args.episodes_per_task),
            "--replan-every",
            str(args.replan_every),
            "--tag",
            args.tag,
        ]
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        for attempt in range(2):
            try:
                proc = subprocess.run(cmd, env=env, timeout=args.timeout_sec, check=False)
                if proc.returncode == 0:
                    return suite, tid, 0
            except subprocess.TimeoutExpired:
                print(f"[TIMEOUT attempt {attempt + 1}] {suite} tid={tid}", flush=True)
        return suite, tid, 1

    failed: list[tuple[str, int]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
        for suite, tid, rc in pool.map(_run_one, tasks):
            if rc != 0:
                failed.append((suite, tid))

    summary = aggregate_per_task_results(args.out_dir, args.tag, list(args.variants))
    summary["mode"] = args.mode
    summary["replan_every"] = args.replan_every
    summary["elapsed_sec"] = round(time.time() - t0, 1)
    summary["failed_tasks"] = failed
    out_summary = args.out_dir / f"libero_summary_{args.tag}.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== LIBERO {args.mode} ({args.tag}) DONE in {summary['elapsed_sec']}s | failed={len(failed)} ===", flush=True)
    for v, ov in summary["overall"].items():
        print(f"  {v:20s} | SR={ov['sr_pct']:5.1f}% | Strict={ov['sr_strict_pct']:5.1f}% ({ov['hits_strict']}/{ov['total']}) | lat={ov['mean_latency_ms']:.2f}ms", flush=True)


def reset_done(w_env: Any) -> None:
    cur = w_env
    for _ in range(6):
        if hasattr(cur, "timestep"):
            cur.timestep = 0
        if hasattr(cur, "done"):
            cur.done = False
        if hasattr(cur, "env"):
            cur = cur.env
        else:
            break


def match_file(task: Any, files: list[str]) -> str:
    import h5py

    exp = f"{task.name}_demo.hdf5"
    for f in files:
        if os.path.basename(f) == exp:
            return f
    tl = task.language.strip().lower()
    for f in files:
        with h5py.File(f, "r") as hf:
            ins = json.loads(hf["data"].attrs["problem_info"])["language_instruction"].strip().lower()
            if ins == tl:
                return f
    raise FileNotFoundError(f"Missing HDF5 for {task.name}")


def main() -> None:
    p = argparse.ArgumentParser(description="Isolated LIBERO MuJoCo evaluator (single, funnel12, full40)")
    p.add_argument("--mode", choices=["single", "funnel12", "full40"], default="single")
    p.add_argument("--suite", default="libero_spatial")
    p.add_argument("--tid", type=int, default=0)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("/workspace/datasets/libero"))
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--episodes-per-task", type=int, default=3)
    p.add_argument("--replan-every", type=int, default=5)
    p.add_argument("--tag", type=str, default="replan5")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--timeout-sec", type=int, default=240)
    args = p.parse_args()

    if args.mode in {"funnel12", "full40"}:
        run_parallel_orchestrator(args)
        return

    _run_single_task(args)


def _run_single_task(args: argparse.Namespace) -> None:
    import h5py
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    from platonic_jepa.embodied.architecture import PlatonicEmbodiedWorldModel
    from platonic_jepa.embodied.libero_data import extract_live_proprio, find_libero_hdf5s

    with torch.no_grad():
        _run_single_task_body(
            args,
            h5py=h5py,
            torch=torch,
            benchmark=benchmark,
            get_libero_path=get_libero_path,
            OffScreenRenderEnv=OffScreenRenderEnv,
            PlatonicEmbodiedWorldModel=PlatonicEmbodiedWorldModel,
            extract_live_proprio=extract_live_proprio,
            find_libero_hdf5s=find_libero_hdf5s,
        )


def _run_single_task_body(
    args: argparse.Namespace,
    *,
    h5py: Any,
    torch: Any,
    benchmark: Any,
    get_libero_path: Any,
    OffScreenRenderEnv: Any,
    PlatonicEmbodiedWorldModel: Any,
    extract_live_proprio: Any,
    find_libero_hdf5s: Any,
) -> None:

    out_file = args.out_dir / f"per_task_{args.tag}" / f"{args.suite}_{args.tid}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        os._exit(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    text_cache = torch.load(args.out_dir / "eval_text_cache.pt", map_location="cpu", weights_only=False)
    by_suite_files = find_libero_hdf5s(args.data_root)

    bm = benchmark.get_benchmark_dict()[args.suite]()
    task = bm.get_task(args.tid)
    strict_limit = 320 if args.suite == "libero_10" else 230
    max_steps = 450 if args.suite == "libero_10" else 280
    hdf = match_file(task, by_suite_files[args.suite])
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    e_task = text_cache[task.language.strip()].unsqueeze(0).to(device)

    init_states = []
    with h5py.File(hdf, "r") as hf:
        keys = sorted(hf["data"].keys(), key=lambda s: int(s.split("_")[-1]))
        for dk in keys[20 : 20 + args.episodes_per_task]:
            init_states.append(hf["data"][dk]["states"][0])

    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
    env.seed(0)
    env.reset()

    replan = max(1, min(5, int(args.replan_every)))
    res: dict[str, Any] = {
        "suite": args.suite,
        "task_id": args.tid,
        "language": task.language,
        "replan_every": replan,
        "strict_limit": strict_limit,
        "max_steps": max_steps,
        "variants": {},
    }
    for v in args.variants:
        payload = torch.load(args.out_dir / f"{v}.pt", map_location="cpu", weights_only=False)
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
        ).to(device).eval()
        model.load_state_dict(payload["model_state"])
        p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]

        hits_ext: list[float] = []
        hits_strict: list[float] = []
        success_steps: list[int | None] = []
        lats: list[float] = []

        for istate in init_states:
            env.reset()
            reset_done(env)
            obs = env.set_init_state(istate)
            reset_done(env)
            for _ in range(3):
                obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

            executed: list[np.ndarray] = []
            prev_chunk = np.zeros((1, 35), dtype=np.float32)
            z_anchor = None
            mem_hidden = None
            cur_plan = np.zeros((5, 7), dtype=np.float32)
            ok_step: int | None = None

            for st in range(max_steps):
                if st % replan == 0:
                    av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
                    wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
                    pr = ((extract_live_proprio(obs) - p_mean) / p_std)[None]
                    if executed:
                        rec_a = np.stack(executed[-5:], axis=0)
                        pc = np.zeros((5, 7), dtype=np.float32)
                        pc[-len(rec_a) :] = rec_a
                        prev_chunk = pc.reshape(1, 35)
                    t_inf = time.perf_counter()
                    act_chunk, z_t, _, mem_hidden = model.act_step(
                        torch.from_numpy(av).to(device),
                        torch.from_numpy(wr).to(device),
                        torch.from_numpy(pr).to(device),
                        torch.from_numpy(prev_chunk).to(device),
                        e_task,
                        z_anchor=z_anchor,
                        mem_hidden=mem_hidden,
                    )
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    lats.append((time.perf_counter() - t_inf) * 1000.0)
                    if z_anchor is None:
                        z_anchor = z_t
                    cur_plan = act_chunk[0].cpu().numpy()

                a = cur_plan[st % replan].astype(np.float64)
                executed.append(a.astype(np.float32))
                reset_done(env)
                obs, _, _, _ = env.step(a)
                if env.check_success():
                    ok_step = st + 1
                    break

            hits_ext.append(1.0 if ok_step is not None else 0.0)
            hits_strict.append(1.0 if (ok_step is not None and ok_step <= strict_limit) else 0.0)
            success_steps.append(ok_step)

        res["variants"][v] = {
            "sr": float(np.mean(hits_ext)),
            "hits": int(sum(hits_ext)),
            "sr_strict": float(np.mean(hits_strict)),
            "hits_strict": int(sum(hits_strict)),
            "total": len(hits_ext),
            "success_steps": success_steps,
            "mean_latency_ms": round(float(np.mean(lats)), 3),
        }
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_file.write_text(json.dumps(res, indent=2), encoding="utf-8")
    parts = [f"{v}: {res['variants'][v]['sr'] * 100:3.0f}%" for v in args.variants]
    print(f"[{args.suite:14s} {args.tid + 1:2d}/10 | r={replan}] " + " | ".join(parts), flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
