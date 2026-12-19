"""G4 Native Capability Probe: Live MuJoCo Zero-Shot Unseen-Adverb Speed Control + 180-Pair Antonym Reversal.

Evaluates trained Stage 3 clean-room embodied models on:
  1. Zero-shot unseen-adverb live MuJoCo EE speed ratio (`mean_speed_fast / mean_speed_slow` in cm/s),
     using strictly UNSEEN adverbs (`"carefully and gently "` vs `"rapidly and urgently "`) never in training!
  2. 180-pair counterfactual antonym reversal (both latent tangent reversal & motor delta-pose reversal,
     explicitly reporting `open_close` alongside all 6 antonym families).
  3. Isolated GPU eager single-step latency (ms) and effective Hz.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "/workspace/.libero_cfg")

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

from platonic_jepa.embodied.architecture import PlatonicEmbodiedWorldModel
from platonic_jepa.embodied.libero_data import (
    FrozenSigLIPTextEncoder,
    extract_live_proprio,
    find_libero_hdf5s,
)

UNSEEN_SLOW = "carefully and gently "
UNSEEN_FAST = "rapidly and urgently "

ANTONYM_PAIRS = [
    ("open_close", "open the middle drawer of the cabinet", "close the middle drawer of the cabinet"),
    ("push_pull", "push the plate to the front of the stove", "pull the plate back from the stove"),
    ("put_take", "put the bowl in the basket", "take the bowl out of the basket"),
    ("pick_put", "pick up the black bowl", "put down the black bowl"),
    ("on_off", "turn on the stove", "turn off the stove"),
    ("left_right", "move the mug to the left", "move the mug to the right"),
]


def _reset_done(w_env: Any) -> None:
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


def _load_model(ckpt_path: Path, device: torch.device) -> tuple[PlatonicEmbodiedWorldModel, dict[str, Any]]:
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
    ).to(device).eval()
    model.load_state_dict(payload["model_state"])
    return model, payload


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description="G4 Live Speed-Control + 180-Pair Reversal Probe")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("/workspace/datasets/libero"))
    p.add_argument("--variants", nargs="+", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    siglip = FrozenSigLIPTextEncoder(device=str(device))
    by_suite = find_libero_hdf5s(args.data_root)

    # Probe 3 representative tasks across spatial/goal for live unseen-adverb speed modulation
    probe_specs = [("libero_spatial", 0), ("libero_spatial", 5), ("libero_goal", 2)]
    results: dict[str, Any] = {}

    for v in args.variants:
        model, payload = _load_model(args.out_dir / f"{v}.pt", device)
        p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]

        slow_speeds: list[float] = []
        fast_speeds: list[float] = []
        base_speeds: list[float] = []
        lat_ms: list[float] = []
        obs_z_pool: list[torch.Tensor] = []

        for suite, tid in probe_specs:
            bm = benchmark.get_benchmark_dict()[suite]()
            task = bm.get_task(tid)
            bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
            exp = f"{task.name}_demo.hdf5"
            hdf = next(f for f in by_suite[suite] if os.path.basename(f) == exp)
            with h5py.File(hdf, "r") as hf:
                dk = sorted(hf["data"].keys(), key=lambda s: int(s.split("_")[-1]))[20]
                istate = hf["data"][dk]["states"][0]

            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
            env.seed(0)
            env.reset()

            for mode, prefix, bucket in [
                ("slow", UNSEEN_SLOW, slow_speeds),
                ("base", "", base_speeds),
                ("fast", UNSEEN_FAST, fast_speeds),
            ]:
                e_txt = siglip.encode([prefix + task.language.strip()]).to(device)
                env.reset()
                _reset_done(env)
                obs = env.set_init_state(istate)
                _reset_done(env)
                for _ in range(3):
                    obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

                executed: list[np.ndarray] = []
                prev_chunk = np.zeros((1, 35), dtype=np.float32)
                z_anchor = None
                mem_hidden = None
                cur_plan = np.zeros((5, 7), dtype=np.float32)
                ee_traj = [np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy()]

                for st in range(80):
                    if st % 5 == 0:
                        av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
                        wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
                        pr = ((extract_live_proprio(obs) - p_mean) / p_std)[None]
                        if executed:
                            rec_a = np.stack(executed[-5:], axis=0)
                            pc = np.zeros((5, 7), dtype=np.float32)
                            pc[-len(rec_a) :] = rec_a
                            prev_chunk = pc.reshape(1, 35)
                        t0 = time.perf_counter()
                        act_chunk, z_t, _, mem_hidden = model.act_step(
                            torch.from_numpy(av).to(device),
                            torch.from_numpy(wr).to(device),
                            torch.from_numpy(pr).to(device),
                            torch.from_numpy(prev_chunk).to(device),
                            e_txt,
                            z_anchor=z_anchor,
                            mem_hidden=mem_hidden,
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        if mode == "base" and st >= 10:
                            lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        if mode == "base" and len(obs_z_pool) < 30:
                            obs_z_pool.append(z_t.detach())
                        if z_anchor is None:
                            z_anchor = z_t
                        cur_plan = act_chunk[0].cpu().numpy()

                    a = cur_plan[st % 5].astype(np.float64)
                    executed.append(a.astype(np.float32))
                    _reset_done(env)
                    obs, _, _, _ = env.step(a)
                    ee_traj.append(np.asarray(obs["robot0_eef_pos"], dtype=np.float32).copy())

                diffs = np.linalg.norm(np.diff(np.stack(ee_traj, axis=0), axis=0), axis=-1)
                # LIBERO runs at 20 Hz -> cm/s = mean_step_m * 100 * 20
                bucket.append(float(diffs.mean() * 2000.0))

            # Release MuJoCo/EGL file descriptors cleanly to prevent Errno 24 (Too many open files)
            with contextlib.suppress(OSError, RuntimeError):
                env.close()
            del env
            gc.collect()

        # 180-pair counterfactual reversal (30 live states x 6 antonym pairs): both latent & motor!
        z_probe = torch.cat(obs_z_pool[:30], dim=0).to(device)
        n_p = z_probe.size(0)
        s_probe = torch.zeros_like(z_probe) if model.has_progress_slots else None
        prev_e_zero = model.action_emb(torch.zeros((n_p, 35), device=device))

        lat_rev: dict[str, float] = {}
        mot_rev: dict[str, float] = {}
        for name, p_txt, n_txt in ANTONYM_PAIRS:
            ep, en = siglip.encode([p_txt, n_txt]).to(device)
            mp, _, _ = model.tangent_field(z_probe, ep.expand(n_p, -1), z_anchor=z_probe, mem_state=s_probe, detach_state=True)
            mn, _, _ = model.tangent_field(z_probe, en.expand(n_p, -1), z_anchor=z_probe, mem_state=s_probe, detach_state=True)
            lat_rev[name] = round(float((F.cosine_similarity(mp, mn, dim=-1) < 0.0).float().mean().item()) * 100.0, 1)

            ap, _ = model.motor_head(z_probe, mp, prev_e_zero, mem_state=s_probe)
            an, _ = model.motor_head(z_probe, mn, prev_e_zero, mem_state=s_probe)
            # Compare mean 3D EE delta translation direction across 5 ticks
            dp = ap.view(n_p, 5, 7)[:, :, :3].mean(dim=1)
            dn = an.view(n_p, 5, 7)[:, :, :3].mean(dim=1)
            mot_rev[name] = round(float((F.cosine_similarity(dp, dn, dim=-1) < 0.0).float().mean().item()) * 100.0, 1)

        s_mean = float(np.mean(slow_speeds))
        b_mean = float(np.mean(base_speeds))
        f_mean = float(np.mean(fast_speeds))
        results[v] = {
            "unseen_slow_cms": round(s_mean, 2),
            "base_cms": round(b_mean, 2),
            "unseen_fast_cms": round(f_mean, 2),
            "unseen_adverb_speed_ratio": round(f_mean / max(s_mean, 1e-4), 2),
            "latent_reversal_180_pct": round(float(np.mean(list(lat_rev.values()))), 1),
            "latent_reversal_by_pair": lat_rev,
            "motor_reversal_180_pct": round(float(np.mean(list(mot_rev.values()))), 1),
            "motor_reversal_by_pair": mot_rev,
            "isolated_eager_latency_ms": round(float(np.mean(lat_ms)), 3),
            "control_hz_eager": round(1000.0 / max(float(np.mean(lat_ms)), 1e-3), 1),
        }
        print(f"[G4 {v:14s}] {json.dumps(results[v])}", flush=True)
        # Incremental checkpoint write so partial results are always persisted cleanly
        out_path = args.out_dir / "g4_capabilities_report.json"
        if out_path.exists():
            with contextlib.suppress(OSError, json.JSONDecodeError):
                prev = json.loads(out_path.read_text(encoding="utf-8"))
                prev.update(results)
                results = prev
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out_path = args.out_dir / "g4_capabilities_report.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved G4 report: {out_path}", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
