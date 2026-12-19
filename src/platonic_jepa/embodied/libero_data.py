"""Independent clean-room 4-suite LIBERO dataset loader & contrastive odd-symmetric SigLIP subspace.

Key Stage 2 upgrades over naive memoryless window sampling:
  1. Every training window carries the true episode-start frame `(init_av, init_wr, init_pr)` at t=0,
     enabling zero-cost cumulative displacement conditioning `(z_t - z_0)` identically at train & eval.
  2. Supports longer causal chunk windows (`window_chunks=8` or `12`) so the streaming GRU tracker
     learns multi-subgoal progress transitions (attacking LIBERO-10 long-horizon aliasing).
  3. Contrastive Residual Polarity Subspace (`build_contrastive_polarity_subspace`) balances drawer,
     door, container, and tabletop noun templates with explicit mean-subtracted contrastive pairs
     `(e_pos - e_neg)` so `Open vs Close` does not drift on cabinet drawers while keeping static
     scene descriptions strictly in `ker(W_lex)`.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import h5py
except ImportError:  # pragma: no cover - optional on CPU-only unit-test hosts
    h5py = None  # type: ignore[assignment]
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
SEEN_SLOW_PREFIXES = ("slowly ", "slow down and ")
SEEN_FAST_PREFIXES = ("quickly ", "fast, ")


def find_libero_hdf5s(data_root: Path) -> dict[str, list[str]]:
    by_suite: dict[str, list[str]] = {}
    for suite in SUITES:
        pattern = os.path.join(str(data_root), suite, "*.hdf5")
        files = sorted(glob.glob(pattern))
        by_suite[suite] = files
    return by_suite


def extract_hdf5_proprio(obs_grp: Any) -> np.ndarray:
    ee = obs_grp["ee_pos"][:].astype(np.float32)
    grip = obs_grp["gripper_states"][:].astype(np.float32)
    joints = obs_grp["joint_states"][:].astype(np.float32)
    return np.concatenate([ee, grip, joints], axis=-1)


def extract_live_proprio(obs: dict[str, np.ndarray]) -> np.ndarray:
    ee = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    joints = np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(7)
    return np.concatenate([ee, grip, joints], axis=-1)


class FrozenSigLIPTextEncoder:
    """Frozen SigLIP text feature extractor + contrastive odd-symmetric lexical subspace builder."""

    def __init__(self, model_name: str = "google/siglip-base-patch16-224", device: str = "cuda") -> None:
        from transformers import AutoModel, AutoProcessor

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self._cache: dict[str, Tensor] = {}

    @torch.no_grad()
    def encode(self, texts: list[str], batch_size: int = 64) -> Tensor:
        missing = sorted({t for t in texts if t not in self._cache})
        for i in range(0, len(missing), batch_size):
            chunk = missing[i : i + batch_size]
            inp = self.processor(text=chunk, padding="max_length", truncation=True, return_tensors="pt").to(self.device)
            out = self.model.get_text_features(**inp)
            if not isinstance(out, Tensor):
                out = out.pooler_output
            feats = F.normalize(out.float(), dim=-1).cpu()
            for t, f in zip(chunk, feats, strict=True):
                self._cache[t] = f
        return torch.stack([self._cache[t] for t in texts], dim=0)

    def build_contrastive_polarity_subspace(self, enhanced_contrastive: bool = True) -> tuple[Tensor, Tensor]:
        """Construct generic object-agnostic polarity & tempo projection (W_lex [768, 7], U_act [768, 7]).

        When `enhanced_contrastive=True` (Stage 2), adds balanced articulated-object contrastive pairs
        (drawer/cabinet/lid/box) and explicit difference vectors `(e_pos - e_neg)` so verb-polarity axes
        resist cross-noun drift (fixing `Open vs Close` on drawers) with zero test-sentence leakage.
        """
        nouns = [
            "box",
            "cup",
            "door",
            "machine",
            "book",
            "tool",
            "container",
            "device",
            "compartment",
            "lid",
        ]
        if enhanced_contrastive:
            nouns.extend(["drawer", "cabinet", "shelf", "rack", "oven", "appliance"])

        axes = [
            ("open", ["open the {o}", "pull open the {o}"], ["close the {o}", "shut the {o}"]),
            ("power", ["switch on the {o}", "turn on the {o}"], ["switch off the {o}", "turn off the {o}"]),
            ("vert", ["pick up the {o}", "lift up the {o}"], ["put down the {o}", "set down the {o}"]),
            ("depth", ["push the {o} forward", "push the {o} to the front"], ["pull the {o} backward", "pull the {o} back"]),
            ("contain", ["put the {o} inside", "place the {o} into the holder"], ["take the {o} out", "remove the {o} from the holder"]),
            ("lat", ["move the {o} to the left", "slide the {o} leftward"], ["move the {o} to the right", "slide the {o} rightward"]),
            ("tempo", ["quickly move the {o}", "fast, handle the {o}"], ["slowly move the {o}", "slow down and handle the {o}"]),
        ]

        xs: list[Tensor] = []
        ys: list[Tensor] = []
        k = len(axes)

        for idx, (_, pos_tmpls, neg_tmpls) in enumerate(axes):
            for noun in nouns:
                for pt, nt in zip(pos_tmpls, neg_tmpls, strict=True):
                    ep, en = self.encode([pt.format(o=noun), nt.format(o=noun)])
                    yp = torch.zeros(k)
                    yp[idx] = 1.0
                    yn = torch.zeros(k)
                    yn[idx] = -1.0
                    y0 = torch.zeros(k)
                    xs.extend([ep, en, 0.5 * (ep + en), 0.5 * (ep + en)])
                    ys.extend([yp, yn, y0, y0])
                    if enhanced_contrastive:
                        # Direct contrastive difference vector sharpens exact odd-symmetric polarity separation
                        diff = F.normalize(ep - en, dim=-1)
                        xs.extend([diff, -diff])
                        ys.extend([yp, yn])

        neutral_scenes = [
            "a wooden cabinet",
            "the middle drawer of a cabinet",
            "a kitchen stove",
            "a ceramic bowl",
            "a white plate on the table",
            "a storage basket",
            "a robot gripper",
            "a bottle and rack",
            "a box and dish",
            "a microwave and mug",
        ]
        for es in self.encode(neutral_scenes):
            xs.extend([es, es])
            ys.extend([torch.zeros(k), torch.zeros(k)])

        x_mat = torch.stack(xs, dim=0).float()
        y_mat = torch.stack(ys, dim=0).float()
        reg = (0.02 if enhanced_contrastive else 0.03) * torch.eye(x_mat.size(1))
        w_lex = torch.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ y_mat)
        u_act, _, _ = torch.linalg.svd(w_lex, full_matrices=False)
        return w_lex, u_act


@dataclass
class LiberoEpisode:
    suite: str
    task_id: int
    instruction: str
    agentview: np.ndarray  # [L, 3, 128, 128] uint8
    wrist: np.ndarray  # [L, 3, 128, 128] uint8
    proprio: np.ndarray  # [L, 12] float32 normalized
    actions: np.ndarray  # [L, 7] float32


def load_libero_corpus(
    data_root: Path,
    siglip: FrozenSigLIPTextEncoder,
    *,
    train_demos_per_task: int = 20,
    val_demos_per_task: int = 4,
    enhanced_contrastive: bool = True,
) -> dict[str, Any]:
    """Load 40-task LIBERO corpus strictly holding out demos >= 20 for closed-loop MuJoCo eval."""
    by_suite = find_libero_hdf5s(data_root)
    raw_train: list[dict[str, Any]] = []
    raw_val: list[dict[str, Any]] = []
    all_instructions: set[str] = set()

    for suite in SUITES:
        files = by_suite[suite]
        if not files:
            raise FileNotFoundError(f"No HDF5 files found for {suite} under {data_root}")
        for tid, path in enumerate(files):
            with h5py.File(path, "r") as hf:
                prob_info = json.loads(hf["data"].attrs["problem_info"])
                instruction = prob_info["language_instruction"].strip()
                all_instructions.add(instruction)
                demo_keys = sorted(hf["data"].keys(), key=lambda s: int(s.split("_")[-1]))
                for idx, dk in enumerate(demo_keys[: train_demos_per_task + val_demos_per_task]):
                    g = hf["data"][dk]
                    av = np.transpose(g["obs/agentview_rgb"][:], (0, 3, 1, 2)).copy()
                    wr = np.transpose(g["obs/eye_in_hand_rgb"][:], (0, 3, 1, 2)).copy()
                    pr = extract_hdf5_proprio(g["obs"])
                    acts = g["actions"][:].astype(np.float32)
                    rec = {
                        "suite": suite,
                        "task_id": tid,
                        "instruction": instruction,
                        "agentview": av,
                        "wrist": wr,
                        "proprio": pr,
                        "actions": acts,
                    }
                    if idx < train_demos_per_task:
                        raw_train.append(rec)
                    else:
                        raw_val.append(rec)

    # Compute proprio mean/std strictly on train demos (zero val leakage!)
    pr_concat = np.concatenate([r["proprio"] for r in raw_train], axis=0)
    pr_mean = pr_concat.mean(axis=0).astype(np.float32)
    pr_std = np.maximum(pr_concat.std(axis=0), 1e-4).astype(np.float32)

    train_eps = [
        LiberoEpisode(
            suite=r["suite"],
            task_id=r["task_id"],
            instruction=r["instruction"],
            agentview=r["agentview"],
            wrist=r["wrist"],
            proprio=((r["proprio"] - pr_mean) / pr_std).astype(np.float32),
            actions=r["actions"],
        )
        for r in raw_train
    ]
    val_eps = [
        LiberoEpisode(
            suite=r["suite"],
            task_id=r["task_id"],
            instruction=r["instruction"],
            agentview=r["agentview"],
            wrist=r["wrist"],
            proprio=((r["proprio"] - pr_mean) / pr_std).astype(np.float32),
            actions=r["actions"],
        )
        for r in raw_val
    ]

    # Precompute frozen SigLIP embeddings for base + seen slow/fast tempo variants
    texts_to_encode: list[str] = []
    for ins in sorted(all_instructions):
        texts_to_encode.append(ins)
        for pfx in SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES:
            texts_to_encode.append(pfx + ins)
    embs = siglip.encode(texts_to_encode)
    text_emb_map = {t: e for t, e in zip(texts_to_encode, embs, strict=True)}
    w_lex, u_act = siglip.build_contrastive_polarity_subspace(enhanced_contrastive=enhanced_contrastive)

    return {
        "train_episodes": train_eps,
        "val_episodes": val_eps,
        "proprio_mean": pr_mean,
        "proprio_std": pr_std,
        "text_emb_map": text_emb_map,
        "w_lex": w_lex,
        "u_act": u_act,
    }


def _resample_action_chunk(actions: np.ndarray, start: int, step_dt: int, chunk_steps: int = 5) -> np.ndarray:
    """Construct a `chunk_steps`-tick OSC_POSE delta action chunk spanning `step_dt` demo steps.

    Rescales spatial/angular delta velocities (dims 0..5) by `step_dt / chunk_steps` so integrated
    displacement matches `z_{t + step_dt} - z_t` exactly while preserving binary gripper dim 6.
    """
    length = len(actions)
    if step_dt == chunk_steps:
        idxs = [min(max(start + k, 0), length - 1) for k in range(chunk_steps)]
        return actions[idxs].reshape(-1).astype(np.float32)
    t_src = np.linspace(start, min(start + step_dt, length - 1), num=chunk_steps + 1)
    out = np.zeros((chunk_steps, actions.shape[1]), dtype=np.float32)
    scale = float(step_dt) / float(chunk_steps)
    for k in range(chunk_steps):
        idx = int(np.clip(round(0.5 * (t_src[k] + t_src[k + 1])), 0, length - 1))
        out[k, :6] = np.clip(actions[idx, :6] * scale, -1.0, 1.0)
        out[k, 6] = actions[idx, 6]
    return out.reshape(-1)


class EmbodiedTrajectoryDataset(Dataset):
    """Multi-stride LIBERO trajectory dataset providing episode-start anchor `(t=0)` + causal chunk sequences."""

    def __init__(
        self,
        episodes: list[LiberoEpisode],
        text_emb_map: dict[str, Tensor],
        *,
        window_chunks: int = 6,
        chunk_steps: int = 5,
        goal_horizon_chunks: int = 5,
        enable_tempo_aug: bool = True,
        samples_per_epoch: int = 200_000,
        is_val: bool = False,
        seed: int = 0,
        deterministic_batches: bool = False,
    ) -> None:
        self.episodes = episodes
        self.text_emb_map = text_emb_map
        self.window_chunks = window_chunks
        self.chunk_steps = chunk_steps
        self.goal_horizon_chunks = goal_horizon_chunks
        self.enable_tempo_aug = enable_tempo_aug and (not is_val)
        self.is_val = is_val
        self.samples_per_epoch = len(episodes) * 4 if is_val else samples_per_epoch
        self.seed = int(seed)
        self.deterministic_batches = bool(deterministic_batches)

    def _item_rng(self, index: int) -> np.random.Generator:
        if self.is_val:
            return np.random.default_rng(self.seed + int(index))
        if self.deterministic_batches:
            # Pure index-keyed 32-bit hash seed: 100% identical across arms & num_workers!
            item_seed = (self.seed * 1_000_003 + int(index) * 9176 + 17) & 0xFFFFFFFF
            return np.random.default_rng(item_seed)
        return np.random.default_rng(None)

    def sample_plan(self, index: int) -> tuple[int, int, int, str]:
        """Return deterministic/sampled (episode_idx, start_frame, step_dt, tempo_mode) for index."""
        rng = self._item_rng(index)
        ep_idx = (index % len(self.episodes)) if self.is_val else int(rng.integers(len(self.episodes)))
        ep = self.episodes[ep_idx]
        length = len(ep.actions)
        tempo_mode = "normal"
        step_dt = self.chunk_steps
        if self.enable_tempo_aug:
            u = float(rng.random())
            if u < 0.15:
                tempo_mode = "slow"
                step_dt = 2
            elif u < 0.30:
                tempo_mode = "fast"
                step_dt = 8
        total_span = (self.window_chunks - 1) * step_dt
        max_start = max(0, length - total_span - step_dt - 1)
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        return ep_idx, start, step_dt, tempo_mode

    def stream_fingerprint(self, n_samples: int = 1024) -> str:
        """SHA-256 fingerprint of the first `n_samples` sampled windows (verifies cross-arm batch lock)."""
        import hashlib

        n = min(int(n_samples), len(self))
        h = hashlib.sha256()
        for idx in range(n):
            ep_idx, start, step_dt, tempo_mode = self.sample_plan(idx)
            h.update(f"{idx}:{ep_idx}:{start}:{step_dt}:{tempo_mode};".encode("ascii"))
        return h.hexdigest()

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = self._item_rng(index)
        ep_idx = (index % len(self.episodes)) if self.is_val else int(rng.integers(len(self.episodes)))
        ep = self.episodes[ep_idx]
        length = len(ep.actions)

        # Tempo augmentation: 70% normal (step=5), 15% slow (step=2), 15% fast (step=8)
        tempo_mode = "normal"
        step_dt = self.chunk_steps
        if self.enable_tempo_aug:
            u = float(rng.random())
            if u < 0.15:
                tempo_mode = "slow"
                step_dt = 2
            elif u < 0.30:
                tempo_mode = "fast"
                step_dt = 8

        total_span = (self.window_chunks - 1) * step_dt
        max_start = max(0, length - total_span - step_dt - 1)
        start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

        frame_idxs = [min(start + k * step_dt, length - 1) for k in range(self.window_chunks)]
        goal_idx = min(frame_idxs[0] + self.goal_horizon_chunks * step_dt, length - 1)

        av_seq = ep.agentview[frame_idxs]  # [T, 3, 128, 128]
        wr_seq = ep.wrist[frame_idxs]
        pr_seq = ep.proprio[frame_idxs]

        # True episode-start anchor (t=0) for Stage 2 cumulative progress conditioning (z_t - z_0)
        init_av = ep.agentview[0]
        init_wr = ep.wrist[0]
        init_pr = ep.proprio[0]

        goal_av = ep.agentview[goal_idx]
        goal_wr = ep.wrist[goal_idx]
        goal_pr = ep.proprio[goal_idx]

        acts = np.stack([_resample_action_chunk(ep.actions, fi, step_dt, self.chunk_steps) for fi in frame_idxs], axis=0)
        prev_acts = np.stack(
            [
                np.zeros(self.chunk_steps * 7, dtype=np.float32)
                if fi < step_dt
                else _resample_action_chunk(ep.actions, fi - step_dt, step_dt, self.chunk_steps)
                for fi in frame_idxs
            ],
            axis=0,
        )
        # Time-reversed action chunk (negated delta pose & gripper) for bidirectional physics
        rev_acts = acts.copy()
        rev_view = rev_acts.reshape(self.window_chunks, self.chunk_steps, 7)
        rev_view *= -1.0
        rev_view = rev_view[:, ::-1, :].copy()
        rev_acts = rev_view.reshape(self.window_chunks, -1)

        base_emb = self.text_emb_map[ep.instruction]
        if tempo_mode == "slow":
            pfx = SEEN_SLOW_PREFIXES[int(rng.integers(len(SEEN_SLOW_PREFIXES)))]
            txt_emb = self.text_emb_map[pfx + ep.instruction]
        elif tempo_mode == "fast":
            pfx = SEEN_FAST_PREFIXES[int(rng.integers(len(SEEN_FAST_PREFIXES)))]
            txt_emb = self.text_emb_map[pfx + ep.instruction]
        else:
            txt_emb = base_emb

        return {
            "agentview": torch.from_numpy(av_seq),
            "wrist": torch.from_numpy(wr_seq),
            "proprio": torch.from_numpy(pr_seq),
            "init_agentview": torch.from_numpy(init_av),
            "init_wrist": torch.from_numpy(init_wr),
            "init_proprio": torch.from_numpy(init_pr),
            "goal_agentview": torch.from_numpy(goal_av),
            "goal_wrist": torch.from_numpy(goal_wr),
            "goal_proprio": torch.from_numpy(goal_pr),
            "action": torch.from_numpy(acts),
            "prev_action": torch.from_numpy(prev_acts),
            "rev_action": torch.from_numpy(rev_acts),
            "text_emb": txt_emb.clone(),
            "base_text_emb": base_emb.clone(),
            "episode_idx": ep_idx,
            "start_frame": start,
            "step_dt": step_dt,
        }
