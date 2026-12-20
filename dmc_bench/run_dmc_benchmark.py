"""End-to-End Raw-Pixel Distracting DeepMind Control Suite Benchmark (DMC-GB / DistractingCS).

Trains from-scratch ConvNet JEPA world models (ZERO pretrained ImageNet weights!) on raw
84x84x3 RGB frames composited pixel-exact over authentic DAVIS-2017 natural videos (20 train
videos; evaluated strictly on 10 disjoint held-out DAVIS-2017 test videos).

Compares canonical `SIGReg(lambd=0.08)`, canonical `VICReg(1, 1, 0.04)`, and ONE SINGLE
DEFAULT `PSReg()` v2 (zero per-task hyperparameter tuning!) across:
  - Tasks:   `cartpole-swingup`, `walker-walk`, `cheetah-run`
  - Regimes: `davis_stochastic` (real natural-image distractors),
             `davis_video` (smooth continuous real natural video playback, DMC-GB video_hard),
             `clean` (standard clean DMControl control)
  - Metrics: Frozen proprioception R^2 (Linear & MLP), Frozen reward R^2, 4-step rollout R^2,
             Unseen DAVIS background leakage R^2 (Linear & MLP), Selectivity (State - BG),
             AND live closed-loop pixel control return (0..1000) on `cartpole-swingup` over
             unseen DAVIS-2017 test videos (+ optional HD side-by-side MP4 videos).
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.baselines import SIGReg, VICReg
from benchmarks.metrics import effective_rank, fit_mlp_probe, fit_ridge_probe
from dmc_bench.davis_loader import load_davis_videos
from dmc_bench.env_wrapper import DistractingDMCEnv, TASK_SPECS, cartpole_swingup_expert
from psreg import PSReg


# ---------------------------------------------------------------------------
# 1. From-Scratch Pixel Vision Encoder & Action-Conditioned Predictor
# ---------------------------------------------------------------------------
class ResBlock2d(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.net(x), inplace=True)


class ScratchPixelEncoder(nn.Module):
    """From-scratch residual ConvNet encoding single 84x84x3 RGB frames -> latent D (ZERO ImageNet)."""

    def __init__(self, latent_dim: int = 64) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),      # 42x42
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1, bias=False),  # 21x21
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            ResBlock2d(64),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),  # 10x10
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
            ResBlock2d(128),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),  # 5x5
            nn.GroupNorm(8, 128),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Sequential(
            nn.Flatten(1),
            nn.Linear(128 * 5 * 5, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, latent_dim),
        )
        self.latent_dim = latent_dim

    def forward(self, x_u8_or_f: torch.Tensor) -> torch.Tensor:
        # Accepts (B, H, W, 3) uint8 or (B, 3, H, W) float
        if x_u8_or_f.ndim == 4 and x_u8_or_f.shape[-1] == 3:
            x = x_u8_or_f.permute(0, 3, 1, 2).contiguous().float() * (1.0 / 127.5) - 1.0
        else:
            x = x_u8_or_f.float()
        return self.head(self.conv(x))


class MomentumActionPredictor(nn.Module):
    """Residual world-model predictor taking (z_t, z_t - sg(z_{t-1}), a_t) -> z_{t+1}."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2 + action_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, latent_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z_t: torch.Tensor, z_prev_sg: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        dz = z_t - z_prev_sg.detach()
        return z_t + self.net(torch.cat([z_t, dz, a_t], dim=-1))

    def rollout(self, z_prev0: torch.Tensor, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        zp = z_prev0.detach()
        zc = z0
        outs = []
        for h in range(actions.shape[1]):
            zn = self.forward(zc, zp, actions[:, h, :])
            outs.append(zn)
            zp = zc.detach()
            zc = zn
        return torch.stack(outs, dim=1)


class MomentumNullPredictor(nn.Module):
    """Action-free baseline predictor taking (sg(z_t), sg(z_t - z_{t-1})) -> z_{t+1}."""

    def __init__(self, latent_dim: int, hidden: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z_t_sg: torch.Tensor, z_prev_sg: torch.Tensor) -> torch.Tensor:
        return z_t_sg + self.net(torch.cat([z_t_sg, z_t_sg - z_prev_sg], dim=-1))


class FrozenBCPolicy(nn.Module):
    """Small 2-layer MLP policy mapping frozen [z_t, z_t - z_{t-1}] -> continuous action."""

    def __init__(self, latent_dim: int, action_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),
        )

    def forward(self, z_t: torch.Tensor, z_prev: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_t, z_t - z_prev], dim=-1))


# ---------------------------------------------------------------------------
# 2. Authentic Offline Raw-Pixel Dataset Collection (Cached per Task/Regime)
# ---------------------------------------------------------------------------
def _sample_exploratory_action(
    task_name: str,
    info: dict,
    step: int,
    ep_idx: int,
    action_dim: int,
    ou_state: np.ndarray,
    rng: np.random.Generator,
    freqs: np.ndarray,
    phases: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if task_name == "cartpole-swingup":
        # 65% noisy physics expert (covers swingup + upright balance + recovery), 35% smooth OU swings
        if ep_idx % 20 < 13:
            a_exp = cartpole_swingup_expert(info["obs_dict"])
            noise_scale = 0.04 if (ep_idx % 3 == 0) else 0.18
            a = np.clip(a_exp + rng.normal(0.0, noise_scale, size=1), -1.0, 1.0).astype(np.float32)
            return a, ou_state
        ou_state = 0.85 * ou_state + 0.45 * rng.standard_normal(action_dim).astype(np.float32)
        return np.clip(ou_state, -1.0, 1.0).astype(np.float32), ou_state

    # Smooth correlated motor gait + Ornstein-Uhlenbeck excitation for walker-walk & cheetah-run
    ou_state = 0.82 * ou_state + 0.45 * rng.standard_normal(action_dim).astype(np.float32)
    if ep_idx % 2 == 0:
        wave = 0.85 * np.sin(freqs * step + phases).astype(np.float32)
        a = np.clip(wave + 0.35 * ou_state, -1.0, 1.0).astype(np.float32)
    else:
        a = np.clip(ou_state, -1.0, 1.0).astype(np.float32)
    return a, ou_state


def collect_base_mujoco_split(
    task_name: str,
    *,
    n_episodes: int,
    ep_len: int,
    seed: int,
    img_size: int = 84,
) -> dict[str, np.ndarray]:
    """Render MuJoCo clean RGB + exact boolean background mask ONCE per task for paired regimes."""
    t0 = time.perf_counter()
    env = DistractingDMCEnv(task_name, "clean", [], img_size=img_size, seed=seed)
    info0 = env.reset(seed=seed * 1000)
    act_dim = env.action_dim
    st_dim = info0["state"].shape[0]
    T1 = ep_len + 1

    rgb_clean = np.empty((n_episodes, T1, img_size, img_size, 3), dtype=np.uint8)
    bg_masks = np.empty((n_episodes, T1, img_size, img_size), dtype=np.bool_)
    actions = np.empty((n_episodes, ep_len, act_dim), dtype=np.float32)
    states = np.empty((n_episodes, T1, st_dim), dtype=np.float32)
    rewards = np.empty((n_episodes, T1, 1), dtype=np.float32)

    def grab_rgb_mask() -> tuple[np.ndarray, np.ndarray]:
        rgb = np.ascontiguousarray(env.env.physics.render(height=img_size, width=img_size, camera_id=env.camera_id))
        seg = env.env.physics.render(height=img_size, width=img_size, camera_id=env.camera_id, segmentation=True)
        mask = np.isin(seg[:, :, 0], env._bg_geom_arr)
        return rgb, mask

    rng = np.random.default_rng(seed + 777)
    for ep in range(n_episodes):
        info = env.reset(seed=seed * 1000 + ep)
        # For 30% of cartpole training episodes, start near upright too so upright balance is densely covered
        if task_name == "cartpole-swingup" and ep % 10 < 3:
            env.env.physics.named.data.qpos["slider"] = float(rng.uniform(-0.4, 0.4))
            env.env.physics.named.data.qpos["hinge_1"] = float(rng.uniform(-0.35, 0.35))
            env.env.physics.named.data.qvel["slider"] = float(rng.uniform(-0.5, 0.5))
            env.env.physics.named.data.qvel["hinge_1"] = float(rng.uniform(-0.8, 0.8))
            env.env.physics.forward()
            info = env.step(np.zeros(1, dtype=np.float32))
        rgb_clean[ep, 0], bg_masks[ep, 0] = grab_rgb_mask()
        states[ep, 0] = info["state"]
        rewards[ep, 0, 0] = info["reward"]

        ou = np.zeros(act_dim, dtype=np.float32)
        freqs = rng.uniform(0.18, 0.45, size=act_dim).astype(np.float32)
        phases = rng.uniform(0.0, 2.0 * np.pi, size=act_dim).astype(np.float32)
        for t in range(ep_len):
            a, ou = _sample_exploratory_action(task_name, info, t, ep, act_dim, ou, rng, freqs, phases)
            info = env.step(a)
            actions[ep, t] = a
            rgb_clean[ep, t + 1], bg_masks[ep, t + 1] = grab_rgb_mask()
            states[ep, t + 1] = info["state"]
            rewards[ep, t + 1, 0] = info["reward"]

    print(
        f"  [base:{task_name:16s}] {n_episodes}x{ep_len} MuJoCo RGB+seg rendered in "
        f"{time.perf_counter()-t0:.1f}s ({rgb_clean.nbytes / 1e6:.1f} MB)"
    )
    return {
        "rgb_clean": rgb_clean,
        "bg_masks": bg_masks,
        "actions": actions,
        "states": states,
        "rewards": rewards,
    }


def composite_regime_dataset(
    base: dict[str, np.ndarray],
    regime: str,
    videos: list[np.ndarray],
    *,
    seed: int,
) -> dict[str, np.ndarray]:
    """Composite a paired distraction regime (`clean`, `davis_stochastic`, `davis_video`) in <0.5s."""
    rgb_clean = base["rgb_clean"]
    masks = base["bg_masks"]
    E, T1, H, W, _ = rgb_clean.shape

    if regime == "clean":
        return {
            "frames": rgb_clean.copy(),
            "actions": base["actions"],
            "states": base["states"],
            "rewards": base["rewards"],
            "bg_descs": np.zeros((E, T1, 48), dtype=np.float32),
        }

    # Resize DAVIS videos once to (H, W) and precompute exact 48D spatial RGB descriptors
    vids_hw = [
        np.stack([cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA) for f in v], axis=0)
        for v in videos
    ]
    descs_all = [
        np.stack(
            [
                ((cv2.resize(f, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1) - 127.5) / 64.0)
                for f in v
            ],
            axis=0,
        ).astype(np.float32)
        for v in vids_hw
    ]

    frames = rgb_clean.copy()
    bg_descs = np.empty((E, T1, 48), dtype=np.float32)
    rng = np.random.default_rng(seed)
    n_vids = len(vids_hw)

    if regime == "davis_stochastic":
        all_bg = np.concatenate(vids_hw, axis=0)
        all_desc = np.concatenate(descs_all, axis=0)
        idx = rng.integers(0, len(all_bg), size=(E, T1))
        for ep in range(E):
            bgs = all_bg[idx[ep]]
            m = masks[ep]
            frames[ep][m] = bgs[m]
            bg_descs[ep] = all_desc[idx[ep]]
    elif regime == "davis_video":
        for ep in range(E):
            vi = ep % n_vids
            vid = vids_hw[vi]
            dsc = descs_all[vi]
            nf = len(vid)
            fi = int(rng.integers(0, nf))
            direction = 1 if rng.random() < 0.5 else -1
            f_idxs = np.empty(T1, dtype=np.int64)
            for t in range(T1):
                f_idxs[t] = fi
                nxt = fi + direction
                if nxt >= nf or nxt < 0:
                    direction = -direction
                    nxt = int(np.clip(fi + direction, 0, nf - 1))
                fi = nxt
            bgs = vid[f_idxs]
            m = masks[ep]
            frames[ep][m] = bgs[m]
            bg_descs[ep] = dsc[f_idxs]
    else:
        raise ValueError(regime)

    return {
        "frames": frames,
        "actions": base["actions"],
        "states": base["states"],
        "rewards": base["rewards"],
        "bg_descs": bg_descs,
    }


# ---------------------------------------------------------------------------
# 3. Fair End-to-End Raw-Pixel JEPA Trainer (Single Default Config Everywhere)
# ---------------------------------------------------------------------------
def train_pixel_jepa(
    method: str,
    train_data: dict[str, np.ndarray],
    device: torch.device,
    *,
    latent_dim: int = 64,
    steps: int = 1600,
    num_eps_b: int = 16,
    frames_ep: int = 8,
    use_ema: bool = False,
    lr: float = 1e-3,
    seed: int = 0,
) -> tuple[ScratchPixelEncoder, MomentumActionPredictor, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    # Keep uint8 frame buffer directly in GPU VRAM (~220 MB on 10 GB RTX 3080) -> zero PCIe bottleneck!
    frames_gpu = torch.from_numpy(train_data["frames"]).to(device)
    acts_gpu = torch.from_numpy(train_data["actions"]).to(device)
    N_ep, T1 = frames_gpu.shape[0], frames_gpu.shape[1]
    act_dim = acts_gpu.shape[-1]

    encoder = ScratchPixelEncoder(latent_dim=latent_dim).to(device)
    enc_ema = copy.deepcopy(encoder).to(device) if use_ema else None
    if enc_ema is not None:
        for p in enc_ema.parameters():
            p.requires_grad_(False)
    predictor = MomentumActionPredictor(latent_dim=latent_dim, action_dim=act_dim).to(device)
    null_pred = MomentumNullPredictor(latent_dim=latent_dim).to(device)

    if method == "SIGReg":
        objective = SIGReg(lambd=0.08, num_slices=256).to(device)
    elif method == "VICReg":
        objective = VICReg(sim_weight=1.0, var_weight=1.0, cov_weight=0.04).to(device)
    elif method == "PSReg":
        # ONE SINGLE DEFAULT CONFIG EVERYWHERE — zero per-task overrides!
        objective = PSReg().to(device)
    else:
        raise ValueError(method)

    params = list(encoder.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": lr},
            {"params": predictor.parameters(), "lr": lr * 2.0},
        ],
        weight_decay=1e-4,
    )
    opt_n = torch.optim.AdamW(null_pred.parameters(), lr=lr * 2.0, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    use_amp = device.type == "cuda"
    nan_steps = 0
    last_loss = 0.0
    encoder.train()
    predictor.train()

    for _ in range(steps):
        # Interleaved (frames_ep, num_eps_b) -> (B,) episode batch for all methods identically
        ep_sel = torch.randperm(N_ep, device=device)[:num_eps_b]
        t_mat = torch.randint(1, T1 - 2, (frames_ep, num_eps_b), device=device)
        off = torch.randint(
            max(T1 // 4, 4), max(T1 - T1 // 4, T1 // 4 + 1), (frames_ep, num_eps_b), device=device
        )
        t_far_mat = (t_mat + off) % T1

        ep_gpu = ep_sel.unsqueeze(0).expand(frames_ep, num_eps_b).reshape(-1)
        ti_gpu = t_mat.reshape(-1)
        tfar_gpu = t_far_mat.reshape(-1)
        B = ep_gpu.shape[0]

        x_prev = frames_gpu[ep_gpu, ti_gpu - 1]
        x_t = frames_gpu[ep_gpu, ti_gpu]
        x_next = frames_gpu[ep_gpu, ti_gpu + 1]
        x_far = frames_gpu[ep_gpu, tfar_gpu]
        a_t = acts_gpu[ep_gpu, ti_gpu]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            if use_ema and enc_ema is not None:
                z_t = encoder(x_t)
                with torch.no_grad():
                    z_tgt = enc_ema(torch.cat([x_prev, x_next, x_far], dim=0))
                    z_prev, z_next, z_far = z_tgt.split(B, dim=0)
            else:
                z_all = encoder(torch.cat([x_prev, x_t, x_next, x_far], dim=0))
                z_prev, z_t, z_next, z_far = z_all.split(B, dim=0)
            z_pred = predictor(z_t, z_prev.detach(), a_t)

        # Float32 regularizer + honest detached action-free null predictor
        z_prev_f, z_t_f, z_next_f, z_far_f, z_pred_f = (
            z_prev.float(), z_t.float(), z_next.float(), z_far.float(), z_pred.float()
        )
        z_null = null_pred(z_t_f.detach(), z_prev_f.detach())
        ln = F.mse_loss(z_null, z_next_f.detach())
        opt_n.zero_grad(set_to_none=True)
        if torch.isfinite(ln):
            ln.backward()
            opt_n.step()

        if method == "PSReg":
            loss = objective(
                z_t_f, z_next_f, z_pred_f,
                z_prev=z_prev_f, z_far=z_far_f, ep_ids=ep_gpu,
                z_pred_null=z_null.detach(),
                return_metrics=False,
            )
        else:
            loss, _ = objective(z_t_f, z_next_f, z_pred_f)

        if not torch.isfinite(loss):
            nan_steps += 1
            sched.step()
            continue

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        sched.step()
        if use_ema and enc_ema is not None:
            with torch.no_grad():
                for pe, po in zip(enc_ema.parameters(), encoder.parameters()):
                    pe.data.mul_(0.99).add_(po.data, alpha=0.01)
        last_loss = float(loss.item())

    train_sec = time.perf_counter() - t0
    encoder.eval()
    predictor.eval()
    del frames_gpu, acts_gpu
    return encoder, predictor, {
        "train_sec": round(train_sec, 1),
        "final_loss": round(last_loss, 4),
        "nan_steps": nan_steps,
    }


# ---------------------------------------------------------------------------
# 4. Frozen Representation Probing, Rollouts & Closed-Loop Pixel Control
# ---------------------------------------------------------------------------
@torch.no_grad()
def _encode_split(
    encoder: ScratchPixelEncoder,
    frames_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> torch.Tensor:
    E, T1 = frames_np.shape[0], frames_np.shape[1]
    flat = frames_np.reshape(-1, *frames_np.shape[2:])
    outs = []
    use_amp = device.type == "cuda"
    for i in range(0, len(flat), batch_size):
        xb = torch.from_numpy(flat[i : i + batch_size]).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            zb = encoder(xb)
        outs.append(zb.float())
    return torch.cat(outs, dim=0).view(E, T1, -1)


def evaluate_representation(
    encoder: ScratchPixelEncoder,
    predictor: MomentumActionPredictor,
    train_data: dict[str, np.ndarray],
    test_data: dict[str, np.ndarray],
    regime: str,
    device: torch.device,
) -> dict[str, float]:
    encoder.eval()
    predictor.eval()
    # Subsample 90 train episodes + all 30 test episodes for fast, clean frozen probes
    Z_tr_seq = _encode_split(encoder, train_data["frames"][:90], device)
    Z_te_seq = _encode_split(encoder, test_data["frames"], device)
    D = Z_tr_seq.shape[-1]

    # Single-frame features (t >= 1) and 2-frame velocity-aware features [z_t, z_t - z_{t-1}]
    def build_feats(z_seq: torch.Tensor, stride: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
        zt = z_seq[:, 1::stride]
        zp = z_seq[:, :-1:stride]
        z_single = zt.reshape(-1, D)
        z_pair = torch.cat([zt, zt - zp], dim=-1).reshape(-1, 2 * D)
        return z_single, z_pair

    Z1_tr_all, Z2_tr_all = build_feats(Z_tr_seq, stride=2)
    Z1_te, Z2_te = build_feats(Z_te_seq, stride=2)

    S_tr_all = torch.from_numpy(train_data["states"][:90, 1::2]).to(device).reshape(-1, train_data["states"].shape[-1])
    S_te = torch.from_numpy(test_data["states"][:, 1::2]).to(device).reshape(-1, test_data["states"].shape[-1])
    R_tr_all = torch.from_numpy(train_data["rewards"][:90, 1::2]).to(device).reshape(-1, 1)
    R_te = torch.from_numpy(test_data["rewards"][:, 1::2]).to(device).reshape(-1, 1)
    BG_tr_all = torch.from_numpy(train_data["bg_descs"][:90, 1::2]).to(device).reshape(-1, 48)
    BG_te = torch.from_numpy(test_data["bg_descs"][:, 1::2]).to(device).reshape(-1, 48)

    # Split train into 80% probe-train / 20% probe-val (strictly disjoint from test episodes + test DAVIS videos!)
    nf = int(0.8 * len(Z1_tr_all))

    # Full proprioceptive physics state (positions + velocities) decoded from [z_t, z_t - z_{t-1}]
    state_lin = fit_ridge_probe(Z2_tr_all[:nf], S_tr_all[:nf], Z2_tr_all[nf:], S_tr_all[nf:], Z2_te, S_te)[0]
    state_mlp = fit_mlp_probe(Z2_tr_all[:nf], S_tr_all[:nf], Z2_tr_all[nf:], S_tr_all[nf:], Z2_te, S_te)
    # Single-frame state probe (from z_t alone)
    state1_mlp = fit_mlp_probe(Z1_tr_all[:nf], S_tr_all[:nf], Z1_tr_all[nf:], S_tr_all[nf:], Z1_te, S_te)
    # Reward decoding
    rew_mlp = fit_mlp_probe(Z2_tr_all[:nf], R_tr_all[:nf], Z2_tr_all[nf:], R_tr_all[nf:], Z2_te, R_te)

    # Unseen DAVIS background natural-video leakage (from z_t)
    if regime != "clean":
        bg_lin = fit_ridge_probe(Z1_tr_all[:nf], BG_tr_all[:nf], Z1_tr_all[nf:], BG_tr_all[nf:], Z1_te, BG_te)[0]
        bg_mlp = fit_mlp_probe(Z1_tr_all[:nf], BG_tr_all[:nf], Z1_tr_all[nf:], BG_tr_all[nf:], Z1_te, BG_te)
    else:
        bg_lin, bg_mlp = 0.0, 0.0

    # 1-step & 4-step world-model rollout R^2 on held-out test episodes
    with torch.no_grad():
        A_te = torch.from_numpy(test_data["actions"]).to(device)
        E_te, T1_te, _ = Z_te_seq.shape
        roll_k = 4
        zp0 = Z_te_seq[:, : T1_te - roll_k - 1].reshape(-1, D)
        z0 = Z_te_seq[:, 1 : T1_te - roll_k].reshape(-1, D)
        z1_true = Z_te_seq[:, 2 : T1_te - roll_k + 1].reshape(-1, D)
        zk_true = Z_te_seq[:, 1 + roll_k : T1_te].reshape(-1, D)
        a_wins = torch.stack(
            [A_te[:, 1 + t : 1 + t + roll_k] for t in range(T1_te - roll_k - 1)], dim=1
        ).reshape(-1, roll_k, A_te.shape[-1])
        z_roll = predictor.rollout(zp0, z0, a_wins)
        r1 = 1.0 - (z1_true - z_roll[:, 0]).pow(2).mean().item() / max(
            (z1_true - z1_true.mean(0)).pow(2).mean().item(), 1e-8
        )
        r4 = 1.0 - (zk_true - z_roll[:, -1]).pow(2).mean().item() / max(
            (zk_true - zk_true.mean(0)).pow(2).mean().item(), 1e-8
        )
        eff_rk = float(effective_rank(Z1_te.cpu()))
        z_std = float(Z1_te.std(dim=0).mean().item())

    return {
        "state_r2_lin": round(float(state_lin), 4),
        "state_r2_mlp": round(float(state_mlp), 4),
        "state1_r2_mlp": round(float(state1_mlp), 4),
        "reward_r2_mlp": round(float(rew_mlp), 4),
        "bg_r2_lin": round(float(bg_lin), 4),
        "bg_r2_mlp": round(float(bg_mlp), 4),
        "selectivity": round(float(state_mlp - bg_mlp), 4),
        "roll1_r2": round(float(max(r1, -1.0)), 4),
        "roll4_r2": round(float(max(r4, -1.0)), 4),
        "eff_rank": round(eff_rk, 2),
        "z_std": round(z_std, 4),
    }


def evaluate_cartpole_closed_loop(
    encoder: ScratchPixelEncoder,
    train_data: dict[str, np.ndarray],
    regime: str,
    test_videos: list[np.ndarray],
    device: torch.device,
    *,
    n_eval_eps: int = 10,
    eval_steps: int = 250,
    seed: int = 0,
    record_hd_eps: int = 0,
) -> tuple[dict[str, float], list[list[np.ndarray]]]:
    """Train a tiny frozen-latent BC policy on expert transitions and run live closed-loop over UNSEEN DAVIS videos."""
    encoder.eval()
    # Use ALL training transitions labeled with exact expert actions on those states (diverse recovery + balance!)
    Z_exp = _encode_split(encoder, train_data["frames"], device)  # (Ne, T1, D)
    S_exp = train_data["states"]  # (Ne, T1, 5): [x, cos, sin, x_dot, th_dot]
    Ne, T1, D = Z_exp.shape
    a_targets = np.empty((Ne, T1 - 1, 1), dtype=np.float32)
    for e in range(Ne):
        for t in range(1, T1):
            st = S_exp[e, t]
            a_targets[e, t - 1] = cartpole_swingup_expert({"position": st[:3], "velocity": st[3:5]})

    z_prev_bc = Z_exp[:, :-1].reshape(-1, D).detach()
    z_curr_bc = Z_exp[:, 1:].reshape(-1, D).detach()
    a_bc = torch.from_numpy(a_targets.reshape(-1, 1)).to(device)

    torch.manual_seed(100 + seed)
    policy = FrozenBCPolicy(latent_dim=D, action_dim=1, hidden=128).to(device)
    opt_p = torch.optim.AdamW(policy.parameters(), lr=3e-3, weight_decay=1e-3)
    policy.train()
    for _ in range(1400):
        idx = torch.randint(0, len(a_bc), (256,), device=device)
        pred_a = policy(z_curr_bc[idx], z_prev_bc[idx])
        loss_p = F.mse_loss(pred_a, a_bc[idx])
        opt_p.zero_grad(set_to_none=True)
        loss_p.backward()
        opt_p.step()
    policy.eval()

    # Live closed-loop rollouts in MuJoCo strictly from raw 84x84 pixels over 10 UNSEEN DAVIS-2017 videos!
    env = DistractingDMCEnv("cartpole-swingup", regime, test_videos, img_size=84, seed=9000)
    returns: list[float] = []
    hd_videos: list[list[np.ndarray]] = []
    use_amp = device.type == "cuda"

    with torch.no_grad():
        for ep in range(n_eval_eps):
            info = env.reset(seed=9000 + ep * 17, video_idx=ep % max(len(test_videos), 1))
            f0 = torch.from_numpy(info["frame"][None]).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                z_cur = encoder(f0).float()
            z_prev = z_cur.clone()
            ep_ret = 0.0
            rec_frames: list[np.ndarray] = []
            do_rec = ep < record_hd_eps
            if do_rec:
                rec_frames.append(env.render(size=256, advance_bg=False))
            for _ in range(eval_steps):
                act = policy(z_cur, z_prev)[0].cpu().numpy()
                info = env.step(act)
                ep_ret += info["reward"] * env.action_repeat
                if do_rec:
                    rec_frames.append(env.render(size=256, advance_bg=False))
                z_prev = z_cur
                ft = torch.from_numpy(info["frame"][None]).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    z_cur = encoder(ft).float()
            # Scale return to standard 1000-step DMControl scale (eval_steps * action_repeat = 500 -> *2 for /1000)
            scale_1000 = 1000.0 / float(eval_steps * env.action_repeat)
            returns.append(ep_ret * scale_1000)
            if do_rec:
                hd_videos.append(rec_frames)

    arr = np.array(returns, dtype=np.float32)
    return {
        "cl_return_mean": round(float(arr.mean()), 1),
        "cl_return_std": round(float(arr.std()), 1),
        "cl_return_max": round(float(arr.max()), 1),
    }, hd_videos


def write_sidebyside_mp4(
    method_frames: dict[str, list[np.ndarray]],
    returns_lbl: dict[str, float],
    title: str,
    out_path: Path,
    fps: int = 25,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    methods = ("SIGReg", "VICReg", "PSReg")
    colors = {"SIGReg": (239, 68, 68), "VICReg": (245, 158, 11), "PSReg": (16, 185, 129)}
    disp = {"SIGReg": "SIGReg", "VICReg": "VICReg", "PSReg": "PSReg v2"}
    n_f = min(len(method_frames[m]) for m in methods)
    sz = method_frames["PSReg"][0].shape[0]
    hud_h, ban_h, gap = 42, 34, 8
    W = sz * 3 + gap * 2 + 12
    H = ban_h + hud_h + sz
    W -= W % 2
    H -= H % 2

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for i in range(n_f):
        canvas = np.full((H, W, 3), (11, 17, 32), dtype=np.uint8)
        cv2.putText(canvas, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (226, 232, 240), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"Step {i:03d}/{n_f-1}", (W - 118, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (148, 163, 184), 1, cv2.LINE_AA)
        x = 6
        for m in methods:
            cv2.rectangle(canvas, (x, ban_h), (x + sz, ban_h + 4), colors[m], -1)
            cv2.putText(
                canvas,
                f"{disp[m]}  (Ret {returns_lbl[m]:.0f}/1000)",
                (x + 6, ban_h + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                colors[m],
                1,
                cv2.LINE_AA,
            )
            canvas[ban_h + hud_h : ban_h + hud_h + sz, x : x + sz] = method_frames[m][i]
            x += sz + gap
        proc.stdin.write(np.ascontiguousarray(canvas).tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed ({ret}) for {out_path}")


# ---------------------------------------------------------------------------
# 5. Summary Table Formatter & Main Orchestrator
# ---------------------------------------------------------------------------
def _agg_runs(runs: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys = [k for k in runs[0].keys() if isinstance(runs[0][k], (int, float))]
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = np.array([r[k] for r in runs], dtype=np.float64)
        out[k] = {"mean": round(float(vals.mean()), 4), "std": round(float(vals.std()), 4)}
    return out


def format_markdown_report(results: dict) -> str:
    lines = [
        "# Distracting DeepMind Control Suite (DMC-GB / DAVIS-2017) — End-to-End Raw-Pixel Benchmark",
        "",
        f"- **Device:** `{results['device']}` | **Seeds:** `{results['seeds']}` | **Steps:** `{results['steps']}` | **Encoder:** From-scratch 4-stage Residual ConvNet (`84x84x3` RGB, **ZERO pretrained ImageNet weights**)",
        f"- **Natural Videos:** Authentic **DAVIS-2017** (`{results['davis']['n_train']}` train videos, `{results['davis']['n_test']}` disjoint held-out test videos)",
        "- **Fairness Rule:** **ONE single default config** everywhere — `PSReg()` v2 (zero overrides), canonical `SIGReg(lambd=0.08)`, canonical `VICReg(1, 1, 0.04)`.",
        "",
        "## Main Results Table (Mean ± Std Across Seeds, Evaluated on Unseen DAVIS-2017 Test Videos)",
        "",
        "| Task / Regime | Method | Physics State $R^2$ (MLP) ↑ | State $R^2$ (Lin) ↑ | Reward $R^2$ ↑ | Unseen DAVIS BG Leak ↓ | Selectivity (`State-BG`) ↑ | 4-Step Rollout $R^2$ ↑ | Closed-Loop Return (/1000) ↑ | Eff. Rank |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for task_name, reg_map in results["results"].items():
        for regime, meth_map in reg_map.items():
            for m in ("SIGReg", "VICReg", "PSReg"):
                if m not in meth_map:
                    continue
                a = meth_map[m]["agg"]
                disp = "**`PSReg v2`**" if m == "PSReg" else f"`{m}`"
                cl_str = (
                    f"{a['cl_return_mean']['mean']:.1f}±{a['cl_return_mean']['std']:.1f}"
                    if "cl_return_mean" in a
                    else "—"
                )
                bg_str = (
                    f"{a['bg_r2_mlp']['mean']:.3f}±{a['bg_r2_mlp']['std']:.3f}"
                    if regime != "clean"
                    else "—"
                )
                lines.append(
                    f"| `{task_name}` / `{regime}` | {disp} "
                    f"| {a['state_r2_mlp']['mean']:.3f}±{a['state_r2_mlp']['std']:.3f} "
                    f"| {a['state_r2_lin']['mean']:.3f}±{a['state_r2_lin']['std']:.3f} "
                    f"| {a['reward_r2_mlp']['mean']:.3f}±{a['reward_r2_mlp']['std']:.3f} "
                    f"| {bg_str} "
                    f"| {a['selectivity']['mean']:.3f}±{a['selectivity']['std']:.3f} "
                    f"| {a['roll4_r2']['mean']:.3f}±{a['roll4_r2']['std']:.3f} "
                    f"| {cl_str} "
                    f"| {a['eff_rank']['mean']:.1f} |"
                )

    if results.get("ema_ablation"):
        lines += [
            "",
            "## EMA Target-Encoder Ablation (`walker-walk` / `davis_stochastic`, `tau=0.99`, From-Scratch Pixels)",
            "",
            "| Method | Physics State $R^2$ (MLP) ↑ | State $R^2$ (Lin) ↑ | Reward $R^2$ ↑ | Unseen DAVIS BG Leak ↓ | Selectivity ↑ | 4-Step Rollout $R^2$ ↑ | `z_std` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in ("SIGReg", "VICReg", "PSReg"):
            if m not in results["ema_ablation"]:
                continue
            a = results["ema_ablation"][m]["agg"]
            disp = "**`PSReg v2`**" if m == "PSReg" else f"`{m}`"
            lines.append(
                f"| {disp} "
                f"| {a['state_r2_mlp']['mean']:.3f}±{a['state_r2_mlp']['std']:.3f} "
                f"| {a['state_r2_lin']['mean']:.3f}±{a['state_r2_lin']['std']:.3f} "
                f"| {a['reward_r2_mlp']['mean']:.3f}±{a['reward_r2_mlp']['std']:.3f} "
                f"| {a['bg_r2_mlp']['mean']:.3f}±{a['bg_r2_mlp']['std']:.3f} "
                f"| {a['selectivity']['mean']:.3f}±{a['selectivity']['std']:.3f} "
                f"| {a['roll4_r2']['mean']:.3f}±{a['roll4_r2']['std']:.3f} "
                f"| {a['z_std']['mean']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["cartpole-swingup", "walker-walk", "cheetah-run"])
    ap.add_argument("--regimes", nargs="+", default=["davis_stochastic", "davis_video", "clean"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--train-eps", type=int, default=120)
    ap.add_argument("--test-eps", type=int, default=30)
    ap.add_argument("--ep-len", type=int, default=80)
    ap.add_argument("--ema-ablation", action="store_true")
    ap.add_argument("--render-videos", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Load existing JSON and skip completed (task, regime) blocks")
    ap.add_argument("--out-name", type=str, default="dmc_davis_results")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Distracting DMControl (DAVIS-2017) Raw-Pixel Benchmark on {gpu_name} ===")

    base_dir = Path(__file__).resolve().parent
    tr_vids, te_vids, davis_meta = load_davis_videos(base_dir / "davis_cache", size=128)
    res_dir = base_dir / "results"
    vid_dir = base_dir / "videos"
    res_dir.mkdir(parents=True, exist_ok=True)

    out_json_path = res_dir / f"{args.out_name}.json"
    out_md_path = res_dir / f"{args.out_name}.md"
    if args.resume and out_json_path.exists():
        payload = json.loads(out_json_path.read_text(encoding="utf-8"))
        payload.setdefault("results", {})
        payload.setdefault("ema_ablation", {})
        print(f"  [RESUME] Loaded existing checkpoint {out_json_path} with tasks={list(payload['results'].keys())}")
    else:
        payload = {
            "device": gpu_name,
            "seeds": args.seeds,
            "steps": args.steps,
            "train_eps": args.train_eps,
            "test_eps": args.test_eps,
            "ep_len": args.ep_len,
            "davis": {
                "n_train": len(tr_vids),
                "n_test": len(te_vids),
                "train_sequences": davis_meta["train_sequences"],
                "test_sequences": davis_meta["test_sequences"],
            },
            "results": {},
            "ema_ablation": {},
        }

    import zlib
    walker_stoch_cache: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None = None

    for task_name in args.tasks:
        payload["results"].setdefault(task_name, {})
        pending_regimes = [
            reg for reg in args.regimes
            if not (
                args.resume
                and reg in payload["results"][task_name]
                and all(m in payload["results"][task_name][reg] for m in ("SIGReg", "VICReg", "PSReg"))
            )
        ]
        if not pending_regimes:
            print(f"\n[SKIP] Task {task_name} already completed in checkpoint for all regimes {args.regimes}")
            continue

        ep_len_task = max(args.ep_len, 100) if task_name == "cartpole-swingup" else args.ep_len
        task_seed = zlib.crc32(task_name.encode()) % 10000
        print(f"\n================ TASK: {task_name.upper()} (collecting paired MuJoCo RGB+Seg ONCE) ================")
        base_tr = collect_base_mujoco_split(
            task_name, n_episodes=args.train_eps, ep_len=ep_len_task, seed=task_seed + 11, img_size=84
        )
        base_te = collect_base_mujoco_split(
            task_name, n_episodes=args.test_eps, ep_len=ep_len_task, seed=task_seed + 501, img_size=84
        )

        for regime in pending_regimes:
            print(f"\n--- {task_name.upper()} | {regime.upper()} ---")
            reg_seed = zlib.crc32(f"{task_name}:{regime}".encode()) % 10000
            tr_data = composite_regime_dataset(base_tr, regime, tr_vids, seed=reg_seed + 101)
            te_data = composite_regime_dataset(base_te, regime, te_vids, seed=reg_seed + 601)
            if task_name == "walker-walk" and regime == "davis_stochastic":
                walker_stoch_cache = (tr_data, te_data)

            payload["results"][task_name][regime] = {}
            hd_clips_seed0: dict[str, list[list[np.ndarray]]] = {}
            hd_rets_seed0: dict[str, float] = {}

            for method in ("SIGReg", "VICReg", "PSReg"):
                runs = []
                for sd in args.seeds:
                    enc, pred, t_stat = train_pixel_jepa(
                        method, tr_data, device,
                        latent_dim=64, steps=args.steps, use_ema=False, seed=sd,
                    )
                    ev = evaluate_representation(enc, pred, tr_data, te_data, regime, device)
                    ev.update(t_stat)

                    if task_name == "cartpole-swingup":
                        do_rec = 2 if (args.render_videos and sd == args.seeds[0]) else 0
                        cl, clips = evaluate_cartpole_closed_loop(
                            enc, tr_data, regime, te_vids, device,
                            n_eval_eps=10, eval_steps=250, seed=sd, record_hd_eps=do_rec,
                        )
                        ev.update(cl)
                        if do_rec:
                            hd_clips_seed0[method] = clips
                            hd_rets_seed0[method] = cl["cl_return_mean"]

                    runs.append(ev)
                    cl_msg = f" | CL_ret={ev['cl_return_mean']:.1f}/1000" if "cl_return_mean" in ev else ""
                    print(
                        f"  [{method:6s} s={sd}] {ev['train_sec']:4.1f}s | state={ev['state_r2_mlp']:.3f}(lin {ev['state_r2_lin']:.3f}) "
                        f"rew={ev['reward_r2_mlp']:.3f} | bg={ev['bg_r2_mlp']:.3f}(lin {ev['bg_r2_lin']:.3f}) "
                        f"| sel={ev['selectivity']:.3f} roll4={ev['roll4_r2']:.3f} rk={ev['eff_rank']:.1f}{cl_msg}"
                    )

                agg = _agg_runs(runs)
                payload["results"][task_name][regime][method] = {"runs": runs, "agg": agg}

            if args.render_videos and task_name == "cartpole-swingup" and len(hd_clips_seed0) == 3:
                for ep_i in range(len(hd_clips_seed0["PSReg"])):
                    vid_name = davis_meta["test_sequences"][ep_i % len(davis_meta["test_sequences"])]
                    out_mp4 = vid_dir / f"cartpole_{regime}_ep{ep_i+1}_{vid_name}.mp4"
                    write_sidebyside_mp4(
                        {m: hd_clips_seed0[m][ep_i] for m in ("SIGReg", "VICReg", "PSReg")},
                        hd_rets_seed0,
                        f"DMControl Cartpole-Swingup | {regime} (unseen DAVIS: {vid_name})",
                        out_mp4,
                    )
                    print(f"  [HD Video] Saved {out_mp4}")

            # Save incrementally so partial results are always preserved
            (res_dir / f"{args.out_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
            (res_dir / f"{args.out_name}.md").write_text(format_markdown_report(payload), encoding="utf-8")

    # Optional EMA Target-Encoder Ablation on walker-walk / davis_stochastic
    if args.ema_ablation and not (
        args.resume and all(m in payload.get("ema_ablation", {}) for m in ("SIGReg", "VICReg", "PSReg"))
    ):
        print("\n================ EMA ABLATION: WALKER-WALK | DAVIS_STOCHASTIC (tau=0.99) ================")
        if walker_stoch_cache is None:
            b_tr = collect_base_mujoco_split(
                "walker-walk", n_episodes=args.train_eps, ep_len=args.ep_len, seed=4211, img_size=84
            )
            b_te = collect_base_mujoco_split(
                "walker-walk", n_episodes=args.test_eps, ep_len=args.ep_len, seed=4701, img_size=84
            )
            tr_w = composite_regime_dataset(b_tr, "davis_stochastic", tr_vids, seed=4311)
            te_w = composite_regime_dataset(b_te, "davis_stochastic", te_vids, seed=4801)
        else:
            tr_w, te_w = walker_stoch_cache
        for method in ("SIGReg", "VICReg", "PSReg"):
            runs = []
            for sd in args.seeds:
                enc, pred, t_stat = train_pixel_jepa(
                    method, tr_w, device,
                    latent_dim=64, steps=args.steps, use_ema=True, seed=sd,
                )
                ev = evaluate_representation(enc, pred, tr_w, te_w, "davis_stochastic", device)
                ev.update(t_stat)
                runs.append(ev)
                print(
                    f"  [EMA {method:6s} s={sd}] {ev['train_sec']:4.1f}s | state={ev['state_r2_mlp']:.3f}(lin {ev['state_r2_lin']:.3f}) "
                    f"rew={ev['reward_r2_mlp']:.3f} | bg={ev['bg_r2_mlp']:.3f} | sel={ev['selectivity']:.3f} "
                    f"roll4={ev['roll4_r2']:.3f} std={ev['z_std']:.3f}"
                )
            payload["ema_ablation"][method] = {"runs": runs, "agg": _agg_runs(runs)}
        (res_dir / f"{args.out_name}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (res_dir / f"{args.out_name}.md").write_text(format_markdown_report(payload), encoding="utf-8")

    print(f"\n[DONE] Saved {res_dir / (args.out_name + '.md')} in {time.perf_counter()-t_all:.1f}s")


if __name__ == "__main__":
    main()
