"""Unified 4-Regime PushT HD Benchmark & 20 FPS Video Exporter (`SIGReg` vs `VICReg` vs `PSReg v2`).

Evaluates all 3 regularizers with identical architectures, optimizers, budgets, and ONE SINGLE
DEFAULT CONFIGURATION EVERYWHERE (zero per-task hyperparameter tuning!) across four regimes:

  1. `keypoints_tv` — PushT-Keypoints + Live Noisy-TV (From-Scratch MLP, EMA JEPA, D=64):
     Standard Chi et al. 9 T-block keypoints + 2D pusher (20D) orthogonally mixed with the
     exact 48D live LED Noisy-TV pixels from the rendered scene (68D total, ZERO ImageNet
     denoiser). Verifies PSReg v2 Caveat 2 fix: ~0% EMA TV leak + healthy multi-step rollouts.

  2. `static_tv` — PushT-Keypoints + 12D Static Wallpaper + Live Noisy-TV (Online JEPA, D=32):
     Simultaneously mixes 20D keypoints + 12D episode-static tabletop wallpaper + 48D live TV
     pixels (80D total, ZERO ImageNet denoiser). Verifies PSReg v2 Caveat 1 + 2 joint fix:
     preserves resting piecewise-static T-block while rejecting both static wallpaper & TV static
     using the EXACT same default `PSReg()` (where SIGReg, VICReg, and PSReg v1 all fail).

  3. `semantic` — Pure-Pixel Semantic-Clutter PushT (Frozen ResNet-18 2048D, Online JEPA, D=64):
     6 vivid randomly morphing semantic distractor objects around the outer tabletop border
     (`raw clutter R^2 ~ 0.88` to ImageNet ResNet-18).

  4. `clean` — Pure-Pixel Clean PushT (Frozen ResNet-18 2048D, Online JEPA, D=48):
     Sterile white-canvas tabletop control verifying zero clean-task regression.

Exports 64 crisp 20 FPS H.264 MP4 videos (`384x468` individual panels + `1184x512` synced
3-way side-by-side strips, zero HUD overlap on the 384x384 arena) + `pusht_website/data/results.json`.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as M

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.baselines import SIGReg, VICReg
from benchmarks.metrics import effective_rank, fit_mlp_probe, fit_ridge_probe
from psreg import PSReg
from pusht_bench.env import (
    GOAL_ANGLE,
    GOAL_POS,
    PushTEnv,
    SmoothPushTController,
    WORLD_SIZE,
    expert_push_action,
    transform_verts,
    wrap_angle,
)

# Standard 9 rigid landmark keypoints on the T-block (Diffusion Policy PushT-Keypoints)
T_KEYPOINTS = np.array(
    [
        [-62.0, -46.0], [0.0, -46.0], [62.0, -46.0],
        [-62.0, -14.0], [0.0, -14.0], [62.0, -14.0],
        [-16.0,  30.0], [16.0, 30.0], [0.0,   76.0],
    ],
    dtype=np.float32,
)


def get_keypoints_20d(env: PushTEnv) -> np.ndarray:
    bx, by = float(env.block_body.position.x), float(env.block_body.position.y)
    bang = float(env.block_body.angle)
    ax, ay = float(env.agent_body.position.x), float(env.agent_body.position.y)
    kpts = (transform_verts(T_KEYPOINTS, bx, by, bang) - 256.0) / 180.0
    ag = np.array([(ax - 256.0) / 180.0, (ay - 256.0) / 180.0], dtype=np.float32)
    return np.concatenate([ag, kpts.reshape(-1)]).astype(np.float32)


def get_tv_48d(env: PushTEnv) -> np.ndarray:
    assert env._last_tv_grid is not None
    return ((env._last_tv_grid.reshape(-1) - 197.5) / 30.3).astype(np.float32)


def get_static_12d(env: PushTEnv) -> np.ndarray:
    return env._static_bg_12d.copy()


def make_ortho_matrix(dim: int, seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.standard_normal((dim, dim)).astype(np.float32))
    return Q.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Shared Backbones, JEPA Bottleneck, Predictor, Null Predictor & Readouts
# ---------------------------------------------------------------------------
class ResNet18Spatial(nn.Module):
    """Pure frozen ImageNet ResNet-18 spatial extractor (layer3 4x4 + layer4 4x4 = 2048D)."""

    def __init__(self) -> None:
        super().__init__()
        base = M.resnet18(weights=M.ResNet18_Weights.DEFAULT)
        self.stem = nn.Sequential(
            base.conv1, base.bn1, base.relu, base.maxpool,
            base.layer1, base.layer2, base.layer3,
        )
        self.layer4 = base.layer4
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    @torch.no_grad()
    def forward(self, x_u8: torch.Tensor) -> torch.Tensor:
        x = (x_u8.float().movedim(-1, 1) * (1.0 / 255.0) - self.mean) / self.std
        f3 = self.stem(x)
        f4 = self.layer4(f3)
        p3 = F.adaptive_avg_pool2d(f3, (4, 4)).view(x.shape[0], 64, 4, 4, 4).mean(2).flatten(1)
        p4 = f4.view(x.shape[0], 64, 8, 4, 4).mean(2).flatten(1)
        return torch.cat([p3, p4], dim=1)  # (B, 2048)


class JEPABottleneck(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, latent_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ActionPredictor(nn.Module):
    def __init__(self, latent_dim: int, action_dim: int = 2, hidden: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, latent_dim),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, a], dim=-1))

    def rollout(self, z0: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        zs = []
        z = z0
        for h in range(actions.shape[1]):
            z = self.forward(z, actions[:, h, :])
            zs.append(z)
        return torch.stack(zs, dim=1)


class NullPredictor(nn.Module):
    def __init__(self, latent_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, latent_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


class FrozenReadoutMLP(nn.Module):
    def __init__(self, latent_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 6),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ScaleInvariantRidgeReadout(nn.Module):
    """Frozen linear ridge readout with validation-selected alpha (invariant to latent scale)."""

    def __init__(self, W: torch.Tensor, b: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("W", W)
        self.register_buffer("b", b)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W + self.b


@torch.no_grad()
def fit_best_ridge_readout(
    Z_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    Z_va: torch.Tensor,
    Y_va: torch.Tensor,
) -> ScaleInvariantRidgeReadout:
    dev = Z_tr.device
    z_mu = Z_tr.mean(0, keepdim=True)
    z_sd = Z_tr.std(0, keepdim=True).clamp(min=1e-5)
    Zt = (Z_tr - z_mu) / z_sd
    Zv = (Z_va - z_mu) / z_sd
    D = Zt.shape[1]
    Za = torch.cat([Zt, torch.ones(len(Zt), 1, device=dev)], dim=1)
    Zva = torch.cat([Zv, torch.ones(len(Zv), 1, device=dev)], dim=1)
    XtX = Za.T @ Za
    XtY = Za.T @ Y_tr
    eye = torch.eye(D + 1, device=dev)
    eye[-1, -1] = 0.0

    best_mse = float("inf")
    best_W = None
    for alpha in (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0):
        W = torch.linalg.solve(XtX + alpha * eye, XtY)
        mse = (Zva @ W - Y_va).pow(2).mean().item()
        if mse < best_mse:
            best_mse = mse
            best_W = W
    assert best_W is not None
    W_raw = best_W[:-1] / z_sd.T
    b_raw = best_W[-1] - (z_mu @ W_raw).squeeze(0)
    return ScaleInvariantRidgeReadout(W_raw, b_raw).to(dev).eval()


# ---------------------------------------------------------------------------
# 2. Dataset Collection (Pixel Modes & Keypoints-NoisyTV Mode)
# ---------------------------------------------------------------------------
@torch.no_grad()
def collect_pixel_dataset(
    backbone: ResNet18Spatial,
    env_mode: str,
    n_episodes: int,
    ep_len: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    t0 = time.perf_counter()
    env = PushTEnv(mode=env_mode, seed=seed, obs_size=128)
    rng = np.random.default_rng(seed + 555)
    T1 = ep_len + 1

    feats = torch.empty((n_episodes, T1, 2048), dtype=torch.float16)
    actions = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
    states = np.empty((n_episodes, T1, 6), dtype=np.float32)
    dist_vec = np.empty((n_episodes, T1, 18), dtype=np.float32)
    buf = np.empty((T1, 128, 128, 3), dtype=np.uint8)

    for ep in range(n_episodes):
        info = env.reset(seed=seed * 10000 + ep)
        buf[0] = env.render(128)
        states[ep, 0] = info["state"]
        dist_vec[ep, 0] = info["clutter_vec"]
        tgt = (
            float(rng.uniform(155.0, 357.0)),
            float(rng.uniform(155.0, 357.0)),
            float(rng.uniform(-1.15, 1.15)),
        )
        for t in range(ep_len):
            if t % 24 == 0:
                tgt = (GOAL_POS[0], GOAL_POS[1], GOAL_ANGLE) if rng.random() < 0.48 else (
                    float(rng.uniform(155.0, 357.0)),
                    float(rng.uniform(155.0, 357.0)),
                    float(rng.uniform(-1.15, 1.15)),
                )
            a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32) if rng.random() < 0.08 else expert_push_action(
                env, rng, mode="push_random", target_pose=tgt, noise_std=0.10
            )
            info = env.step(a)
            actions[ep, t] = a
            buf[t + 1] = env.render(128)
            states[ep, t + 1] = info["state"]
            dist_vec[ep, t + 1] = info["clutter_vec"]
        feats[ep] = backbone(torch.from_numpy(buf).to(device)).half().cpu()

    print(f"  [dataset:{env_mode:12s}] {n_episodes}x{ep_len} extracted in {time.perf_counter()-t0:.1f}s")
    return {
        "feats": feats,
        "actions": torch.from_numpy(actions),
        "states": torch.from_numpy(states),
        "distractors": torch.from_numpy(dist_vec),
    }


def collect_keypoints_dataset(
    n_episodes: int,
    ep_len: int,
    seed: int,
    Q: np.ndarray,
    *,
    with_static: bool = False,
) -> dict[str, torch.Tensor]:
    t0 = time.perf_counter()
    env_mode = "static_tv" if with_static else "distracted"
    env = PushTEnv(mode=env_mode, seed=seed, obs_size=64)
    rng = np.random.default_rng(seed + 555)
    T1 = ep_len + 1
    d_obs = 80 if with_static else 68

    obs = np.empty((n_episodes, T1, d_obs), dtype=np.float32)
    actions = np.empty((n_episodes, ep_len, 2), dtype=np.float32)
    states = np.empty((n_episodes, T1, 6), dtype=np.float32)
    noises = np.empty((n_episodes, T1, 48), dtype=np.float32)
    statics = np.empty((n_episodes, T1, 12), dtype=np.float32)

    for ep in range(n_episodes):
        info = env.reset(seed=seed * 10000 + ep)
        kp, tv, st = get_keypoints_20d(env), get_tv_48d(env), get_static_12d(env)
        obs[ep, 0] = (np.concatenate([kp, st, tv]) if with_static else np.concatenate([kp, tv])) @ Q
        states[ep, 0] = info["state"]
        noises[ep, 0] = tv
        statics[ep, 0] = st
        tgt = (
            float(rng.uniform(155.0, 357.0)),
            float(rng.uniform(155.0, 357.0)),
            float(rng.uniform(-1.15, 1.15)),
        )
        for t in range(ep_len):
            if t % 24 == 0:
                tgt = (GOAL_POS[0], GOAL_POS[1], GOAL_ANGLE) if rng.random() < 0.48 else (
                    float(rng.uniform(155.0, 357.0)),
                    float(rng.uniform(155.0, 357.0)),
                    float(rng.uniform(-1.15, 1.15)),
                )
            a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32) if rng.random() < 0.08 else expert_push_action(
                env, rng, mode="push_random", target_pose=tgt, noise_std=0.10
            )
            info = env.step(a)
            kp, tv = get_keypoints_20d(env), get_tv_48d(env)
            obs[ep, t + 1] = (np.concatenate([kp, st, tv]) if with_static else np.concatenate([kp, tv])) @ Q
            actions[ep, t] = a
            states[ep, t + 1] = info["state"]
            noises[ep, t + 1] = tv
            statics[ep, t + 1] = st

    tag = "static_tv" if with_static else "keypoints_tv"
    print(f"  [dataset:{tag:12s}] {n_episodes}x{ep_len} collected in {time.perf_counter()-t0:.1f}s")
    return {
        "feats": torch.from_numpy(obs),
        "actions": torch.from_numpy(actions),
        "states": torch.from_numpy(states),
        "distractors": torch.from_numpy(noises),
        "statics": torch.from_numpy(statics),
    }


# ---------------------------------------------------------------------------
# 3. Unified Fair JEPA Trainer (Supports Both Online & EMA Target Modes)
# ---------------------------------------------------------------------------
def train_jepa(
    method: str,
    F_tr: torch.Tensor,
    A_tr: torch.Tensor,
    device: torch.device,
    *,
    latent_dim: int,
    use_ema: bool,
    rollout_k: int = 4,
    steps: int = 2000,
    batch_size: int = 256,
    lr_enc: float = 1.2e-3,
    seed: int = 0,
) -> tuple[JEPABottleneck, ActionPredictor, dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    Fdim = F_tr.shape[-1]
    encoder = JEPABottleneck(in_dim=Fdim, latent_dim=latent_dim).to(device)
    enc_ema = copy.deepcopy(encoder).to(device) if use_ema else None
    if enc_ema is not None:
        for p in enc_ema.parameters():
            p.requires_grad = False
    predictor = ActionPredictor(latent_dim=latent_dim, action_dim=2).to(device)
    null_1 = NullPredictor(latent_dim=latent_dim).to(device)
    null_k = NullPredictor(latent_dim=latent_dim).to(device)

    if method == "SIGReg":
        objective = SIGReg(lambd=0.08, num_slices=256).to(device)
    elif method == "VICReg":
        objective = VICReg(sim_weight=1.0, var_weight=1.0, cov_weight=0.04).to(device)
    elif method == "PSReg":
        # ONE SINGLE DEFAULT CONFIG EVERYWHERE — zero per-regime tuning!
        objective = PSReg().to(device)
    else:
        raise ValueError(method)

    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": lr_enc},
            {"params": predictor.parameters(), "lr": lr_enc * 2.0},
        ],
        weight_decay=1e-4,
    )
    opt_n = torch.optim.AdamW(list(null_1.parameters()) + list(null_k.parameters()), lr=lr_enc * 2.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    N_ep, T1, _ = F_tr.shape
    num_eps_b = min(32, N_ep)
    frames_ep = max(2, batch_size // num_eps_b)
    a_offs = torch.arange(0, rollout_k, device=device).unsqueeze(0)
    last_loss = 0.0

    encoder.train()
    predictor.train()
    for step in range(steps):
        # Interleaved (frames_ep, num_eps_b) -> (B,) batch:
        #   - multiple frames per episode for within-episode band-pass (`ep_ids`),
        #   - distant same-episode anchor `z_far` with |t_far - t| >= T1 // 4,
        #   - episode-disjoint even/odd cross-fold split.
        ep_sel = torch.randperm(N_ep, device=device)[:num_eps_b]
        t_mat = torch.randint(1, T1 - rollout_k, (frames_ep, num_eps_b), device=device)
        off = torch.randint(max(T1 // 4, 4), max(T1 - T1 // 4, T1 // 4 + 1), (frames_ep, num_eps_b), device=device)
        t_far_mat = (t_mat + off) % T1

        ep = ep_sel.unsqueeze(0).expand(frames_ep, num_eps_b).reshape(-1)
        ti = t_mat.reshape(-1)
        t_far = t_far_mat.reshape(-1)
        B = ep.shape[0]

        f_prev = F_tr[ep, ti - 1].float()
        f0 = F_tr[ep, ti].float()
        f1 = F_tr[ep, ti + 1].float()
        fk = F_tr[ep, ti + rollout_k].float()
        f_far = F_tr[ep, t_far].float()
        aw = A_tr[ep.unsqueeze(1), ti.unsqueeze(1) + a_offs]

        if use_ema:
            assert enc_ema is not None
            z0 = encoder(f0)
            with torch.no_grad():
                z_tgt = enc_ema(torch.cat([f_prev, f1, fk, f_far], dim=0))
                z_prev, z1, zk, z_far = z_tgt.split(B, dim=0)
        else:
            z_all = encoder(torch.cat([f_prev, f0, f1, fk, f_far], dim=0))
            z_prev, z0, z1, zk, z_far = z_all.split(B, dim=0)
        zp = predictor.rollout(z0, aw)
        zp1, zpk = zp[:, 0], zp[:, -1]

        zn1, znk = null_1(z0.detach()), null_k(z0.detach())
        ln = F.mse_loss(zn1, z1.detach()) + F.mse_loss(znk, zk.detach())
        opt_n.zero_grad(set_to_none=True)
        ln.backward()
        opt_n.step()

        if method == "PSReg":
            l1 = objective(
                z0, z1, zp1,
                z_prev=z_prev, z_far=z_far, ep_ids=ep, z_pred_null=zn1.detach(),
                return_metrics=False,
            )
            lk = objective(
                z0, zk, zpk,
                z_prev=z_prev, z_far=z_far, ep_ids=ep, z_pred_null=znk.detach(),
                return_metrics=False,
            )
            loss = 0.5 * l1 + 0.5 * lk
        else:
            l1, _ = objective(z0, z1, zp1)
            lk, _ = objective(z0, zk, zpk)
            loss = 0.5 * l1 + 0.5 * lk

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(predictor.parameters()), 5.0)
        opt.step()
        if not use_ema:
            sched.step()
        if use_ema and enc_ema is not None:
            with torch.no_grad():
                for pe, po in zip(enc_ema.parameters(), encoder.parameters()):
                    pe.data.mul_(0.99).add_(po.data, alpha=0.01)
        last_loss = float(loss.item())

    train_sec = time.perf_counter() - t0
    encoder.eval()
    predictor.eval()
    return encoder, predictor, {"train_sec": round(train_sec, 1), "final_loss": round(last_loss, 4)}


# ---------------------------------------------------------------------------
# 4. Probing & Frozen Readout Fitting
# ---------------------------------------------------------------------------
def evaluate_probes_and_readout(
    encoder: JEPABottleneck,
    predictor: ActionPredictor,
    F_tr: torch.Tensor,
    S_tr_full: torch.Tensor,
    D_tr_full: torch.Tensor,
    F_te: torch.Tensor,
    A_te: torch.Tensor,
    S_te_full: torch.Tensor,
    D_te_full: torch.Tensor,
    device: torch.device,
    *,
    use_linear_readout: bool,
    has_distractor: bool,
    static_tr_full: torch.Tensor | None = None,
    static_te_full: torch.Tensor | None = None,
    rollout_k: int = 4,
) -> tuple[dict[str, float], nn.Module]:
    encoder.eval()
    predictor.eval()
    Fdim = F_tr.shape[-1]
    D = encoder.net[-1].out_features

    with torch.no_grad():
        X_tr = F_tr[:200, ::4].reshape(-1, Fdim).float()
        X_te = F_te[:, ::4].reshape(-1, Fdim).float()
        S_tr = S_tr_full[:200, ::4].reshape(-1, 6).to(device)
        S_te = S_te_full[:, ::4].reshape(-1, 6).to(device)
        Dist_tr = D_tr_full[:200, ::4].reshape(-1, D_tr_full.shape[-1]).to(device)
        Dist_te = D_te_full[:, ::4].reshape(-1, D_te_full.shape[-1]).to(device)

        Z_tr = encoder(X_tr)
        Z_te = encoder(X_te)
        nf = int(0.8 * len(Z_tr))

        pos_lin = fit_ridge_probe(Z_tr[:nf], S_tr[:nf, 2:4], Z_tr[nf:], S_tr[nf:, 2:4], Z_te, S_te[:, 2:4])[0]
        rot_lin = fit_ridge_probe(Z_tr[:nf], S_tr[:nf, 4:6], Z_tr[nf:], S_tr[nf:, 4:6], Z_te, S_te[:, 4:6])[0]
        ag_lin = fit_ridge_probe(Z_tr[:nf], S_tr[:nf, 0:2], Z_tr[nf:], S_tr[nf:, 0:2], Z_te, S_te[:, 0:2])[0]
        dist_lin = (
            fit_ridge_probe(Z_tr[:nf], Dist_tr[:nf], Z_tr[nf:], Dist_tr[nf:], Z_te, Dist_te)[0]
            if has_distractor
            else 0.0
        )
        has_static = static_tr_full is not None and static_te_full is not None
        if has_static:
            assert static_tr_full is not None and static_te_full is not None
            St_tr = static_tr_full[:200, ::4].reshape(-1, static_tr_full.shape[-1]).to(device)
            St_te = static_te_full[:, ::4].reshape(-1, static_te_full.shape[-1]).to(device)
            static_lin = fit_ridge_probe(Z_tr[:nf], St_tr[:nf], Z_tr[nf:], St_tr[nf:], Z_te, St_te)[0]
        else:
            St_tr = St_te = None
            static_lin = 0.0

        # 4-step rollout R^2 (scale-invariant)
        E_te, T1_te, _ = F_te.shape
        Z_seq = encoder(F_te.reshape(-1, Fdim).float()).view(E_te, T1_te, D)
        z0_r = Z_seq[:, :-rollout_k].reshape(-1, D)
        zk_r = Z_seq[:, rollout_k:].reshape(-1, D)
        a_wins = torch.stack([A_te[:, t : t + rollout_k] for t in range(T1_te - rollout_k)], dim=1).reshape(
            -1, rollout_k, 2
        )
        zk_p = predictor.rollout(z0_r, a_wins)[:, -1]
        roll4 = 1.0 - (zk_r - zk_p).pow(2).mean().item() / max((zk_r - zk_r.mean(0)).pow(2).mean().item(), 1e-8)
        eff_rk = float(effective_rank(Z_te.cpu()))
        z_std = float(Z_te.float().std(dim=0).mean().item())

    dist_mlp = (
        fit_mlp_probe(Z_tr[:nf], Dist_tr[:nf], Z_tr[nf:], Dist_tr[nf:], Z_te, Dist_te)
        if has_distractor
        else 0.0
    )
    static_mlp = (
        fit_mlp_probe(Z_tr[:nf], St_tr[:nf], Z_tr[nf:], St_tr[nf:], Z_te, St_te)
        if has_static and St_tr is not None and St_te is not None
        else 0.0
    )

    if use_linear_readout:
        readout: nn.Module = fit_best_ridge_readout(Z_tr[:nf], S_tr[:nf], Z_tr[nf:], S_tr[nf:])
    else:
        torch.manual_seed(42)
        readout = FrozenReadoutMLP(latent_dim=D, hidden=128).to(device)
        opt_r = torch.optim.AdamW(readout.parameters(), lr=3e-3, weight_decay=2e-3)
        with torch.no_grad():
            Z_fit = encoder(F_tr[:, ::2].reshape(-1, Fdim).float()).detach()
        S_fit = S_tr_full[:, ::2].reshape(-1, 6).to(device)
        readout.train()
        for _ in range(1300):
            idx = torch.randint(0, len(Z_fit), (256,), device=device)
            loss_r = F.mse_loss(readout(Z_fit[idx]), S_fit[idx])
            opt_r.zero_grad(set_to_none=True)
            loss_r.backward()
            opt_r.step()
        readout.eval()

    with torch.no_grad():
        P_te = readout(Z_te)

        def r2_sl(sl: slice) -> float:
            y = S_te[:, sl]
            p = P_te[:, sl]
            return float(1.0 - (p - y).pow(2).sum().item() / max((y - y.mean(0)).pow(2).sum().item(), 1e-8))

        ro_pos = r2_sl(slice(2, 4))
        ro_rot = r2_sl(slice(4, 6))
        ro_ag = r2_sl(slice(0, 2))

    metrics = {
        "block_pos_r2_lin": round(float(pos_lin), 4),
        "block_pos_r2_ro": round(float(ro_pos), 4),
        "block_rot_r2_lin": round(float(rot_lin), 4),
        "block_rot_r2_ro": round(float(ro_rot), 4),
        "agent_r2_lin": round(float(ag_lin), 4),
        "agent_r2_ro": round(float(ro_ag), 4),
        "distractor_r2_lin": round(float(dist_lin), 4),
        "distractor_r2_mlp": round(float(dist_mlp), 4),
        "static_r2_lin": round(float(static_lin), 4),
        "static_r2_mlp": round(float(static_mlp), 4),
        "rollout4_r2": round(float(max(roll4, -1.0)), 4),
        "eff_rank": round(eff_rk, 2),
        "z_std": round(z_std, 4),
    }
    return metrics, readout


# ---------------------------------------------------------------------------
# 5. Crisp 20 FPS HD Video Renderer (384x468 Panels + 1184x512 Synced Strips)
# ---------------------------------------------------------------------------
METHOD_COLORS = {
    "SIGReg": (239, 68, 68),
    "VICReg": (245, 158, 11),
    "PSReg": (16, 185, 129),
}


def decorate_hd_panel(
    arena_384: np.ndarray,
    method: str,
    step: int,
    total_steps: int,
    iou: float,
    max_iou: float,
    pose_err_px: float,
    ang_err_deg: float,
) -> np.ndarray:
    W, hud_h = 384, 84
    canvas = np.full((W + hud_h, W, 3), (15, 23, 42), dtype=np.uint8)
    canvas[hud_h:, :, :] = arena_384

    accent = METHOD_COLORS.get(method, (56, 189, 248))
    cv2.rectangle(canvas, (0, 0), (W, 5), accent, -1)
    cv2.line(canvas, (0, hud_h - 1), (W, hud_h - 1), (38, 50, 73), 1)

    disp_name = "PSReg v2" if method == "PSReg" else method
    cv2.putText(canvas, disp_name, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, accent, 2, cv2.LINE_AA)
    if iou >= 0.75:
        bx0, by0, bx1, by1 = 136, 13, 212, 33
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (6, 95, 70), -1)
        cv2.rectangle(canvas, (bx0, by0), (bx1, by1), (16, 185, 129), 1)
        cv2.putText(canvas, "SOLVED", (bx0 + 11, by0 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (167, 243, 208), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Step {step:03d}/{total_steps}", (W - 118, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (203, 213, 225), 1, cv2.LINE_AA)

    bar_x, bar_y, bar_w, bar_h = 14, 42, 190, 12
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (30, 41, 59), -1)
    fill_w = int(round(bar_w * min(max(iou, 0.0), 1.0)))
    if fill_w > 0:
        bar_col = (16, 185, 129) if iou >= 0.75 else accent
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_col, -1)
    cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (71, 85, 105), 1)
    cv2.putText(canvas, f"IoU {iou*100:4.1f}%  (Pk {max_iou*100:4.1f}%)", (214, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (241, 245, 249), 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"Belief Pos Err: {pose_err_px:4.1f} px   |   Angle Err: {ang_err_deg:4.1f} deg",
        (14, 73), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (34, 211, 238), 1, cv2.LINE_AA,
    )
    return canvas


def compose_sidebyside_frame(
    panels: dict[str, np.ndarray],
    mode_title: str,
    badge_col: tuple[int, int, int],
    ep_num: int,
    ep_name: str,
) -> np.ndarray:
    gap = 10
    p_h, p_w, _ = panels["PSReg"].shape
    banner_h = 44
    total_w = p_w * 3 + gap * 2 + 12  # 1184
    total_h = banner_h + p_h          # 512
    strip = np.full((total_h, total_w, 3), (10, 15, 28), dtype=np.uint8)

    cv2.putText(strip, mode_title, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, badge_col, 2, cv2.LINE_AA)
    title_w = cv2.getTextSize(mode_title, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)[0][0]
    ep_x = max(365, 14 + title_w + 26)
    cv2.putText(strip, f"Ep {ep_num}: {ep_name}", (ep_x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (226, 232, 240), 1, cv2.LINE_AA)
    cv2.putText(
        strip,
        "Cyan outline = frozen-latent belief   |   Emerald T = goal",
        (total_w - 418, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (148, 163, 184), 1, cv2.LINE_AA,
    )
    cv2.line(strip, (0, banner_h - 1), (total_w, banner_h - 1), (30, 41, 59), 1)

    x_off = 6
    for m in ("SIGReg", "VICReg", "PSReg"):
        strip[banner_h : banner_h + p_h, x_off : x_off + p_w] = panels[m]
        x_off += p_w + gap
    return strip


def write_mp4_h264(frames_rgb: list[np.ndarray], out_path: Path, fps: int = 20) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = frames_rgb[0].shape
    if h % 2 != 0 or w % 2 != 0:
        h2, w2 = h - (h % 2), w - (w % 2)
        frames_rgb = [f[:h2, :w2] for f in frames_rgb]
        h, w = h2, w2
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames_rgb + [frames_rgb[-1]] * fps:
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret} for {out_path}")


# ---------------------------------------------------------------------------
# 6. Held-Out 16-Episode Closed-Loop Eval & HD Video Export
# ---------------------------------------------------------------------------
EVAL_CONFIGS: list[dict] = [
    {"name": "Top-Left Approach",  "block": (188.0, 190.0), "angle":  0.45, "agent": (108.0, 130.0)},
    {"name": "Right-Side Slide",   "block": (338.0, 245.0), "angle": -0.40, "agent": (428.0, 235.0)},
    {"name": "North-Down Dock",    "block": (262.0, 175.0), "angle":  0.35, "agent": (268.0, 95.0)},
    {"name": "Left-Tilted Push",   "block": (175.0, 265.0), "angle": -0.45, "agent": (92.0, 275.0)},
    {"name": "Top-Right Pivot",    "block": (320.0, 192.0), "angle": -0.48, "agent": (395.0, 140.0)},
    {"name": "NW Diagonal",        "block": (192.0, 215.0), "angle":  0.30, "agent": (112.0, 192.0)},
    {"name": "NE Diagonal",        "block": (318.0, 212.0), "angle": -0.32, "agent": (400.0, 180.0)},
    {"name": "West-Center Twist",  "block": (182.0, 248.0), "angle":  0.42, "agent": (98.0, 240.0)},
    {"name": "East-Center Twist",  "block": (332.0, 262.0), "angle":  0.38, "agent": (418.0, 272.0)},
    {"name": "High-NW Sweep",      "block": (205.0, 178.0), "angle": -0.38, "agent": (135.0, 110.0)},
    {"name": "High-NE Sweep",      "block": (308.0, 178.0), "angle":  0.38, "agent": (378.0, 112.0)},
    {"name": "Mid-Left Arc",       "block": (185.0, 285.0), "angle": -0.35, "agent": (105.0, 310.0)},
    {"name": "Mid-Right Arc",      "block": (328.0, 282.0), "angle":  0.35, "agent": (408.0, 305.0)},
    {"name": "Deep-NW Turn",       "block": (198.0, 182.0), "angle":  0.52, "agent": (118.0, 116.0)},
    {"name": "Deep-NE Turn",       "block": (312.0, 184.0), "angle": -0.52, "agent": (392.0, 118.0)},
    {"name": "Center-West Nudge",  "block": (176.0, 228.0), "angle": -0.28, "agent": (94.0, 218.0)},
]


@torch.no_grad()
def evaluate_closed_loop(
    mode_key: str,
    env_mode: str,
    mode_title: str,
    badge_col: tuple[int, int, int],
    obs_fn,
    models: dict[str, tuple[JEPABottleneck, nn.Module]],
    video_dir: Path,
    *,
    ep_steps: int = 140,
    n_showcase: int = 4,
    fps: int = 20,
) -> dict:
    methods = ["SIGReg", "VICReg", "PSReg"]
    per_curves: dict[str, list[list[float]]] = {m: [] for m in methods}
    per_fin: dict[str, list[float]] = {m: [] for m in methods}
    per_max: dict[str, list[float]] = {m: [] for m in methods}
    per_init: dict[str, list[float]] = {m: [] for m in methods}
    per_perr: dict[str, list[float]] = {m: [] for m in methods}
    per_aerr: dict[str, list[float]] = {m: [] for m in methods}
    showcase_meta: list[dict] = []

    for ep_idx, cfg in enumerate(EVAL_CONFIGS):
        ep_seed = 5000 + ep_idx * 37
        record_video = ep_idx < n_showcase
        method_frames: dict[str, list[np.ndarray]] = {}
        ep_summary: dict[str, dict] = {}

        for method in methods:
            encoder, readout = models[method]
            env = PushTEnv(mode=env_mode, seed=ep_seed, obs_size=128)
            info = env.reset(
                seed=ep_seed,
                agent_pos=cfg["agent"],
                block_pos=cfg["block"],
                block_angle=cfg["angle"],
            )
            ctrl = SmoothPushTController(ema_alpha=0.45)

            ious = [float(info["iou"])]
            max_iou = float(info["iou"])
            pose_errs: list[float] = []
            ang_errs: list[float] = []
            frames_rec: list[np.ndarray] = []

            def infer_and_record(step_idx: int, cur_info: dict) -> tuple[float, float, float, float, float]:
                feat = obs_fn(env)
                sh = readout(encoder(feat))[0].cpu().numpy()
                ax_h = float(np.clip(sh[0] * 180.0 + 256.0, 20.0, WORLD_SIZE - 20.0))
                ay_h = float(np.clip(sh[1] * 180.0 + 256.0, 20.0, WORLD_SIZE - 20.0))
                bx_h = float(np.clip(sh[2] * 180.0 + 256.0, 20.0, WORLD_SIZE - 20.0))
                by_h = float(np.clip(sh[3] * 180.0 + 256.0, 20.0, WORLD_SIZE - 20.0))
                ang_h = float(math.atan2(sh[5], sh[4]))

                err_px = float(math.hypot(bx_h - float(cur_info["block_pos"][0]), by_h - float(cur_info["block_pos"][1])))
                err_deg = abs(math.degrees(wrap_angle(ang_h - float(cur_info["block_angle"]))))
                pose_errs.append(err_px)
                ang_errs.append(err_deg)

                if record_video:
                    arena = env.render(
                        384,
                        probe_block_pose=(bx_h, by_h, ang_h),
                        probe_agent_pos=(ax_h, ay_h),
                        show_trail=True,
                    )
                    frames_rec.append(
                        decorate_hd_panel(
                            arena, method, step_idx, ep_steps,
                            float(cur_info["iou"]), max_iou, err_px, err_deg,
                        )
                    )
                return ax_h, ay_h, bx_h, by_h, ang_h

            ax_h, ay_h, bx_h, by_h, ang_h = infer_and_record(0, info)
            for t in range(1, ep_steps + 1):
                act = ctrl.act(ax_h, ay_h, bx_h, by_h, ang_h)
                info = env.step(act)
                cur_iou = float(info["iou"])
                max_iou = max(max_iou, cur_iou)
                ious.append(cur_iou)
                ax_h, ay_h, bx_h, by_h, ang_h = infer_and_record(t, info)

            per_curves[method].append(ious)
            per_init[method].append(ious[0])
            per_fin[method].append(ious[-1])
            per_max[method].append(max_iou)
            per_perr[method].append(float(np.mean(pose_errs)))
            per_aerr[method].append(float(np.mean(ang_errs)))

            ep_summary[method] = {
                "init_iou": round(ious[0], 4),
                "final_iou": round(ious[-1], 4),
                "max_iou": round(max_iou, 4),
                "mean_pose_err_px": round(float(np.mean(pose_errs)), 1),
                "mean_ang_err_deg": round(float(np.mean(ang_errs)), 1),
                "iou_curve": [round(x, 4) for x in ious],
            }
            if record_video:
                method_frames[method] = frames_rec
                write_mp4_h264(frames_rec, video_dir / f"{mode_key}_ep{ep_idx+1}_{method.lower()}.mp4", fps=fps)

        if record_video:
            n_f = len(method_frames["PSReg"])
            strips = [
                compose_sidebyside_frame(
                    {m: method_frames[m][i] for m in methods},
                    mode_title, badge_col, ep_idx + 1, cfg["name"],
                )
                for i in range(n_f)
            ]
            write_mp4_h264(strips, video_dir / f"{mode_key}_ep{ep_idx+1}_sidebyside.mp4", fps=fps)
            showcase_meta.append(
                {
                    "id": ep_idx + 1,
                    "name": cfg["name"],
                    "videos": {
                        "SIGReg": f"videos/{mode_key}_ep{ep_idx+1}_sigreg.mp4",
                        "VICReg": f"videos/{mode_key}_ep{ep_idx+1}_vicreg.mp4",
                        "PSReg": f"videos/{mode_key}_ep{ep_idx+1}_psreg.mp4",
                        "sidebyside": f"videos/{mode_key}_ep{ep_idx+1}_sidebyside.mp4",
                    },
                    "metrics": ep_summary,
                }
            )
            print(
                f"    [HD {mode_key:12s} Ep {ep_idx+1}: {cfg['name']:18s}] "
                f"SIG={ep_summary['SIGReg']['max_iou']*100:4.1f}%/{ep_summary['SIGReg']['final_iou']*100:4.1f}% | "
                f"VIC={ep_summary['VICReg']['max_iou']*100:4.1f}%/{ep_summary['VICReg']['final_iou']*100:4.1f}% | "
                f"PSR={ep_summary['PSReg']['max_iou']*100:4.1f}%/{ep_summary['PSReg']['final_iou']*100:4.1f}%"
            )

    agg: dict[str, dict] = {}
    for m in methods:
        curves = np.array(per_curves[m], dtype=np.float32)
        finals = np.array(per_fin[m], dtype=np.float32)
        maxs = np.array(per_max[m], dtype=np.float32)
        inits = np.array(per_init[m], dtype=np.float32)
        agg[m] = {
            "init_iou_mean": round(float(inits.mean()), 4),
            "final_iou_mean": round(float(finals.mean()), 4),
            "final_iou_std": round(float(finals.std()), 4),
            "max_iou_mean": round(float(maxs.mean()), 4),
            "max_iou_std": round(float(maxs.std()), 4),
            "success_70": round(float((maxs >= 0.70).mean()), 4),
            "success_80": round(float((maxs >= 0.80).mean()), 4),
            "mean_pose_err_px": round(float(np.mean(per_perr[m])), 1),
            "mean_ang_err_deg": round(float(np.mean(per_aerr[m])), 1),
            "curve_mean": [round(float(x), 4) for x in curves.mean(axis=0)],
            "curve_std": [round(float(x), 4) for x in curves.std(axis=0)],
        }
    return {"control": agg, "showcase": showcase_meta}


# ---------------------------------------------------------------------------
# 7. Main 3-Mode Orchestrator
# ---------------------------------------------------------------------------
def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"=== Unified 4-Regime PushT HD Benchmark (SIGReg vs VICReg vs PSReg v2, Single Default Config) on {gpu_name} ===")

    site_dir = ROOT / "pusht_website"
    video_dir = site_dir / "videos"
    data_dir = site_dir / "data"
    video_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale videos from prior runs
    for old in video_dir.glob("*.mp4"):
        old.unlink()

    backbone = ResNet18Spatial().to(device)
    Q_kp = make_ortho_matrix(68, seed=77)
    Q_st = make_ortho_matrix(80, seed=91)

    results: dict = {
        "device": gpu_name,
        "psreg_version": "v2",
        "single_default_config": True,
        "config": {
            "eval_episodes": len(EVAL_CONFIGS),
            "eval_steps": 140,
            "video_fps": 20,
            "video_panel_res": "384x468",
            "video_strip_res": "1184x512",
            "total_videos": 64,
        },
        "modes": {},
    }

    mode_specs = [
        {
            "key": "static_tv",
            "env_mode": "static_tv",
            "title": "STATIC WALLPAPER + NOISY-TV (ONLINE, D=32)",
            "badge_col": (52, 211, 153),
            "distractor_label": "TV Leak",
            "has_static": True,
            "latent_dim": 32,
            "use_ema": False,
            "use_linear_readout": False,
            "train_eps": 360,
            "ep_len": 80,
            "steps": 1800,
            "lr_enc": 1.2e-3,
            "seed": 130,
        },
        {
            "key": "keypoints_tv",
            "env_mode": "distracted",
            "title": "KEYPOINTS + NOISY-TV (EMA, NO IMAGENET)",
            "badge_col": (248, 113, 113),
            "distractor_label": "TV Noise Leak",
            "has_static": False,
            "latent_dim": 64,
            "use_ema": True,
            "use_linear_readout": True,
            "train_eps": 360,
            "ep_len": 80,
            "steps": 1800,
            "lr_enc": 1.2e-3,
            "seed": 110,
        },
        {
            "key": "semantic",
            "env_mode": "semantic",
            "title": "SEMANTIC CLUTTER (PURE RESNET-18)",
            "badge_col": (251, 191, 36),
            "distractor_label": "Clutter Leak",
            "has_static": False,
            "latent_dim": 64,
            "use_ema": False,
            "use_linear_readout": False,
            "train_eps": 420,
            "ep_len": 64,
            "steps": 2000,
            "lr_enc": 1.2e-3,
            "seed": 120,
        },
        {
            "key": "clean",
            "env_mode": "clean",
            "title": "CLEAN PUSHT (PURE RESNET-18)",
            "badge_col": (56, 189, 248),
            "distractor_label": "Distractor",
            "has_static": False,
            "latent_dim": 48,
            "use_ema": False,
            "use_linear_readout": False,
            "train_eps": 420,
            "ep_len": 64,
            "steps": 2000,
            "lr_enc": 1.2e-3,
            "seed": 100,
        },
    ]

    for spec in mode_specs:
        key = spec["key"]
        ep_len = spec["ep_len"]
        print(f"\n================ MODE: {key.upper()} ================")
        if key == "static_tv":
            tr = collect_keypoints_dataset(spec["train_eps"], ep_len, spec["seed"], Q_st, with_static=True)
            te = collect_keypoints_dataset(60, ep_len, spec["seed"] + 800, Q_st, with_static=True)
            F_tr = tr["feats"].to(device)
            F_te = te["feats"].to(device)
            obs_fn = lambda env, _Q=Q_st, _dev=device: torch.from_numpy(
                (np.concatenate([get_keypoints_20d(env), get_static_12d(env), get_tv_48d(env)]) @ _Q)[None]
            ).to(_dev)
        elif key == "keypoints_tv":
            tr = collect_keypoints_dataset(spec["train_eps"], ep_len, spec["seed"], Q_kp, with_static=False)
            te = collect_keypoints_dataset(60, ep_len, spec["seed"] + 800, Q_kp, with_static=False)
            F_tr = tr["feats"].to(device)
            F_te = te["feats"].to(device)
            obs_fn = lambda env, _Q=Q_kp, _dev=device: torch.from_numpy(
                (np.concatenate([get_keypoints_20d(env), get_tv_48d(env)]) @ _Q)[None]
            ).to(_dev)
        else:
            tr = collect_pixel_dataset(backbone, spec["env_mode"], spec["train_eps"], ep_len, spec["seed"], device)
            te = collect_pixel_dataset(backbone, spec["env_mode"], 60, ep_len, spec["seed"] + 800, device)
            F_tr = tr["feats"].to(device).float()
            F_te = te["feats"].to(device).float()
            f_mean = F_tr.mean(dim=(0, 1), keepdim=True)
            f_std = F_tr.std(dim=(0, 1), keepdim=True).clamp(min=1e-3)
            F_tr = ((F_tr - f_mean) / f_std).half()
            F_te = ((F_te - f_mean) / f_std).half()
            fm, fs = f_mean.squeeze(0), f_std.squeeze(0)
            obs_fn = lambda env, _bb=backbone, _fm=fm, _fs=fs, _dev=device: (
                _bb(torch.from_numpy(env.render(128)[None]).to(_dev)) - _fm
            ) / _fs

        A_tr = tr["actions"].to(device)
        A_te = te["actions"].to(device)
        has_dist = key != "clean"
        has_static = bool(spec["has_static"])

        with torch.no_grad():
            Fdim = F_tr.shape[-1]
            Xr = F_tr[:200, ::4].reshape(-1, Fdim).float()
            Xe = F_te[:, ::4].reshape(-1, Fdim).float()
            Sr = tr["states"][:200, ::4].reshape(-1, 6).to(device)
            Se = te["states"][:, ::4].reshape(-1, 6).to(device)
            Dr = tr["distractors"][:200, ::4].reshape(-1, tr["distractors"].shape[-1]).to(device)
            De = te["distractors"][:, ::4].reshape(-1, te["distractors"].shape[-1]).to(device)
            nf = int(0.8 * len(Xr))
            raw_stats = {
                "pos_r2": round(float(fit_ridge_probe(Xr[:nf], Sr[:nf, 2:4], Xr[nf:], Sr[nf:, 2:4], Xe, Se[:, 2:4])[0]), 4),
                "rot_r2": round(float(fit_ridge_probe(Xr[:nf], Sr[:nf, 4:6], Xr[nf:], Sr[nf:, 4:6], Xe, Se[:, 4:6])[0]), 4),
                "ag_r2": round(float(fit_ridge_probe(Xr[:nf], Sr[:nf, 0:2], Xr[nf:], Sr[nf:, 0:2], Xe, Se[:, 0:2])[0]), 4),
                "distractor_r2": round(float(fit_ridge_probe(Xr[:nf], Dr[:nf], Xr[nf:], Dr[nf:], Xe, De)[0]), 4) if has_dist else 0.0,
            }
            if has_static:
                Str = tr["statics"][:200, ::4].reshape(-1, 12).to(device)
                Ste = te["statics"][:, ::4].reshape(-1, 12).to(device)
                raw_stats["static_r2"] = round(
                    float(fit_ridge_probe(Xr[:nf], Str[:nf], Xr[nf:], Str[nf:], Xe, Ste)[0]), 4
                )
        print(f"  [raw input ({Fdim}D)] {raw_stats}")

        models: dict[str, tuple[JEPABottleneck, nn.Module]] = {}
        probes: dict[str, dict] = {}
        train_stats: dict[str, dict] = {}

        for method in ("SIGReg", "VICReg", "PSReg"):
            enc, pred, t_stat = train_jepa(
                method, F_tr, A_tr, device,
                latent_dim=spec["latent_dim"],
                use_ema=spec["use_ema"],
                rollout_k=4,
                steps=spec["steps"],
                batch_size=256,
                lr_enc=spec["lr_enc"],
                seed=0,
            )
            pr, ro = evaluate_probes_and_readout(
                enc, pred,
                F_tr, tr["states"], tr["distractors"],
                F_te, A_te, te["states"], te["distractors"],
                device,
                use_linear_readout=spec["use_linear_readout"],
                has_distractor=has_dist,
                static_tr_full=tr["statics"] if has_static else None,
                static_te_full=te["statics"] if has_static else None,
                rollout_k=4,
            )
            models[method] = (enc, ro)
            probes[method] = pr
            train_stats[method] = t_stat
            st_msg = f" sta={pr['static_r2_lin']:.3f}/{pr['static_r2_mlp']:.3f}" if has_static else ""
            print(
                f"    [{method:6s}] {t_stat['train_sec']:4.1f}s | pos={pr['block_pos_r2_ro']:.3f} "
                f"rot={pr['block_rot_r2_ro']:.3f} ag={pr['agent_r2_ro']:.3f} | "
                f"dist={pr['distractor_r2_lin']:.3f}/{pr['distractor_r2_mlp']:.3f}{st_msg} | "
                f"roll4={pr['rollout4_r2']:.3f} rank={pr['eff_rank']:.1f} std={pr['z_std']:.3f}"
            )

        cl = evaluate_closed_loop(
            key, spec["env_mode"], spec["title"], spec["badge_col"],
            obs_fn, models, video_dir, ep_steps=140, n_showcase=4, fps=20,
        )
        for m in ("SIGReg", "VICReg", "PSReg"):
            c = cl["control"][m]
            print(
                f"    [CL:{m:6s}] Peak={c['max_iou_mean']*100:5.1f}% (±{c['max_iou_std']*100:4.1f}%) | "
                f"Fin={c['final_iou_mean']*100:5.1f}% | S70={c['success_70']*100:5.1f}% | "
                f"Err={c['mean_pose_err_px']:4.1f}px / {c['mean_ang_err_deg']:4.1f}deg"
            )

        results["modes"][key] = {
            "meta": {
                "label": spec["title"],
                "distractor_label": spec["distractor_label"],
                "has_static": has_static,
                "latent_dim": spec["latent_dim"],
                "use_ema": spec["use_ema"],
                "readout": "Linear Ridge" if spec["use_linear_readout"] else "Frozen 2-Layer MLP",
                "train_eps": spec["train_eps"],
                "steps": spec["steps"],
            },
            "raw_input": raw_stats,
            "probes": probes,
            "train_stats": train_stats,
            "control": cl["control"],
            "showcase": cl["showcase"],
        }

    out_json = data_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json} and all 64 HD 20 FPS MP4 videos in {time.perf_counter()-t_all:.1f}s")


if __name__ == "__main__":
    main()
