"""Phase 2 GPU Benchmark Suite — PSReg v2 Caveats (Piecewise-Static & Zero-Leak EMA).

Evaluates `PSReg_v1`, `SIGReg`, `VICReg`, and all `v2_*.py` candidate regularizers
using **ONE single default hyperparameter configuration** (zero manual `w_dyn` tuning!)
across:
  1. `T7_piecewise`              : Piecewise-Static Object (20% active / 80% exact delta=0)
                                   + Continuous Mover + Static Wallpaper + Noisy-TV (Online, D=16)
  2. `T4C_ema`                   : Strict EMA Noisy-TV (8D nonlinear + 32D mixed noise, D=64, tau=0.99)
  3. `pusht_kp_tv_ema`           : Real PushT-Keypoints (20D) + Live LED Noisy-TV (48D), EMA (D=64)
  4. `pusht_kp_tv_online`        : Real PushT-Keypoints (20D) + Live LED Noisy-TV (48D), Online (D=64)
  5. `pusht_kp_static_tv_online` : Real PushT-Keypoints (20D) + 12D Static Wallpaper + 48D TV, Online (D=32)
  6. Regression checks           : Phase 1 `T1_noisy_tv`, `T3A_static`, `T3B_static_act`, `T6_scaling`

Examples:
    python -m benchmarks.v2_caveat_bench --baselines-only --tag v2_baselines
    python -m benchmarks.v2_caveat_bench --seeds 2 --tag v2_runoff
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import math
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.baselines import SIGReg, VICReg
from benchmarks.interface import ObjectiveFactory, call_objective, validate_objective
from benchmarks.metrics import effective_rank, evaluate_probes, fit_mlp_probe, fit_ridge_probe, predictor_r2
from benchmarks.tasks import (
    NonlinearMixer,
    VectorEncoder,
    VectorPredictor,
    build_noisy_tv_data,
    build_static_trap_data,
    run_noisy_tv,
    run_scaling,
    run_static_trap,
    sample_mixed_noise,
    set_seed,
)
from psreg import PSReg
from pusht_bench.env import GOAL_ANGLE, GOAL_POS, PushTEnv, expert_push_action
from pusht_bench.train_and_eval import (
    ActionPredictor,
    JEPABottleneck,
    NullPredictor,
    get_keypoints_20d,
    get_tv_48d,
    make_ortho_matrix,
)

ALL_V2_TASKS = (
    "T7_piecewise",
    "T4C_ema",
    "pusht_kp_tv_ema",
    "pusht_kp_tv_online",
    "pusht_kp_static_tv_online",
    "T1_noisy_tv",
    "T3A_static",
    "T3B_static_act",
    "T6_scaling",
)


# ---------------------------------------------------------------------------
# 1. Task T7_piecewise: Piecewise-Static Object + Continuous Mover + Wallpaper + TV
# ---------------------------------------------------------------------------


def _osc2_rhs(s: torch.Tensor) -> torch.Tensor:
    """2 coupled nonlinear Van der Pol-Duffing oscillators (s: (..., 4))."""
    q = s[..., 0::2]
    p = s[..., 1::2]
    omega = torch.tensor([0.55, 0.88], device=s.device, dtype=s.dtype)
    q_other = torch.flip(q, dims=[-1])
    dq = p
    dp = -(omega.pow(2)) * q - 0.30 * q.pow(3) + 0.50 * (1.0 - q.pow(2)) * p + 0.25 * torch.tanh(q_other)
    out = torch.empty_like(s)
    out[..., 0::2] = dq
    out[..., 1::2] = dp
    return out


@torch.no_grad()
def _simulate_piecewise_world(
    num_episodes: int,
    steps: int,
    *,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Simulate (E, T, 4) continuous mover + (E, T, 4) piecewise-static object (exact delta=0 ~80% of steps)."""
    dt, substeps = 0.45, 5
    h = dt / substeps

    # Fixed 4D orthogonal rotation matrix for active contact motion of piecewise-static object
    a_rot = torch.tensor(
        [
            [0.92, -0.36, 0.12, -0.09],
            [0.36,  0.92, -0.08, 0.13],
            [-0.10, 0.11, 0.90, -0.41],
            [0.11, -0.10, 0.41,  0.90],
        ],
        device=device,
        dtype=torch.float32,
    )
    R_pw, _ = torch.linalg.qr(a_rot)

    m = torch.randn((num_episodes, 4), device=device, generator=gen) * 1.2
    p = torch.randn((num_episodes, 4), device=device, generator=gen) * 1.0

    def step_m(state: torch.Tensor) -> torch.Tensor:
        cur = state
        for _ in range(substeps):
            k1 = _osc2_rhs(cur)
            k2 = _osc2_rhs(cur + 0.5 * h * k1)
            k3 = _osc2_rhs(cur + 0.5 * h * k2)
            k4 = _osc2_rhs(cur + h * k3)
            cur = cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        cur = cur + 0.03 * torch.randn(cur.shape, device=device, generator=gen)
        return 5.0 * torch.tanh(cur / 5.0)

    # Burn-in continuous mover to stationary attractor
    for _ in range(40):
        m = step_m(m)

    # Compute empirical threshold so mover[:, 0] triggers contact on ~20% of steps
    m_seq = torch.empty((num_episodes, steps, 4), device=device)
    p_seq = torch.empty((num_episodes, steps, 4), device=device)
    active_count = 0
    total_count = 0

    for t in range(steps):
        m_seq[:, t] = m
        p_seq[:, t] = p
        # Contact condition deterministically observable from m_t (triggers ~20% of steps)
        contact = m[:, 0] > 1.22  # (E,) bool
        active_count += int(contact.sum().item())
        total_count += num_episodes

        p_moved = 0.86 * (p @ R_pw) + 0.45 * m + 0.015 * torch.randn(p.shape, device=device, generator=gen)
        p_moved = 4.5 * torch.tanh(p_moved / 4.5)
        p = torch.where(contact.unsqueeze(-1), p_moved, p)  # Exact delta == 0.0 when not in contact!
        m = step_m(m)

    active_frac = active_count / max(total_count, 1)
    return m_seq, p_seq, active_frac


@dataclass
class EpisodeWorldData:
    x_tr: torch.Tensor                  # (E_tr, T, d_obs)
    x_va: torch.Tensor                  # (E_va, T, d_obs)
    x_te: torch.Tensor                  # (E_te, T, d_obs)
    targs_tr: dict[str, torch.Tensor]   # each (E_tr, T, d_k)
    targs_va: dict[str, torch.Tensor]
    targs_te: dict[str, torch.Tensor]
    obs_dim: int
    active_frac: float


def _norm_ep_triplet(
    tr: torch.Tensor, va: torch.Tensor, te: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mu = tr.reshape(-1, tr.shape[-1]).mean(dim=0)
    sd = tr.reshape(-1, tr.shape[-1]).std(dim=0).clamp_min(1e-6)
    return (tr - mu) / sd, (va - mu) / sd, (te - mu) / sd


def build_piecewise_world_data(device: torch.device, seed: int = 700) -> EpisodeWorldData:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    mixer = NonlinearMixer(d_in=32, d_obs=64, device=device, seed=seed + 29)

    T = 64
    m_tr, p_tr, af_tr = _simulate_piecewise_world(256, T, device=device, gen=gen)
    m_va, p_va, _ = _simulate_piecewise_world(64, T, device=device, gen=gen)
    m_te, p_te, _ = _simulate_piecewise_world(128, T, device=device, gen=gen)

    m_tr, m_va, m_te = _norm_ep_triplet(m_tr, m_va, m_te)
    p_tr, p_va, p_te = _norm_ep_triplet(p_tr, p_va, p_te)

    def make_obs(m_seq: torch.Tensor, p_seq: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        E, T_len, _ = m_seq.shape
        w_ep = torch.randn((E, 1, 8), device=device, generator=gen).expand(E, T_len, 8).contiguous()
        n_seq = sample_mixed_noise((E, T_len, 16), device=device, gen=gen)
        u_seq = torch.cat([m_seq, p_seq, w_ep, n_seq], dim=-1)
        x_seq = mixer(u_seq)
        return x_seq, {"moving": m_seq, "piecewise": p_seq, "wallpaper": w_ep, "noise": n_seq}

    x_tr, t_tr = make_obs(m_tr, p_tr)
    x_va, t_va = make_obs(m_va, p_va)
    x_te, t_te = make_obs(m_te, p_te)
    return EpisodeWorldData(
        x_tr=x_tr, x_va=x_va, x_te=x_te,
        targs_tr=t_tr, targs_va=t_va, targs_te=t_te,
        obs_dim=64, active_frac=af_tr,
    )


def _sample_interleaved_episode_batch(
    x_ep: torch.Tensor,
    *,
    num_eps_per_batch: int = 32,
    frames_per_ep: int = 8,
    step_k: int = 1,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample interleaved (K, B_ep) -> (B,) episode batch providing (x_prev, x_t, x_next, x_far, ep_ids).

    Interleaving by frame-major `(K, B_ep)` ensures:
      - `frames_per_ep` distinct frames per episode for within-episode centering via `ep_ids`,
      - `x_far` from the same episode with `|t_far - t| >= T // 4`,
      - even/odd batch rows (`0::2` vs `1::2`) come from DISJOINT episodes for cross-fold estimators!
    """
    E, T, D = x_ep.shape
    # Sample distinct episodes when E >= num_eps_per_batch
    ep_sel = torch.randperm(E, device=device)[:num_eps_per_batch]  # (B_ep,)
    # Valid t in [1, T - 1 - step_k] so both t-1 and t+step_k exist
    t_mat = torch.randint(1, T - step_k, (frames_per_ep, num_eps_per_batch), device=device)  # (K, B_ep)
    min_off = max(T // 4, 4)
    max_off = max(T - min_off, min_off + 1)
    off = torch.randint(min_off, max_off, (frames_per_ep, num_eps_per_batch), device=device)
    t_far = (t_mat + off) % T

    ep_grid = ep_sel.unsqueeze(0).expand(frames_per_ep, num_eps_per_batch)  # (K, B_ep)
    ep_flat = ep_grid.reshape(-1)
    t_flat = t_mat.reshape(-1)
    tfar_flat = t_far.reshape(-1)

    x_prev = x_ep[ep_flat, t_flat - 1]
    x_t = x_ep[ep_flat, t_flat]
    x_next = x_ep[ep_flat, t_flat + step_k]
    x_far = x_ep[ep_flat, tfar_flat]
    return x_prev, x_t, x_next, x_far, ep_flat


def run_t7_piecewise(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    seed: int = 0,
    steps: int = 1200,
    latent_dim: int = 16,
    data: EpisodeWorldData | None = None,
) -> dict[str, float]:
    """Run Task T7_piecewise (Online JEPA, single default configuration, D=16 bottleneck)."""
    if data is None:
        data = build_piecewise_world_data(device=device, seed=700 + seed)

    set_seed(seed)
    encoder = VectorEncoder(data.obs_dim, latent_dim, hidden_dim=256).to(device)
    predictor = VectorPredictor(latent_dim, action_dim=0, hidden_dim=256).to(device)
    objective = objective_factory().to(device)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    nan_steps = 0
    encoder.train()
    predictor.train()
    objective.train()

    for _ in range(steps):
        x_prev, x_t, x_next, x_far, ep_ids = _sample_interleaved_episode_batch(
            data.x_tr, num_eps_per_batch=32, frames_per_ep=8, step_k=1, device=device
        )
        B = x_t.shape[0]
        z_all = encoder(torch.cat([x_prev, x_t, x_next, x_far], dim=0))
        z_prev, z_t, z_next, z_far = z_all.split(B, dim=0)
        z_pred = predictor(z_t)

        opt.zero_grad(set_to_none=True)
        loss, _ = call_objective(
            objective, z_t, z_next, z_pred, z_prev=z_prev, z_far=z_far, ep_ids=ep_ids
        )
        if not torch.isfinite(loss):
            nan_steps += 1
            sched.step()
            continue
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()

    encoder.eval()
    predictor.eval()
    with torch.no_grad():
        # Subsample every 2nd step across episodes for fast uniform probing
        x_tr_f = data.x_tr[:, 1:-1:2].reshape(-1, data.obs_dim)[:4096]
        x_va_f = data.x_va[:, 1:-1:2].reshape(-1, data.obs_dim)[:1536]
        x_te_f = data.x_te[:, 1:-1:2].reshape(-1, data.obs_dim)[:2048]
        x_te_n = data.x_te[:, 2::2].reshape(-1, data.obs_dim)[:2048]

        z_tr = encoder(x_tr_f)
        z_va = encoder(x_va_f)
        z_te = encoder(x_te_f)
        zn_te = encoder(x_te_n)
        zp_te = predictor(z_te)

    out: dict[str, float] = {}
    for key in ("moving", "piecewise", "wallpaper", "noise"):
        y_tr = data.targs_tr[key][:, 1:-1:2].reshape(-1, data.targs_tr[key].shape[-1])[:4096]
        y_va = data.targs_va[key][:, 1:-1:2].reshape(-1, data.targs_va[key].shape[-1])[:1536]
        y_te = data.targs_te[key][:, 1:-1:2].reshape(-1, data.targs_te[key].shape[-1])[:2048]
        out.update(evaluate_probes(z_tr, y_tr, z_va, y_va, z_te, y_te, prefix=key))

    out["eff_rank"] = effective_rank(z_te)
    out["pred_r2"] = predictor_r2(zn_te, zp_te)
    out["z_std"] = float(z_te.float().std(dim=0).mean().item()) if torch.isfinite(z_te).all() else float("nan")
    out["active_frac"] = data.active_frac
    out["nan_steps"] = float(nan_steps)
    return out


# ---------------------------------------------------------------------------
# 2. Task T4C_ema: Strict EMA Noisy-TV (Minimal 2-frame EMA target encoder)
# ---------------------------------------------------------------------------


def run_t4c_ema(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    seed: int = 0,
    steps: int = 1000,
    batch_size: int = 256,
    latent_dim: int = 64,
    ema_tau: float = 0.99,
    data: Any = None,
) -> dict[str, float]:
    if data is None:
        data = build_noisy_tv_data(device=device, seed=400 + seed)

    set_seed(seed)
    encoder = VectorEncoder(data.obs_dim, latent_dim, hidden_dim=256).to(device)
    target_encoder = copy.deepcopy(encoder)
    for p in target_encoder.parameters():
        p.requires_grad_(False)
    predictor = VectorPredictor(latent_dim, action_dim=0, hidden_dim=256).to(device)
    objective = objective_factory().to(device)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    N = data.train.x_t.shape[0]
    nan_steps = 0
    encoder.train()
    predictor.train()
    objective.train()

    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=device)
        z_t = encoder(data.train.x_t[idx])
        with torch.no_grad():
            z_next = target_encoder(data.train.x_next[idx])
        z_pred = predictor(z_t)

        opt.zero_grad(set_to_none=True)
        loss, _ = call_objective(objective, z_t, z_next, z_pred)
        if not torch.isfinite(loss):
            nan_steps += 1
            sched.step()
            continue
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        opt.step()
        sched.step()
        with torch.no_grad():
            for pt, po in zip(target_encoder.parameters(), encoder.parameters()):
                pt.data.mul_(ema_tau).add_(po.data, alpha=1.0 - ema_tau)

    encoder.eval()
    predictor.eval()
    with torch.no_grad():
        n_probe = min(4096, data.train.x_t.shape[0])
        z_tr = encoder(data.train.x_t[:n_probe])
        z_va = encoder(data.val.x_t)
        z_te = encoder(data.test.x_t)
        zn_te = encoder(data.test.x_next)
        zp_te = predictor(z_te)

    sig_m = evaluate_probes(
        z_tr, data.train.targets["signal"][:n_probe],
        z_va, data.val.targets["signal"],
        z_te, data.test.targets["signal"],
        prefix="ema_sig",
    )
    noi_m = evaluate_probes(
        z_tr, data.train.targets["noise"][:n_probe],
        z_va, data.val.targets["noise"],
        z_te, data.test.targets["noise"],
        prefix="ema_noi",
    )
    return {
        **sig_m,
        **noi_m,
        "ema_sel": sig_m["ema_sig_r2"] - noi_m["ema_noi_r2"],
        "eff_rank": effective_rank(z_te),
        "pred_r2": predictor_r2(zn_te, zp_te),
        "z_std": float(z_te.float().std(dim=0).mean().item()) if torch.isfinite(z_te).all() else float("nan"),
        "nan_steps": float(nan_steps),
    }


# ---------------------------------------------------------------------------
# 3. Real-Physics PushT-Keypoints Suite (EMA + Online + Static-Wallpaper + Noisy-TV)
# ---------------------------------------------------------------------------


def load_or_collect_pusht_kp_raw(cache_path: Path, seed: int = 2026) -> dict[str, dict[str, torch.Tensor]]:
    """Collect (or load cached) real PushTEnv keypoints (20D) + live LED TV (48D) + states (6D) + actions (2D)."""
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    def collect_split(n_ep: int, ep_len: int, split_seed: int) -> dict[str, torch.Tensor]:
        env = PushTEnv(mode="distracted", seed=split_seed, obs_size=64)
        rng = np.random.default_rng(split_seed + 555)
        T1 = ep_len + 1
        kps = np.empty((n_ep, T1, 20), dtype=np.float32)
        tvs = np.empty((n_ep, T1, 48), dtype=np.float32)
        acts = np.empty((n_ep, ep_len, 2), dtype=np.float32)
        states = np.empty((n_ep, T1, 6), dtype=np.float32)

        for ep in range(n_ep):
            info = env.reset(seed=split_seed * 10000 + ep)
            kps[ep, 0] = get_keypoints_20d(env)
            tvs[ep, 0] = get_tv_48d(env)
            states[ep, 0] = info["state"]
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
                a = (
                    rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                    if rng.random() < 0.08
                    else expert_push_action(env, rng, mode="push_random", target_pose=tgt, noise_std=0.10)
                )
                info = env.step(a)
                kps[ep, t + 1] = get_keypoints_20d(env)
                tvs[ep, t + 1] = get_tv_48d(env)
                acts[ep, t] = a
                states[ep, t + 1] = info["state"]
        return {
            "kp": torch.from_numpy(kps),
            "tv": torch.from_numpy(tvs),
            "actions": torch.from_numpy(acts),
            "states": torch.from_numpy(states),
        }

    t0 = time.perf_counter()
    print("  [pusht_kp] Collecting real PushT-Keypoints + Live Noisy-TV dataset (cached once)...")
    payload = {
        "train": collect_split(200, 80, seed),
        "val": collect_split(40, 80, seed + 100),
        "test": collect_split(60, 80, seed + 200),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    print(f"  [pusht_kp] Cached 300 real PushT episodes to {cache_path.name} in {time.perf_counter()-t0:.1f}s")
    return payload


def build_pusht_kp_tensors(
    raw: dict[str, dict[str, torch.Tensor]],
    *,
    with_static: bool,
    device: torch.device,
    seed: int = 0,
) -> dict[str, dict[str, torch.Tensor]]:
    """Build GPU PushT-Keypoints observations: [kp(20), (static(12)), tv(48)] @ Q."""
    d_static = 12 if with_static else 0
    d_obs = 20 + d_static + 48
    Q = torch.from_numpy(make_ortho_matrix(d_obs, seed=77 + seed)).to(device)
    gen = torch.Generator(device=device)
    gen.manual_seed(900 + seed)

    out: dict[str, dict[str, torch.Tensor]] = {}
    for split in ("train", "val", "test"):
        kp = raw[split]["kp"].to(device)
        tv = raw[split]["tv"].to(device)
        E, T1, _ = kp.shape
        parts = [kp]
        static_t: torch.Tensor | None = None
        if with_static:
            static_ep = torch.randn((E, 1, d_static), device=device, generator=gen).expand(E, T1, d_static).contiguous()
            parts.append(static_ep)
            static_t = static_ep
        parts.append(tv)
        obs = torch.cat(parts, dim=-1) @ Q
        d_out: dict[str, torch.Tensor] = {
            "obs": obs,
            "actions": raw[split]["actions"].to(device),
            "states": raw[split]["states"].to(device),
            "tv": tv,
        }
        if static_t is not None:
            d_out["static"] = static_t
        out[split] = d_out
    return out


def run_pusht_kp(
    objective_factory: ObjectiveFactory,
    raw: dict[str, dict[str, torch.Tensor]],
    *,
    use_ema: bool,
    with_static: bool,
    device: torch.device,
    seed: int = 0,
    steps: int = 1500,
    rollout_k: int = 4,
    latent_dim: int | None = None,
    tensors: dict[str, dict[str, torch.Tensor]] | None = None,
) -> dict[str, float]:
    """Train JEPA on real PushT-Keypoints + Live Noisy-TV (+ optional 12D Static Wallpaper)."""
    if tensors is None:
        tensors = build_pusht_kp_tensors(raw, with_static=with_static, device=device, seed=seed)

    D = latent_dim if latent_dim is not None else (32 if with_static else 64)
    F_tr = tensors["train"]["obs"]
    A_tr = tensors["train"]["actions"]
    Fdim = F_tr.shape[-1]

    set_seed(seed)
    encoder = JEPABottleneck(in_dim=Fdim, latent_dim=D).to(device)
    enc_ema = copy.deepcopy(encoder) if use_ema else None
    if enc_ema is not None:
        for p in enc_ema.parameters():
            p.requires_grad_(False)
    predictor = ActionPredictor(latent_dim=D, action_dim=2).to(device)
    null_1 = NullPredictor(latent_dim=D).to(device)
    null_k = NullPredictor(latent_dim=D).to(device)
    objective = objective_factory().to(device)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(objective.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": encoder.parameters(), "lr": 1.2e-3},
            {"params": predictor.parameters(), "lr": 2.4e-3},
            {"params": objective.parameters(), "lr": 1.2e-3},
        ],
        weight_decay=1e-4,
    )
    opt_n = torch.optim.AdamW(list(null_1.parameters()) + list(null_k.parameters()), lr=2.4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    N_ep, T1, _ = F_tr.shape
    num_eps_b, frames_ep = 32, 8  # B = 256 interleaved
    k_offs = torch.arange(1, rollout_k + 1, device=device).unsqueeze(0)
    a_offs = torch.arange(0, rollout_k, device=device).unsqueeze(0)
    nan_steps = 0

    encoder.train()
    predictor.train()
    objective.train()

    for _ in range(steps):
        ep_sel = torch.randperm(N_ep, device=device)[:num_eps_b]
        t_mat = torch.randint(1, T1 - rollout_k, (frames_ep, num_eps_b), device=device)
        off = torch.randint(T1 // 4, T1 - T1 // 4, (frames_ep, num_eps_b), device=device)
        t_far_mat = (t_mat + off) % T1

        ep = ep_sel.unsqueeze(0).expand(frames_ep, num_eps_b).reshape(-1)
        ti = t_mat.reshape(-1)
        t_far = t_far_mat.reshape(-1)
        B = ep.shape[0]

        f_prev = F_tr[ep, ti - 1]
        f0 = F_tr[ep, ti]
        f1 = F_tr[ep, ti + 1]
        fk = F_tr[ep, ti + rollout_k]
        f_far = F_tr[ep, t_far]
        aw = A_tr[ep.unsqueeze(1), ti.unsqueeze(1) + a_offs]

        if use_ema and enc_ema is not None:
            z0 = encoder(f0)
            with torch.no_grad():
                z_tgt = enc_ema(torch.cat([f_prev, f1, fk, f_far], dim=0))
                z_prev, z1, zk, z_far = z_tgt.split(B, dim=0)
        else:
            z_all = encoder(torch.cat([f_prev, f0, f1, fk, f_far], dim=0))
            z_prev, z0, z1, zk, z_far = z_all.split(B, dim=0)

        zp = predictor.rollout(z0, aw)
        zp1, zpk = zp[:, 0], zp[:, -1]

        # Update honest detached null predictors
        zn1 = null_1(z0.detach())
        znk = null_k(z0.detach())
        ln = F.mse_loss(zn1, z1.detach()) + F.mse_loss(znk, zk.detach())
        opt_n.zero_grad(set_to_none=True)
        if torch.isfinite(ln):
            ln.backward()
            opt_n.step()

        l1, _ = call_objective(
            objective, z0, z1, zp1,
            z_prev=z_prev, z_far=z_far, ep_ids=ep, actions=aw[:, 0], z_pred_null=zn1.detach(),
        )
        lk, _ = call_objective(
            objective, z0, zk, zpk,
            z_prev=z_prev, z_far=z_far, ep_ids=ep, actions=aw[:, -1], z_pred_null=znk.detach(),
        )
        loss = 0.5 * l1 + 0.5 * lk

        if not torch.isfinite(loss):
            nan_steps += 1
            if not use_ema:
                sched.step()
            continue

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in params if p.grad is not None):
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            if not use_ema:
                sched.step()
            continue

        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        if not use_ema:
            sched.step()
        if use_ema and enc_ema is not None:
            with torch.no_grad():
                for pe, po in zip(enc_ema.parameters(), encoder.parameters()):
                    pe.data.mul_(0.99).add_(po.data, alpha=0.01)

    encoder.eval()
    predictor.eval()
    with torch.no_grad():
        X_tr = tensors["train"]["obs"][:, ::4].reshape(-1, Fdim)[:4096]
        X_va = tensors["val"]["obs"][:, ::4].reshape(-1, Fdim)
        X_te = tensors["test"]["obs"][:, ::4].reshape(-1, Fdim)
        S_tr = tensors["train"]["states"][:, ::4].reshape(-1, 6)[:4096]
        S_va = tensors["val"]["states"][:, ::4].reshape(-1, 6)
        S_te = tensors["test"]["states"][:, ::4].reshape(-1, 6)
        TV_tr = tensors["train"]["tv"][:, ::4].reshape(-1, 48)[:4096]
        TV_va = tensors["val"]["tv"][:, ::4].reshape(-1, 48)
        TV_te = tensors["test"]["tv"][:, ::4].reshape(-1, 48)

        Z_tr = encoder(X_tr)
        Z_va = encoder(X_va)
        Z_te = encoder(X_te)

        # 4-step rollout R^2 on test set
        F_te_full = tensors["test"]["obs"]
        A_te_full = tensors["test"]["actions"]
        E_te, T1_te, _ = F_te_full.shape
        Z_seq = encoder(F_te_full.reshape(-1, Fdim)).view(E_te, T1_te, D)
        z0_r = Z_seq[:, :-rollout_k].reshape(-1, D)
        zk_r = Z_seq[:, rollout_k:].reshape(-1, D)
        a_wins = torch.stack([A_te_full[:, t : t + rollout_k] for t in range(T1_te - rollout_k)], dim=1).reshape(
            -1, rollout_k, 2
        )
        zk_p = predictor.rollout(z0_r, a_wins)[:, -1]
        roll4 = predictor_r2(zk_r, zk_p)

    pos_m = evaluate_probes(Z_tr, S_tr[:, 2:4], Z_va, S_va[:, 2:4], Z_te, S_te[:, 2:4], prefix="block_pos")
    rot_m = evaluate_probes(Z_tr, S_tr[:, 4:6], Z_va, S_va[:, 4:6], Z_te, S_te[:, 4:6], prefix="block_rot")
    ag_m = evaluate_probes(Z_tr, S_tr[:, 0:2], Z_va, S_va[:, 0:2], Z_te, S_te[:, 0:2], prefix="agent")
    tv_m = evaluate_probes(Z_tr, TV_tr, Z_va, TV_va, Z_te, TV_te, prefix="tv")

    res: dict[str, float] = {
        **pos_m,
        **rot_m,
        **ag_m,
        **tv_m,
        "pose_avg_r2": 0.5 * (pos_m["block_pos_r2"] + rot_m["block_rot_r2"]),
        "rollout4_r2": roll4,
        "eff_rank": effective_rank(Z_te),
        "z_std": float(Z_te.float().std(dim=0).mean().item()) if torch.isfinite(Z_te).all() else float("nan"),
        "nan_steps": float(nan_steps),
    }

    if with_static:
        ST_tr = tensors["train"]["static"][:, ::4].reshape(-1, 12)[:4096]
        ST_va = tensors["val"]["static"][:, ::4].reshape(-1, 12)
        ST_te = tensors["test"]["static"][:, ::4].reshape(-1, 12)
        res.update(evaluate_probes(Z_tr, ST_tr, Z_va, ST_va, Z_te, ST_te, prefix="static"))

    return res


# ---------------------------------------------------------------------------
# 4. Discovery, Aggregation, and Markdown Report
# ---------------------------------------------------------------------------


def discover_v2_proposals(
    proposals_dir: Path,
    only_stems: set[str] | None = None,
) -> dict[str, ObjectiveFactory]:
    found: dict[str, ObjectiveFactory] = {}
    if not proposals_dir.exists():
        return found

    for py_file in sorted(proposals_dir.glob("v2_*.py")):
        if only_stems is not None and py_file.stem not in only_stems:
            continue
        mod_name = f"proposals.{py_file.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, py_file)
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            cands = getattr(mod, "CANDIDATES", None)
            if isinstance(cands, dict):
                for cname, factory in cands.items():
                    key = cname if cname not in found else f"{py_file.stem}:{cname}"
                    found[key] = factory
                    print(f"[discover] Loaded v2 candidate `{key}` from {py_file.name}")
        except Exception as exc:
            print(f"[discover][WARN] Failed loading {py_file.name}: {type(exc).__name__}: {exc}")
    return found


def _agg_seeds(seed_list: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    keys: list[str] = []
    for d in seed_list:
        for k in d:
            if k not in keys:
                keys.append(k)
    agg: dict[str, dict[str, float]] = {}
    for k in keys:
        vals = [float(d[k]) for d in seed_list if k in d and math.isfinite(float(d[k]))]
        if not vals:
            agg[k] = {"mean": float("nan"), "std": float("nan")}
        elif len(vals) == 1:
            agg[k] = {"mean": vals[0], "std": 0.0}
        else:
            agg[k] = {"mean": statistics.mean(vals), "std": statistics.stdev(vals)}
    return agg


def _f(agg: dict[str, dict[str, float]], k: str, d: int = 3, show_std: bool = False) -> str:
    if k not in agg:
        return "-"
    m, s = agg[k]["mean"], agg[k]["std"]
    if not math.isfinite(m):
        return "NaN"
    if show_std and s > 0:
        return f"{m:.{d}f}±{s:.{d}f}"
    return f"{m:.{d}f}"


def _build_v2_markdown(
    results: dict[str, Any],
    methods: list[str],
    tasks: list[str],
    seeds: list[int],
    device_name: str,
    elapsed: float,
) -> str:
    show_std = len(seeds) > 1
    lines = [
        "# PSReg v2 Caveat Benchmark Leaderboard (Single Default Config Everywhere)",
        "",
        f"- **Device**: `{device_name}` | **Seeds**: `{seeds}` | **Wall Time**: `{elapsed:.1f}s`",
        f"- **Rule**: EVERY method runs with **ONE single default hyperparameter set** (ZERO manual `w_dyn` tuning!).",
        "",
        "## Executive Summary (Caveat 1 + Caveat 2 + PushT + Regression)",
        "",
        "| Method | T7 `mov` ↑ | T7 `pw` ↑ | T7 `wall` ↓ | T7 `noi` ↓ | T4C `ema_sig` ↑ | T4C `ema_noi` ↓ | PT-EMA `rot` ↑ | PT-EMA `tv` ↓ | PT-On `rot` ↑ | PT-St `rot` ↑ | PT-St `sta` ↓ | PT-St `tv` ↓ | T1 `sel` ↑ | T3A `rat` ↑ | T6 `D4096 ms` ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in methods:
        r = results[m]
        t7 = r.get("T7_piecewise", {}).get("agg", {})
        t4 = r.get("T4C_ema", {}).get("agg", {})
        pe = r.get("pusht_kp_tv_ema", {}).get("agg", {})
        po = r.get("pusht_kp_tv_online", {}).get("agg", {})
        ps = r.get("pusht_kp_static_tv_online", {}).get("agg", {})
        t1 = r.get("T1_noisy_tv", {}).get("agg", {})
        t3 = r.get("T3A_static", {}).get("agg", {})
        t6 = r.get("T6_scaling", {}).get("agg", {})
        lines.append(
            f"| `{m}` | {_f(t7,'moving_r2')} | {_f(t7,'piecewise_r2')} | {_f(t7,'wallpaper_r2')} | {_f(t7,'noise_r2')} "
            f"| {_f(t4,'ema_sig_r2')} | {_f(t4,'ema_noi_r2')} "
            f"| {_f(pe,'block_rot_r2')} | {_f(pe,'tv_r2')} "
            f"| {_f(po,'block_rot_r2')} "
            f"| {_f(ps,'block_rot_r2')} | {_f(ps,'static_r2')} | {_f(ps,'tv_r2')} "
            f"| {_f(t1,'signal_to_noise_selectivity')} | {_f(t3,'dynamic_vs_static_ratio',2)} | {_f(t6,'D4096_ms',2)} |"
        )
    lines.append("")

    if "T7_piecewise" in tasks:
        lines += [
            "## 1. `T7_piecewise` — Piecewise-Static (20% active / 80% exact Δ=0) vs. Static Wallpaper (Online, D=16)",
            "Targets: `moving >= 0.95`, `piecewise >= 0.90`, `wallpaper <= 0.15`, `noise <= 0.02`.",
            "",
            "| Method | `moving` (lin) ↑ | `piecewise` (lin) ↑ | `wallpaper` (lin) ↓ | `noise` (lin) ↓ | `eff_rank` | `pred_r2` | `nan` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            a = results[m].get("T7_piecewise", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_f(a,'moving_r2',3,show_std)} ({_f(a,'moving_r2_lin')}) "
                f"| {_f(a,'piecewise_r2',3,show_std)} ({_f(a,'piecewise_r2_lin')}) "
                f"| {_f(a,'wallpaper_r2',3,show_std)} ({_f(a,'wallpaper_r2_lin')}) "
                f"| {_f(a,'noise_r2',3,show_std)} ({_f(a,'noise_r2_lin')}) "
                f"| {_f(a,'eff_rank',2)} | {_f(a,'pred_r2')} | {_f(a,'nan_steps',0)} |"
            )
        lines.append("")

    if "T4C_ema" in tasks:
        lines += [
            "## 2. `T4C_ema` — Strict EMA Noisy-TV (8D nonlinear + 32D mixed noise, D=64, tau=0.99)",
            "Targets: `ema_sig >= 0.97`, `ema_noi <= 0.03`.",
            "",
            "| Method | `ema_sig` (lin) ↑ | `ema_noi` (lin) ↓ | `ema_sel` ↑ | `eff_rank` | `z_std` | `pred_r2` | `nan` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            a = results[m].get("T4C_ema", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_f(a,'ema_sig_r2',3,show_std)} ({_f(a,'ema_sig_r2_lin')}) "
                f"| {_f(a,'ema_noi_r2',3,show_std)} ({_f(a,'ema_noi_r2_lin')}) "
                f"| {_f(a,'ema_sel',3,show_std)} | {_f(a,'eff_rank',2)} | {_f(a,'z_std')} "
                f"| {_f(a,'pred_r2')} | {_f(a,'nan_steps',0)} |"
            )
        lines.append("")

    for tname, title in (
        ("pusht_kp_tv_ema", "3A. `pusht_kp_tv_ema` — Real PushT-Keypoints + Live Noisy-TV (EMA, D=64, default kwargs)"),
        ("pusht_kp_tv_online", "3B. `pusht_kp_tv_online` — Real PushT-Keypoints + Live Noisy-TV (Online, D=64, default kwargs)"),
        ("pusht_kp_static_tv_online", "3C. `pusht_kp_static_tv_online` — Real PushT-Keypoints + 12D Static Wallpaper + Live TV (Online, D=32)"),
    ):
        if tname in tasks:
            has_sta = tname == "pusht_kp_static_tv_online"
            lines += [f"## {title}", ""]
            if has_sta:
                lines += [
                    "| Method | `pos` (lin) ↑ | `rot` (lin) ↑ | `agent` ↑ | `static` (lin) ↓ | `tv` (lin) ↓ | `roll4` ↑ | `rank` |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            else:
                lines += [
                    "| Method | `pos` (lin) ↑ | `rot` (lin) ↑ | `agent` ↑ | `tv` (lin) ↓ | `roll4` ↑ | `rank` | `z_std` |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|",
                ]
            for m in methods:
                a = results[m].get(tname, {}).get("agg", {})
                if has_sta:
                    lines.append(
                        f"| `{m}` | {_f(a,'block_pos_r2',3,show_std)} ({_f(a,'block_pos_r2_lin')}) "
                        f"| {_f(a,'block_rot_r2',3,show_std)} ({_f(a,'block_rot_r2_lin')}) "
                        f"| {_f(a,'agent_r2')} "
                        f"| {_f(a,'static_r2',3,show_std)} ({_f(a,'static_r2_lin')}) "
                        f"| {_f(a,'tv_r2',3,show_std)} ({_f(a,'tv_r2_lin')}) "
                        f"| {_f(a,'rollout4_r2')} | {_f(a,'eff_rank',1)} |"
                    )
                else:
                    lines.append(
                        f"| `{m}` | {_f(a,'block_pos_r2',3,show_std)} ({_f(a,'block_pos_r2_lin')}) "
                        f"| {_f(a,'block_rot_r2',3,show_std)} ({_f(a,'block_rot_r2_lin')}) "
                        f"| {_f(a,'agent_r2')} "
                        f"| {_f(a,'tv_r2',3,show_std)} ({_f(a,'tv_r2_lin')}) "
                        f"| {_f(a,'rollout4_r2')} | {_f(a,'eff_rank',1)} | {_f(a,'z_std')} |"
                    )
            lines.append("")

    if any(t in tasks for t in ("T1_noisy_tv", "T3A_static", "T3B_static_act", "T6_scaling")):
        lines += [
            "## 4. Phase 1 Regression & Speed Check (`T1`, `T3A`, `T3B`, `T6 D=4096`)",
            "",
            "| Method | T1 `sig` ↑ | T1 `noi` (lin) ↓ | T1 `sel` ↑ | T3A `dyn` ↑ | T3A `sta` ↓ | T3A `rat` ↑ | T3B `dyn` ↑ | T3B `rat` ↑ | T6 `D64 ms` | T6 `D4096 ms` ↓ | T6 `MB` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in methods:
            r = results[m]
            t1 = r.get("T1_noisy_tv", {}).get("agg", {})
            t3a = r.get("T3A_static", {}).get("agg", {})
            t3b = r.get("T3B_static_act", {}).get("agg", {})
            t6 = r.get("T6_scaling", {}).get("agg", {})
            lines.append(
                f"| `{m}` | {_f(t1,'signal_r2')} | {_f(t1,'noise_r2')} ({_f(t1,'noise_r2_lin')}) | {_f(t1,'signal_to_noise_selectivity')} "
                f"| {_f(t3a,'dynamic_r2')} | {_f(t3a,'static_r2')} | {_f(t3a,'dynamic_vs_static_ratio',2)} "
                f"| {_f(t3b,'dynamic_r2')} | {_f(t3b,'dynamic_vs_static_ratio',2)} "
                f"| {_f(t6,'D64_ms',2)} | {_f(t6,'D4096_ms',2)} | {_f(t6,'D4096_peak_mb',1)} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Run PSReg v2 Caveat GPU Benchmarks.")
    parser.add_argument("--baselines-only", action="store_true", help="Only run PSReg_v1, SIGReg, VICReg.")
    parser.add_argument("--proposals-dir", type=Path, default=ROOT / "proposals")
    parser.add_argument("--proposal-files", type=str, default="", help="Optional comma-separated v2 stems.")
    parser.add_argument("--methods", type=str, default="", help="Optional comma-separated method filter.")
    parser.add_argument("--tasks", type=str, default=",".join(ALL_V2_TASKS))
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    parser.add_argument("--tag", type=str, default="v2_caveat_bench")
    args = parser.parse_args()

    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"=== PSReg v2 Caveat Benchmark | Device: {device_name} ===")

    registry: dict[str, ObjectiveFactory] = {
        "SIGReg": lambda: SIGReg(lambd=0.08, num_slices=256),
        "VICReg": lambda: VICReg(sim_weight=1.0, var_weight=1.0, cov_weight=0.04),
        "PSReg_v1": lambda: PSReg(),  # Strict single default config!
    }
    if not args.baselines_only:
        only_stems = (
            {s.strip() for s in args.proposal_files.split(",") if s.strip()}
            if args.proposal_files.strip()
            else None
        )
        registry.update(discover_v2_proposals(args.proposals_dir, only_stems=only_stems))

    if args.methods.strip():
        req = [m.strip() for m in args.methods.split(",") if m.strip()]
        registry = {k: v for k, v in registry.items() if k in req}

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    for t in tasks:
        if t not in ALL_V2_TASKS:
            raise ValueError(f"Unknown task `{t}`. Choose from {ALL_V2_TASKS}")

    seeds = list(range(args.seeds))

    valid_reg: dict[str, ObjectiveFactory] = {}
    for name, fac in registry.items():
        ok, msg = validate_objective(fac, device=device)
        if ok:
            valid_reg[name] = fac
            print(f"[validate] {name}: PASS")
        else:
            print(f"[validate] {name}: FAIL ({msg}) — skipping!")

    methods = list(valid_reg.keys())
    if not methods:
        print("No valid methods.")
        return

    # Load/cache real PushT keypoints once if any PushT task requested
    pusht_raw: dict[str, dict[str, torch.Tensor]] | None = None
    if any(t.startswith("pusht_") for t in tasks):
        pusht_raw = load_or_collect_pusht_kp_raw(args.out_dir / "_pusht_kp_v2_cache.pt")

    t_global = time.perf_counter()
    results: dict[str, dict[str, Any]] = {m: {} for m in methods}

    for task in tasks:
        print(f"\n--- Running Task: {task} ---")
        if task == "T6_scaling":
            for m in methods:
                t0 = time.perf_counter()
                sc = run_scaling(valid_reg[m], device=device, seed=0)
                results[m][task] = {"seeds": [sc], "agg": _agg_seeds([sc])}
                print(
                    f"  [{task:25s}] {m:20s} | D64={sc['D64_ms']:.2f}ms D4096={sc['D4096_ms']:.2f}ms "
                    f"({sc['D4096_peak_mb']:.1f}MB, nan={sc['D4096_nan_rate']:.2f}) [{time.perf_counter()-t0:.1f}s]"
                )
        else:
            # Build shared per-seed data once for exact fairness
            seed_data: dict[int, Any] = {}
            for s in seeds:
                if task == "T7_piecewise":
                    seed_data[s] = build_piecewise_world_data(device=device, seed=700 + s)
                    if s == 0:
                        print(f"  [T7_piecewise] empirical piecewise active fraction = {seed_data[s].active_frac*100:.1f}%")
                elif task == "T4C_ema":
                    seed_data[s] = build_noisy_tv_data(device=device, seed=400 + s)
                elif task in ("pusht_kp_tv_ema", "pusht_kp_tv_online"):
                    assert pusht_raw is not None
                    seed_data[s] = build_pusht_kp_tensors(pusht_raw, with_static=False, device=device, seed=s)
                elif task == "pusht_kp_static_tv_online":
                    assert pusht_raw is not None
                    seed_data[s] = build_pusht_kp_tensors(pusht_raw, with_static=True, device=device, seed=s)
                elif task == "T1_noisy_tv":
                    seed_data[s] = build_noisy_tv_data(device=device, seed=100 + s)
                elif task == "T3A_static":
                    seed_data[s] = build_static_trap_data(device=device, action_conditioned=False, seed=300 + s)
                elif task == "T3B_static_act":
                    seed_data[s] = build_static_trap_data(device=device, action_conditioned=True, seed=350 + s)

            for m in methods:
                per_seed: list[dict[str, float]] = []
                t0 = time.perf_counter()
                fac = valid_reg[m]
                for s in seeds:
                    if task == "T7_piecewise":
                        res = run_t7_piecewise(fac, device=device, seed=s, data=seed_data[s])
                    elif task == "T4C_ema":
                        res = run_t4c_ema(fac, device=device, seed=s, data=seed_data[s])
                    elif task == "pusht_kp_tv_ema":
                        assert pusht_raw is not None
                        res = run_pusht_kp(fac, pusht_raw, use_ema=True, with_static=False, device=device, seed=s, tensors=seed_data[s])
                    elif task == "pusht_kp_tv_online":
                        assert pusht_raw is not None
                        res = run_pusht_kp(fac, pusht_raw, use_ema=False, with_static=False, device=device, seed=s, tensors=seed_data[s])
                    elif task == "pusht_kp_static_tv_online":
                        assert pusht_raw is not None
                        res = run_pusht_kp(fac, pusht_raw, use_ema=False, with_static=True, device=device, seed=s, tensors=seed_data[s])
                    elif task == "T1_noisy_tv":
                        res = run_noisy_tv(fac, device=device, seed=s, data=seed_data[s])
                    elif task == "T3A_static":
                        res = run_static_trap(fac, device=device, action_conditioned=False, seed=s, data=seed_data[s])
                    elif task == "T3B_static_act":
                        res = run_static_trap(fac, device=device, action_conditioned=True, seed=s, data=seed_data[s])
                    else:
                        raise RuntimeError(task)
                    per_seed.append(res)

                agg = _agg_seeds(per_seed)
                results[m][task] = {"seeds": per_seed, "agg": agg}
                dt = time.perf_counter() - t0

                if task == "T7_piecewise":
                    msg = (
                        f"mov={agg['moving_r2']['mean']:.3f} pw={agg['piecewise_r2']['mean']:.3f} "
                        f"wall={agg['wallpaper_r2']['mean']:.3f} noi={agg['noise_r2']['mean']:.3f} "
                        f"rk={agg['eff_rank']['mean']:.1f}"
                    )
                elif task == "T4C_ema":
                    msg = (
                        f"ema_sig={agg['ema_sig_r2']['mean']:.3f} ema_noi={agg['ema_noi_r2']['mean']:.3f} "
                        f"(lin={agg['ema_noi_r2_lin']['mean']:.3f}) rk={agg['eff_rank']['mean']:.1f}"
                    )
                elif task.startswith("pusht_"):
                    sta_s = f" sta={agg['static_r2']['mean']:.3f}" if "static_r2" in agg else ""
                    msg = (
                        f"pos={agg['block_pos_r2']['mean']:.3f} rot={agg['block_rot_r2']['mean']:.3f} "
                        f"(lin={agg['block_rot_r2_lin']['mean']:.3f}) tv={agg['tv_r2']['mean']:.3f}{sta_s} "
                        f"roll4={agg['rollout4_r2']['mean']:.3f}"
                    )
                elif task == "T1_noisy_tv":
                    msg = (
                        f"sig={agg['signal_r2']['mean']:.3f} noi={agg['noise_r2']['mean']:.3f} "
                        f"sel={agg['signal_to_noise_selectivity']['mean']:.3f}"
                    )
                else:
                    msg = (
                        f"dyn={agg['dynamic_r2']['mean']:.3f} sta={agg['static_r2']['mean']:.3f} "
                        f"rat={agg['dynamic_vs_static_ratio']['mean']:.2f}"
                    )
                print(f"  [{task:25s}] {m:20s} | {msg} [{dt:.1f}s]")

        # Save incremental checkpoint after each task
        args.out_dir.mkdir(parents=True, exist_ok=True)
        elapsed_now = time.perf_counter() - t_global
        done_tasks = tasks[: tasks.index(task) + 1]
        payload = {
            "meta": {
                "device": device_name,
                "seeds": seeds,
                "tasks": done_tasks,
                "methods": methods,
                "elapsed_sec": elapsed_now,
            },
            "results": results,
        }
        (args.out_dir / f"{args.tag}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (args.out_dir / f"{args.tag}.md").write_text(
            _build_v2_markdown(results, methods, done_tasks, seeds, device_name, elapsed_now),
            encoding="utf-8",
        )

    print(f"\n=== Saved v2 caveat benchmark results to {args.out_dir / (args.tag + '.md')} ({time.perf_counter()-t_global:.1f}s) ===")


if __name__ == "__main__":
    main()
