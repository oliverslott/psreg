"""The 6 GPU-accelerated adversarial stress-test benchmarks for JEPA regularizers.

Tasks:
  1. `noisy_tv`        : Noisy-TV Nonlinear World (8D coupled oscillators + 32D mixed noise)
  2. `rank1_trap`      : Rank-1 / Easy-Clock Collapse Trap (2D 100%-pred clock + 8D hard + 24D noise)
  3. `static_trap`     : Static-Identity / Copy-Paste Shortcut Trap (action-free, minimal interface)
     `static_trap_act` : Static-Identity / Copy-Paste Shortcut Trap (action-conditioned, full interface)
  4. `collapse_scale`  : Early-Collapse Escape (A) + Scale-Cheating Stability (B) + EMA Compatibility (C)
  5. `visual_world`    : GPU-rendered 32x32x3 Moving Balls + Static Wallpaper + RGB TV Static (ConvNet)
  6. `scaling`         : High-Dim Scaling & Numerical Stability (B=128, D in {64, 256, 1024, 4096})

All tasks train in symmetric online JEPA mode (NO EMA target encoder) by default,
except Task 4 Subtest C which explicitly verifies stop_grad / EMA compatibility.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interface import ObjectiveFactory
from .metrics import (
    effective_rank,
    evaluate_probes,
    fit_ridge_probe,
    predictor_r2,
    signal_effective_rank,
)


# ---------------------------------------------------------------------------
# Reproducibility & synthetic dynamical world primitives (pure GPU PyTorch)
# ---------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _oscillator_rhs(s: torch.Tensor, actions: torch.Tensor | None = None) -> torch.Tensor:
    """RHS of 4 coupled nonlinear Van der Pol-Duffing oscillators (s: (..., 8))."""
    q = s[..., 0::2]  # (..., 4)
    p = s[..., 1::2]  # (..., 4)
    omega = torch.tensor([0.45, 0.65, 0.85, 1.10], device=s.device, dtype=s.dtype)
    q_next = torch.roll(q, shifts=-1, dims=-1)
    q_prev = torch.roll(q, shifts=1, dims=-1)

    dq = p
    dp = (
        -(omega.pow(2)) * q
        - 0.30 * q.pow(3)
        + 0.50 * (1.0 - q.pow(2)) * p
        + 0.25 * torch.tanh(q_next)
        - 0.15 * torch.tanh(q_prev)
    )
    if actions is not None:
        dp = dp + 0.85 * actions

    out = torch.empty_like(s)
    out[..., 0::2] = dq
    out[..., 1::2] = dp
    return out


@torch.no_grad()
def simulate_coupled_oscillators(
    num_episodes: int,
    steps: int,
    *,
    dt: float = 0.45,
    substeps: int = 5,
    process_noise: float = 0.03,
    action_dim: int = 0,
    burn_in: int = 40,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Simulate (E, T, 8) coupled nonlinear oscillators and optional (E, T, A) actions."""
    h = dt / substeps
    s = torch.randn((num_episodes, 8), device=device, generator=gen) * 1.2

    def rk4_step(state: torch.Tensor, act: torch.Tensor | None) -> torch.Tensor:
        cur = state
        for _ in range(substeps):
            k1 = _oscillator_rhs(cur, act)
            k2 = _oscillator_rhs(cur + 0.5 * h * k1, act)
            k3 = _oscillator_rhs(cur + 0.5 * h * k2, act)
            k4 = _oscillator_rhs(cur + h * k3, act)
            cur = cur + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if process_noise > 0.0:
            cur = cur + process_noise * torch.randn(cur.shape, device=device, generator=gen)
        # Soft bounding safeguard well outside natural attractor (~[-2.5, 2.5])
        return 5.0 * torch.tanh(cur / 5.0)

    for _ in range(burn_in):
        act_b = (
            torch.randn((num_episodes, action_dim), device=device, generator=gen)
            if action_dim > 0
            else None
        )
        s = rk4_step(s, act_b)

    traj = torch.empty((num_episodes, steps, 8), device=device)
    acts = torch.empty((num_episodes, steps, action_dim), device=device) if action_dim > 0 else None
    for t in range(steps):
        traj[:, t] = s
        act_t = (
            torch.randn((num_episodes, action_dim), device=device, generator=gen)
            if action_dim > 0
            else None
        )
        if acts is not None and act_t is not None:
            acts[:, t] = act_t
        s = rk4_step(s, act_t)

    return traj, acts


@torch.no_grad()
def sample_mixed_noise(
    shape: tuple[int, ...],
    device: torch.device,
    gen: torch.Generator,
) -> torch.Tensor:
    """Sample unit-variance, zero-mean i.i.d. noise mixing Gaussian, Uniform, and Laplace."""
    d_n = shape[-1]
    d1 = d_n // 3
    d2 = d_n // 3
    d3 = d_n - d1 - d2

    parts: list[torch.Tensor] = []
    if d1 > 0:
        parts.append(torch.randn((*shape[:-1], d1), device=device, generator=gen))
    if d2 > 0:
        u = torch.rand((*shape[:-1], d2), device=device, generator=gen)
        parts.append((2.0 * u - 1.0) * math.sqrt(3.0))
    if d3 > 0:
        # Inverse-CDF Laplace(0, b = 1/sqrt(2)) -> variance = 2*b^2 = 1.0
        u = torch.rand((*shape[:-1], d3), device=device, generator=gen).clamp(1e-6, 1.0 - 1e-6) - 0.5
        lap = -torch.sign(u) * torch.log1p(-2.0 * u.abs()) / math.sqrt(2.0)
        parts.append(lap)
    return torch.cat(parts, dim=-1)


class NonlinearMixer:
    """Fixed smooth, globally well-conditioned nonlinear mixing map R^{d_in} -> R^{d_obs}."""

    def __init__(self, d_in: int, d_obs: int, device: torch.device, seed: int) -> None:
        gen = torch.Generator(device=device)
        gen.manual_seed(seed)

        def rand_orth(n: int) -> torch.Tensor:
            a = torch.randn((n, n), device=device, generator=gen)
            q, r = torch.linalg.qr(a)
            return q * torch.sign(torch.diag(r)).unsqueeze(0)

        self.Q1 = rand_orth(d_in)
        self.W1 = rand_orth(d_in)
        self.Q2 = rand_orth(d_in)
        self.W2 = rand_orth(d_in)

        a_big = torch.randn((d_obs, d_in), device=device, generator=gen)
        q_big, _ = torch.linalg.qr(a_big, mode="reduced")  # (d_obs, d_in), Q^T Q = I
        self.P = q_big.T.contiguous()  # (d_in, d_obs), P P^T = I

    @torch.no_grad()
    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        h1 = u @ self.Q1 + 0.55 * torch.tanh(u @ self.W1)
        h2 = h1 @ self.Q2 + 0.45 * torch.tanh(h1 @ self.W2)
        return h2 @ self.P


# ---------------------------------------------------------------------------
# Encoders & Predictors
# ---------------------------------------------------------------------------


class VectorEncoder(nn.Module):
    """3-layer MLP encoder with hidden LayerNorm and NO output LayerNorm."""

    def __init__(self, in_dim: int, latent_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


class VectorPredictor(nn.Module):
    """2-layer MLP predictor P(z_t) or P(z_t, a_t)."""

    def __init__(self, latent_dim: int, action_dim: int = 0, hidden_dim: int = 256) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z_t: torch.Tensor, actions: torch.Tensor | None = None) -> torch.Tensor:
        if self.action_dim > 0 and actions is not None:
            inp = torch.cat([z_t, actions], dim=-1)
        else:
            inp = z_t
        return self.net(inp)


class ConvEncoder(nn.Module):
    """Lightweight GroupNorm ConvNet for 32x32x3 visual frames (NO BatchNorm, NO output LN)."""

    def __init__(self, latent_dim: int = 32) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),   # 16x16
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), # 4x4
            nn.GroupNorm(8, 128),
            nn.SiLU(),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
        )
        self.head = nn.Linear(256, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.fc(self.conv(x)))


# ---------------------------------------------------------------------------
# Generic vector-world dataset container & training engine
# ---------------------------------------------------------------------------


@dataclass
class VectorSplit:
    x_prev: torch.Tensor | None   # (N, d_obs)
    x_t: torch.Tensor             # (N, d_obs)
    x_next: torch.Tensor          # (N, d_obs)
    actions: torch.Tensor | None  # (N, d_act)
    targets: dict[str, torch.Tensor]  # each (N, d_k)


@dataclass
class VectorWorldData:
    train: VectorSplit
    val: VectorSplit
    test: VectorSplit
    obs_dim: int
    action_dim: int


def _normalize_by_train(
    tr: torch.Tensor, va: torch.Tensor, te: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = tr.reshape(-1, tr.shape[-1]).mean(dim=0)
    std = tr.reshape(-1, tr.shape[-1]).std(dim=0).clamp_min(1e-6)
    return (tr - mean) / std, (va - mean) / std, (te - mean) / std


def _flatten_episodes(
    x_seq: torch.Tensor,
    targets_seq: dict[str, torch.Tensor],
    actions_seq: torch.Tensor | None = None,
    include_prev: bool = False,
) -> VectorSplit:
    """Convert (E, T, ...) episode tensors into aligned transition batches."""
    if include_prev:
        # t runs from 1 .. T-2 so t-1 and t+1 both exist
        x_prev = x_seq[:, :-2].reshape(-1, x_seq.shape[-1]).contiguous()
        x_t = x_seq[:, 1:-1].reshape(-1, x_seq.shape[-1]).contiguous()
        x_next = x_seq[:, 2:].reshape(-1, x_seq.shape[-1]).contiguous()
        act = actions_seq[:, 1:-1].reshape(-1, actions_seq.shape[-1]).contiguous() if actions_seq is not None else None
        targs = {k: v[:, 1:-1].reshape(-1, v.shape[-1]).contiguous() for k, v in targets_seq.items()}
    else:
        x_prev = None
        x_t = x_seq[:, :-1].reshape(-1, x_seq.shape[-1]).contiguous()
        x_next = x_seq[:, 1:].reshape(-1, x_seq.shape[-1]).contiguous()
        act = actions_seq[:, :-1].reshape(-1, actions_seq.shape[-1]).contiguous() if actions_seq is not None else None
        targs = {k: v[:, :-1].reshape(-1, v.shape[-1]).contiguous() for k, v in targets_seq.items()}
    return VectorSplit(x_prev=x_prev, x_t=x_t, x_next=x_next, actions=act, targets=targs)


def _train_vector_jepa(
    data: VectorWorldData,
    objective_factory: ObjectiveFactory,
    *,
    latent_dim: int,
    steps: int,
    batch_size: int,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    init_head_scale: float = 1.0,
    use_ema: bool = False,
    ema_tau: float = 0.99,
    pass_prev: bool = False,
    pass_actions: bool = False,
    seed: int = 0,
    device: torch.device,
) -> tuple[nn.Module, nn.Module, dict[str, float]]:
    """Train encoder + predictor with a BaseJEPAObjective on a VectorWorldData."""
    set_seed(seed)
    encoder = VectorEncoder(data.obs_dim, latent_dim).to(device)
    if init_head_scale != 1.0:
        with torch.no_grad():
            encoder.head.weight.mul_(init_head_scale)
            encoder.head.bias.mul_(init_head_scale)

    act_dim = data.action_dim if pass_actions else 0
    predictor = VectorPredictor(latent_dim, action_dim=act_dim).to(device)
    objective = objective_factory().to(device)

    target_encoder: nn.Module | None = None
    if use_ema:
        target_encoder = copy.deepcopy(encoder)
        for p in target_encoder.parameters():
            p.requires_grad_(False)

    # Honest auxiliary action-free predictor for z_pred_null when actions are used
    null_predictor: nn.Module | None = None
    null_opt: torch.optim.Optimizer | None = None
    if pass_actions and act_dim > 0:
        null_predictor = VectorPredictor(latent_dim, action_dim=0).to(device)
        null_opt = torch.optim.AdamW(null_predictor.parameters(), lr=lr, weight_decay=1e-4)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    N = data.train.x_t.shape[0]
    nan_steps = 0
    initial_norm = 0.0
    initial_grad_norm = 0.0
    norm_mid = 0.0
    norm_final = 0.0
    max_norm = 0.0
    mid_step = steps // 2

    encoder.train()
    predictor.train()
    objective.train()

    for step in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=device)
        x_t = data.train.x_t[idx]
        x_next = data.train.x_next[idx]
        x_prev = data.train.x_prev[idx] if (pass_prev and data.train.x_prev is not None) else None
        actions = data.train.actions[idx] if (pass_actions and data.train.actions is not None) else None

        z_t = encoder(x_t)
        if use_ema and target_encoder is not None:
            with torch.no_grad():
                z_next = target_encoder(x_next)
        else:
            z_next = encoder(x_next)

        z_prev = encoder(x_prev) if x_prev is not None else None
        z_pred = predictor(z_t, actions)

        # Update honest null-action predictor (never receives gradients from objective!)
        z_pred_null: torch.Tensor | None = None
        if null_predictor is not None and null_opt is not None:
            null_opt.zero_grad(set_to_none=True)
            z_pn_train = null_predictor(z_t.detach())
            null_loss = F.mse_loss(z_pn_train, z_next.detach())
            if torch.isfinite(null_loss):
                null_loss.backward()
                null_opt.step()
            z_pred_null = z_pn_train.detach()

        opt.zero_grad(set_to_none=True)
        loss, _ = objective(
            z_t,
            z_next,
            z_pred,
            z_prev=z_prev,
            actions=actions,
            z_pred_null=z_pred_null,
        )

        # Track norm trajectory
        with torch.no_grad():
            cur_norm = float(z_t.norm(dim=-1).mean().item()) if torch.isfinite(z_t).all() else float("nan")
            if math.isfinite(cur_norm):
                if step == 0:
                    initial_norm = cur_norm
                if step == mid_step:
                    norm_mid = cur_norm
                if step == steps - 1:
                    norm_final = cur_norm
                if cur_norm > max_norm:
                    max_norm = cur_norm

        if not torch.isfinite(loss):
            nan_steps += 1
            sched.step()
            continue

        loss.backward()

        # Compute gradient norm on step 0 and check finiteness
        grad_sq = 0.0
        grads_finite = True
        for p in params:
            if p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    grads_finite = False
                    break
                if step == 0:
                    grad_sq += float(p.grad.detach().pow(2).sum().item())

        if step == 0:
            initial_grad_norm = math.sqrt(grad_sq) if grads_finite else float("nan")

        if not grads_finite:
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        opt.step()
        sched.step()

        if use_ema and target_encoder is not None:
            with torch.no_grad():
                for p_t, p_o in zip(target_encoder.parameters(), encoder.parameters()):
                    p_t.data.mul_(ema_tau).add_(p_o.data, alpha=1.0 - ema_tau)

    # Final norm measurement in eval mode
    encoder.eval()
    predictor.eval()
    with torch.no_grad():
        z_eval_sample = encoder(data.val.x_t[:256])
        if torch.isfinite(z_eval_sample).all():
            norm_final = float(z_eval_sample.norm(dim=-1).mean().item())
            max_norm = max(max_norm, norm_final)

    stats = {
        "nan_steps": float(nan_steps),
        "initial_norm": initial_norm,
        "initial_grad_norm": initial_grad_norm,
        "norm_mid": norm_mid,
        "norm_final": norm_final,
        "max_norm": max_norm,
        "norm_ratio": norm_final / max(norm_mid, 1e-8) if math.isfinite(norm_final) and math.isfinite(norm_mid) else float("nan"),
    }
    return encoder, predictor, stats


@torch.no_grad()
def _encode_split(
    encoder: nn.Module,
    predictor: nn.Module,
    split: VectorSplit,
    pass_actions: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    z_t = encoder(split.x_t)
    z_next = encoder(split.x_next)
    act = split.actions if pass_actions else None
    z_pred = predictor(z_t, act)
    return z_t, z_next, z_pred


# ---------------------------------------------------------------------------
# Task 1: Noisy-TV Nonlinear World (`noisy_tv`)
# ---------------------------------------------------------------------------


def build_noisy_tv_data(device: torch.device, seed: int = 100) -> VectorWorldData:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    mixer = NonlinearMixer(d_in=40, d_obs=64, device=device, seed=seed + 17)

    # Disjoint episodes for train / val / test
    s_tr, _ = simulate_coupled_oscillators(256, 33, process_noise=0.03, device=device, gen=gen)
    s_va, _ = simulate_coupled_oscillators(64, 17, process_noise=0.03, device=device, gen=gen)
    s_te, _ = simulate_coupled_oscillators(128, 17, process_noise=0.03, device=device, gen=gen)
    s_tr, s_va, s_te = _normalize_by_train(s_tr, s_va, s_te)

    def make_split(s_seq: torch.Tensor) -> VectorSplit:
        n_seq = sample_mixed_noise((*s_seq.shape[:-1], 32), device=device, gen=gen)
        u_seq = torch.cat([s_seq, n_seq], dim=-1)
        x_seq = mixer(u_seq)
        return _flatten_episodes(x_seq, {"signal": s_seq, "noise": n_seq}, include_prev=False)

    return VectorWorldData(
        train=make_split(s_tr),
        val=make_split(s_va),
        test=make_split(s_te),
        obs_dim=64,
        action_dim=0,
    )


def run_noisy_tv(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    seed: int = 0,
    steps: int = 1000,
    batch_size: int = 256,
    latent_dim: int = 64,
    data: VectorWorldData | None = None,
) -> dict[str, float]:
    if data is None:
        data = build_noisy_tv_data(device=device, seed=100 + seed)

    encoder, predictor, stats = _train_vector_jepa(
        data,
        objective_factory,
        latent_dim=latent_dim,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )

    z_tr, _, _ = _encode_split(encoder, predictor, data.train)
    z_va, _, _ = _encode_split(encoder, predictor, data.val)
    z_te, zn_te, zp_te = _encode_split(encoder, predictor, data.test)

    # Cap train probe sample count for fast uniform probing
    n_probe = min(4096, z_tr.shape[0])
    sig_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["signal"][:n_probe],
        z_va, data.val.targets["signal"],
        z_te, data.test.targets["signal"],
        prefix="signal",
    )
    noi_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["noise"][:n_probe],
        z_va, data.val.targets["noise"],
        z_te, data.test.targets["noise"],
        prefix="noise",
    )

    res: dict[str, float] = {
        **sig_m,
        **noi_m,
        "signal_to_noise_selectivity": sig_m["signal_r2"] - noi_m["noise_r2"],
        "signal_to_noise_selectivity_lin": sig_m["signal_r2_lin"] - noi_m["noise_r2_lin"],
        "eff_rank": effective_rank(z_te),
        "z_std": float(z_te.float().std(dim=0).mean().item()) if torch.isfinite(z_te).all() else float("nan"),
        "pred_r2": predictor_r2(zn_te, zp_te),
        "nan_steps": stats["nan_steps"],
    }
    return res


# ---------------------------------------------------------------------------
# Task 2: Rank-1 / Easy-Clock Collapse Trap (`rank1_trap`)
# ---------------------------------------------------------------------------


def build_rank1_trap_data(device: torch.device, seed: int = 200) -> VectorWorldData:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    mixer = NonlinearMixer(d_in=34, d_obs=64, device=device, seed=seed + 19)

    s_tr, _ = simulate_coupled_oscillators(256, 33, process_noise=0.16, device=device, gen=gen)
    s_va, _ = simulate_coupled_oscillators(64, 17, process_noise=0.16, device=device, gen=gen)
    s_te, _ = simulate_coupled_oscillators(128, 17, process_noise=0.16, device=device, gen=gen)
    s_tr, s_va, s_te = _normalize_by_train(s_tr, s_va, s_te)

    def make_split(s_seq: torch.Tensor) -> VectorSplit:
        E, T, _ = s_seq.shape
        # 100%-predictable harmonic clock (cos theta_t, sin theta_t) with zero noise
        theta0 = torch.rand((E, 1), device=device, generator=gen) * (2.0 * math.pi)
        t_grid = torch.arange(T, device=device, dtype=torch.float32).unsqueeze(0)
        theta = theta0 + 0.25 * t_grid
        # Scale by sqrt(2) so each coordinate has exact unit variance 1.0
        clock = torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1) * math.sqrt(2.0)

        n_seq = sample_mixed_noise((E, T, 24), device=device, gen=gen)
        u_seq = torch.cat([clock, s_seq, n_seq], dim=-1)
        x_seq = mixer(u_seq)
        return _flatten_episodes(
            x_seq,
            {"easy_clock": clock, "hard_signal": s_seq, "noise": n_seq},
            include_prev=False,
        )

    return VectorWorldData(
        train=make_split(s_tr),
        val=make_split(s_va),
        test=make_split(s_te),
        obs_dim=64,
        action_dim=0,
    )


def run_rank1_trap(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    seed: int = 0,
    steps: int = 1000,
    batch_size: int = 256,
    latent_dim: int = 32,
    data: VectorWorldData | None = None,
) -> dict[str, float]:
    if data is None:
        data = build_rank1_trap_data(device=device, seed=200 + seed)

    encoder, predictor, stats = _train_vector_jepa(
        data,
        objective_factory,
        latent_dim=latent_dim,
        steps=steps,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )

    z_tr, _, _ = _encode_split(encoder, predictor, data.train)
    z_va, _, _ = _encode_split(encoder, predictor, data.val)
    z_te, zn_te, zp_te = _encode_split(encoder, predictor, data.test)

    n_probe = min(4096, z_tr.shape[0])
    hard_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["hard_signal"][:n_probe],
        z_va, data.val.targets["hard_signal"],
        z_te, data.test.targets["hard_signal"],
        prefix="hard_signal",
    )
    clock_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["easy_clock"][:n_probe],
        z_va, data.val.targets["easy_clock"],
        z_te, data.test.targets["easy_clock"],
        prefix="easy_clock",
    )
    noi_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["noise"][:n_probe],
        z_va, data.val.targets["noise"],
        z_te, data.test.targets["noise"],
        prefix="noise",
    )
    sig_eff_rank, rec_dims = signal_effective_rank(
        z_tr[:n_probe], data.train.targets["hard_signal"][:n_probe],
        z_va, data.val.targets["hard_signal"],
        z_te, data.test.targets["hard_signal"],
    )

    return {
        **hard_m,
        **clock_m,
        **noi_m,
        "signal_eff_rank": sig_eff_rank,
        "recovered_hard_dims": rec_dims,
        "eff_rank": effective_rank(z_te),
        "z_std": float(z_te.float().std(dim=0).mean().item()) if torch.isfinite(z_te).all() else float("nan"),
        "pred_r2": predictor_r2(zn_te, zp_te),
        "nan_steps": stats["nan_steps"],
    }


# ---------------------------------------------------------------------------
# Task 3: Static-Identity / Copy-Paste Shortcut Trap (`static_trap` & `static_trap_act`)
# ---------------------------------------------------------------------------


def build_static_trap_data(
    device: torch.device,
    *,
    action_conditioned: bool = False,
    seed: int = 300,
) -> VectorWorldData:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    mixer = NonlinearMixer(d_in=32, d_obs=64, device=device, seed=seed + 23)

    act_dim = 4 if action_conditioned else 0
    proc_noise = 0.08 if action_conditioned else 0.12
    # Need T+1 extra step when include_prev=True for action-conditioned mode
    t_tr = 34 if action_conditioned else 33
    t_ev = 18 if action_conditioned else 17

    s_tr, a_tr = simulate_coupled_oscillators(256, t_tr, process_noise=proc_noise, action_dim=act_dim, device=device, gen=gen)
    s_va, a_va = simulate_coupled_oscillators(64, t_ev, process_noise=proc_noise, action_dim=act_dim, device=device, gen=gen)
    s_te, a_te = simulate_coupled_oscillators(128, t_ev, process_noise=proc_noise, action_dim=act_dim, device=device, gen=gen)
    s_tr, s_va, s_te = _normalize_by_train(s_tr, s_va, s_te)

    def make_split(s_seq: torch.Tensor, a_seq: torch.Tensor | None) -> VectorSplit:
        E, T, _ = s_seq.shape
        # 8D episode-constant static ID c ~ N(0, I_8)
        c_ep = torch.randn((E, 1, 8), device=device, generator=gen).expand(E, T, 8).contiguous()
        n_seq = sample_mixed_noise((E, T, 16), device=device, gen=gen)
        u_seq = torch.cat([c_ep, s_seq, n_seq], dim=-1)
        x_seq = mixer(u_seq)
        return _flatten_episodes(
            x_seq,
            {"dynamic": s_seq, "static": c_ep, "noise": n_seq},
            actions_seq=a_seq,
            include_prev=action_conditioned,
        )

    return VectorWorldData(
        train=make_split(s_tr, a_tr),
        val=make_split(s_va, a_va),
        test=make_split(s_te, a_te),
        obs_dim=64,
        action_dim=act_dim,
    )


def run_static_trap(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    action_conditioned: bool = False,
    seed: int = 0,
    steps: int = 1000,
    batch_size: int = 256,
    latent_dim: int = 12,  # Deliberate capacity pressure: d_dyn(8) < D(12) < d_dyn + d_static(16)
    data: VectorWorldData | None = None,
) -> dict[str, float]:
    if data is None:
        data = build_static_trap_data(
            device=device,
            action_conditioned=action_conditioned,
            seed=(350 if action_conditioned else 300) + seed,
        )

    encoder, predictor, stats = _train_vector_jepa(
        data,
        objective_factory,
        latent_dim=latent_dim,
        steps=steps,
        batch_size=batch_size,
        pass_prev=action_conditioned,
        pass_actions=action_conditioned,
        seed=seed,
        device=device,
    )

    z_tr, _, _ = _encode_split(encoder, predictor, data.train, pass_actions=action_conditioned)
    z_va, _, _ = _encode_split(encoder, predictor, data.val, pass_actions=action_conditioned)
    z_te, zn_te, zp_te = _encode_split(encoder, predictor, data.test, pass_actions=action_conditioned)

    n_probe = min(4096, z_tr.shape[0])
    dyn_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["dynamic"][:n_probe],
        z_va, data.val.targets["dynamic"],
        z_te, data.test.targets["dynamic"],
        prefix="dynamic",
    )
    sta_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["static"][:n_probe],
        z_va, data.val.targets["static"],
        z_te, data.test.targets["static"],
        prefix="static",
    )
    noi_m = evaluate_probes(
        z_tr[:n_probe], data.train.targets["noise"][:n_probe],
        z_va, data.val.targets["noise"],
        z_te, data.test.targets["noise"],
        prefix="noise",
    )

    return {
        **dyn_m,
        **sta_m,
        **noi_m,
        "dynamic_vs_static_ratio": dyn_m["dynamic_r2"] / (max(0.0, sta_m["static_r2"]) + 0.05),
        "dynamic_minus_static": dyn_m["dynamic_r2"] - sta_m["static_r2"],
        "eff_rank": effective_rank(z_te),
        "z_std": float(z_te.float().std(dim=0).mean().item()) if torch.isfinite(z_te).all() else float("nan"),
        "pred_r2": predictor_r2(zn_te, zp_te),
        "nan_steps": stats["nan_steps"],
    }


# ---------------------------------------------------------------------------
# Task 4: Early-Collapse Escape, Scale Stability & EMA Compatibility (`collapse_scale`)
# ---------------------------------------------------------------------------


def run_collapse_scale(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    seed: int = 0,
    latent_dim: int = 64,
    data: VectorWorldData | None = None,
) -> dict[str, float]:
    if data is None:
        data = build_noisy_tv_data(device=device, seed=400 + seed)

    # Subtest A: Near-collapse initialization (encoder final head scaled by 1e-4)
    enc_a, pred_a, stats_a = _train_vector_jepa(
        data,
        objective_factory,
        latent_dim=latent_dim,
        steps=1000,
        batch_size=256,
        init_head_scale=1e-4,
        seed=seed,
        device=device,
    )
    z_tr_a, _, _ = _encode_split(enc_a, pred_a, data.train)
    z_va_a, _, _ = _encode_split(enc_a, pred_a, data.val)
    z_te_a, _, _ = _encode_split(enc_a, pred_a, data.test)
    n_probe = min(4096, z_tr_a.shape[0])
    sig_a = evaluate_probes(
        z_tr_a[:n_probe], data.train.targets["signal"][:n_probe],
        z_va_a, data.val.targets["signal"],
        z_te_a, data.test.targets["signal"],
        prefix="escape_signal",
    )
    noi_a = evaluate_probes(
        z_tr_a[:n_probe], data.train.targets["noise"][:n_probe],
        z_va_a, data.val.targets["noise"],
        z_te_a, data.test.targets["noise"],
        prefix="escape_noise",
    )

    # Subtest B: Scale-cheating test (1500 steps, NO weight decay, NO output LayerNorm)
    enc_b, pred_b, stats_b = _train_vector_jepa(
        data,
        objective_factory,
        latent_dim=latent_dim,
        steps=1500,
        batch_size=256,
        weight_decay=0.0,
        seed=seed + 1,
        device=device,
    )
    z_tr_b, _, _ = _encode_split(enc_b, pred_b, data.train)
    z_va_b, _, _ = _encode_split(enc_b, pred_b, data.val)
    z_te_b, _, _ = _encode_split(enc_b, pred_b, data.test)
    sig_b = evaluate_probes(
        z_tr_b[:n_probe], data.train.targets["signal"][:n_probe],
        z_va_b, data.val.targets["signal"],
        z_te_b, data.test.targets["signal"],
        prefix="scale_signal",
    )
    noi_b = evaluate_probes(
        z_tr_b[:n_probe], data.train.targets["noise"][:n_probe],
        z_va_b, data.val.targets["noise"],
        z_te_b, data.test.targets["noise"],
        prefix="scale_noise",
    )

    # Subtest C: Stop-grad / EMA target encoder compatibility check
    enc_c, pred_c, stats_c = _train_vector_jepa(
        data,
        objective_factory,
        latent_dim=latent_dim,
        steps=800,
        batch_size=256,
        use_ema=True,
        ema_tau=0.99,
        seed=seed + 2,
        device=device,
    )
    z_tr_c, _, _ = _encode_split(enc_c, pred_c, data.train)
    z_va_c, _, _ = _encode_split(enc_c, pred_c, data.val)
    z_te_c, _, _ = _encode_split(enc_c, pred_c, data.test)
    sig_c = evaluate_probes(
        z_tr_c[:n_probe], data.train.targets["signal"][:n_probe],
        z_va_c, data.val.targets["signal"],
        z_te_c, data.test.targets["signal"],
        prefix="ema_signal",
    )
    noi_c = evaluate_probes(
        z_tr_c[:n_probe], data.train.targets["noise"][:n_probe],
        z_va_c, data.val.targets["noise"],
        z_te_c, data.test.targets["noise"],
        prefix="ema_noise",
    )

    return {
        # Subtest A
        "escape_initial_norm": stats_a["initial_norm"],
        "escape_initial_grad_norm": stats_a["initial_grad_norm"],
        "escape_final_norm": stats_a["norm_final"],
        "escape_signal_r2": sig_a["escape_signal_r2"],
        "escape_signal_r2_lin": sig_a["escape_signal_r2_lin"],
        "escape_noise_r2": noi_a["escape_noise_r2"],
        "escape_eff_rank": effective_rank(z_te_a),
        "escape_nan_steps": stats_a["nan_steps"],
        # Subtest B
        "norm_mid": stats_b["norm_mid"],
        "norm_final": stats_b["norm_final"],
        "norm_ratio": stats_b["norm_ratio"],
        "max_norm": stats_b["max_norm"],
        "scale_signal_r2": sig_b["scale_signal_r2"],
        "scale_noise_r2": noi_b["scale_noise_r2"],
        "scale_nan_steps": stats_b["nan_steps"],
        # Subtest C
        "ema_signal_r2": sig_c["ema_signal_r2"],
        "ema_signal_r2_lin": sig_c["ema_signal_r2_lin"],
        "ema_noise_r2": noi_c["ema_noise_r2"],
        "ema_eff_rank": effective_rank(z_te_c),
        "ema_nan_steps": stats_c["nan_steps"],
    }


# ---------------------------------------------------------------------------
# Task 5: Visual Pixel World (`visual_world`) — GPU-rendered 32x32x3 frames
# ---------------------------------------------------------------------------


@dataclass
class VisualSplit:
    pos_prev2: torch.Tensor  # (N, 4) ball positions at t-2 (for t-1 tail)
    pos_prev: torch.Tensor   # (N, 4) ball positions at t-1
    vel_prev: torch.Tensor   # (N, 4)
    pos: torch.Tensor        # (N, 4) ball positions at t
    vel: torch.Tensor        # (N, 4) ball velocities at t
    pos_next: torch.Tensor   # (N, 4) ball positions at t+1
    vel_next: torch.Tensor   # (N, 4)
    bg_id: torch.Tensor      # (N, 6) static episode background params
    tv_prev: torch.Tensor    # (N, 16) i.i.d. TV static latent at t-1
    tv_t: torch.Tensor       # (N, 16) i.i.d. TV static latent at t
    tv_next: torch.Tensor    # (N, 16) i.i.d. TV static latent at t+1


class VisualWorldRenderer:
    """100% vectorized GPU renderer for 32x32x3 Moving Balls + Static Wallpaper + TV Static."""

    def __init__(self, device: torch.device, seed: int = 555) -> None:
        self.device = device
        yy, xx = torch.meshgrid(
            torch.arange(32, device=device, dtype=torch.float32),
            torch.arange(32, device=device, dtype=torch.float32),
            indexing="ij",
        )
        self.yy = yy.view(1, 1, 32, 32)  # (1, 1, H, W)
        self.xx = xx.view(1, 1, 32, 32)
        self.yy_norm = (self.yy / 15.5) - 1.0
        self.xx_norm = (self.xx / 15.5) - 1.0

        self.ball1_head = torch.tensor([1.0, 0.10, 0.10], device=device).view(1, 3, 1, 1)
        self.ball1_tail = torch.tensor([1.0, 0.95, 0.05], device=device).view(1, 3, 1, 1)
        self.ball2_head = torch.tensor([0.10, 0.35, 1.0], device=device).view(1, 3, 1, 1)
        self.ball2_tail = torch.tensor([0.10, 1.0, 0.30], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def render(
        self,
        pos: torch.Tensor,       # (B, 4): x1, y1, x2, y2 in [3.5, 28.5]
        tail_pos: torch.Tensor,  # (B, 4): true previous-step ball position (encodes velocity smoothly!)
        bg_id: torch.Tensor,     # (B, 6) in [-1, 1]
        tv: torch.Tensor,        # (B, 16) in [-1, 1]
    ) -> torch.Tensor:
        B = pos.shape[0]
        # 1. Episode-specific static colored stripe + checkerboard background
        base_rgb = 0.25 + 0.16 * bg_id[:, 0:3].view(B, 3, 1, 1)
        angle = bg_id[:, 3].view(B, 1, 1, 1) * math.pi
        freq = (2.5 + 1.5 * bg_id[:, 4]).view(B, 1, 1, 1)
        phase = bg_id[:, 5].view(B, 1, 1, 1) * math.pi

        proj = self.xx_norm * torch.cos(angle) + self.yy_norm * torch.sin(angle)
        stripes = 0.5 * torch.sin(freq * math.pi * proj + phase)
        checker = 0.35 * torch.sin(3.0 * math.pi * self.xx_norm + phase) * torch.sin(3.0 * math.pi * self.yy_norm)
        tint = torch.tensor([0.10, -0.08, 0.12], device=self.device).view(1, 3, 1, 1)
        img = (base_rgb + (stripes + checker) * tint).clamp(0.05, 0.60)

        # 2. High-contrast 16x16 corner patch of flickering RGB TV static in [16:32, 16:32]
        tile_vals = (0.5 + 0.5 * tv).clamp(0.0, 1.0)  # (B, 16)
        tiles_rgb = torch.stack(
            [tile_vals, 1.0 - tile_vals, (tile_vals * 2.0) % 1.0], dim=-1
        ).view(B, 4, 4, 3).permute(0, 3, 1, 2)  # (B, 3, 4, 4)
        tv_patch = tiles_rgb.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)
        img[:, :, 16:32, 16:32] = tv_patch

        # 3. Render 2 bouncing colored balls + contrasting previous-position velocity tail
        def draw_dot(
            canvas: torch.Tensor,
            cx: torch.Tensor,
            cy: torch.Tensor,
            radius: float,
            color: torch.Tensor,
        ) -> torch.Tensor:
            dist2 = (self.xx - cx.view(B, 1, 1, 1)).pow(2) + (self.yy - cy.view(B, 1, 1, 1)).pow(2)
            mask = torch.sigmoid((radius * radius - dist2) * 1.4)
            return canvas * (1.0 - mask) + color * mask

        img = draw_dot(img, tail_pos[:, 0], tail_pos[:, 1], 2.1, self.ball1_tail)
        img = draw_dot(img, pos[:, 0], pos[:, 1], 2.7, self.ball1_head)
        img = draw_dot(img, tail_pos[:, 2], tail_pos[:, 3], 2.1, self.ball2_tail)
        img = draw_dot(img, pos[:, 2], pos[:, 3], 2.7, self.ball2_head)
        return img.clamp(0.0, 1.0)


@torch.no_grad()
def _simulate_visual_episodes(
    num_episodes: int,
    steps: int,
    device: torch.device,
    gen: torch.Generator,
) -> VisualSplit:
    """Simulate 2 elastic bouncing balls + static wallpaper ID + i.i.d. TV static."""
    lo, hi = 3.5, 28.5
    pos = torch.rand((num_episodes, 4), device=device, generator=gen) * (hi - lo) + lo
    # Lively speeds in [2.8, 4.6] px/step so velocity is genuinely needed for next-frame prediction!
    angles = torch.rand((num_episodes, 2), device=device, generator=gen) * (2.0 * math.pi)
    speeds = torch.rand((num_episodes, 2), device=device, generator=gen) * 1.8 + 2.8
    vel = torch.stack(
        [
            speeds[:, 0] * torch.cos(angles[:, 0]),
            speeds[:, 0] * torch.sin(angles[:, 0]),
            speeds[:, 1] * torch.cos(angles[:, 1]),
            speeds[:, 1] * torch.sin(angles[:, 1]),
        ],
        dim=-1,
    )

    pos_seq = torch.empty((num_episodes, steps, 4), device=device)
    vel_seq = torch.empty((num_episodes, steps, 4), device=device)

    for t in range(steps):
        pos_seq[:, t] = pos
        vel_seq[:, t] = vel
        pos = pos + vel
        hit_lo = pos < lo
        pos = torch.where(hit_lo, 2.0 * lo - pos, pos)
        vel = torch.where(hit_lo, -vel, vel)
        hit_hi = pos > hi
        pos = torch.where(hit_hi, 2.0 * hi - pos, pos)
        vel = torch.where(hit_hi, -vel, vel)

    bg_ep = torch.rand((num_episodes, 1, 6), device=device, generator=gen) * 2.0 - 1.0
    bg_seq = bg_ep.expand(num_episodes, steps, 6).contiguous()
    tv_seq = torch.rand((num_episodes, steps, 16), device=device, generator=gen) * 2.0 - 1.0

    # Align quadruples (t-2, t-1, t, t+1) so each rendered frame has its true previous-step tail
    return VisualSplit(
        pos_prev2=pos_seq[:, :-3].reshape(-1, 4).contiguous(),
        pos_prev=pos_seq[:, 1:-2].reshape(-1, 4).contiguous(),
        vel_prev=vel_seq[:, 1:-2].reshape(-1, 4).contiguous(),
        pos=pos_seq[:, 2:-1].reshape(-1, 4).contiguous(),
        vel=vel_seq[:, 2:-1].reshape(-1, 4).contiguous(),
        pos_next=pos_seq[:, 3:].reshape(-1, 4).contiguous(),
        vel_next=vel_seq[:, 3:].reshape(-1, 4).contiguous(),
        bg_id=bg_seq[:, 2:-1].reshape(-1, 6).contiguous(),
        tv_prev=tv_seq[:, 1:-2].reshape(-1, 16).contiguous(),
        tv_t=tv_seq[:, 2:-1].reshape(-1, 16).contiguous(),
        tv_next=tv_seq[:, 3:].reshape(-1, 16).contiguous(),
    )


@dataclass
class VisualWorldData:
    train: VisualSplit
    val: VisualSplit
    test: VisualSplit
    renderer: VisualWorldRenderer


def build_visual_world_data(device: torch.device, seed: int = 500) -> VisualWorldData:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    renderer = VisualWorldRenderer(device=device, seed=seed + 31)
    train = _simulate_visual_episodes(384, 31, device=device, gen=gen)  # 10,752 triples
    val = _simulate_visual_episodes(64, 19, device=device, gen=gen)     # 1,024 triples
    test = _simulate_visual_episodes(128, 19, device=device, gen=gen)   # 2,048 triples
    return VisualWorldData(train=train, val=val, test=test, renderer=renderer)


@torch.no_grad()
def _encode_visual_split(
    encoder: nn.Module,
    predictor: nn.Module,
    split: VisualSplit,
    renderer: VisualWorldRenderer,
    max_samples: int,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = min(max_samples, split.pos.shape[0])
    z_t_list, z_n_list, z_p_list = [], [], []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        img_t = renderer.render(split.pos[start:end], split.pos_prev[start:end], split.bg_id[start:end], split.tv_t[start:end])
        img_n = renderer.render(split.pos_next[start:end], split.pos[start:end], split.bg_id[start:end], split.tv_next[start:end])
        zt = encoder(img_t)
        zn = encoder(img_n)
        zp = predictor(zt)
        z_t_list.append(zt)
        z_n_list.append(zn)
        z_p_list.append(zp)
    return torch.cat(z_t_list, dim=0), torch.cat(z_n_list, dim=0), torch.cat(z_p_list, dim=0)


def run_visual_world(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    seed: int = 0,
    steps: int = 800,
    batch_size: int = 256,
    latent_dim: int = 64,
    lr: float = 1.5e-3,
    data: VisualWorldData | None = None,
) -> dict[str, float]:
    if data is None:
        data = build_visual_world_data(device=device, seed=500 + seed)

    set_seed(seed)
    encoder = ConvEncoder(latent_dim=latent_dim).to(device)
    predictor = VectorPredictor(latent_dim=latent_dim, action_dim=0, hidden_dim=256).to(device)
    objective = objective_factory().to(device)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(objective.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    N = data.train.pos.shape[0]
    nan_steps = 0
    renderer = data.renderer

    encoder.train()
    predictor.train()
    objective.train()

    for _ in range(steps):
        idx = torch.randint(0, N, (batch_size,), device=device)
        img_prev = renderer.render(
            data.train.pos_prev[idx], data.train.pos_prev2[idx], data.train.bg_id[idx], data.train.tv_prev[idx]
        )
        img_t = renderer.render(
            data.train.pos[idx], data.train.pos_prev[idx], data.train.bg_id[idx], data.train.tv_t[idx]
        )
        img_next = renderer.render(
            data.train.pos_next[idx], data.train.pos[idx], data.train.bg_id[idx], data.train.tv_next[idx]
        )

        # Single batched conv forward over (3B, 3, 32, 32) for max GPU utilization!
        imgs_all = torch.cat([img_prev, img_t, img_next], dim=0)
        z_all = encoder(imgs_all)
        z_prev, z_t, z_next = z_all.chunk(3, dim=0)
        z_pred = predictor(z_t)

        opt.zero_grad(set_to_none=True)
        loss, _ = objective(z_t, z_next, z_pred, z_prev=z_prev)
        if not torch.isfinite(loss):
            nan_steps += 1
            sched.step()
            continue

        loss.backward()
        grads_finite = all(
            torch.isfinite(p.grad).all() for p in params if p.grad is not None
        )
        if not grads_finite:
            nan_steps += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue

        opt.step()
        sched.step()

    encoder.eval()
    predictor.eval()
    n_tr = min(3072, data.train.pos.shape[0])
    z_tr, _, _ = _encode_visual_split(encoder, predictor, data.train, renderer, n_tr)
    z_va, _, _ = _encode_visual_split(encoder, predictor, data.val, renderer, data.val.pos.shape[0])
    z_te, zn_te, zp_te = _encode_visual_split(encoder, predictor, data.test, renderer, data.test.pos.shape[0])

    pos_m = evaluate_probes(
        z_tr, data.train.pos[:n_tr], z_va, data.val.pos, z_te, data.test.pos, prefix="ball_pos"
    )
    vel_m = evaluate_probes(
        z_tr, data.train.vel[:n_tr], z_va, data.val.vel, z_te, data.test.vel, prefix="ball_vel"
    )
    tv_m = evaluate_probes(
        z_tr, data.train.tv_t[:n_tr], z_va, data.val.tv_t, z_te, data.test.tv_t, prefix="tv_static"
    )
    bg_m = evaluate_probes(
        z_tr, data.train.bg_id[:n_tr], z_va, data.val.bg_id, z_te, data.test.bg_id, prefix="bg_id"
    )

    ball_avg = 0.5 * (pos_m["ball_pos_r2"] + vel_m["ball_vel_r2"])
    return {
        **pos_m,
        **vel_m,
        **tv_m,
        **bg_m,
        "ball_avg_r2": ball_avg,
        "ball_minus_tv": ball_avg - tv_m["tv_static_r2"],
        "eff_rank": effective_rank(z_te),
        "z_std": float(z_te.float().std(dim=0).mean().item()) if torch.isfinite(z_te).all() else float("nan"),
        "pred_r2": predictor_r2(zn_te, zp_te),
        "nan_steps": float(nan_steps),
    }


# ---------------------------------------------------------------------------
# Task 6: High-Dim Scaling & Numerical Stability (`scaling`)
# ---------------------------------------------------------------------------


def run_scaling(
    objective_factory: ObjectiveFactory,
    *,
    device: torch.device,
    batch_size: int = 128,
    dims: tuple[int, ...] = (64, 256, 1024, 4096),
    warmup_iters: int = 5,
    timed_iters: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure forward+backward ms/iter, peak CUDA MB, and NaN/Inf rate across D."""
    set_seed(seed)
    out: dict[str, Any] = {}
    is_cuda = device.type == "cuda"

    for D in dims:
        prefix = f"D{D}"
        try:
            obj = objective_factory().to(device)
            obj.train()

            def one_step(z_t: torch.Tensor, z_n: torch.Tensor, z_p: torch.Tensor) -> bool:
                z_t = z_t.detach().requires_grad_(True)
                z_n = z_n.detach().requires_grad_(True)
                z_p = z_p.detach().requires_grad_(True)
                loss, _ = obj(z_t, z_n, z_p)
                if not torch.isfinite(loss):
                    return False
                loss.backward()
                for t in (z_t, z_n, z_p):
                    if t.grad is not None and not torch.isfinite(t.grad).all():
                        return False
                return True

            # Warmup
            for _ in range(warmup_iters):
                zt = torch.randn(batch_size, D, device=device)
                zn = 0.7 * zt + 0.7 * torch.randn(batch_size, D, device=device)
                zp = 0.7 * zt + 0.1 * torch.randn(batch_size, D, device=device)
                one_step(zt, zn, zp)

            if is_cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                base_mem = torch.cuda.memory_allocated(device)

            t0 = time.perf_counter()
            n_ok = 0
            for _ in range(timed_iters):
                zt = torch.randn(batch_size, D, device=device)
                zn = 0.7 * zt + 0.7 * torch.randn(batch_size, D, device=device)
                zp = 0.7 * zt + 0.1 * torch.randn(batch_size, D, device=device)
                if one_step(zt, zn, zp):
                    n_ok += 1

            if is_cuda:
                torch.cuda.synchronize(device)
                peak_mb = max(0.0, (torch.cuda.max_memory_allocated(device) - base_mem) / (1024.0 * 1024.0))
            else:
                peak_mb = 0.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0 / timed_iters

            # 5 adversarial edge-case stability probes at this D
            edge_cases: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            # 1) tiny near-collapse scale 1e-5
            zt = torch.randn(batch_size, D, device=device) * 1e-5
            edge_cases.append((zt, zt * 0.9 + torch.randn_like(zt) * 1e-6, zt * 0.85))
            # 2) huge scale 1e3
            zt = torch.randn(batch_size, D, device=device) * 1e3
            edge_cases.append((zt, zt * 0.9 + torch.randn_like(zt) * 1e2, zt * 0.85))
            # 3) exact rank-1
            u = torch.randn(batch_size, 1, device=device)
            v = torch.randn(1, D, device=device)
            edge_cases.append((u @ v, (0.9 * u) @ v, (0.85 * u) @ v))
            # 4) exact constant (collapsed)
            c = torch.ones(batch_size, D, device=device) * 0.5
            edge_cases.append((c, c.clone(), c.clone()))
            # 5) pure i.i.d. noise
            edge_cases.append((
                torch.randn(batch_size, D, device=device),
                torch.randn(batch_size, D, device=device),
                torch.randn(batch_size, D, device=device) * 0.01,
            ))

            edge_ok = sum(1 for a, b, c_ in edge_cases if one_step(a, b, c_))
            total_checks = timed_iters + len(edge_cases)
            nan_rate = 1.0 - (n_ok + edge_ok) / total_checks

            out[f"{prefix}_ms"] = elapsed_ms
            out[f"{prefix}_peak_mb"] = peak_mb
            out[f"{prefix}_nan_rate"] = nan_rate
            out[f"{prefix}_oom"] = 0.0
        except RuntimeError:
            if is_cuda:
                torch.cuda.empty_cache()
            out[f"{prefix}_ms"] = float("nan")
            out[f"{prefix}_peak_mb"] = float("nan")
            out[f"{prefix}_nan_rate"] = 1.0
            out[f"{prefix}_oom"] = 1.0

    return out
