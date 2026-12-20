"""Evaluation probes and representation geometry metrics (GPU-accelerated)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _is_usable(z: torch.Tensor) -> bool:
    if z.numel() == 0 or not torch.isfinite(z).all():
        return False
    if z.shape[0] < 4:
        return False
    return bool(z.std(dim=0).max().item() > 1e-9)


def _standardize_pair(
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    x_te: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = x_tr.mean(dim=0, keepdim=True)
    std = x_tr.std(dim=0, keepdim=True)
    valid = std > eps
    safe_std = torch.where(valid, std, torch.ones_like(std))
    tr_s = torch.where(valid, (x_tr - mean) / safe_std, torch.zeros_like(x_tr))
    va_s = torch.where(valid, (x_va - mean) / safe_std, torch.zeros_like(x_va))
    te_s = torch.where(valid, (x_te - mean) / safe_std, torch.zeros_like(x_te))
    return tr_s, va_s, te_s, valid.squeeze(0)


def _compute_r2(y_true: torch.Tensor, y_pred: torch.Tensor) -> tuple[float, torch.Tensor]:
    """Mean R^2 across target dimensions (targets already standardized)."""
    ss_res = (y_true - y_pred).pow(2).sum(dim=0)
    ss_tot = (y_true - y_true.mean(dim=0, keepdim=True)).pow(2).sum(dim=0).clamp_min(1e-8)
    r2_per_dim = 1.0 - ss_res / ss_tot
    r2_per_dim = r2_per_dim.clamp(min=-1.0, max=1.0)
    return float(r2_per_dim.mean().item()), r2_per_dim


@torch.no_grad()
def fit_ridge_probe(
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_va: torch.Tensor,
    y_va: torch.Tensor,
    z_te: torch.Tensor,
    y_te: torch.Tensor,
    alphas: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e6),
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """Fast SVD-based Ridge regression probe with validation-selected alpha.

    Returns:
        (mean_test_r2, test_r2_per_dim, y_te_pred_standardized)
    """
    device = z_tr.device
    K = y_te.shape[1]
    if not _is_usable(z_tr) or not torch.isfinite(z_va).all() or not torch.isfinite(z_te).all():
        zeros_pred = torch.zeros_like(y_te, dtype=torch.float32)
        return 0.0, torch.zeros(K, device=device), zeros_pred

    z_tr_s, z_va_s, z_te_s, _ = _standardize_pair(z_tr.float(), z_va.float(), z_te.float())
    y_tr_s, y_va_s, y_te_s, _ = _standardize_pair(y_tr.float(), y_va.float(), y_te.float())

    # Economy SVD on standardized Z_tr
    try:
        U, S, Vh = torch.linalg.svd(z_tr_s, full_matrices=False)
    except RuntimeError:
        zeros_pred = torch.zeros_like(y_te_s)
        return 0.0, torch.zeros(K, device=device), zeros_pred

    UtY = U.T @ y_tr_s          # (r, K)
    ZvaV = z_va_s @ Vh.T        # (N_va, r)
    ZteV = z_te_s @ Vh.T        # (N_te, r)
    S2 = S.pow(2)

    # Include constant-zero (mean) baseline so noise targets cannot overfit
    best_mse = float(y_va_s.pow(2).mean().item())
    best_alpha: float | None = None

    for alpha in alphas:
        filt = S / (S2 + alpha)
        pred_va = (ZvaV * filt.unsqueeze(0)) @ UtY
        mse = float((y_va_s - pred_va).pow(2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_alpha = alpha

    if best_alpha is None:
        pred_te = torch.zeros_like(y_te_s)
    else:
        filt = S / (S2 + best_alpha)
        pred_te = (ZteV * filt.unsqueeze(0)) @ UtY

    mean_r2, r2_per_dim = _compute_r2(y_te_s, pred_te)
    return mean_r2, r2_per_dim, pred_te


def fit_mlp_probe(
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_va: torch.Tensor,
    y_va: torch.Tensor,
    z_te: torch.Tensor,
    y_te: torch.Tensor,
    hidden_dim: int = 128,
    steps: int = 250,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 12345,
) -> float:
    """Fast 2-layer GPU MLP probe with early stopping against mean baseline."""
    if not _is_usable(z_tr) or not torch.isfinite(z_va).all() or not torch.isfinite(z_te).all():
        return 0.0

    device = z_tr.device
    z_tr_s, z_va_s, z_te_s, _ = _standardize_pair(z_tr.float(), z_va.float(), z_te.float())
    y_tr_s, y_va_s, y_te_s, _ = _standardize_pair(y_tr.float(), y_va.float(), y_te.float())

    D = z_tr_s.shape[1]
    K = y_tr_s.shape[1]

    # Save RNG state so probing never perturbs outer training RNG
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)

        mlp = nn.Sequential(
            nn.Linear(D, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, K),
        ).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=weight_decay)

        # Baseline: predicting standardized train mean (0)
        best_val_mse = float(y_va_s.pow(2).mean().item())
        best_pred_te = torch.zeros_like(y_te_s)

        for step in range(steps):
            mlp.train()
            opt.zero_grad(set_to_none=True)
            pred = mlp(z_tr_s)
            loss = F.mse_loss(pred, y_tr_s)
            loss.backward()
            opt.step()

            if (step + 1) % 25 == 0 or step == steps - 1:
                mlp.eval()
                with torch.no_grad():
                    val_pred = mlp(z_va_s)
                    val_mse = float(F.mse_loss(val_pred, y_va_s).item())
                    if val_mse < best_val_mse:
                        best_val_mse = val_mse
                        best_pred_te = mlp(z_te_s).detach()

        mean_r2, _ = _compute_r2(y_te_s, best_pred_te)
        return mean_r2
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)


@torch.no_grad()
def effective_rank(z: torch.Tensor) -> float:
    """Exponential Shannon entropy effective rank of empirical covariance of Z."""
    if not _is_usable(z):
        return 0.0
    zf = z.float()
    z_c = zf - zf.mean(dim=0, keepdim=True)
    # Use singular values of centered Z: eigenvalues of Cov are s^2 / (N - 1)
    try:
        svals = torch.linalg.svdvals(z_c)
    except RuntimeError:
        return 0.0
    eigvals = svals.pow(2)
    total = eigvals.sum()
    if total.item() <= 1e-12 or not torch.isfinite(total):
        return 0.0
    p = (eigvals / total).clamp_min(1e-12)
    # Only sum positive probability mass
    mask = eigvals > (1e-12 * total)
    p = p[mask]
    entropy = -(p * torch.log(p)).sum()
    return float(torch.exp(entropy).item())


@torch.no_grad()
def signal_effective_rank(
    z_tr: torch.Tensor,
    s_tr: torch.Tensor,
    z_va: torch.Tensor,
    s_va: torch.Tensor,
    z_te: torch.Tensor,
    s_te: torch.Tensor,
) -> tuple[float, float]:
    """Effective rank of the linear projection recovering true signal `s` from `z`.

    Returns:
        (signal_eff_rank, recovered_signal_dims)
        where `recovered_signal_dims = sum_j max(0, R^2_j)` (in [0, d_s]),
        and `signal_eff_rank` is `effective_rank(s_hat_te)` (0.0 if mean R^2 < 0.02
        so collapsed/noise-floor probes cannot score a fake uniform rank).
    """
    mean_r2, r2_per_dim, s_hat_te = fit_ridge_probe(z_tr, s_tr, z_va, s_va, z_te, s_te)
    recovered_dims = float(r2_per_dim.clamp_min(0.0).sum().item())
    if mean_r2 < 0.02:
        return 0.0, recovered_dims
    return effective_rank(s_hat_te), recovered_dims


@torch.no_grad()
def predictor_r2(z_next: torch.Tensor, z_pred: torch.Tensor) -> float:
    """Test-set explained variance R^2(Z_{t+1}, Z_hat_{t+1})."""
    if not _is_usable(z_next) or not torch.isfinite(z_pred).all():
        return 0.0
    zn = z_next.float()
    zp = z_pred.float()
    ss_res = (zn - zp).pow(2).sum()
    ss_tot = (zn - zn.mean(dim=0, keepdim=True)).pow(2).sum()
    if ss_tot.item() <= 1e-10:
        return 0.0
    val = 1.0 - float((ss_res / ss_tot).item())
    return max(-1.0, min(1.0, val))


def evaluate_probes(
    z_tr: torch.Tensor,
    y_tr: torch.Tensor,
    z_va: torch.Tensor,
    y_va: torch.Tensor,
    z_te: torch.Tensor,
    y_te: torch.Tensor,
    prefix: str,
) -> dict[str, float]:
    """Run both Ridge (linear) and 2-layer MLP probes and return metric dict."""
    r2_lin, _, _ = fit_ridge_probe(z_tr, y_tr, z_va, y_va, z_te, y_te)
    r2_mlp = fit_mlp_probe(z_tr, y_tr, z_va, y_va, z_te, y_te)
    return {
        f"{prefix}_r2": r2_mlp,
        f"{prefix}_r2_lin": r2_lin,
        f"{prefix}_r2_mlp": r2_mlp,
    }
