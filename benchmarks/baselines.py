"""Faithful baseline JEPA objectives: PureJEPA, VICReg, and LeJEPA SIGReg."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .interface import BaseJEPAObjective


class PureJEPA(BaseJEPAObjective):
    """Unregularized symmetric JEPA prediction MSE (control baseline: expected to collapse)."""

    def forward(
        self,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        z_pred: torch.Tensor,
        *,
        z_prev: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        z_pred_null: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_loss = F.mse_loss(z_pred, z_next)
        return pred_loss, {
            "loss_total": float(pred_loss.detach().item()),
            "loss_pred": float(pred_loss.detach().item()),
            "loss_reg": 0.0,
        }


class VICReg(BaseJEPAObjective):
    """VICReg (Bardes et al., 2022) adapted to symmetric online JEPA.

    Uses the paper's canonical 25:25:1 (invariance : variance : covariance) ratio,
    rescaled by 1/25 (1.0 : 1.0 : 0.04) so gradient magnitude matches PureJEPA.
    Regularizes both `z_t` and `z_next` symmetrically (skipping `z_next` reg
    gradient naturally when `z_next` is detached under EMA).
    """

    def __init__(
        self,
        sim_weight: float = 1.0,
        var_weight: float = 1.0,
        cov_weight: float = 0.04,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.sim_weight = sim_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.gamma = gamma
        self.eps = eps

    def _var_cov(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, D = z.shape
        z_c = z - z.mean(dim=0, keepdim=True)
        var = z_c.pow(2).sum(dim=0) / max(B - 1, 1)
        std = torch.sqrt(var + self.eps)
        var_loss = F.relu(self.gamma - std).mean()

        # Off-diagonal covariance penalty normalized by D (O(B*D^2) for small D,
        # or via Frobenius identity tr((Z^T Z)^2) = ||Z Z^T||_F^2 for large D!).
        if D <= B:
            cov = (z_c.T @ z_c) / max(B - 1, 1)
            diag_sq = cov.diagonal().pow(2).sum()
            off_diag_sq = cov.pow(2).sum() - diag_sq
        else:
            # Dual Gram trick: ||Z^T Z||_F^2 == ||Z Z^T||_F^2, O(B^2 D) instead of O(B D^2)!
            scale = 1.0 / max(B - 1, 1)
            gram = (z_c @ z_c.T) * scale
            total_sq = gram.pow(2).sum()
            diag_sq = var.pow(2).sum()
            off_diag_sq = (total_sq - diag_sq).clamp_min(0.0)
        cov_loss = off_diag_sq / max(D, 1)
        return var_loss, cov_loss

    def forward(
        self,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        z_pred: torch.Tensor,
        *,
        z_prev: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        z_pred_null: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_loss = F.mse_loss(z_pred, z_next)
        var_t, cov_t = self._var_cov(z_t)
        if z_next.requires_grad:
            var_n, cov_n = self._var_cov(z_next)
            var_loss = 0.5 * (var_t + var_n)
            cov_loss = 0.5 * (cov_t + cov_n)
        else:
            var_loss, cov_loss = var_t, cov_t

        reg_loss = self.var_weight * var_loss + self.cov_weight * cov_loss
        total = self.sim_weight * pred_loss + reg_loss
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(pred_loss.detach().item()),
            "loss_reg": float(reg_loss.detach().item()),
            "loss_var": float(var_loss.detach().item()),
            "loss_cov": float(cov_loss.detach().item()),
        }


class SIGReg(BaseJEPAObjective):
    """Faithful LeJEPA SIGReg (Balestriero & LeCun, 2025).

    Applies the univariate Epps-Pulley characteristic-function Gaussianity test
    across M random unit-sphere projections u_m ~ Unif(S^{D-1}):
        T_m = B * integral_{-t_max}^{t_max} |phi_hat_m(t) - exp(-t^2/2)|^2 * exp(-t^2/2) dt
    averaged over m = 1..M, applied symmetrically to `z_t` and `z_next`.

    Combined with JEPA prediction MSE via:
        L = (1 - lambd) * MSE(z_pred, z_next) + lambd * SIGReg(z_t, z_next)
    (exact LeJEPA convex combination, default lambd=0.08).
    """

    def __init__(
        self,
        lambd: float = 0.08,
        num_slices: int = 256,
        num_knots: int = 17,
        t_max: float = 3.0,
    ) -> None:
        super().__init__()
        self.lambd = lambd
        self.num_slices = num_slices
        self.num_knots = num_knots
        self.t_max = t_max

        # Precompute quadrature nodes, target Gaussian CF phi(t), and trapezoidal weights on [0, t_max].
        t = torch.linspace(0.0, t_max, num_knots)
        dt = t_max / (num_knots - 1)
        weights = torch.full((num_knots,), 2.0 * dt)
        weights[0] = dt  # endpoint t=0 counted once when doubling [0, t_max] -> [-t_max, t_max]
        weights[-1] = dt  # endpoint t_max (half-weight * 2)
        phi = torch.exp(-0.5 * t.pow(2))
        self.register_buffer("t_nodes", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights * phi)

    def _epps_pulley(self, z: torch.Tensor) -> torch.Tensor:
        B, D = z.shape
        # Sample M random unit vectors u_m ~ S^{D-1}
        dirs = torch.randn(D, self.num_slices, device=z.device, dtype=z.dtype)
        dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)

        # 1D projections: (B, M)
        proj = z @ dirs
        # Evaluate characteristic function at quadrature nodes: (B, M, K)
        angles = proj.unsqueeze(-1) * self.t_nodes.to(dtype=z.dtype)
        ecf_cos = torch.cos(angles).mean(dim=0)  # (M, K)
        ecf_sin = torch.sin(angles).mean(dim=0)  # (M, K)

        phi = self.phi.to(dtype=z.dtype)
        err = (ecf_cos - phi).pow(2) + ecf_sin.pow(2)  # (M, K)
        stat = (err @ self.weights.to(dtype=z.dtype)) * float(B)  # (M,)
        return stat.mean()

    def forward(
        self,
        z_t: torch.Tensor,
        z_next: torch.Tensor,
        z_pred: torch.Tensor,
        *,
        z_prev: torch.Tensor | None = None,
        actions: torch.Tensor | None = None,
        z_pred_null: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_loss = F.mse_loss(z_pred, z_next)
        reg_t = self._epps_pulley(z_t)
        if z_next.requires_grad:
            reg_n = self._epps_pulley(z_next)
            reg_loss = 0.5 * (reg_t + reg_n)
        else:
            reg_loss = reg_t

        total = (1.0 - self.lambd) * pred_loss + self.lambd * reg_loss
        return total, {
            "loss_total": float(total.detach().item()),
            "loss_pred": float(pred_loss.detach().item()),
            "loss_reg": float(reg_loss.detach().item()),
        }


BASELINES: dict[str, Callable[[], BaseJEPAObjective]] = {
    "PureJEPA": lambda: PureJEPA(),
    "VICReg": lambda: VICReg(sim_weight=1.0, var_weight=1.0, cov_weight=0.04),
    "SIGReg": lambda: SIGReg(lambd=0.08, num_slices=256),
}
