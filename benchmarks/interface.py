"""Shared objective interface for the Predictable-Spread Regularization benchmark suite.

All baselines (PureJEPA, VICReg, SIGReg) and all candidate proposals in
`proposals/*.py` MUST conform to `BaseJEPAObjective`.
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing import Any, Callable

import torch
import torch.nn as nn


class BaseJEPAObjective(nn.Module):
    """Unified interface for JEPA training objectives (prediction + regularization).

    Objectives are tested in **symmetric online JEPA** mode (no EMA target
    encoder: gradients flow into both `z_t` and `z_next`, as well as `z_pred`),
    and in **EMA / stop-grad** mode (where `z_next` is detached).

    Optional keyword arguments (`z_prev`, `z_far`, `ep_ids`, `actions`,
    `z_pred_null`) may be `None` depending on the benchmark task. Every
    objective MUST run cleanly when all optional arguments are `None`, and may
    optionally leverage them when provided.
    """

    def forward(
        self,
        z_t: torch.Tensor,          # (B, D) online encoding of x_t
        z_next: torch.Tensor,       # (B, D) encoding of x_{t+k} (online by default, detached in EMA)
        z_pred: torch.Tensor,       # (B, D) predictor output P(z_t) or P(z_t, a_t)
        *,
        z_prev: torch.Tensor | None = None,       # (B, D) optional encoding of x_{t-k}
        z_far: torch.Tensor | None = None,        # (B, D) optional distant same-episode anchor x_{t_far}
        ep_ids: torch.Tensor | None = None,       # (B,)   optional integer episode IDs for batch items
        actions: torch.Tensor | None = None,      # (B, A) optional action vector a_t
        z_pred_null: torch.Tensor | None = None,  # (B, D) optional honest detached action-free prediction P_null(z_t)
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute scalar training loss and a dict of scalar diagnostic metrics."""
        raise NotImplementedError


ObjectiveFactory = Callable[[], nn.Module]


@lru_cache(maxsize=256)
def _accepted_kwargs(forward_fn: Any) -> tuple[bool, frozenset[str]]:
    """Inspect a module's forward signature once and cache accepted keyword names."""
    sig = inspect.signature(forward_fn)
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    names = frozenset(
        name
        for name, p in sig.parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    return has_var_kw, names


def call_objective(
    obj: nn.Module,
    z_t: torch.Tensor,
    z_next: torch.Tensor,
    z_pred: torch.Tensor,
    **optional_kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Invoke any BaseJEPAObjective / PSReg module forwarding only supported optional kwargs."""
    has_var_kw, accepted = _accepted_kwargs(type(obj).forward)
    if has_var_kw:
        filtered = optional_kwargs
    else:
        filtered = {k: v for k, v in optional_kwargs.items() if k in accepted}
    out = obj(z_t, z_next, z_pred, **filtered)
    if isinstance(out, tuple):
        return out
    return out, {}


def validate_objective(
    factory: ObjectiveFactory,
    device: torch.device | str = "cpu",
    dims: tuple[int, ...] = (16, 64),
) -> tuple[bool, str]:
    """Quick interface & gradient sanity check for any candidate objective."""
    dev = torch.device(device)
    try:
        for D in dims:
            obj = factory().to(dev)
            B = 32
            z_t = torch.randn(B, D, device=dev, requires_grad=True)
            z_next = torch.randn(B, D, device=dev, requires_grad=True)
            z_pred = torch.randn(B, D, device=dev, requires_grad=True)

            # 1. Minimal signature (all optional args None)
            loss, metrics = obj(z_t, z_next, z_pred)
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                return False, f"Loss must be a scalar tensor, got {type(loss)} shape={getattr(loss, 'shape', None)}"
            if not torch.isfinite(loss):
                return False, f"Non-finite loss at D={D}: {loss.item()}"
            if not isinstance(metrics, dict):
                return False, f"Metrics must be a dict, got {type(metrics)}"
            loss.backward()
            for name, t in (("z_t", z_t), ("z_next", z_next), ("z_pred", z_pred)):
                if t.grad is not None and not torch.isfinite(t.grad).all():
                    return False, f"Non-finite gradient for {name} at D={D}"

            # 2. Full signature with optional args + detached z_next (EMA mode)
            z_t2 = torch.randn(B, D, device=dev, requires_grad=True)
            z_next2 = torch.randn(B, D, device=dev)  # detached
            z_pred2 = torch.randn(B, D, device=dev, requires_grad=True)
            z_prev2 = torch.randn(B, D, device=dev, requires_grad=True)
            z_far2 = torch.randn(B, D, device=dev)  # detached same-ep anchor in EMA
            ep_ids2 = torch.arange(8, device=dev).repeat(B // 8)
            actions2 = torch.randn(B, 4, device=dev)
            z_pred_null2 = torch.randn(B, D, device=dev)
            loss2, _ = call_objective(
                obj,
                z_t2,
                z_next2,
                z_pred2,
                z_prev=z_prev2,
                z_far=z_far2,
                ep_ids=ep_ids2,
                actions=actions2,
                z_pred_null=z_pred_null2,
            )
            if not torch.isfinite(loss2):
                return False, f"Non-finite loss in full/EMA mode at D={D}"
            loss2.backward()
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, "ok"
