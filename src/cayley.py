"""Torch Cayley primitives for an orthogonal linear map at any chosen midpoint."""

from __future__ import annotations

from typing import Callable

import torch


def skew_part(mat: torch.Tensor) -> torch.Tensor:
    """Enforce exact algebraic skew-symmetry: 0.5 * (A - A^T)."""
    return 0.5 * (mat - mat.transpose(-1, -2))


def is_skew_symmetric(mat: torch.Tensor, atol: float = 1e-12) -> bool:
    return bool(torch.allclose(mat + mat.transpose(-1, -2), torch.zeros_like(mat), atol=atol))


def cayley_orthogonal_apply(j_skew: torch.Tensor, x: torch.Tensor, dt: float) -> torch.Tensor:
    """Compute (I - (dt/2) J)^{-1} (I + (dt/2) J) x with exact orthogonality."""
    d = x.numel()
    eye = torch.eye(d, dtype=x.dtype, device=x.device)
    half_dt_j = 0.5 * dt * skew_part(j_skew)
    rhs = (eye + half_dt_j) @ x
    return torch.linalg.solve(eye - half_dt_j, rhs)


def cayley_step(
    j_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    dt: float,
    midpoint_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cayley step with a fixed number of midpoint corrections.

    Returns:
        x_next: [d] state at t + dt, conserving squared norm to roundoff
        v_eff: [d] discrete secant velocity (x_next - x) / dt
    """
    j0 = skew_part(j_fn(x))
    x_next = cayley_orthogonal_apply(j0, x, dt)

    for _ in range(midpoint_iters):
        x_mid = 0.5 * (x + x_next)
        j_mid = skew_part(j_fn(x_mid))
        x_next = cayley_orthogonal_apply(j_mid, x, dt)

    v_eff = (x_next - x) / dt
    return x_next, v_eff
