"""Orthogonal predictor constraints, lossless consolidation, and energy reclamation."""

from __future__ import annotations

import math
import torch


class OrthogonalCoreProjector:
    """Maintains orthonormal basis U_k in R^{d_k x c_k} across dimension births & prunings."""

    def __init__(self, d_init: int, initial_basis: torch.Tensor | None = None, dtype: torch.dtype = torch.float64) -> None:
        self.dim = int(d_init)
        self.dtype = dtype
        if initial_basis is not None and initial_basis.numel() > 0:
            q, _ = torch.linalg.qr(initial_basis.to(dtype=dtype), mode="reduced")
            self.u_basis = q  # [d, c]
        else:
            self.u_basis = torch.zeros((self.dim, 0), dtype=dtype)

    @property
    def num_consolidated(self) -> int:
        return int(self.u_basis.shape[1])

    @property
    def free_rank(self) -> int:
        return max(0, self.dim - self.num_consolidated)

    def projector_perp(self) -> torch.Tensor:
        """Return P_k^perp = I_d - U_k U_k^T in R^{d x d}."""
        eye = torch.eye(self.dim, dtype=self.dtype, device=self.u_basis.device)
        if self.num_consolidated == 0:
            return eye
        return eye - (self.u_basis @ self.u_basis.T)

    def project_perp_vec(self, x: torch.Tensor) -> torch.Tensor:
        """Compute P_k^perp x in O(d * c)."""
        if self.num_consolidated == 0:
            return x
        return x - self.u_basis @ (self.u_basis.T @ x)

    def expand_dimension(self, delta_d: int) -> None:
        """Inductive isometric embedding iota_k: pad U_k with zeros on newly born coordinates."""
        if delta_d <= 0:
            return
        pad = torch.zeros((delta_d, self.num_consolidated), dtype=self.dtype, device=self.u_basis.device)
        self.u_basis = torch.cat([self.u_basis, pad], dim=0)
        self.dim += int(delta_d)

    def truncate_tail_dimensions(self, delta_d: int, tol: float = 1e-10) -> None:
        """Remove un-consolidated tail dimensions after energy reclamation."""
        if delta_d <= 0:
            return
        new_dim = self.dim - delta_d
        if new_dim < self.num_consolidated:
            raise ValueError("Truncation leaves too few dimensions for the protected basis")
        if self.num_consolidated > 0:
            tail_norm = float(self.u_basis[new_dim:, :].norm().item())
            if tail_norm > tol:
                raise RuntimeError(f"Cannot prune consolidated axis (tail basis norm={tail_norm:.3e} > {tol}).")
        self.u_basis = self.u_basis[:new_dim, :].contiguous()
        self.dim = new_dim

    def consolidate_direction(
        self,
        raw_dir: torch.Tensor,
        m_frozen: torch.Tensor,
        w_plastic: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        """Consolidate one unit direction u_new in C_k^perp into M_frozen without discontinuity.

        Before: M(x) = m_frozen @ x + w_plastic @ P_k^perp @ x
        After : M(x) = m_frozen_new @ x + w_plastic_new @ P_{k,next}^perp @ x
        Exact identity: m_frozen_new + w_plastic_new @ P_{k,next}^perp == m_frozen + w_plastic @ P_k^perp!
        """
        if self.free_rank <= 0:
            return m_frozen, w_plastic, False

        u_cand = self.project_perp_vec(raw_dir.to(dtype=self.dtype))
        # Re-project for float64 orthogonality
        u_cand = self.project_perp_vec(u_cand)
        nrm = float(u_cand.norm().item())
        if nrm <= 1e-10:
            return m_frozen, w_plastic, False

        u_new = u_cand / nrm  # [d], ||u_new||_2 = 1, U_k^T u_new = 0
        # Transfer exact rank-1 slice (w_plastic @ u_new) @ u_new^T into m_frozen
        col = w_plastic @ u_new  # [d_out]
        m_frozen_next = m_frozen + torch.outer(col, u_new)
        self.u_basis = torch.cat([self.u_basis, u_new.unsqueeze(1)], dim=1)
        P_next = self.projector_perp()
        w_plastic_next = w_plastic @ P_next
        return m_frozen_next, w_plastic_next, True


def reclaim_mode_energy_orthogonally(
    x: torch.Tensor,
    core_proj: OrthogonalCoreProjector,
    tail_dim: int = 2,
) -> torch.Tensor:
    """Transfer squared tail norm into a retained free direction, preserving Uᵀx."""
    if not 0 < tail_dim < x.numel() or x.numel() != core_proj.dim:
        raise ValueError("Reclamation requires both a retained space and a matching tail")
    base_dim = x.numel() - tail_dim
    z = x[:base_dim]
    w = x[base_dim:]
    if float(core_proj.u_basis[base_dim:].norm()) > 1e-12:
        raise ValueError("The pruned tail intersects the protected basis")
    w_sq = float(w.square().sum())
    if w_sq == 0.0:
        return z.clone()

    u_base = core_proj.u_basis[:base_dim, :]
    if u_base.shape[1] >= base_dim:
        raise ValueError("Nonzero tail energy requires a retained free direction")
    z_core = u_base @ (u_base.T @ z)
    z_free = z - z_core
    z_free = z_free - u_base @ (u_base.T @ z_free)
    free_sq = float(z_free.square().sum())

    if free_sq > (32.0 * torch.finfo(x.dtype).eps * float(z.norm())) ** 2:
        u_free = z_free / math.sqrt(free_sq)
    else:
        free = torch.eye(base_dim, dtype=x.dtype, device=x.device) - u_base @ u_base.T
        col_norms = free.norm(dim=0)
        best_col = int(col_norms.argmax())
        u_free = free[:, best_col] / col_norms[best_col]

    return z_core + math.sqrt(free_sq + w_sq) * u_free
