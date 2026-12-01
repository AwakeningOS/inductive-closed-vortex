"""CPU kernels for the autonomous frontier and the exact observable control."""

from __future__ import annotations

import numpy as np


INERTIA = np.array([0.75, 1.45, 2.35])
PRECESSION = np.array([0.25, 0.15, 0.35])
EULER_SCALE = 2.2
MIDPOINT_TOL = 2e-15
MIDPOINT_MAX_ITERS = 40


def advance_core(core: np.ndarray, dt: float) -> np.ndarray:
    """Cayley rotation for the isolated unit-frequency core."""
    # Evaluate the two-component rotation before rounding to float64. Repeatedly
    # multiplying by rounded rotation coefficients introduces secular norm drift.
    h = np.longdouble(dt) / 2.0
    cos = (1.0 - h * h) / (1.0 + h * h)
    sin = 2.0 * h / (1.0 + h * h)
    a, b = core.astype(np.longdouble, copy=False).T
    return np.stack((cos * a - sin * b, sin * a + cos * b), axis=-1).astype(np.float64)


def euler_hamiltonian(z: np.ndarray) -> np.ndarray:
    """First integral of (2.2 A z + b) × z, including the precession term."""
    return (EULER_SCALE / 2.0) * (np.square(z) @ INERTIA) + z @ PRECESSION


class FrontierFlow:
    """Frozen skew field and its midpoint map, with optional polynomial observables."""

    def __init__(self, modes: list, slaved: bool) -> None:
        self.dim = 3 + 2 * len(modes)
        self.eye = np.eye(self.dim)
        self.base_eye = np.eye(3)
        self.slaved = slaved and bool(modes)
        self.modes = len(modes)
        if self.slaved:
            self.observable_matrices = np.concatenate([mode.observable_matrices for mode in modes])
            self.observable_offsets = np.concatenate([mode.observable_offsets for mode in modes])
        elif modes:
            self.portals = np.zeros((2 * self.modes, self.dim))
            self.gates = np.zeros((self.modes, self.dim))
            self.back = np.zeros((2 * self.modes, self.dim, self.dim))
            self.omega = np.array([mode.omega for mode in modes])
            self.cap = np.array([mode.energy_cap for mode in modes])
            self.pairs = np.arange(3, self.dim, 2)
            for i, mode in enumerate(modes):
                stop = mode.start_idx - 2
                rows = slice(2 * i, 2 * i + 2)
                self.portals[rows, :stop] = mode.portal_mat[2:].T.numpy()
                self.gates[i, :stop] = mode.gate_vec[2:].numpy()
                self.back[2 * i, :stop, :stop] = mode.back_skew_1[2:, 2:].numpy()
                self.back[2 * i + 1, :stop, :stop] = mode.back_skew_2[2:, 2:].numpy()
            self.back_flat = self.back.reshape(2 * self.modes, -1)

    @staticmethod
    def _base_generator(z: np.ndarray) -> np.ndarray:
        a, b, c = (EULER_SCALE * z * INERTIA + PRECESSION).T
        result = np.zeros((len(z), 3, 3))
        result[:, 0, 1], result[:, 0, 2], result[:, 1, 2] = -c, b, -a
        result[:, 1, 0], result[:, 2, 0], result[:, 2, 1] = c, -b, a
        return result

    def generator(self, z: np.ndarray, include_backreaction: bool = True) -> np.ndarray:
        """Skew representation for a batch of noncore states."""
        if not self.modes:
            return self._base_generator(z)
        if self.slaved:
            return self._observable_generator(z)

        result = np.zeros((len(z), self.dim, self.dim))
        result[:, :3, :3] = self._base_generator(z[:, :3])
        mode_state = z[:, 3:].reshape(len(z), self.modes, 2)
        gate = np.tanh(z @ self.gates.T)
        energy = np.square(mode_state).sum(axis=-1)
        capped = np.maximum(0.0, 1.0 - energy / self.cap)
        portal = (capped * gate).repeat(2, axis=1)[..., None] * self.portals
        result[:, 3:, :] += portal
        result[:, :, 3:] -= portal.swapaxes(-1, -2)
        omega = self.omega * (1.0 + 0.25 * gate)
        result[:, self.pairs, self.pairs + 1] -= omega
        result[:, self.pairs + 1, self.pairs] += omega
        if include_backreaction:
            result += (z[:, 3:] @ self.back_flat).reshape(result.shape)
        return result

    def last_mode_base_effect(self, z: np.ndarray) -> np.ndarray:
        """Last pair's instantaneous contribution to the three original frontier velocities."""
        if self.slaved:
            return np.zeros((len(z), 3))
        w = z[:, -2:]
        gate = np.tanh(z @ self.gates[-1])
        capped = np.maximum(0.0, 1.0 - np.square(w).sum(axis=1) / self.cap[-1])
        portal = -(gate * capped)[:, None] * (w @ self.portals[-2:, :3])
        back = (w @ self.back_flat[-2:]).reshape(len(z), self.dim, self.dim)
        return portal + (back[:, :3] @ z[..., None])[..., 0]

    def latent(self, z: np.ndarray) -> np.ndarray:
        """Undo the observable lift on its graph."""
        if not self.slaved:
            return z[:, :3]
        head = z[:, :3]
        radii = np.linalg.norm(head, axis=1)
        total = np.linalg.norm(z, axis=1)
        if np.any((radii == 0.0) & (total > 0.0)):
            raise ValueError("A nonzero observable lift requires a base direction")
        scale = np.divide(total, radii, out=np.ones_like(radii), where=radii > 0.0)
        return head * scale[:, None]

    def observable_values(self, head: np.ndarray, energy: np.ndarray) -> np.ndarray:
        quadratic = np.einsum("bi,kij,bj->bk", head, self.observable_matrices, head)
        return quadratic - energy[:, None] * self.observable_offsets

    def lift(self, latent: np.ndarray) -> np.ndarray:
        """Invert r² + ||Phi(r n)||² = ||latent||² using its unique positive root."""
        r = np.linalg.norm(latent, axis=1)
        energy = np.square(r)
        unit = np.divide(latent, r[:, None], out=np.zeros_like(latent), where=r[:, None] > 0.0)
        coefficients = self.observable_values(unit, np.zeros_like(r))
        offset = energy[:, None] * self.observable_offsets
        a = np.square(coefficients).sum(axis=1)
        b = 1.0 - 2.0 * (coefficients * offset).sum(axis=1)
        c = energy - np.square(offset).sum(axis=1)
        if np.any(c < 0.0):
            raise ValueError("Observable offsets exceed the available frontier energy")
        radius_sq = 2.0 * c / (b + np.sqrt(b * b + 4.0 * a * c))
        head = unit * np.sqrt(radius_sq)[:, None]
        return np.concatenate((head, self.observable_values(head, energy)), axis=1)

    def _observable_generator(self, z: np.ndarray) -> np.ndarray:
        """Continuous skew lift on the polynomial graph, including its radial compensation."""
        head = z[:, :3]
        tail = z[:, 3:]
        result = np.zeros((len(z), self.dim, self.dim))
        result[:, :3, :3] = self._base_generator(self.latent(z))
        angular = (result[:, :3, :3] @ head[..., None])[..., 0]
        jac = 2.0 * np.einsum("kij,bj->bki", self.observable_matrices, head)
        jac_angular = (jac @ angular[..., None])[..., 0]
        jac_head = (jac @ head[..., None])[..., 0]
        radii_sq = np.square(head).sum(axis=1)
        denominator = radii_sq + (tail * jac_head).sum(axis=1)
        radial = np.divide(-(tail * jac_angular).sum(axis=1), denominator,
                           out=np.zeros_like(radii_sq), where=radii_sq > 0.0)
        tail_velocity = jac_angular + radial[:, None] * jac_head
        tail_per_radius = np.divide(tail_velocity, radii_sq[:, None],
                                   out=np.zeros_like(tail_velocity), where=radii_sq[:, None] > 0.0)
        portal = head[..., None] * tail_per_radius[:, None, :]
        result[:, :3, 3:] = -portal
        result[:, 3:, :3] = portal.swapaxes(-1, -2)
        return result

    @staticmethod
    def _midpoint(z: np.ndarray, dt: float, generator, eye: np.ndarray) -> np.ndarray:
        """Solve the implicit midpoint equation, then apply its orthogonal Cayley map."""
        half = dt / 2.0
        mid = z
        for _ in range(MIDPOINT_MAX_ITERS):
            j = generator(mid)
            updated = z + half * (j @ mid[..., None])[..., 0]
            if np.max(np.abs(updated - mid)) <= MIDPOINT_TOL:
                hj = half * j
                rhs = z + (hj @ z[..., None])[..., 0]
                return np.linalg.solve(eye - hj, rhs[..., None])[..., 0]
            mid = updated
        raise RuntimeError(f"Cayley midpoint did not converge at dt={dt:g}")

    def step(self, states: np.ndarray, dt: float, include_backreaction: bool = True) -> np.ndarray:
        """Step one or more full states. The observable arm lifts the base Cayley step."""
        core = advance_core(states[:, :2], dt)
        z = states[:, 2:]
        if self.slaved:
            next_z = self.lift(self._midpoint(self.latent(z), dt, self._base_generator, self.base_eye))
        elif not self.modes:
            next_z = self._midpoint(z, dt, self._base_generator, self.base_eye)
        else:
            next_z = self._midpoint(z, dt, lambda mid: self.generator(mid, include_backreaction), self.eye)
        return np.concatenate((core, next_z), axis=1)
