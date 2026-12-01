"""Closed skew flow, orthogonal velocity learning, and endogenous structural trials."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
import torch

from .dynamics import FrontierFlow, advance_core
from .meta_generator import CandidateRecipe, GenerativeGrammarConfig, SelfEvolvingGenerator
from .selection import evaluate_trial, power_entropy, tapered_power
from .subspace_protection import OrthogonalCoreProjector, reclaim_mode_energy_orthogonally


EngineMode = Literal["fixed_closed", "koopman_slaved", "unpruned_tape", "icv_fixed_G", "icv_full"]


@dataclass
class SymplecticVortexMode:
    """Two-coordinate oscillator with portals and lower-space backreaction."""

    mode_id: int
    start_idx: int
    omega: float
    portal_mat: torch.Tensor
    gate_vec: torch.Tensor
    back_skew_1: torch.Tensor
    back_skew_2: torch.Tensor
    energy_cap: float
    observable_matrices: np.ndarray | None = None
    observable_offsets: np.ndarray | None = None
    consolidated: bool = False


@dataclass
class UniverseConfig:
    mode: EngineMode = "icv_full"
    d_core: int = 2
    d_frontier_init: int = 3
    max_dim: int = 25
    dt: float = 0.06
    lr_plastic: float = 0.85
    plastic_ridge: float = 0.04
    err_trigger: float = 0.015
    sat_warmup_steps: int = 384
    seed: int = 42

    def __post_init__(self) -> None:
        if (self.d_core, self.d_frontier_init) != (2, 3):
            raise ValueError("The birth system requires a 2D core and a 3D Euler frontier")
        if self.max_dim < 5 or self.sat_warmup_steps < 32:
            raise ValueError("Require max_dim ≥ 5 and at least 32 steps per window")
        if not math.isfinite(self.dt) or self.dt <= 0.0 or not 0.0 <= self.lr_plastic < 2.0:
            raise ValueError("Require finite dt > 0 and NLMS learning rate in [0, 2)")
        if not 0.0 <= self.plastic_ridge <= 1.0:
            raise ValueError("Require NLMS ridge weight in [0, 1]")
        if not math.isfinite(self.err_trigger) or self.err_trigger < 0.0:
            raise ValueError("Require a finite nonnegative residual threshold")


class InductiveClosedVortex:
    """An autonomous engine with a protected birth oscillator and learned mode couplings."""

    def __init__(self, cfg: UniverseConfig | None = None) -> None:
        self.cfg = cfg or UniverseConfig()
        self.rng = torch.Generator(device="cpu").manual_seed(self.cfg.seed)
        self.d_core = self.cfg.d_core
        self.d_0 = self.d_core + self.cfg.d_frontier_init
        self.omega_core = 1.0
        self.omega_front_base = 1.20

        x_core = torch.tensor([0.5, 0.0], dtype=torch.float64)
        jitter = 0.12 * torch.randn(3, generator=self.rng, dtype=torch.float64)
        raw_front = torch.tensor([0.62, 0.55, 0.48], dtype=torch.float64) + jitter
        x_front = raw_front / raw_front.norm() * math.sqrt(0.75)
        self.x = torch.cat((x_core, x_front))
        self.initial_state = self.x.clone()
        self.initial_energy = float(self.x.square().sum())
        self._core_reference = x_core.numpy().copy()

        birth_basis = torch.eye(self.d_0, self.d_core, dtype=torch.float64)
        self.core_proj = OrthogonalCoreProjector(self.d_0, initial_basis=birth_basis)
        self.m_frozen = torch.zeros((self.d_0, self.d_0), dtype=torch.float64)
        self.m_frozen[0, 1] = -self.omega_core
        self.m_frozen[1, 0] = self.omega_core
        self.w_plastic = torch.zeros_like(self.m_frozen)

        self.modes: list[SymplecticVortexMode] = []
        self.flow = FrontierFlow(self.modes, self.cfg.mode == "koopman_slaved")
        self.meta_gen = SelfEvolvingGenerator(
            GenerativeGrammarConfig(evolve_grammar=self.cfg.mode == "icv_full", seed=self.cfg.seed + 99)
        )
        self._pending_recipe: CandidateRecipe | None = None
        self._trial_midpoint_weights: torch.Tensor | None = None
        self._buf_x: list[torch.Tensor] = []
        self._buf_v0: list[torch.Tensor] = []
        self.step_count = 0
        self.events_log: list[dict] = []
        self.capacity_windows = 0
        self.max_energy_drift = 0.0
        self.max_core_trajectory_error = 0.0
        self.max_core_predictor_error = 0.0
        self.max_plastic_protected_leak = 0.0
        self.max_plastic_norm = 0.0
        self.max_frozen_predictor_norm = float(self.m_frozen.norm())
        self.max_dimension = self.d_0
        self.max_window_nmse = 0.0

    @property
    def dim(self) -> int:
        return int(self.x.numel())

    @property
    def has_pending_trial(self) -> bool:
        return self._pending_recipe is not None

    def generator_matrix(self, state: torch.Tensor, include_backreaction: bool = True) -> torch.Tensor:
        """Continuous skew representation, with the decoupled birth-core block."""
        j = torch.zeros((state.numel(), state.numel()), dtype=state.dtype, device=state.device)
        j[0, 1], j[1, 0] = -self.omega_core, self.omega_core
        j[2:, 2:] = torch.from_numpy(self.flow.generator(state[None, 2:].numpy(), include_backreaction)[0])
        return j

    def predict_base_velocity(self, state: torch.Tensor) -> torch.Tensor:
        return self.m_frozen @ state + self.w_plastic @ self.core_proj.project_perp_vec(state)

    def predictor_matrix(self) -> torch.Tensor:
        return self.m_frozen + self.w_plastic @ self.core_proj.projector_perp()

    def flow_step(
        self, state: torch.Tensor, dt: float | None = None, include_backreaction: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance only the state using the current structure."""
        dt = self.cfg.dt if dt is None else dt
        next_state = torch.from_numpy(self.flow.step(state[None, :].numpy(), dt, include_backreaction)[0])
        return next_state, (next_state - state) / dt

    def _plastic_update(self, state: torch.Tensor, error: torch.Tensor) -> None:
        p = self.core_proj.project_perp_vec(state)
        update = self.cfg.lr_plastic / (1.0 + torch.dot(p, p))
        self.w_plastic = (1.0 - update * self.cfg.plastic_ridge) * self.w_plastic + update * torch.outer(error, p)
        # Explicit right projection arrests accumulated roundoff on already protected axes.
        basis = self.core_proj.u_basis
        self.w_plastic -= (self.w_plastic @ basis) @ basis.T

    def _record_state_invariants(self) -> None:
        self.max_energy_drift = max(self.max_energy_drift, abs(float(self.x.square().sum()) - self.initial_energy))
        self.max_core_trajectory_error = max(
            self.max_core_trajectory_error, float(np.max(np.abs(self.x[:2].numpy() - self._core_reference)))
        )
        expected = torch.stack((-self.x[1], self.x[0]))
        actual = self.predict_base_velocity(self.x)[:2]
        self.max_core_predictor_error = max(self.max_core_predictor_error, float((actual - expected).abs().max()))
        leak = float((self.w_plastic @ self.core_proj.u_basis).abs().max())
        self.max_plastic_protected_leak = max(self.max_plastic_protected_leak, leak)
        self.max_plastic_norm = max(self.max_plastic_norm, float(self.w_plastic.norm()))

    def _consolidate_dominant_plastic_axis(self, xs: torch.Tensor, vs: torch.Tensor) -> dict:
        """Freeze a well-excited direction if its current contribution helps on the held-out block."""
        result = {
            "predictor_shock": None, "predictor_direction_nmse_gain": None,
            "predictor_direction_power": None, "predictor_direction_postfit_nmse_gain": None,
        }
        if self.core_proj.free_rank <= 1 or self._trial_midpoint_weights is None:
            return result
        perp = self.core_proj.projector_perp()
        snapshot = self._trial_midpoint_weights @ perp
        if float(snapshot.norm()) <= 1e-6:
            return result
        _, _, vh = torch.linalg.svd(snapshot, full_matrices=False)
        direction = vh[0]
        coordinates = xs @ direction
        power = float(coordinates.square().mean()) / self.initial_energy
        scale = float(vs.square().mean()) + 1e-12

        def score(weights: torch.Tensor) -> float:
            contribution = torch.outer(coordinates, (weights @ direction)[self.d_core:])
            residual = vs - xs @ (self.m_frozen + weights)[self.d_core:].T
            return float(((residual + contribution).square() - residual.square()).mean()) / scale

        effective = self.w_plastic @ perp
        gain, postfit_gain = score(snapshot), score(effective)
        result.update(predictor_direction_nmse_gain=gain, predictor_direction_power=power,
                      predictor_direction_postfit_nmse_gain=postfit_gain)
        if gain <= 5e-4 or postfit_gain <= 0.0 or power < 0.005:
            return result
        before = self.m_frozen + effective
        self.m_frozen, self.w_plastic, ok = self.core_proj.consolidate_direction(
            direction, self.m_frozen, self.w_plastic
        )
        if ok:
            result["predictor_shock"] = float((self.predictor_matrix() - before).abs().max())
            self.max_frozen_predictor_norm = max(self.max_frozen_predictor_norm, float(self.m_frozen.norm()))
        return result

    def _direction(self, vec: torch.Tensor) -> torch.Tensor:
        outside_core = vec.clone()
        outside_core[:self.d_core] = 0.0
        return outside_core / outside_core.norm().clamp_min(1e-12)

    def _random_direction(self) -> torch.Tensor:
        return self._direction(torch.randn(self.dim, generator=self.rng, dtype=torch.float64))

    def _observable_pair(self, col1: torch.Tensor, col2: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Two birth-anchored quadratic observables on the original frontier."""
        frame, _ = np.linalg.qr(torch.stack((col1[2:5], col2[2:5]), dim=1).numpy(), mode="complete")
        capacity = (self.cfg.max_dim - self.d_0) // 2
        energy = float(self.x[self.d_core:].square().sum())
        scale = min(0.24, 0.5 / math.sqrt(2 * capacity * energy))
        forms = [np.outer(frame[:, i], frame[:, i + 1]) for i in range(2)]
        forms = scale * np.stack([(a + a.T) / 2.0 for a in forms])
        head = self.x[2:5].numpy()
        offsets = np.einsum("i,kij,j->k", head, forms, head) / energy
        return forms, offsets

    def _spawn_candidate_mode(self, cov: torch.Tensor, nmse: float, entropy: float) -> None:
        energy_ratio = float(self.core_proj.project_perp_vec(self.x).square().sum()) / self.initial_energy
        recipe = self.meta_gen.propose_recipe(self.dim, nmse, entropy, energy_ratio)
        _, sigma, vh = torch.linalg.svd(cov, full_matrices=False)
        emp1, emp2 = self._direction(vh[0]), self._direction(vh[1])
        random1, random2 = self._random_direction(), self._random_direction()
        alignment = recipe.cov_alignment
        col1 = self._direction(alignment * emp1 + (1.0 - alignment) * random1)
        mixed2 = alignment * emp2 + (1.0 - alignment) * random2
        col2 = self._direction(mixed2 - torch.dot(col1, mixed2) * col1)
        p1, p2 = self._random_direction(), self._random_direction()

        def back(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
            return recipe.backreaction_gain * (torch.outer(p, q) - torch.outer(q, p))

        mode = SymplecticVortexMode(
            mode_id=self.meta_gen.proposals_total,
            start_idx=self.dim,
            omega=self.omega_front_base * recipe.freq_detuning,
            portal_mat=recipe.portal_gain * torch.stack((col1, col2), dim=1),
            gate_vec=emp1,
            back_skew_1=back(p1, emp1),
            back_skew_2=back(p2, emp2),
            energy_cap=recipe.energy_cap_share * self.initial_energy,
        )
        if self.cfg.mode == "koopman_slaved":
            mode.observable_matrices, mode.observable_offsets = self._observable_pair(col1, col2)

        e_before = float(self.x.square().sum())
        self.x = torch.cat((self.x, self.x.new_zeros(2)))
        self.core_proj.expand_dimension(2)
        self.m_frozen = torch.cat((self.m_frozen, self.m_frozen.new_zeros((self.d_0, 2))), dim=1)
        self.w_plastic = torch.cat((self.w_plastic, self.w_plastic.new_zeros((self.d_0, 2))), dim=1)
        self.modes.append(mode)
        self.flow = FrontierFlow(self.modes, self.cfg.mode == "koopman_slaved")
        self._pending_recipe = recipe
        self.max_dimension = max(self.max_dimension, self.dim)
        overlap = vh[:2] @ torch.stack((col1, col2), dim=1)
        self.events_log.append({
            "step": self.step_count,
            "event": "spawn",
            "mode_id": mode.mode_id,
            "new_dim": self.dim,
            "energy_error": abs(float(self.x.square().sum()) - e_before),
            "trigger_nmse": nmse,
            "residual_cov_singular_values": sigma.tolist(),
            "portal_empirical_overlap": float(overlap.square().sum() / 2.0),
            "omega": mode.omega,
            **recipe.audit(),
        })

    def _judge_candidate(self, xs: torch.Tensor, vs: torch.Tensor, recipe: CandidateRecipe) -> None:
        candidate = self.modes[-1]
        # Leave the first eighth for the zero-embedded mode to start moving.
        start = len(xs) // 8
        xs, vs = xs[start:], vs[start:]
        vs_front = vs[:, self.d_core:]
        raw_residual = vs_front - xs @ self.m_frozen[self.d_core:].T
        projected_xs = xs @ self.core_proj.projector_perp()
        base_effect = torch.from_numpy(self.flow.last_mode_base_effect(xs[:, self.d_core:].numpy()))
        result = evaluate_trial(
            xs, vs_front, raw_residual, projected_xs, base_effect,
            self.initial_energy, self.meta_gen.cfg.mdl_cost_per_dim,
        )
        forced = self.cfg.mode in ("unpruned_tape", "koopman_slaved")
        passed = result["eligible"] and result["mdl_fitness"] > 0.0
        survived = forced or passed
        result["selection_pass"] = passed
        result["forced_retention"] = forced
        self.meta_gen.update_from_selection_outcome(recipe, result, survived)

        event = {"step": self.step_count, "mode_id": candidate.mode_id, **result}
        if survived:
            candidate.consolidated = True
            predictor = self._consolidate_dominant_plastic_axis(xs[len(xs) // 2:], vs_front[len(xs) // 2:])
            event.update(event="consolidate", dim=self.dim, **predictor)
        else:
            e_before = float(self.x.square().sum())
            protected_before = self.core_proj.u_basis.T @ self.x
            reclaimed = reclaim_mode_energy_orthogonally(self.x, self.core_proj, tail_dim=2)
            self.core_proj.truncate_tail_dimensions(2)
            self.x = reclaimed
            self.m_frozen = self.m_frozen[:, :-2].contiguous()
            self.w_plastic = self.w_plastic[:, :-2].contiguous()
            self.modes.pop()
            self.flow = FrontierFlow(self.modes, False)
            protected_after = self.core_proj.u_basis.T @ self.x
            event.update(
                event="prune_mdl",
                dim=self.dim,
                energy_error=abs(float(self.x.square().sum()) - e_before),
                protected_error=float((protected_after - protected_before).abs().max()),
            )
        self.events_log.append(event)
        self._pending_recipe = None
        self._trial_midpoint_weights = None

    def _evaluate_window(self) -> None:
        xs, vs = torch.stack(self._buf_x), torch.stack(self._buf_v0)
        out = slice(self.d_core, self.d_0)
        residual = (vs - xs @ self.predictor_matrix().T)[:, out]
        nmse = float(residual.square().mean()) / (float(vs[:, out].square().mean()) + 1e-12)
        self.max_window_nmse = max(self.max_window_nmse, nmse)

        if self.has_pending_trial:
            self._judge_candidate(xs, vs, self._pending_recipe)
        elif self.cfg.mode != "fixed_closed" and nmse > self.cfg.err_trigger:
            if self.dim + 2 <= self.cfg.max_dim:
                sample = xs @ self.core_proj.projector_perp()
                cov = (residual - residual.mean(dim=0)).T @ (sample - sample.mean(dim=0)) / len(xs)
                self._spawn_candidate_mode(cov, nmse, power_entropy(tapered_power(vs[:, out])))
            else:
                self.capacity_windows += 1

    def step(self) -> dict[str, float]:
        """Advance one closed-system step and update the velocity self-model."""
        previous = self.x
        self.x, velocity = self.flow_step(previous)
        base_velocity = velocity[:self.d_0]
        error = base_velocity - self.predict_base_velocity(previous)
        error[:self.d_core] = 0.0
        self._plastic_update(previous, error)

        self._core_reference = advance_core(self._core_reference, self.cfg.dt)
        self.step_count += 1
        self._buf_x.append(previous)
        self._buf_v0.append(base_velocity)
        self._record_state_invariants()
        window = self.cfg.sat_warmup_steps
        if self.has_pending_trial and len(self._buf_x) == window // 8 + (window - window // 8) // 2:
            self._trial_midpoint_weights = self.w_plastic.clone()
        if len(self._buf_x) == window:
            self._evaluate_window()
            self._buf_x.clear()
            self._buf_v0.clear()
            self._record_state_invariants()

        return {
            "dim": float(self.dim),
            "consolidated_rank": float(self.core_proj.num_consolidated),
            "energy_drift": abs(float(self.x.square().sum()) - self.initial_energy),
            "inst_err_sq": float(error.square().sum()),
        }
