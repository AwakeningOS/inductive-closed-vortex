"""CPU invariant and diagnostic tests for the closed-vortex engine."""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch

from src.cayley import cayley_step, is_skew_symmetric
from src.diagnostics import (
    lyapunov_rollout,
    non_koopman_unexplained_variance,
    split_spectrum,
    verify_core_trajectory_invariance,
)
from src.dynamics import euler_hamiltonian
from src.inductive_universe import InductiveClosedVortex, UniverseConfig
from src.selection import evaluate_trial
from src.subspace_protection import OrthogonalCoreProjector, reclaim_mode_energy_orthogonally


DTYPE = torch.float64
DT = 0.06


def evolve(mode: str, windows: int, seed: int = 11, window: int = 96) -> InductiveClosedVortex:
    universe = InductiveClosedVortex(UniverseConfig(mode=mode, seed=seed, sat_warmup_steps=window))
    for _ in range(windows * window):
        universe.step()
    return universe


class OrthogonalInvariantTests(unittest.TestCase):
    def test_consolidation_preserves_entire_operator(self) -> None:
        rng = torch.Generator().manual_seed(10)
        projection = OrthogonalCoreProjector(8, torch.eye(8, 2, dtype=DTYPE))
        frozen = torch.randn(4, 8, generator=rng, dtype=DTYPE)
        weights = torch.randn(4, 8, generator=rng, dtype=DTYPE)
        before = frozen + weights @ projection.projector_perp()
        for _ in range(3):
            direction = torch.randn(8, generator=rng, dtype=DTYPE)
            frozen, weights, consolidated = projection.consolidate_direction(direction, frozen, weights)
            self.assertTrue(consolidated)
        after = frozen + weights @ projection.projector_perp()
        self.assertLess(float((after - before).abs().max()), 1e-14)
        self.assertLess(float((weights @ projection.u_basis).abs().max()), 1e-14)

    def test_prune_conserves_energy_and_protected_coordinates(self) -> None:
        basis = torch.eye(5, 2, dtype=DTYPE)
        basis = torch.cat((basis, torch.tensor([[0.0], [0.0], [0.6], [0.8], [0.0]], dtype=DTYPE)), dim=1)
        for retained in (torch.tensor([0.2, 0.4, 0.5, 0.6, 0.1], dtype=DTYPE), basis[:, 2]):
            with self.subTest(retained=retained):
                projection = OrthogonalCoreProjector(5, basis)
                projection.expand_dimension(2)
                x = torch.cat((retained, torch.tensor([0.1, -0.3], dtype=DTYPE)))
                protected = projection.u_basis.T @ x
                reclaimed = reclaim_mode_energy_orthogonally(x, projection)
                projection.truncate_tail_dimensions(2)
                self.assertLess(float((projection.u_basis.T @ reclaimed - protected).abs().max()), 1e-15)
                self.assertLess(float((reclaimed.square().sum() - x.square().sum()).abs()), 1e-14)

    def test_prune_requires_a_retained_free_direction(self) -> None:
        projection = OrthogonalCoreProjector(5, torch.eye(5, dtype=DTYPE))
        projection.expand_dimension(2)
        with self.assertRaisesRegex(ValueError, "free direction"):
            reclaim_mode_energy_orthogonally(torch.ones(7, dtype=DTYPE), projection)
        self.assertEqual(projection.dim, 7)

    def test_nlms_contraction_at_high_regressor_norm(self) -> None:
        u = evolve("unpruned_tape", 22)
        self.assertEqual(u.dim, 25)
        self.assertLess(u.max_plastic_norm, 20.0)
        self.assertLess(u.max_frozen_predictor_norm, 20.0)
        rng = torch.Generator().manual_seed(404)
        sample = 100.0 * torch.randn(u.dim, generator=rng, dtype=DTYPE)
        correction = torch.tensor([0.0, 0.0, 0.3, -0.2, 0.7], dtype=DTYPE)
        target = u.predict_base_velocity(sample) + correction
        p = u.core_proj.project_perp_vec(sample)
        step = u.cfg.lr_plastic / (1.0 + float(p @ p))
        gain = step * float(p @ p)
        decay = step * u.cfg.plastic_ridge * (u.w_plastic @ p)
        u._plastic_update(sample, correction)
        residual = target - u.predict_base_velocity(sample)
        torch.testing.assert_close(residual, (1.0 - gain) * correction + decay, rtol=0, atol=1e-12)
        self.assertLess(float((u.w_plastic @ u.core_proj.u_basis).abs().max()), 1e-13)


class ClosedFlowTests(unittest.TestCase):
    def test_base_cayley_map_and_two_integrals(self) -> None:
        u = InductiveClosedVortex(UniverseConfig(mode="fixed_closed"))
        self.assertTrue(is_skew_symmetric(u.generator_matrix(u.x)))
        new, _ = u.flow_step(u.x)
        reference, _ = cayley_step(u.generator_matrix, u.x, dt=DT, midpoint_iters=12)
        torch.testing.assert_close(new, reference, atol=2e-15, rtol=0)
        recovered, _ = u.flow_step(new, dt=-DT)
        torch.testing.assert_close(recovered, u.x, atol=2e-15, rtol=0)
        x = u.x.numpy()[None]
        initial_energy = float(np.square(x).sum())
        initial_h = float(euler_hamiltonian(x[0, 2:]))
        for _ in range(1800):
            x = u.flow.step(x, DT)
            self.assertLess(abs(float(np.square(x).sum()) - initial_energy), 1e-12)
            self.assertLess(abs(float(euler_hamiltonian(x[0, 2:])) - initial_h), 1e-12)

    def test_observable_arm_is_an_exact_graph_over_the_fixed_frontier(self) -> None:
        fixed = evolve("fixed_closed", 12)
        slaved = evolve("koopman_slaved", 12)
        self.assertGreater(slaved.dim, fixed.dim)
        x = slaved.x[None].numpy()
        latent = slaved.flow.latent(x[:, 2:])
        np.testing.assert_allclose(latent[0], fixed.x[2:].numpy(), atol=2e-12, rtol=0)
        lifted = slaved.flow.lift(latent)
        np.testing.assert_allclose(lifted, x[:, 2:], atol=2e-15, rtol=0)
        self.assertLess(slaved.max_energy_drift, 1e-12)
        self.assertTrue(is_skew_symmetric(slaved.generator_matrix(slaved.x)))
        self.assertTrue(torch.equal(slaved.generator_matrix(slaved.x),
                                    slaved.generator_matrix(slaved.x, include_backreaction=False)))
        dt = 1e-5
        ahead, _ = slaved.flow_step(slaved.x, dt=dt)
        behind, _ = slaved.flow_step(slaved.x, dt=-dt)
        torch.testing.assert_close((ahead - behind) / (2 * dt), slaved.generator_matrix(slaved.x) @ slaved.x,
                                   atol=2e-9, rtol=0)

    def test_actual_growing_and_pruning_arms_preserve_the_core(self) -> None:
        for mode in ("unpruned_tape", "icv_full"):
            with self.subTest(mode=mode):
                u = evolve(mode, 22)
                event_types = {e["event"] for e in u.events_log}
                self.assertIn("spawn", event_types)
                self.assertIn("consolidate" if mode == "unpruned_tape" else "prune_mdl", event_types)
                self.assertLess(u.max_energy_drift, 1e-12)
                self.assertLess(u.max_core_trajectory_error, 1e-13)
                self.assertLess(u.max_core_predictor_error, 1e-13)
                self.assertLess(u.max_plastic_protected_leak, 1e-13)
                self.assertLess(max(verify_core_trajectory_invariance(u)), 1e-13)
                for event in u.events_log:
                    if event["event"] == "prune_mdl":
                        self.assertLess(event["energy_error"], 1e-14)
                        self.assertLess(event["protected_error"], 1e-15)
                    if event.get("predictor_shock") is not None:
                        self.assertLess(event["predictor_shock"], 1e-13)

    def test_grammar_arms_share_initial_trial_and_only_full_learns(self) -> None:
        frozen = evolve("icv_fixed_G", 8, window=160)
        full = evolve("icv_full", 8, window=160)
        self.assertGreater(len(full.meta_gen.history), 1)
        self.assertEqual(frozen.events_log[0], full.events_log[0])
        self.assertTrue(torch.equal(frozen.meta_gen.initial_bias, frozen.meta_gen.b_g))
        self.assertEqual(float(frozen.meta_gen.w_g.norm()), 0.0)
        self.assertGreater(float((full.meta_gen.b_g - full.meta_gen.initial_bias).norm()), 0.0)
        self.assertGreater(float(full.meta_gen.w_g.norm()), 0.0)


class DiagnosticTests(unittest.TestCase):
    def test_regular_frontier_exhibits_shear_with_decaying_slope(self) -> None:
        u = InductiveClosedVortex(UniverseConfig(mode="fixed_closed", seed=11))
        data, _, _ = lyapunov_rollout(u, 6000, DT, renorm_every=20, eps=1e-6, seed=777)
        self.assertGreater(data["short_rate"], 0.01)
        self.assertLess(abs(data["late_third_slope"]), 0.006)
        self.assertLess(abs(data["shear_power"] - 1.0), 0.2)

    def test_trial_penalizes_redundant_or_weak_modes_and_rewards_predictive_pair(self) -> None:
        t = torch.arange(384, dtype=DTYPE) * DT
        slow = torch.stack((torch.sin(1.8 * t), torch.cos(1.8 * t)), dim=1)
        fast = torch.stack((torch.sin(3.8 * t), torch.cos(3.8 * t)), dim=1)
        base = torch.cat((torch.zeros(len(t), 2, dtype=DTYPE), slow, slow[:, :1] ** 2), dim=1)
        target = torch.cat((fast, fast[:, :1] - fast[:, 1:]), dim=1)

        def score(pair: torch.Tensor, coupling: float) -> dict:
            xs = torch.cat((base, pair), dim=1)
            return evaluate_trial(xs, target, target, xs, coupling * target, 1.0, 0.038)

        strong = score(fast, 0.20)
        self.assertTrue(strong["eligible"])
        self.assertGreater(strong["mdl_fitness"], 0)
        weak = score(fast * 1e-4, 1e-4)
        self.assertIn("low_activity", weak["eligibility_failures"])
        self.assertIn("weak_coupling", weak["eligibility_failures"])
        redundant = score(slow, 0.20)
        self.assertIn("near_1_to_1_lock", redundant["eligibility_failures"])
        self.assertLess(redundant["mdl_fitness"], 0)

    def test_polynomial_and_spectral_controls(self) -> None:
        t = torch.arange(12000, dtype=DTYPE) * DT
        phase = 2 * math.pi * 0.173 * t
        x, y = phase.sin(), phase.cos()
        independent = (math.sqrt(2.0) * phase).sin()
        base = torch.stack((x, y, (2 * phase).sin()), dim=1)
        graph = torch.stack((x * y, y.square() - 0.5, x ** 3), dim=1)
        self.assertLess(non_koopman_unexplained_variance(base, graph), 1e-10)
        self.assertGreater(non_koopman_unexplained_variance(base, independent[:, None]), 0.95)
        self.assertFalse(split_spectrum(base, DT)["nonharmonic_lines_hz"])
        mixed = torch.cat((base, independent[:, None]), dim=1)
        self.assertTrue(split_spectrum(mixed, DT)["nonharmonic_lines_hz"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
