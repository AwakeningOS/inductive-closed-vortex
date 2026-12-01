"""Matched long runs, covariance ablation and same-snapshot generator interventions."""

from __future__ import annotations

import copy
from dataclasses import asdict
import hashlib
from itertools import product
import math

import numpy as np
import torch

from src.dynamics import FrontierFlow
from src.inductive_universe import InductiveClosedVortex, UniverseConfig
from .grammar import RuleTable, compose


SEEDS = (11, 22, 33, 44, 55, 66, 77, 88)
ARMS = ("icv_fixed_G", "icv_param_G_long", "icv_syntactic_G", "cov_aligned", "icv_random_proposal")
BLOCKS = {"first20": (0, 20), "middle40": (20, 60), "last20": (60, 80),
          "after20": (20, 80), "all80": (0, 80)}


def digest_arrays(*arrays) -> str:
    h = hashlib.sha256()
    for array in arrays:
        v = np.ascontiguousarray(array)
        h.update(str((v.dtype.str, v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def mode_arrays(mode):
    return (mode.portal_mat, mode.gate_vec, mode.back_skew_1, mode.back_skew_2,
            np.array([mode.omega, mode.energy_cap]))


def unit(v):
    n = v.norm()
    if n < 1e-12:
        raise ArithmeticError("degenerate frame")
    return v / n


def set_frame(mode, cov, recipe, seed: int, trial: int, empirical: bool):
    """Match the two portal norms, gate norm and both feedback Frobenius norms exactly."""
    d = cov.shape[1] - 2
    rng = np.random.default_rng([seed, trial, 7919])
    gaussian = torch.from_numpy(rng.standard_normal((d, 4)))
    if empirical:
        _, _, vh = torch.linalg.svd(cov[:, 2:], full_matrices=False)
        a, b = vh[:2]
    else:
        a = unit(gaussian[:, 0])
        b = unit(gaussian[:, 1] - torch.dot(a, gaussian[:, 1]) * a)
    pad = lambda v: torch.cat((v.new_zeros(2), v))
    mode.portal_mat = recipe.portal_gain * torch.stack((pad(a), pad(b)), dim=1)
    mode.gate_vec = pad(a)
    feedback = []
    for v, anchor in zip(gaussian[:, 2:].T, (a, b)):
        p = pad(unit(v - torch.dot(v, anchor) * anchor))
        q = pad(anchor)
        feedback.append(recipe.backreaction_gain * (torch.outer(p, q) - torch.outer(q, p)))
    mode.back_skew_1, mode.back_skew_2 = feedback
    recipe.cov_alignment = float(empirical)


class RevisionUniverse(InductiveClosedVortex):
    def __init__(self, arm: str, seed: int, window: int = 384):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__(UniverseConfig(mode="icv_full" if arm == "icv_param_G_long" else "icv_fixed_G",
                                        seed=seed, max_dim=165, sat_warmup_steps=window))
        self.arm = arm
        self.table = RuleTable(seed + 1009) if arm == "icv_syntactic_G" else None
        self.capture_trial = 0
        self.probe = None
        self.used = None

    def _spawn_candidate_mode(self, cov, nmse, entropy):
        if self.meta_gen.proposals_total + 1 == self.capture_trial:
            self.capture_trial = 0
            self.probe = (copy.deepcopy(self), cov.clone(), nmse, entropy)
        super()._spawn_candidate_mode(cov, nmse, entropy)
        recipe, mode = self._pending_recipe, self.modes[-1]
        event = self.events_log[-1]
        if self.arm in ("icv_random_proposal", "cov_aligned"):
            set_frame(mode, cov, recipe, self.cfg.seed, mode.mode_id, self.arm == "cov_aligned")
        if self.table is not None:
            context = float(recipe.context_feat[1])
            index, word = self.table.select(context)
            self.used = (index, word, context)
            compose(mode, word, recipe)
            event.update(regime=index, word=word, structure_before=self.table.structure())
        if self.arm not in ("icv_fixed_G", "icv_param_G_long"):
            self.flow = FrontierFlow(self.modes, False)
        _, _, vh = torch.linalg.svd(cov[:, 2:], full_matrices=False)
        frame = mode.portal_mat[2:] / recipe.portal_gain
        event.update(omega=mode.omega, cov_alignment=recipe.cov_alignment,
                     portal_empirical_overlap=float((vh[:2] @ frame).square().sum() / 2),
                     frame_gram_error=float((frame.T @ frame - torch.eye(2, dtype=frame.dtype)).abs().max()),
                     gate_norm=float(mode.gate_vec.norm()),
                     feedback_norms=[float(s.norm()) for s in (mode.back_skew_1, mode.back_skew_2)],
                     operator_sha256=digest_arrays(*mode_arrays(mode)))

    def _judge_candidate(self, xs, vs, recipe):
        super()._judge_candidate(xs, vs, recipe)
        if self.table is not None:
            row = self.meta_gen.history[-1]
            self.table.record(*self.used, row["selection_reward"], row["survived"], row["proposal_idx"])
            row["structure_after"] = self.table.structure()
            row["regime"], row["word"], _ = self.used


def probe_policy(probe, table: RuleTable, draws: int = 8, steps: int = 96):
    base, cov, nmse, entropy = probe
    frozen_arrays = [base.x, base.core_proj.u_basis, base.m_frozen, base.w_plastic, cov,
                     base.rng.get_state(), base.meta_gen.rng.get_state()]
    for mode in base.modes:
        frozen_arrays.extend(mode_arrays(mode))
    record = {"step": base.step_count, "trial": base.meta_gen.proposals_total + 1,
              "x": base.x.tolist(), "nmse": nmse, "entropy": entropy, "steps": steps,
              "snapshot_sha256": digest_arrays(*frozen_arrays), "draws": []}
    for draw in range(draws):
        def evaluate(policy):
            u = copy.deepcopy(base)
            u.table = copy.deepcopy(policy)
            # Draw zero uses the actual stream at this snapshot. Further paired draws change only innovations.
            if draw:
                u.rng.manual_seed(70001 + 100*base.cfg.seed + draw)
                u.meta_gen.rng.manual_seed(80001 + 100*base.cfg.seed + draw)
            u._spawn_candidate_mode(cov, nmse, entropy)
            mode = u.modes[-1]
            initial = u.x.numpy()[None]
            state = initial
            trace = []
            for _ in range(steps):
                state = u.flow.step(state, u.cfg.dt)
                trace.append(state[0, 2:5])
            return (u.events_log[-1], np.concatenate([np.asarray(v).ravel() for v in mode_arrays(mode)]),
                    np.asarray(trace), digest_arrays(initial, u.core_proj.u_basis, u.m_frozen, u.w_plastic,
                                                      u.rng.get_state(), u.meta_gen.rng.get_state()))
        early = RuleTable(base.cfg.seed + 1009)
        a, op_a, z_a, hash_a = evaluate(early)
        b, op_b, z_b, hash_b = evaluate(table)
        if hash_a != hash_b or a["raw_latent"] != b["raw_latent"]:
            raise AssertionError("snapshot/innovations mismatch")
        if draw == 0:
            sham, _, z_sham, sham_hash = evaluate(early)
            record["sham_max_distance"] = float(np.linalg.norm(z_a-z_sham, axis=1).max())
            assert sham_hash == hash_a and sham["operator_sha256"] == a["operator_sha256"]
        distance = np.linalg.norm(z_a-z_b, axis=1)
        record["draws"].append({"draw": draw, "matched_state_and_stream_sha256": hash_a,
                                "early_word": a["word"], "evolved_word": b["word"],
                                "operators": [a["operator_sha256"], b["operator_sha256"]],
                                "operator_l2": float(np.linalg.norm(op_a-op_b)),
                                "base_distance_1_24_96": [float(distance[t-1]) for t in (1, 24, steps)],
                                "max_base_distance": float(distance.max())})
    return record


def block(history):
    n = len(history)
    return {"n": n, "kept": sum(r["survived"] for r in history),
            "retention": sum(r["survived"] for r in history) / n,
            "fitness": float(np.mean([r["mdl_fitness"] for r in history])),
            "delta_nmse": float(np.mean([r["pred_gain"] for r in history]))}


def run_arm(arm: str, seed: int) -> dict:
    u = RevisionUniverse(arm, seed)
    if u.table is not None:
        u.capture_trial = 41
    # A missing residual trigger can delay a trial. Record the actual window count.
    while len(u.meta_gen.history) < 80 and u.step_count < 320 * u.cfg.sat_warmup_steps:
        u.step()
    h = u.meta_gen.history
    if len(h) != 80 or u.has_pending_trial:
        raise RuntimeError(f"{arm} seed {seed} graded {len(h)} of 80")
    def maximum(field, events):
        return max((e[field] for e in events if e.get(field) is not None), default=0.)
    births = [e for e in u.events_log if e["event"] == "spawn"]
    grades = [e for e in u.events_log if e["event"] != "spawn"]
    invariant = {"energy_drift": u.max_energy_drift, "core_trajectory": u.max_core_trajectory_error,
                 "core_predictor": u.max_core_predictor_error, "protected_leak": u.max_plastic_protected_leak,
                 "birth_energy": maximum("energy_error", births), "prune_energy": maximum("energy_error", grades),
                 "prune_protected": maximum("protected_error", grades), "consolidation_shock": maximum("predictor_shock", grades),
                 "portal_gram": maximum("frame_gram_error", births)}
    return {"arm": arm, "seed": seed, "config": asdict(u.cfg), "policy_config": asdict(u.meta_gen.cfg),
            "initial": u.initial_state.tolist(), "final": u.x.tolist(), "windows": u.step_count // u.cfg.sat_warmup_steps,
            "capacity_windows": u.capacity_windows, "final_dim": u.dim, "max_dim_seen": u.max_dimension,
            "invariants": invariant, "births": births, "grades": grades, "history": h,
            "blocks": {k: block(h[a:b]) for k, (a,b) in BLOCKS.items()},
            "initial_policy_bias": u.meta_gen.initial_bias.tolist(), "final_bias": u.meta_gen.b_g.tolist(),
            "final_weights": u.meta_gen.w_g.tolist(), "policy_displacement": math.hypot(
                float((u.meta_gen.b_g-u.meta_gen.initial_bias).norm()), float(u.meta_gen.w_g.norm())),
            "grammar": u.table.export() if u.table is not None else None,
            "intervention": probe_policy(u.probe, u.table) if u.table is not None else None}


def paired(differences):
    d = np.array(differences, dtype=float)
    observed = abs(d.sum())
    permutations = np.asarray(list(product((-1, 1), repeat=len(d)))) @ d
    return {"per_seed": d.tolist(), "mean": float(d.mean()),
            "positive_zero_negative": [int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())],
            "sign_flip_two_sided_p": float(np.mean(np.abs(permutations) >= observed - 1e-12))}


def comparisons(runs):
    lookup = {(r["seed"], r["arm"]): r["blocks"] for r in runs}
    pairs = [("cov_aligned", "icv_random_proposal"), ("icv_syntactic_G", "icv_fixed_G"),
             ("icv_syntactic_G", "icv_random_proposal"), ("icv_syntactic_G", "cov_aligned"),
             ("icv_syntactic_G", "icv_param_G_long"), ("icv_param_G_long", "icv_fixed_G")]
    result = {}
    def contrast(a, b, p, q):
        return {k: paired([lookup[s,a][p][k] - lookup[s,b][q][k] for s in SEEDS])
                for k in ("retention", "fitness", "delta_nmse")}
    for a, b in pairs:
        result[a+" minus "+b] = {k: contrast(a,b,k,k) for k in BLOCKS}
    for arm in ARMS:
        result[arm+" horizon"] = {p+" minus first20": contrast(arm,arm,p,"first20")
                                  for p in ("last20", "after20", "all80")}
    return result
