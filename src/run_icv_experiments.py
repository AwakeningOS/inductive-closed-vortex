"""Run the five-condition closed-vortex audit and save its full primary record."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time

import numpy as np
import torch

from src.diagnostics import (
    AUDIT_STEPS,
    LYAP_EPS,
    LYAP_EXTENDED_SHEAR_POWER,
    LYAP_POSITIVE_FLOOR,
    LYAP_RATE_RATIO_MAX,
    LYAP_RATE_RATIO_MIN,
    LYAP_RENORM,
    SPECTRAL_HALF_MATCH_BINS,
    SPECTRAL_LINE_LOCAL_FRACTION,
    SPECTRAL_MAX_HARMONIC,
    SPECTRAL_MIN_CYCLES_PER_HALF,
    SPECTRAL_PEAK_REL_POWER,
    full_post_evolution_audit,
)
from src.dynamics import EULER_SCALE, INERTIA, MIDPOINT_MAX_ITERS, MIDPOINT_TOL, PRECESSION
from src.inductive_universe import EngineMode, InductiveClosedVortex, UniverseConfig
from src.selection import (
    LOCK_MAX_BIN_DISTANCE,
    LOCK_POWER_FRACTION,
    MIN_COUPLING,
    MIN_MODE_ENERGY,
    RIDGE_PENALTY,
    RIDGE_SCALE_FLOOR,
)


CONDITIONS: tuple[EngineMode, ...] = (
    "fixed_closed", "koopman_slaved", "unpruned_tape", "icv_fixed_G", "icv_full",
)
DEFAULT_SEEDS = [11, 22, 33, 44, 55]
DEFAULT_STEPS = 15360
DEFAULT_WINDOW = 384


def _validate_invariants(metrics: dict) -> dict:
    checks = {
        "max_energy_drift": 1e-12,
        "frozen_energy_drift": 1e-12,
        "extended_frozen_energy_drift": 1e-12,
        "core_trajectory_interference": 1e-13,
        "core_predictor_interference": 1e-13,
        "max_plastic_protected_leak": 1e-13,
        "max_birth_energy_error": 1e-14,
        "max_prune_energy_error": 1e-14,
        "max_prune_protected_error": 1e-15,
        "max_consolidation_shock": 1e-13,
        "observable_graph_error": 1e-13,
    }
    status = {
        name: {"value": metrics[name], "limit": limit, "passed": metrics[name] < limit}
        for name, limit in checks.items() if metrics[name] is not None
    }
    status["trial_accounting"] = {
        "passed": (metrics["proposals_total"] == metrics["trials_evaluated"] + metrics["trials_pending"]
                   and metrics["trials_evaluated"] == metrics["survivals_total"] + metrics["prunings_total"]),
    }
    return status


def run_condition(
    mode: EngineMode, seed: int, steps: int, max_dim: int, warmup_steps: int, audit_steps: int = AUDIT_STEPS,
    extended: bool = False,
) -> dict:
    started = time.monotonic()
    config = UniverseConfig(mode=mode, max_dim=max_dim, sat_warmup_steps=warmup_steps, seed=seed)
    universe = InductiveClosedVortex(config)
    for _ in range(steps):
        universe.step()
    evolved = time.monotonic()
    audit = full_post_evolution_audit(universe, sample_steps=audit_steps, with_details=True, extended=extended)
    return {
        "condition": mode,
        "seed": seed,
        "config": asdict(config),
        "grammar_config": asdict(universe.meta_gen.cfg),
        "initial_state": universe.initial_state.tolist(),
        "final_state": universe.x.tolist(),
        "events": universe.events_log,
        "proposal_history": universe.meta_gen.history,
        "initial_grammar_bias": universe.meta_gen.initial_bias.tolist(),
        "learned_grammar_bias": universe.meta_gen.b_g.tolist(),
        "learned_grammar_weights": universe.meta_gen.w_g.tolist(),
        "invariants": _validate_invariants(audit["metrics"]),
        "evolution_sec": evolved - started,
        "audit_sec": time.monotonic() - evolved,
        **audit,
    }


def aggregate_seeds(runs: list[dict]) -> dict:
    summary = {}
    for cond in CONDITIONS:
        sub = [r["metrics"] for r in runs if r["condition"] == cond]
        if not sub:
            continue
        values = {}
        for key in sub[0]:
            measured = [m[key] for m in sub if m[key] is not None]
            values[key] = sum(measured) / len(measured) if measured else None
        summary[cond] = values
    return summary


def paired_grammar_results(runs: list[dict], seeds: list[int]) -> dict:
    keys = ("survival_rate", "mean_mdl_fitness", "late_survival_rate", "late_mdl_fitness", "pr_attractor_dim",
            "takens_x3_dim", "non_koopman_indep_var", "final_velocity_nmse", "causal_j_backreaction_div",
            "nonharmonic_noncore_lines")
    by_pair = {(r["seed"], r["condition"]): r["metrics"] for r in runs}
    deltas = []
    for seed in seeds:
        full, fixed = by_pair[(seed, "icv_full")], by_pair[(seed, "icv_fixed_G")]
        deltas.append({"seed": seed, **{
            k: full[k] - fixed[k] if full[k] is not None and fixed[k] is not None else None for k in keys
        }})
    averages = {}
    for key in keys:
        measured = [d[key] for d in deltas if d[key] is not None]
        averages[key] = sum(measured) / len(measured) if measured else None
    return {"per_seed_full_minus_fixed": deltas, "mean_full_minus_fixed": averages}


def experiment_settings() -> dict:
    root = Path(__file__).resolve().parent
    return {
        "schema_version": 2,
        "environment": {
            "host": platform.node(),
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "longdouble_mantissa_bits": int(np.finfo(np.longdouble).nmant + 1),
        },
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("*.py"))},
        "numerics": {
            "midpoint_tol": MIDPOINT_TOL, "midpoint_max_iterations": MIDPOINT_MAX_ITERS,
            "inverse_inertia": INERTIA.tolist(), "euler_scale": EULER_SCALE, "precession": PRECESSION.tolist(),
            "enforced_cpu_threads_per_worker": torch.get_num_threads(),
        },
        "selection": {
            "ridge_penalty": RIDGE_PENALTY, "ridge_scale_floor": RIDGE_SCALE_FLOOR,
            "mode_energy_floor": MIN_MODE_ENERGY, "relative_coupling_floor": MIN_COUPLING,
            "lock_min_pair_power_fraction": LOCK_POWER_FRACTION, "lock_max_bin_distance": LOCK_MAX_BIN_DISTANCE,
        },
        "diagnostic_settings": {
            "lyapunov_renorm_steps": LYAP_RENORM, "lyapunov_eps": LYAP_EPS,
            "lyapunov_positive_floor": LYAP_POSITIVE_FLOOR, "refinement_dt_factor": 0.5,
            "extended_shear_power_limit": LYAP_EXTENDED_SHEAR_POWER,
            "extended_rate_ratio_range": [LYAP_RATE_RATIO_MIN, LYAP_RATE_RATIO_MAX],
            "peak_relative_power": SPECTRAL_PEAK_REL_POWER, "half_match_tolerance_bins": SPECTRAL_HALF_MATCH_BINS,
            "local_line_fraction": SPECTRAL_LINE_LOCAL_FRACTION, "min_cycles_per_half": SPECTRAL_MIN_CYCLES_PER_HALF,
            "max_common_harmonic": SPECTRAL_MAX_HARMONIC,
        },
    }


def _configure_threads() -> None:
    torch.set_num_threads(1)


def _print_run(run: dict) -> None:
    m = run["metrics"]
    verdict = "PASS" if all(check["passed"] for check in run["invariants"].values()) else "FAIL"
    print(
        f"{run['seed']:2d} {run['condition']:15s} d={m['final_dim']:2d} "
        f"keep={m['survivals_total']:2d}/{m['trials_evaluated']:2d} "
        f"NMSE={m['final_velocity_nmse']:.3f} late-slope={m['lyapunov_late']:+.4f} "
        f"J-div={m['causal_j_backreaction_div']:.3f} energy-drift={m['frozen_energy_drift']:.2e} "
        f"invariants={verdict} ({run['evolution_sec'] + run['audit_sec']:.1f}s)", flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--max-dim", type=int, default=25)
    parser.add_argument("--warmup-steps", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--audit-steps", type=int, default=AUDIT_STEPS)
    parser.add_argument("--extended-audit", action="store_true",
                        help="Check every retained autonomous system at half dt for twice the physical horizon")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out-dir", type=Path, default=Path("results/icv_5way_final"))
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or args.steps < 1 or args.workers < 1:
        parser.error("Use distinct seeds and positive step and worker counts")
    if args.audit_steps < 12 * LYAP_RENORM or args.audit_steps % LYAP_RENORM:
        parser.error(f"Audit needs at least 12 complete blocks of {LYAP_RENORM} steps")
    _configure_threads()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    pairs = list(product(args.seeds, CONDITIONS))
    completed = {}
    shared = (args.steps, args.max_dim, args.warmup_steps, args.audit_steps, args.extended_audit)
    if args.workers == 1:
        for seed, cond in pairs:
            completed[seed, cond] = run_condition(cond, seed, *shared)
            _print_run(completed[seed, cond])
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=mp.get_context("spawn"), initializer=_configure_threads,
        ) as pool:
            jobs = {pool.submit(run_condition, cond, seed, *shared): (seed, cond) for seed, cond in pairs}
            for job in as_completed(jobs):
                completed[jobs[job]] = job.result()
                _print_run(completed[jobs[job]])

    runs = [completed[pair] for pair in pairs]
    results = {
        **experiment_settings(),
        "elapsed_sec": time.monotonic() - started,
        "seeds": args.seeds,
        "conditions": CONDITIONS,
        "steps": args.steps,
        "max_dim": args.max_dim,
        "warmup_steps": args.warmup_steps,
        "audit_steps": args.audit_steps,
        "run_extended_audit": args.extended_audit,
        "workers": args.workers,
        "summary": aggregate_seeds(runs),
        "paired_grammar_results": paired_grammar_results(runs, args.seeds),
        "runs": runs,
    }
    out = args.out_dir / "icv_falsification_results.json"
    staged = out.with_suffix(".json.tmp")
    staged.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staged.replace(out)
    print(f"Saved {len(runs)} runs to {out} in {results['elapsed_sec']:.1f} s", flush=True)
    if any(not check["passed"] for run in runs for check in run["invariants"].values()):
        raise SystemExit("At least one numerical invariant exceeded its audit tolerance")


if __name__ == "__main__":
    main()
