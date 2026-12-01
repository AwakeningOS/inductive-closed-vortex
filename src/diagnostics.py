"""Frozen-flow diagnostics and counterfactuals for the five-way audit."""

from __future__ import annotations

from itertools import combinations_with_replacement
import math

import numpy as np
import torch

from .cayley import cayley_orthogonal_apply
from .dynamics import euler_hamiltonian
from .inductive_universe import InductiveClosedVortex
from .selection import interpolate_peak, power_entropy, tapered_power


AUDIT_STEPS = 12000
LYAP_RENORM = 20
LYAP_EPS = 1e-6
LYAP_POSITIVE_FLOOR = 0.006
LYAP_EXTENDED_SHEAR_POWER = 2.0
LYAP_RATE_RATIO_MIN = 0.4
LYAP_RATE_RATIO_MAX = 2.5
SPECTRAL_PEAK_REL_POWER = 0.02
SPECTRAL_HALF_MATCH_BINS = 0.6
SPECTRAL_LINE_LOCAL_FRACTION = 0.80
SPECTRAL_MIN_CYCLES_PER_HALF = 4
SPECTRAL_MAX_HARMONIC = 12


def participation_ratio_dim(traj: torch.Tensor) -> float:
    """Effective covariance rank of the centered samples."""
    centered = traj - traj.mean(dim=0)
    cov = centered.T @ centered
    denominator = float(cov.square().sum())
    return float(cov.trace().square()) / denominator if denominator > 1e-24 else 0.0


def takens_delay_pr_dim(scalar_series: torch.Tensor, embed_dim: int = 12, delay: int = 4) -> float:
    if len(scalar_series) <= (embed_dim - 1) * delay + embed_dim:
        return 0.0
    delay_windows = scalar_series.unfold(0, (embed_dim - 1) * delay + 1, 1)[:, ::delay]
    return participation_ratio_dim(delay_windows)


def non_koopman_unexplained_variance(
    base_frontier_traj: torch.Tensor, spawned_traj: torch.Tensor, reg: float = 1e-8,
) -> float | None:
    """Held-out 1 − R² for all polynomial monomials of degree ≤3 on the original frontier."""
    if not spawned_traj.shape[1]:
        return None
    n, d = base_frontier_traj.shape
    split = n // 2
    columns = [torch.ones_like(base_frontier_traj[:, 0])]
    for degree in (1, 2, 3):
        for indices in combinations_with_replacement(range(d), degree):
            columns.append(base_frontier_traj[:, list(indices)].prod(dim=1))
    features = torch.stack(columns, dim=1)
    train, test = features[:split], features[split:]
    penalty = (reg * split) * torch.eye(features.shape[1], dtype=features.dtype, device=features.device)
    penalty[0, 0] = 0.0
    weights = torch.linalg.solve(train.T @ train + penalty, train.T @ spawned_traj[:split])
    target = spawned_traj[split:]
    variance = float((target - target.mean(dim=0)).square().sum())
    if variance <= 1e-16:
        return None
    return float((target - test @ weights).square().sum()) / variance


def _peaks(series: torch.Tensor, dt: float) -> tuple[torch.Tensor, list[dict]]:
    power = tapered_power(series)
    maximum = float(power.max())
    result = []
    if maximum <= 1e-24:
        return power, result
    locs = torch.nonzero(
        (power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])
        & (power[1:-1] >= SPECTRAL_PEAK_REL_POWER * maximum)
    ).flatten() + 1
    spacing = 1.0 / (len(series) * dt)
    for i in locs.tolist():
        central = float(power[max(1, i - 1):i + 2].sum())
        neighborhood = float(power[max(1, i - 4):i + 5].sum())
        result.append({
            "frequency": spacing * interpolate_peak(power, i),
            "relative_power": float(power[i]) / maximum,
            "local_line_fraction": central / neighborhood,
        })
    result.sort(key=lambda peak: peak["relative_power"], reverse=True)
    return power, result


def spectral_complexity_metrics(scalar_series: torch.Tensor) -> tuple[float, int]:
    power, peaks = _peaks(scalar_series[:, None], 1.0)
    return power_entropy(power), len(peaks)


def split_spectrum(series: torch.Tensor, dt: float) -> dict:
    """Match resolved narrow peaks across halves and test a common low-order harmonic clock."""
    split = len(series) // 2
    power, all_peaks = _peaks(series, dt)
    first, second = _peaks(series[:split], dt)[1], _peaks(series[-split:], dt)[1]
    bin_hz = 1.0 / (split * dt)
    minimum = SPECTRAL_MIN_CYCLES_PER_HALF * bin_hz
    match_tolerance = SPECTRAL_HALF_MATCH_BINS * bin_hz

    def resolved(peaks: list[dict]) -> list[dict]:
        return [p for p in peaks if p["frequency"] >= minimum
                and p["local_line_fraction"] >= SPECTRAL_LINE_LOCAL_FRACTION]

    unmatched = resolved(second)
    persistent = []
    for p in resolved(first):
        if not unmatched:
            break
        q = min(unmatched, key=lambda item: abs(item["frequency"] - p["frequency"]))
        gap = abs(p["frequency"] - q["frequency"])
        if gap <= match_tolerance:
            unmatched.remove(q)
            persistent.append({
                "frequency": (p["frequency"] + q["frequency"]) / 2.0,
                "half_frequency_shift": gap,
                "min_relative_power": min(p["relative_power"], q["relative_power"]),
            })

    persistent.sort(key=lambda p: p["min_relative_power"], reverse=True)
    fundamental, unexplained = None, []
    if persistent:
        strongest = persistent[0]["frequency"]

        def residual(clock: float, peak: dict) -> float:
            frequency = peak["frequency"]
            harmonic = max(1, min(SPECTRAL_MAX_HARMONIC, round(frequency / clock)))
            return abs(frequency - harmonic * clock)

        clocks = [strongest / k for k in range(1, SPECTRAL_MAX_HARMONIC + 1) if strongest / k >= minimum]

        def clock_score(clock: float) -> tuple[float, float]:
            matches = [p for p in persistent if residual(clock, p) <= match_tolerance]
            return sum(p["min_relative_power"] for p in matches), clock

        fundamental = max(clocks or [strongest], key=clock_score)
        unexplained = [p["frequency"] for p in persistent if residual(fundamental, p) > match_tolerance]

    return {
        "entropy": power_entropy(power),
        "peak_count": len(all_peaks),
        "full_window_peaks": all_peaks,
        "half_window_bin_hz": bin_hz,
        "persistent_lines": persistent,
        "single_clock_hz": fundamental,
        "nonharmonic_lines_hz": unexplained,
    }


def section_metrics(traj: np.ndarray, base: np.ndarray, dt: float) -> dict:
    """Measure recurrence and modal phases at oriented crossings of a base-space plane."""
    normal = base[1] - base[0]
    signed = (base - base[0]) @ normal
    hits = np.flatnonzero((signed[:-1] < 0.0) & (signed[1:] >= 0.0))
    frac = -signed[hits] / (signed[hits + 1] - signed[hits])
    points = traj[hits] + frac[:, None] * (traj[hits + 1] - traj[hits])
    periods = np.diff((hits + frac) * dt)
    centered = points - points.mean(axis=0) if len(points) else points
    spread = math.sqrt(float(np.square(centered).sum()) / len(points)) if len(points) else None
    variances = []
    for i in range(3, traj.shape[1], 2):
        complex_points = points[:, i] + 1j * points[:, i + 1]
        complex_points = complex_points[np.abs(complex_points) > 1e-4]
        variance = 1.0 - abs(np.mean(complex_points / np.abs(complex_points))) if len(complex_points) >= 5 else None
        variances.append(max(0.0, float(variance)) if variance is not None else None)
    return {
        "crossings": len(hits),
        "period_mean": float(periods.mean()) if len(periods) else None,
        "period_cv": float(periods.std() / periods.mean()) if len(periods) > 1 else None,
        "return_spread": spread,
        "modal_phase_circular_variance": variances,
    }


def _regression(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xc, yc = x - x.mean(), y - y.mean()
    slope = float(xc @ yc / (xc @ xc))
    residual = yc - slope * xc
    return slope, float(residual @ residual)


def _perturb(
    universe: InductiveClosedVortex, ref: np.ndarray, ref_noncore: np.ndarray, direction: np.ndarray, eps: float,
) -> tuple[np.ndarray, float]:
    radius = np.linalg.norm(ref_noncore)
    tangent = direction - (direction @ ref_noncore / (radius * radius)) * ref_noncore
    neighbor = ref_noncore + (eps / np.linalg.norm(tangent)) * tangent
    neighbor *= radius / np.linalg.norm(neighbor)
    separation = float(np.linalg.norm(neighbor - ref_noncore))
    if universe.flow.slaved:
        neighbor = universe.flow.lift(neighbor[None])[0]
    return np.concatenate((ref[:2], neighbor)), separation


def lyapunov_rollout(
    universe: InductiveClosedVortex, steps: int, dt: float, renorm_every: int, eps: float, seed: int,
    keep_trajectory: bool = False,
) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    """Renormalize in the tangent space of the noncore energy shell or the slaved latent sphere."""
    if steps < 12 * renorm_every or steps % renorm_every:
        raise ValueError("Use at least 12 complete Lyapunov renormalization blocks")
    ref = universe.x.numpy()
    flow = universe.flow
    ref_nc = flow.latent(ref[None, 2:])[0] if flow.slaved else ref[2:]
    direction = np.random.default_rng(seed).normal(size=len(ref_nc))
    neighbor, start_dist = _perturb(universe, ref, ref_nc, direction, eps)
    batch = np.stack((ref, neighbor))
    traj = np.empty((steps + 1, universe.dim)) if keep_trajectory else None
    if traj is not None:
        traj[0] = ref

    growth = 0.0
    logs = []
    for i in range(1, steps + 1):
        batch = flow.step(batch, dt)
        if traj is not None:
            traj[i] = batch[0]
        if i % renorm_every == 0:
            nc = flow.latent(batch[:, 2:]) if flow.slaved else batch[:, 2:]
            diff = nc[1] - nc[0]
            dist = float(np.linalg.norm(diff))
            if dist <= 0.0 or not math.isfinite(dist):
                raise RuntimeError("Lyapunov perturbation collapsed or became nonfinite")
            growth += math.log(dist / start_dist)
            logs.append(growth)
            batch[1], start_dist = _perturb(universe, batch[0], nc[0], diff, eps)

    y = np.asarray(logs)
    time = dt * renorm_every * np.arange(1, len(logs) + 1)
    first, second = len(logs) // 3, len(logs) * 2 // 3
    mid_slope, _ = _regression(time[first:second], y[first:second])
    late_slope, _ = _regression(time[second:], y[second:])
    tail_slope, exp_resid = _regression(time[first:], y[first:])
    log_time = np.log(time[first:])
    shear_power, shear_resid = _regression(log_time, y[first:])
    bounded_power = np.clip(shear_power, -LYAP_EXTENDED_SHEAR_POWER, LYAP_EXTENDED_SHEAR_POWER)
    bounded_residual = y[first:] - y[first:].mean() - bounded_power * (log_time - log_time.mean())
    short = min(len(logs), max(1, round(60.0 / (dt * renorm_every))))
    align = min(short - 1, round(12.0 / (dt * renorm_every)))
    align_growth = y[align - 1] if align else 0.0
    result = {
        "dt": dt,
        "steps": steps,
        "renormalize_every": renorm_every,
        "epsilon": eps,
        "tangent_seed": seed,
        "total_time": float(time[-1]),
        "short_rate": float((y[short - 1] - align_growth) / (time[short - 1] - align * dt * renorm_every)),
        "full_rate": float(y[-1] / time[-1]),
        "middle_third_slope": mid_slope,
        "late_third_slope": late_slope,
        "tail_slope": tail_slope,
        "shear_power": shear_power,
        "exponential_tail_sse": exp_resid,
        "power_law_tail_sse": shear_resid,
        "bounded_shear_tail_sse": float(bounded_residual @ bounded_residual),
        "log_growth": logs,
    }
    if traj is None:
        return result, None, None
    latent = flow.latent(traj[:, 2:]) if flow.slaved else traj[:, 2:5]
    return result, traj, latent


def estimate_largest_lyapunov_exponent(
    universe: InductiveClosedVortex, steps: int = AUDIT_STEPS, renorm_every: int = LYAP_RENORM,
    eps: float = LYAP_EPS,
) -> float:
    """Return the fitted late-tail rate of the frozen evolution."""
    data, _, _ = lyapunov_rollout(universe, steps, universe.cfg.dt, renorm_every, eps, seed=777)
    return data["tail_slope"]


def _positive_growth(data: dict) -> bool:
    tolerance = max(LYAP_POSITIVE_FLOOR, 4.0 / data["total_time"])
    return (min(data["middle_third_slope"], data["late_third_slope"]) > tolerance
            and data["exponential_tail_sse"] < data["power_law_tail_sse"])


def _sustained_against_bounded_shear(data: dict) -> bool:
    middle, late = data["middle_third_slope"], data["late_third_slope"]
    return (min(middle, late) > max(LYAP_POSITIVE_FLOOR, 4.0 / data["total_time"])
            and min(middle, late) >= LYAP_RATE_RATIO_MIN * max(middle, late)
            and data["exponential_tail_sse"] < data["bounded_shear_tail_sse"])


def _causal_backreaction(universe: InductiveClosedVortex, horizon_steps: int) -> tuple[float, float]:
    flow = universe.flow
    if not flow.modes or flow.slaved:
        return 0.0, 0.0
    dt = universe.cfg.dt
    a = b = universe.x[None].numpy()
    max_front_div, max_block_delta = 0.0, 0.0
    for _ in range(horizon_steps):
        jj = flow.generator(a[:, 2:])[0, :3, :3]
        j0 = flow.generator(a[:, 2:], include_backreaction=False)[0, :3, :3]
        max_block_delta = max(max_block_delta, float(np.linalg.norm(jj - j0)))
        a = flow.step(a, dt)
        b = flow.step(b, dt, include_backreaction=False)
        max_front_div = max(max_front_div, float(np.linalg.norm(a[0, 2:5] - b[0, 2:5])))
    return max_front_div, max_block_delta


def measure_causal_j_backreaction(universe: InductiveClosedVortex, horizon_steps: int = 200) -> float:
    """Measure base divergence after removing only the explicit mode-to-J terms."""
    return _causal_backreaction(universe, horizon_steps)[0]


def _phase_intervention(universe: InductiveClosedVortex, horizon_steps: int = 120) -> dict | None:
    flow = universe.flow
    if not flow.modes or flow.slaved:
        return None
    states = np.stack((universe.x.numpy(), universe.x.numpy()))
    pairs = states[0, 5:].reshape(-1, 2)
    pair_idx = int(np.square(pairs).sum(axis=1).argmax())
    idx = 5 + pair_idx * 2
    angle = 0.3
    y0, y1 = pairs[pair_idx]
    states[1, idx:idx + 2] = math.cos(angle) * y0 - math.sin(angle) * y1, math.sin(angle) * y0 + math.cos(angle) * y1
    initial_difference = float(np.linalg.norm(states[0] - states[1]))
    max_base, max_mode = 0.0, initial_difference
    for _ in range(horizon_steps):
        states = flow.step(states, universe.cfg.dt)
        max_base = max(max_base, float(np.linalg.norm(states[0, 2:5] - states[1, 2:5])))
        max_mode = max(max_mode, float(np.linalg.norm(states[0, idx:idx + 2] - states[1, idx:idx + 2])))
    return {
        "mode_id": universe.modes[pair_idx].mode_id,
        "rotation_radians": angle,
        "horizon_steps": horizon_steps,
        "initial_difference": initial_difference,
        "max_mode_difference": max_mode,
        "max_base_divergence": max_base,
    }


def verify_core_trajectory_invariance(
    evolved_universe: InductiveClosedVortex, probe_steps: int = 250,
) -> tuple[float, float]:
    """Probe an arbitrary pure-core phase against an independent Torch Cayley solve."""
    core = torch.tensor([math.cos(0.6), math.sin(0.6)], dtype=torch.float64)
    test_state = torch.cat((core, core.new_zeros(evolved_universe.dim - 2)))
    j = torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64)
    traj_err, pred_err = 0.0, 0.0
    for _ in range(probe_steps):
        expected = torch.cat((j @ core, core.new_zeros(3)))
        pred = evolved_universe.predict_base_velocity(test_state)
        pred_err = max(pred_err, float((pred - expected).abs().max()))
        core = cayley_orthogonal_apply(j, core, evolved_universe.cfg.dt)
        test_state, _ = evolved_universe.flow_step(test_state)
        traj_err = max(traj_err, float((test_state[:2] - core).abs().max()), float(test_state[2:].abs().max()))
    return traj_err, pred_err


def _trial_metrics(universe: InductiveClosedVortex) -> dict:
    history = universe.meta_gen.history
    evaluated = len(history)
    mid = evaluated // 2

    def average(rows: list, key: str) -> float | None:
        return sum(row[key] for row in rows) / len(rows) if rows else None

    spawn = [e for e in universe.events_log if e["event"] == "spawn"]
    prunes = [e for e in universe.events_log if e["event"] == "prune_mdl"]
    shocks = [e["predictor_shock"] for e in universe.events_log if e["event"] == "consolidate"
              and e["predictor_shock"] is not None]
    return {
        "proposals_total": universe.meta_gen.proposals_total,
        "trials_evaluated": evaluated,
        "trials_pending": int(universe.has_pending_trial),
        "survivals_total": universe.meta_gen.survivals_total,
        "prunings_total": len(prunes),
        "selection_passes": sum(h["selection_pass"] for h in history),
        "survival_rate": average(history, "survived"),
        "mean_mdl_fitness": average(history, "mdl_fitness"),
        "early_survival_rate": average(history[:mid], "survived"),
        "late_survival_rate": average(history[mid:], "survived") if mid else None,
        "early_mdl_fitness": average(history[:mid], "mdl_fitness"),
        "late_mdl_fitness": average(history[mid:], "mdl_fitness") if mid else None,
        "grammar_parameter_drift": math.hypot(
            float((universe.meta_gen.b_g - universe.meta_gen.initial_bias).norm()), float(universe.meta_gen.w_g.norm()),
        ),
        "predictor_consolidations": len(shocks),
        "max_consolidation_shock": max(shocks, default=None),
        "max_birth_energy_error": max((e["energy_error"] for e in spawn), default=None),
        "max_prune_energy_error": max((e["energy_error"] for e in prunes), default=None),
        "max_prune_protected_error": max((e["protected_error"] for e in prunes), default=None),
        "windows_blocked_at_capacity": universe.capacity_windows,
    }


def full_post_evolution_audit(
    universe: InductiveClosedVortex, sample_steps: int = AUDIT_STEPS, *,
    with_details: bool = False, extended: bool = False,
) -> dict:
    """Measure a long frozen-flow orbit, retaining the late-window evidence and refinements."""
    dt = universe.cfg.dt
    lyap, trajectory, latent = lyapunov_rollout(
        universe, sample_steps, dt, LYAP_RENORM, LYAP_EPS, seed=777, keep_trajectory=True,
    )
    positive = _positive_growth(lyap)
    refined = None
    if positive and universe.modes and not universe.flow.slaved:
        refined, _, _ = lyapunov_rollout(
            universe, 2 * sample_steps, dt / 2, 2 * LYAP_RENORM, LYAP_EPS / 10, seed=778,
        )
    refined_positive = (refined is not None and _positive_growth(refined)
                        and LYAP_RATE_RATIO_MIN <= refined["tail_slope"] / lyap["tail_slope"] <= LYAP_RATE_RATIO_MAX)

    extended_data = None
    if extended and universe.modes and not universe.flow.slaved:
        longer, extended_traj, extended_latent = lyapunov_rollout(
            universe, 4 * sample_steps, dt / 2, 2 * LYAP_RENORM, LYAP_EPS / 10, seed=779, keep_trajectory=True,
        )
        extended_series = torch.from_numpy(extended_traj[:-1])
        extended_data = {
            "lyapunov": longer,
            "frontier_spectrum": split_spectrum(extended_series[:, 2:5], dt / 2),
            "noncore_spectrum": split_spectrum(extended_series[:, 2:], dt / 2),
            "section": section_metrics(extended_traj[:, 2:], extended_latent, dt / 2),
            "energy_drift": float(np.max(np.abs(np.square(extended_traj).sum(axis=1) - universe.initial_energy))),
            "sustained_growth": (
                _sustained_against_bounded_shear(lyap) and _sustained_against_bounded_shear(longer)
                and LYAP_RATE_RATIO_MIN <= longer["tail_slope"] / lyap["tail_slope"] <= LYAP_RATE_RATIO_MAX
            ),
        }

    traj = torch.from_numpy(trajectory[:-1])
    front, spawned = traj[:, 2:5], traj[:, 5:]
    base_spectrum = split_spectrum(front, dt)
    total_spectrum = split_spectrum(traj[:, 2:], dt)
    section = section_metrics(trajectory[:, 2:], latent, dt)
    multifrequency = bool(total_spectrum["nonharmonic_lines_hz"])
    section_spread = section["return_spread"]
    torus_compatible = (multifrequency and not positive and section_spread is not None and section_spread > 0.005)

    velocity = torch.from_numpy(np.diff(trajectory, axis=0)[:, 2:5] / dt)
    prediction = traj @ universe.predictor_matrix()[2:].T
    nmse = float((velocity - prediction).square().mean()) / (float(velocity.square().mean()) + 1e-12)
    j_div, j_delta = _causal_backreaction(universe, 200)
    core_traj, core_pred = verify_core_trajectory_invariance(universe)
    latent_h = euler_hamiltonian(latent) if not universe.modes or universe.flow.slaved else None
    birth_h = float(euler_hamiltonian(universe.initial_state[2:].numpy()))

    metrics = {
        "final_dim": universe.dim,
        "max_dim_reached": universe.max_dimension,
        "consolidated_rank": universe.core_proj.num_consolidated,
        **_trial_metrics(universe),
        "final_velocity_nmse": nmse,
        "max_window_velocity_nmse": universe.max_window_nmse,
        "max_plastic_norm": universe.max_plastic_norm,
        "max_frozen_predictor_norm": universe.max_frozen_predictor_norm,
        "pr_attractor_dim": participation_ratio_dim(traj[:, 2:]),
        "takens_x3_dim": takens_delay_pr_dim(front[:, 0]),
        "non_koopman_indep_var": non_koopman_unexplained_variance(front, spawned),
        "lyapunov_short": lyap["short_rate"],
        "lyapunov_middle": lyap["middle_third_slope"],
        "lyapunov_late": lyap["late_third_slope"],
        "lyapunov_max": lyap["tail_slope"],
        "lyapunov_refined": refined["tail_slope"] if refined else None,
        "lyapunov_positive_supported": bool(refined_positive),
        "lyapunov_extended": extended_data["lyapunov"]["tail_slope"] if extended_data else None,
        "lyapunov_extended_sustained": extended_data["sustained_growth"] if extended_data else None,
        "spectral_entropy": base_spectrum["entropy"],
        "spectral_peaks": base_spectrum["peak_count"],
        "persistent_frontier_lines": len(base_spectrum["persistent_lines"]),
        "persistent_noncore_lines": len(total_spectrum["persistent_lines"]),
        "nonharmonic_frontier_lines": len(base_spectrum["nonharmonic_lines_hz"]),
        "nonharmonic_noncore_lines": len(total_spectrum["nonharmonic_lines_hz"]),
        "extended_nonharmonic_frontier_lines": len(extended_data["frontier_spectrum"]["nonharmonic_lines_hz"])
        if extended_data else None,
        "extended_nonharmonic_noncore_lines": len(extended_data["noncore_spectrum"]["nonharmonic_lines_hz"])
        if extended_data else None,
        "torus_compatible_spectrum": bool(torus_compatible),
        "section_return_spread": section_spread,
        "causal_j_backreaction_div": j_div,
        "causal_j_backreaction_block_fro": j_delta,
        "active_base_frontier_energy": float(front.square().sum(dim=1).mean()),
        "spawned_modes_energy": float(spawned.square().sum(dim=1).mean()),
        "max_energy_drift": universe.max_energy_drift,
        "frozen_energy_drift": float(np.max(np.abs(np.square(trajectory).sum(axis=1) - universe.initial_energy))),
        "extended_frozen_energy_drift": extended_data["energy_drift"] if extended_data else None,
        "euler_hamiltonian_frozen_drift": float(np.max(np.abs(latent_h - latent_h[0]))) if latent_h is not None else None,
        "euler_hamiltonian_birth_to_freeze": abs(float(latent_h[0]) - birth_h) if latent_h is not None else None,
        "core_trajectory_interference": max(core_traj, universe.max_core_trajectory_error),
        "core_predictor_interference": max(core_pred, universe.max_core_predictor_error),
        "actual_core_trajectory_interference": universe.max_core_trajectory_error,
        "actual_core_predictor_interference": universe.max_core_predictor_error,
        "max_plastic_protected_leak": universe.max_plastic_protected_leak,
        "observable_graph_error": float(np.max(np.abs(universe.flow.lift(latent) - trajectory[:, 2:])))
        if universe.flow.slaved else None,
    }
    if not with_details:
        return metrics
    return {
        "metrics": metrics,
        "phase_intervention": _phase_intervention(universe),
        "lyapunov": lyap,
        "lyapunov_refined": refined,
        "frontier_spectrum": base_spectrum,
        "noncore_spectrum": total_spectrum,
        "section": section,
        "extended_audit": extended_data,
    }
