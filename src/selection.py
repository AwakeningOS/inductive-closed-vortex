"""Blocked predictive comparison and eligibility checks for a pending pair."""

from __future__ import annotations

import math

import torch


RIDGE_PENALTY = 0.02
RIDGE_SCALE_FLOOR = 0.03
MIN_MODE_ENERGY = 1e-4
MIN_COUPLING = 0.01
LOCK_POWER_FRACTION = 0.90
LOCK_MAX_BIN_DISTANCE = 0.5


def tapered_power(series: torch.Tensor) -> torch.Tensor:
    """Hann-tapered Fourier power summed over centered input channels."""
    centered = series - series.mean(dim=0)
    taper = torch.hann_window(len(series), periodic=False, dtype=series.dtype, device=series.device)
    power = torch.fft.rfft(centered * taper[:, None], dim=0).abs().square().sum(dim=1)
    power[0] = 0.0
    return power


def power_entropy(power: torch.Tensor) -> float:
    total = float(power.sum())
    if total <= 1e-24:
        return 0.0
    p = power / total
    return float(-(p * p.clamp_min(1e-30).log()).sum()) / math.log(max(2, power.numel()))


def interpolate_peak(power: torch.Tensor, i: int) -> float:
    if i <= 0 or i + 1 >= power.numel():
        return float(i)
    a, b, c = power[i - 1:i + 2].clamp_min(1e-40).log().tolist()
    curvature = a - 2.0 * b + c
    correction = 0.5 * (a - c) / curvature if curvature < 0.0 else 0.0
    return i + max(-0.5, min(0.5, correction))


def _locked_to_frontier(w: torch.Tensor, frontier: torch.Tensor) -> tuple[float, float | None, bool]:
    wp, fp = tapered_power(w), tapered_power(frontier)
    wpeak, fpeak = int(wp.argmax()), int(fp.argmax())
    total = float(wp.sum())
    if total <= 1e-24 or float(fp.sum()) <= 1e-24:
        return 0.0, None, False
    frac = float(wp[max(1, wpeak - 2):wpeak + 3].sum()) / total
    gap = abs(interpolate_peak(wp, wpeak) - interpolate_peak(fp, fpeak))
    locked = min(wpeak, fpeak) >= 2 and frac >= LOCK_POWER_FRACTION and gap <= LOCK_MAX_BIN_DISTANCE
    return frac, gap, locked


def blocked_prediction_error(
    design: torch.Tensor, targets: torch.Tensor, split: int, ridge: float = RIDGE_PENALTY,
) -> float:
    """Fit linear weights on an early block and return the later block's mean squared error."""
    fit, evaluate = design[:split], design[split:]
    scale = fit.square().mean(dim=0).sqrt().clamp_min(RIDGE_SCALE_FLOOR)
    fit, evaluate = fit / scale, evaluate / scale
    penalty = (ridge * split) * torch.eye(fit.shape[1], dtype=fit.dtype, device=fit.device)
    weights = torch.linalg.solve(fit.T @ fit + penalty, fit.T @ targets[:split])
    return float((targets[split:] - evaluate @ weights).square().mean())


def evaluate_trial(
    xs: torch.Tensor,
    vs_front: torch.Tensor,
    raw_residual: torch.Tensor,
    projected_xs: torch.Tensor,
    base_effect: torch.Tensor,
    energy_at_birth: float,
    mdl_cost_per_dim: float,
) -> dict:
    """Compare refit nested predictors on the same future targets using one shared score."""
    split = len(xs) // 2
    w = xs[:, -2:]
    target_power = float(vs_front[split:].square().mean()) + 1e-12
    old_error = blocked_prediction_error(projected_xs[:, :-2], raw_residual, split)
    new_error = blocked_prediction_error(projected_xs, raw_residual, split)
    old_nmse, new_nmse = old_error / target_power, new_error / target_power
    code_gain = 0.5 * math.log((old_nmse + 1e-10) / (new_nmse + 1e-10))
    cost = 2.0 * mdl_cost_per_dim

    energy_ratio = float(w[split:].square().sum(dim=1).mean()) / energy_at_birth
    coupling = math.sqrt(float(base_effect[split:].square().mean()) / target_power)
    concentration, peak_gap, locked = _locked_to_frontier(w, xs[:, 2:5])
    failures = []
    if energy_ratio < MIN_MODE_ENERGY:
        failures.append("low_activity")
    if coupling < MIN_COUPLING:
        failures.append("weak_coupling")
    if locked:
        failures.append("near_1_to_1_lock")
    return {
        "heldout_nmse_without_pair": old_nmse,
        "heldout_nmse_with_pair": new_nmse,
        "pred_gain": old_nmse - new_nmse,
        "predictive_code_gain": code_gain,
        "mdl_cost": cost,
        "mdl_fitness": code_gain - cost,
        "mode_energy_ratio": energy_ratio,
        "realized_base_coupling": coupling,
        "mode_peak_concentration": concentration,
        "frontier_peak_gap_bins": peak_gap,
        "eligibility_failures": failures,
        "eligible": not failures,
    }
