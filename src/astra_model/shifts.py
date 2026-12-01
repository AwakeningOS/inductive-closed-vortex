"""Change only the ambient shift, then observe structural growth and physical returns."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from fractions import Fraction

from .model import Shift, Updater
from .observables import EPS, squared, start_tick
from .reachability import require


def shift_run(size: int | None, ticks: int) -> dict:
    updater = Updater(Shift(size))
    state = updater.initial()
    stages, returns, last_reads = {}, defaultdict(list), {}
    births, sweep_sites = [], []
    max_error, min_chord, min_active = 0.0, math.inf, math.inf
    for t in range(ticks):
        n, site = state.n, state.head + 1
        if n not in stages:
            stages[n] = {"n": n, "start": t, "sweeps": 0, "rank_counts": Counter(),
                         "first_sweep_read_ticks": [], "last_checked_t": None}
        stage = stages[n]
        x = updater.coordinates(state)
        energy = math.fsum(map(squared, x))
        active = squared(x[site + 1])
        max_error = max(max_error, abs(energy - 3))
        min_active = min(min_active, active)
        if site in last_reads:
            last_t, previous_n = last_reads[site]
            gap = t - last_t
            require(gap == previous_n, "site return time differs from the preceding sweep length")
            returns[site].append(gap)
        last_reads[site] = t, n
        sweep_sites.append(site)
        if stage["sweeps"] == 0:
            stage["first_sweep_read_ticks"].append(t)
        after = updater.step(state)
        chord = abs(after.u - state.u)
        min_chord = min(min_chord, chord)
        require(abs(energy - 3) <= 64 * EPS * (t + 1) * 3 and
                chord >= 1 - 32 * EPS * (t + 1) and active >= 1 - 16 * EPS,
                "shift control violates energy or excitation")
        if after.head == 0:
            rank = len(updater.shift.outside_images(n))
            require(sweep_sites == list(range(1, n + 1)) and after.n - n == rank,
                    "sweep coverage or defect decision differs")
            stage["sweeps"] += 1
            stage["rank_counts"][rank] += 1
            stage["last_checked_t"] = t + 1
            stage["cover_ticks"] = len(sweep_sites)
            sweep_sites = []
            if after.n > n:
                births.append([t + 1, n, after.n])
        else:
            require(after.n == n, "birth inside a sweep")
        state = after
    final_x = updater.coordinates(state)
    max_error = max(max_error, abs(math.fsum(map(squared, final_x)) - 3))
    min_active = min(min_active, squared(final_x[state.head + 2]))
    require(max_error <= 64 * EPS * (ticks + 1) * 3 and min_active >= 1 - 16 * EPS,
            "terminal energy or active site violation")
    if size is None:
        require(all(s["start"] == start_tick(n) and s["sweeps"] == 1
                    for n, s in stages.items()), "triangular growth clock failed")
    else:
        require(state.n == size and len(births) == size - 2 and
                stages[size]["rank_counts"][0] > 0, "ring failed to close")
    site_rows = []
    for site in sorted(last_reads):
        gaps = returns[site]
        row = {"site": site, "returns": len(gaps), "last_read_t": last_reads[site][0],
               "min_gap": min(gaps, default=None), "max_gap": max(gaps, default=None)}
        if size is None:
            row["consecutive_gaps"] = gaps
        site_rows.append(row)
    return {"M": size, "s0": "0", "ticks": ticks, "terminal_n": state.n, "births": births,
            "stages": list(stages.values()), "site_returns": site_rows,
            "max_norm2_error": max_error, "min_chord": min_chord, "min_active2": min_active}


def shift_controls(last_complete: int = 129) -> dict:
    ticks = start_tick(last_complete + 1)
    rings = [shift_run(size, ticks) for size in (2, 3, 4, 5)]
    infinite = shift_run(None, ticks)
    by_n = {s["n"]: s for s in infinite["stages"]}
    a, b = by_n[32], by_n[128]
    exponent = math.log(b["n"] / a["n"]) / math.log(b["start"] / a["start"])
    require(abs(exponent - 0.5) < 0.015, "two-endpoint growth exponent")
    return {"rings": rings, "unilateral": infinite, "growth_fit_stages": [32, 128],
            "two_endpoint_log_slope": exponent,
            "last_n_over_sqrt_start_t": last_complete / math.sqrt(by_n[last_complete]["start"])}


def cat_map(sweeps: int = 80) -> dict:
    updater = Updater(Shift(2))
    initial = updater.initial
    denom = 257
    columns = []
    for turns in ((Fraction(1, denom), Fraction(0)), (Fraction(0), Fraction(1, denom))):
        state = updater.run(initial(phases=turns), 2)
        column = [v * denom for v in state.phases]
        require(all(v.denominator == 1 for v in column), "probe left the tangent grid")
        columns.append([int(v) for v in column])
    matrix = [list(row) for row in zip(*columns)]
    (a, b), (c, d) = matrix
    det, trace = a * d - b * c, a + d
    require(matrix == [[2, 1], [1, 1]] and det == 1, "wrong torus map")
    eigen = (trace + math.sqrt(trace * trace - 4 * det)) / 2

    # Follow two actual torus trajectories. This separation stays below 1/2
    # for the whole interval, so the torus quotient never aliases the lift.
    delta = Fraction(1, 1 << (2 * sweeps + 32))
    base = initial()
    near = initial(phases=(base.phases[0] + delta, base.phases[1]))
    previous = float(delta)
    rates = []
    for lap in range(1, sweeps + 1):
        base, near = updater.run(base, 2), updater.run(near, 2)
        diff = [(y - x + Fraction(1, 2)) % 1 - Fraction(1, 2)
                for x, y in zip(base.phases, near.phases)]
        length = math.hypot(*map(float, diff))
        require(0 < length < 0.25, "torus separation wrapped or vanished")
        rates.append({"sweep": lap, "difference_turns": list(map(str, diff)),
                      "log_growth": math.log(length / previous)})
        previous = length
    exponent = math.log(eigen)
    late = math.fsum(row["log_growth"] for row in rates[-20:]) / 20
    require(abs(late - exponent) < 2e-14, "Lyapunov measurement differs from spectrum")
    fixed = initial(phases=(Fraction(0), Fraction(0)))
    returned = updater.run(fixed, 6)
    chord = abs(fixed.u - returned.u)
    require(fixed.phases == returned.phases and fixed.head == returned.head and
            fixed.cursor == returned.cursor and fixed.rule == returned.rule and
            fixed.law == returned.law and fixed.s == returned.s and chord < 1e-14,
            "six-tick recurrence failed")
    return {"matrix": matrix, "basis_probe_denominator": denom, "det": det, "trace": trace,
            "expanding_eigenvalue": eigen, "contracting_eigenvalue": det / eigen,
            "theoretical_log_per_sweep": exponent, "delta0": str(delta), "rates": rates,
            "late20_log_per_sweep": late, "late20_log_per_site_tick": late / 2,
            "mean_log_per_sweep": math.fsum(r["log_growth"] for r in rates) / sweeps,
            "zero_mode_orbit_return_ticks": 6, "zero_mode_return_u_error": chord}
