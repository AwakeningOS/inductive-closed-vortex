"""Direct physical observations, paired initial states and automaton experiments."""

from __future__ import annotations

import itertools
import math
import sys
from dataclasses import replace
from fractions import Fraction

from .cantor import cantor_preimage, half_turn_preimage
from .model import State, UnaryCycle, Updater
from .reachability import require


EPS = sys.float_info.epsilon


def squared(z: complex) -> float:
    return z.real * z.real + z.imag * z.imag


def start_tick(n: int) -> int:
    return n * (n - 1) // 2 - 1


def physical_trace(updater: Updater, last: int = 20) -> dict:
    expected = updater.C + updater.B + updater.W
    state = updater.initial(Fraction(17, 53))
    rows, first_reads = [], []
    for t in range(start_tick(last + 1) + 1):
        x = updater.coordinates(state)
        n = state.n
        energy = math.fsum(map(squared, x))
        active = squared(x[2 + state.head])
        site_total = math.fsum(map(squared, x[2:]))
        reserve = updater.W / (1 << n)
        allocation = [updater.W / (1 << j) + (updater.B if j == state.head + 1 else 0)
                      for j in range(1, n + 1)]
        exact = updater.C + reserve + sum(allocation)
        budget = 64 * EPS * (t + 1) * float(expected)
        row = {"t": t, "n": n, "h": state.head + 1, "norm2": energy,
               "exact_allocation_sum": str(exact), "u2": squared(x[0]),
               "active2": active, "strong_sites": sum(squared(z) >= 1 for z in x[2:]),
               "site_rms": math.sqrt(site_total / n), "norm2_budget": budget}
        require(exact == expected and abs(energy - float(expected)) <= budget and
                active >= float(updater.B) - 16 * EPS and
                site_total <= float(expected) + budget, "energy/amplitude violation")
        require(row["strong_sites"] <= int(expected), "simultaneous amplitude bound")
        rows.append(row)
        if state.head == n - 1 and n >= 3:
            first_reads.append((t, x))
        if t < start_tick(last + 1):
            after = updater.step(state)
            chord = abs(after.u - state.u)
            require(chord >= 1 - 32 * EPS * (t + 1), "old oscillator stopped")
            row["old_chord"] = chord
            state = after
    distances = []
    for (t, x), (v, y) in itertools.combinations(first_reads, 2):
        dist = math.sqrt(math.fsum(squared(a - b) for a, b in
                                   itertools.zip_longest(x, y, fillvalue=0j)))
        require(dist >= math.sqrt(updater.B) - 16 * EPS, "loss of physical separation")
        distances.append([t, v, dist])
    return {"s0": "17/53", "steps": len(rows) - 1, "states": rows,
            "max_norm2_error": max(abs(r["norm2"] - expected) for r in rows),
            "max_u2_error": max(abs(r["u2"] - updater.C) for r in rows),
            "min_old_chord": min(r["old_chord"] for r in rows[:-1]),
            "min_active2": min(r["active2"] for r in rows),
            "max_norm2_budget": rows[-1]["norm2_budget"],
            "first_read_distances": distances,
            "min_first_read_distance": min(v[2] for v in distances)}


def _new_site_read(updater: Updater, n: int, born: Fraction) -> tuple[State, Fraction]:
    seed = cantor_preimage(Fraction(0), born)
    for _ in range(n - 3):
        seed = half_turn_preimage(seed)
    state = updater.run(updater.initial(seed), start_tick(n) + n - 1)
    require(state.n == n and state.head == n - 1, "incorrect first-read timing")
    return state, seed


def causal_pairs(updater: Updater, last: int = 20) -> list[dict]:
    rows = []
    for n in range(2, last + 1):
        pair = []
        if n == 2:
            # Site 2 exists initially. Adjust its initial angle for the incoming shear.
            source = updater.initial().phases[0]
            offset = source
            for target in (Fraction(0), Fraction(1, 2)):
                initial_angle = (target - offset) % 1
                initial = updater.initial(Fraction(0), (source, initial_angle))
                pair.append((updater.step(initial), Fraction(0), initial_angle))
        else:
            reference, _ = _new_site_read(updater, n, Fraction(0))
            offset = reference.phases[-1]
            for target in (Fraction(0), Fraction(1, 2)):
                born = (target - offset) % 1
                state, seed = _new_site_read(updater, n, born)
                pair.append((state, seed, born))
        a, b = (entry[0] for entry in pair)
        require(a == replace(b, phases=b.phases[:-1] + (a.phases[-1],)) and
                (a.phases[-1], b.phases[-1]) == (0, Fraction(1, 2)) and a.s == 0,
                "paired states differ outside the read phase")
        u0, upi = updater.step(a).u, updater.step(b).u
        response = abs(u0 - upi)
        t = start_tick(n) + n - 1
        bound = 2 * math.sqrt(updater.C) * math.sin(updater.kappa)
        require(abs(response - bound) <= 32 * EPS * (t + 2), "causal chord differs")
        rows.append({"n": n, "first_read_t": t, "initial_site_control": n == 2,
                     "s0_pair": [str(entry[1]) for entry in pair],
                     "birth_or_initial_turns": [str(entry[2]) for entry in pair],
                     "incoming_shear": str(offset), "read_turns": ["0", "1/2"],
                     "common_u_before": [a.u.real, a.u.imag],
                     "u_after": [[u0.real, u0.imag], [upi.real, upi.imag]],
                     "response": response, "abs_error_from_one": abs(response - 1)})
    return rows


def distinguish(rule: UnaryCycle) -> dict:
    """Reachability and a distinguishing unary suffix for each unordered state pair."""
    q = rule.mark
    reachable = []
    while q not in reachable:
        reachable.append(q)
        q = rule.edges[q]
    # The row for a state is its acceptance vector for suffix lengths 0..p-1.
    signatures = {}
    for start in reachable:
        q, bits = start, []
        for _ in reachable:
            bits.append(q == rule.mark)
            q = rule.edges[q]
        signatures[start] = tuple(bits)
    witnesses = []
    for a, b in itertools.combinations(reachable, 2):
        suffix = next((k for k, (x, y) in enumerate(zip(signatures[a], signatures[b]))
                       if x != y), None)
        require(suffix is not None, "two states have identical cycle signatures")
        witnesses.append([a, b, suffix])
    return {"edges": rule.edges, "mark": rule.mark, "reachable_order": reachable,
            "minimal_states": len(set(signatures.values())), "pair_suffix_lengths": witnesses}


def rule_tables(updater: Updater) -> list[dict]:
    state = updater.initial()
    rows = []
    while len(state.rule.edges) <= 16:
        if not rows or len(state.rule.edges) != rows[-1]["minimal_states"]:
            proof = distinguish(state.rule)
            proof["first_n"] = state.n
            rows.append(proof)
        state = updater.step(state)
    require([r["minimal_states"] for r in rows] == [2, 4, 8, 16], "missing rule rewrite")
    return rows


def _first_fifth_read(updater: Updater, base: State, birth: Fraction) -> State:
    s = cantor_preimage(Fraction(0), birth)
    return updater.run(replace(base, s=s), 8)  # four ticks to birth, four to h=5


def winding(updater: Updater, mesh: int = 64) -> list[dict]:
    shared = updater.run(updater.initial(), start_tick(4))
    rows = []
    for rule in (shared.rule, shared.rule.double_cover()):
        base = replace(shared, rule=rule, cursor=rule.mark)
        reference = _first_fifth_read(updater, base, Fraction(0))
        offset = reference.phases[-1]
        responses, s_values = [], []
        for i in range(mesh + 1):
            target = Fraction(i, mesh) % 1
            before = _first_fifth_read(updater, base, (target - offset) % 1)
            require(before.phases[-1] == target and
                    replace(before, phases=reference.phases) == reference and
                    before.phases[:-1] == reference.phases[:-1],
                    "winding experiment changed another pre-read variable")
            after = updater.step(before)
            responses.append((after.phases[0] - before.phases[0]) % 1)
            s_values.append(str(cantor_preimage(Fraction(0), (target - offset) % 1)))
        increments = [(b - a + Fraction(1, 2)) % 1 - Fraction(1, 2)
                      for a, b in itertools.pairwise(responses)]
        degree = sum(increments)
        weight = reference.law.weights[-1]
        require(2 * weight < mesh and degree.denominator == 1 and
                responses[0] == responses[-1], "ambiguous circle lift")
        rows.append({"p": len(rule.edges), "n_before": base.n, "c5": weight,
                     "rule_after": reference.rule.edges, "mesh": mesh, "s_at_n4": s_values,
                     "site1_response_turns": list(map(str, responses)),
                     "lift_increments": list(map(str, increments)), "winding": int(degree)})
    require(rows[0]["s_at_n4"] == rows[1]["s_at_n4"] and
            [r["winding"] for r in rows] == [4, 1], "rule intervention failed")
    return rows
