"""Finite witnesses for the reachability theorem, quantization and the closed relation."""

from __future__ import annotations

from collections import Counter
from fractions import Fraction
from itertools import product

from .cantor import CantorAddress, cantor_preimage, peano, round_code
from .model import BirthCircle, State, Updater


Q = 8
BIRTHS = 3
TICKS = sum(range(2, 2 + BIRTHS))


def require(condition: bool, description: str) -> None:
    if not condition:
        raise ArithmeticError(description)


def make_address(first: int, second: int, third: int) -> CantorAddress:
    # Work backwards from s3=0. Only the outermost interleaving needs compression.
    s2 = cantor_preimage(Fraction(0), Fraction(third, Q))
    s1 = cantor_preimage(s2, Fraction(second, Q))
    return CantorAddress.interleave(s1, Fraction(first, Q), 3)


def rollout(updater: Updater, seed: Fraction | CantorAddress) -> tuple[State, tuple]:
    state = updater.initial(seed)
    births = []
    for _ in range(TICKS):
        after = updater.step(state)
        if after.n > state.n:
            births.append(after.phases[-1])
        state = after
    return state, tuple(births)


def grid_vector(phases: tuple[Fraction, ...], q: int = Q) -> tuple[int, ...]:
    values = [phase * q for phase in phases]
    require(all(v.denominator == 1 for v in values), "phase outside exact grid")
    return tuple(v.numerator for v in values)


def undo_births(vector: tuple[int, ...], weights: tuple[int, ...], q: int = Q) -> tuple:
    """Independently reverse each completed sweep with integer subtraction in Z/qZ."""
    sites = list(vector)
    births = []
    while len(sites) > 2:
        births.append(sites.pop())
        n = len(sites)
        for h in reversed(range(n)):
            target = (h + 1) % n
            sites[target] = (sites[target] - weights[h] * sites[h]) % q
    return tuple(sites), tuple(reversed(births))


def enumerate_witnesses(updater: Updater) -> tuple:
    initial_modes = grid_vector(updater.initial().phases)
    records, addresses = [], []
    vectors = set()
    for wanted in product(range(Q), repeat=BIRTHS):
        address = make_address(*wanted)
        # Serialize the single scalar, then restart the forward computation.
        scalar = [address.pairs, address.prefix, str(address.tail)]
        seed = CantorAddress(scalar[0], scalar[1], Fraction(scalar[2]))
        state, births = rollout(updater, seed)
        vector = grid_vector(state.phases)
        initial, recovered = undo_births(vector, state.law.weights)
        require(initial == initial_modes and recovered == wanted == grid_vector(births),
                "birth history did not survive forward and inverse transport")
        require(state.s == 0, "residual differs from the common fiber")
        records.append({"s0": scalar, "birth_indices": wanted, "modes": vector,
                        "inverse_birth_indices": recovered, "s3": str(state.s)})
        addresses.append(seed)
        vectors.add(vector)
    require(len(vectors) == len(records) == Q ** BIRTHS, "collision in exact phase vectors")
    repeated, repeated_births = rollout(updater, addresses[-1])
    require((repeated, repeated_births) == rollout(updater, addresses[-1]),
            "fixed initial state has inconsistent deterministic successors")
    result = {"q": Q, "births": BIRTHS, "tick": TICKS, "initial_modes": initial_modes,
              "u0": [1, 0], "terminal_residual": "0", "distinct_vectors": len(vectors),
              "distinct_new_site_tuples": len({v[2:] for v in vectors}),
              "collisions": len(records) - len(vectors), "fixed_seed_replay_equal": True,
              "s0_fields": ["base9_prefix_length", "base9_prefix_integer", "odd_bit_tail_fraction"],
              "witnesses": records}
    return result, addresses, vectors


def finite_bits(updater: Updater, addresses: list, targets: set) -> list[dict]:
    experiments = []
    for bits in (3, 6, 8, 9):
        levels = 1 << bits
        codes = [round_code(s, bits) for s in addresses]
        counts = Counter(codes)
        records, modes, bins, exact_targets = [], [], [], []
        for code in range(levels):
            seed = Fraction(code, levels - 1)
            state, born = rollout(updater, seed)
            modes.append(state.phases)
            bins.append(tuple(int(Q * turn) for turn in born))
            on_grid = all((v * Q).denominator == 1 for v in state.phases)
            hit = on_grid and grid_vector(state.phases) in targets and state.s == 0
            exact_targets.append(hit)
            records.append({"code": code, "s0": str(seed), "witness_count": counts[code],
                            "birth_turns": list(map(str, born)), "birth_bins": bins[-1],
                            "modes": list(map(str, state.phases)), "s3": str(state.s),
                            "hits_target_fiber": hit})

        def summary(active) -> dict:
            active = set(active)
            return {"codes": len(active), "distinct_mode_vectors": len({modes[i] for i in active}),
                    "distinct_birth_bins": len({bins[i] for i in active}),
                    "distinct_exact_target_vectors_at_s3_zero":
                        len({modes[i] for i in active if exact_targets[i]})}

        rounded, full = summary(codes), summary(range(levels))
        require(rounded["distinct_mode_vectors"] <= rounded["codes"] <= levels and
                full["distinct_mode_vectors"] <= levels, "finite-bit pigeonhole bound")
        experiments.append({"bits": bits, "levels": levels, "rounded_512": rounded,
                            "whole_codebook": full, "codes_in_witness_order": codes,
                            "codebook_runs": records})
    return experiments


def relation_grid(updater: Updater, targets: set) -> dict:
    initial = updater.initial(Fraction(0))
    frontier = [initial]
    layers = []
    for tick in range(1, TICKS + 1):
        following = []
        birth = False
        for state in frontier:
            result = updater.relation(state)
            if isinstance(result, BirthCircle):
                following.extend(result.grid(Q))
                birth = True
            else:
                following.append(result)
        frontier = following
        if birth:
            vectors = [grid_vector(s.phases) for s in frontier]
            histories = {undo_births(v, s.law.weights)[1] for v, s in zip(vectors, frontier)}
            k = frontier[0].n - initial.n
            require(len(histories) == len(set(vectors)) == len(frontier) == Q ** k,
                    "closed relation lost a branch")
            layers.append({"tick": tick, "n": frontier[0].n, "paths": len(frontier),
                           "distinct_histories": len(histories), "vectors": vectors})
    require(set(layers[-1]["vectors"]) == targets and all(s.s == 0 for s in frontier),
            "single-point relation disagrees with the deterministic fiber")
    return {"fixed_s0": "0", "fixed_initial_modes": grid_vector(initial.phases),
            "q": Q, "layers": layers, "same_final_mode_set_as_deterministic": True}


def regularity_witnesses() -> list[dict]:
    rows = []
    for r in (1, 2, 4, 8, 16, 32):
        s = Fraction(2, 3 ** (2 * r))
        x, y = peano(s)
        require((x, y) == (0, Fraction(1, 2 ** r)), "wrong local expansion of P")
        rows.append({"r": r, "s": str(s), "P": [str(x), str(y)], "slope": str(y / s)})
    return rows
