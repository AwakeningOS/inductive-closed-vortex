"""Falsification and boundary tests for the four-level Astra model."""

import itertools
import math
import unittest
from dataclasses import replace
from fractions import Fraction as F
from unittest.mock import patch

from src.astra_model.cantor import (
    CantorAddress, cantor_preimage, half_turn_preimage, peano, peano_enclosures, round_code,
)
from src.astra_model.model import BirthCircle, Shift, UnaryCycle, Updater
from src.astra_model.observables import (
    causal_pairs, distinguish, physical_trace, rule_tables, squared, start_tick, winding,
)
from src.astra_model.reachability import (
    enumerate_witnesses, finite_bits, grid_vector, regularity_witnesses, relation_grid, undo_births,
)
from src.astra_model.shifts import cat_map, shift_run


class CantorTests(unittest.TestCase):
    def test_gap_interpolation_and_double_names(self):
        samples = [(F(0), (0, 0)), (F(1), (1, 1)), (F(1, 3), (F(1, 2), 1)),
                   (F(2, 3), (F(1, 2), 0)), (F(1, 9), (F(1, 2), F(1, 2))),
                   (F(2, 9), (0, F(1, 2))), (F(4, 9), (F(1, 2), F(2, 3))),
                   (F(5, 18), (F(1, 4), F(3, 4))), (F(1, 4), (0, 1)),
                   (F(3, 4), (1, 0))]
        for s, expected in samples:
            self.assertEqual(peano(s), expected)
        for digits in ([1] + [0] * 39, [0] + [2] * 39):
            box = list(peano_enclosures(digits))[-1]
            for (lo, hi), target in zip(box, peano(F(1, 3))):
                self.assertLessEqual(lo, target)
                self.assertLessEqual(target, hi)
                self.assertLessEqual(hi - lo, F(1, 2 ** 20))

    def test_periodic_inverse_and_arbitrary_precision(self):
        coords = [F(0), F(1), F(1, 2), F(1, 7), F(3, 5)]
        for x, y in itertools.product(coords, repeat=2):
            self.assertEqual(peano(cantor_preimage(x, y)), (x, y))
        x = F(1, 2) + F(1, 2 ** 180)
        seed = CantorAddress.interleave(x, F(3, 8), 3)
        self.assertEqual(peano(seed), (x, F(3, 8)))
        self.assertEqual(float(seed), float(CantorAddress.interleave(F(1, 2), F(3, 8), 3)))

    def test_arbitrary_ternary_name_and_gap_boxes(self):
        bits = [i.bit_count() % 2 for i in range(90)]
        trits = [2 * bit for bit in bits]
        box = list(peano_enclosures(trits))[-1]
        for axis in (0, 1):
            prefix = sum(F(bit, 2 ** j) for j, bit in enumerate(bits[axis::2], 1))
            self.assertEqual(box[axis], (prefix, prefix + F(1, 2 ** 45)))
        for s in (F(5, 18), F(29, 31), F(1, 7), F(17, 53)):
            r, trits = s.numerator, []
            for _ in range(60):
                digit, r = divmod(3 * r, s.denominator)
                trits.append(digit)
            prior = ((0, 1), (0, 1))
            for box in peano_enclosures(trits):
                for (lo, hi), (a, b), z in zip(box, prior, peano(s)):
                    self.assertTrue(a <= lo <= z <= hi <= b)
                prior = box

    def test_exact_comparison_rounding_and_gap_inverse(self):
        for x in (F(0), F(1), F(1, 3), F(3, 4), F(2, 7)):
            self.assertEqual(peano(half_turn_preimage(x)), (x, F(1, 2)))
            seed = CantorAddress.interleave(x, F(5, 8), 3)
            scalar = cantor_preimage(x, F(5, 8))
            for bits in (3, 6, 8, 9):
                self.assertEqual(round_code(seed, bits), round_code(scalar, bits))
            self.assertEqual(seed.compare(scalar), 0)
            self.assertEqual(seed.compare(scalar + F(1, 10 ** 80)), -1)
        self.assertEqual(round_code(F(1, 14), 3), 1)
        self.assertEqual(round_code(F(0), 3), 0)
        self.assertEqual(round_code(F(1), 3), 7)

    def test_non_lipschitz_ratios(self):
        for row in regularity_witnesses():
            self.assertEqual(F(row["slope"]), F(9, 2) ** row["r"] / 2)


class PhysicsTests(unittest.TestCase):
    def test_preupdate_shear_readout_and_boundary_birth(self):
        u = Updater()
        s = u.initial(F(1, 9))
        first = u.step(s)
        self.assertEqual(first.phases, (F(1, 8), F(1, 2)))
        self.assertEqual((first.head, first.cursor, first.s), (1, 1, s.s))
        second = u.step(first)
        self.assertEqual(second.phases, (F(5, 8), F(1, 2), F(1, 2)))
        self.assertEqual((second.head, second.cursor, second.s), (0, 0, F(1, 2)))
        self.assertEqual(second.law.weights, (1, 1, 2))
        self.assertEqual(second.law.successors, (1, 2, 0))
        self.assertAlmostEqual(abs(first.u - second.u), 1, places=14)

    def test_complex_coordinates_match_allocation(self):
        u = Updater(C=F(3, 2), B=F(5, 3), W=F(7, 4))
        state = u.initial(F(13, 37))
        for _ in range(82):
            x = u.coordinates(state)
            self.assertAlmostEqual(squared(x[0]), u.C, places=12)
            self.assertAlmostEqual(squared(x[1]), u.W / 2 ** state.n, places=14)
            for j, z in enumerate(x[2:]):
                self.assertAlmostEqual(squared(z), u.W / 2 ** (j + 1) + (j == state.head) * u.B)
            self.assertAlmostEqual(math.fsum(map(squared, x)), u.C + u.B + u.W, places=12)
            state = u.step(state)

    def test_energy_motion_separation_and_reachable_pairs(self):
        u = Updater()
        trace = physical_trace(u)
        self.assertEqual(trace["steps"], 209)
        self.assertEqual(len(trace["first_read_distances"]), math.comb(18, 2))
        self.assertGreaterEqual(trace["min_first_read_distance"], 1)
        self.assertLess(trace["max_norm2_error"], 1e-12)
        pairs = causal_pairs(u)
        self.assertEqual([r["n"] for r in pairs], list(range(2, 21)))
        for pair in pairs:
            self.assertLess(pair["abs_error_from_one"], 1e-13)
            if pair["n"] >= 3:
                self.assertNotEqual(*pair["s0_pair"])


class ReachabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.exact, cls.seeds, cls.targets = enumerate_witnesses(Updater())

    def test_all_512_from_scalar_alone_and_inverse_shear(self):
        self.assertEqual((self.exact["tick"], self.exact["collisions"]), (9, 0))
        self.assertEqual(len(set(self.seeds)), 512)
        self.assertEqual(len(self.targets), 512)
        for v in self.targets:
            old, history = undo_births(v, (1, 1, 2, 1, 4))
            self.assertEqual(old, (1, 3))
            self.assertEqual(len(history), 3)
        self.assertEqual(self.exact["distinct_new_site_tuples"], 512)

    def test_rounded_real_and_full_codebook(self):
        for row in finite_bits(Updater(), self.seeds, self.targets):
            levels = 2 ** row["bits"]
            runs = row["codebook_runs"]
            self.assertEqual(len(runs), levels)
            self.assertEqual(sum(r["witness_count"] for r in runs), 512)
            used = {tuple(r["modes"]) for r in runs if r["witness_count"]}
            self.assertEqual(row["rounded_512"]["distinct_mode_vectors"], len(used))
            self.assertLess(len(used), 512)
            self.assertLessEqual(len(used), levels)
            self.assertEqual(runs[-1]["s0"], "1")

    def test_relation_from_one_point_without_peano(self):
        with patch("src.astra_model.model.peano", side_effect=AssertionError("P was called")):
            control = relation_grid(Updater(), self.targets)
            u = Updater()
            circle = u.relation(u.step(u.initial()))
            self.assertIsInstance(circle, BirthCircle)
            self.assertEqual(circle.at(F(2, 19)).phases[-1], F(2, 19))
            self.assertEqual(circle.at(F(1)), circle.at(F(0)))
        self.assertEqual([r["paths"] for r in control["layers"]], [8, 64, 512])


class RuleAndShiftTests(unittest.TestCase):
    def test_relabelled_table_double_cover_and_actual_cursor(self):
        r = UnaryCycle((2, 3, 1, 0), 2)
        lifted = r.double_cover()
        self.assertEqual([i % 4 for i in lifted.edges], list(r.edges) * 2)
        self.assertEqual(distinguish(lifted)["minimal_states"], 8)
        u = Updater()
        initial = replace(u.initial(), rule=r, cursor=r.mark)
        one = u.step(initial)
        self.assertEqual(one.cursor, r.edges[r.mark])
        two = u.step(one)
        self.assertEqual(two.rule, r)
        self.assertEqual((two.law.weights[-1], two.cursor), (1, r.mark))
        for row in rule_tables(u):
            p = row["minimal_states"]
            self.assertEqual(len(row["pair_suffix_lengths"]), math.comb(p, 2))
            for a, b, length in row["pair_suffix_lengths"]:
                for _ in range(length):
                    a, b = row["edges"][a], row["edges"][b]
                self.assertNotEqual(a == row["mark"], b == row["mark"])

    def test_same_n_physical_winding(self):
        rows = winding(Updater())
        self.assertEqual([(r["p"], r["c5"], r["winding"]) for r in rows], [(4, 4, 4), (8, 1, 1)])
        self.assertEqual(rows[0]["s_at_n4"], rows[1]["s_at_n4"])
        for r in rows:
            self.assertEqual(sum(map(F, r["lift_increments"])), r["winding"])

    def test_projected_shift_and_growth_clock(self):
        for n in range(2, 16):
            self.assertEqual(Shift().outside_images(n), (n,))
            self.assertEqual(Shift(n).outside_images(n), ())
        for m in (2, 3, 4, 5):
            r = shift_run(m, 128)
            self.assertEqual(len(r["births"]), m - 2)
            self.assertEqual(r["terminal_n"], m)
            self.assertGreater(r["stages"][-1]["sweeps"], 20)
        r = shift_run(None, start_tick(18))
        self.assertEqual(r["terminal_n"], 18)
        for stage in r["stages"]:
            n = stage["n"]
            self.assertEqual(stage["first_sweep_read_ticks"], list(range(start_tick(n), start_tick(n) + n)))
        for site in r["site_returns"]:
            self.assertEqual(site["consecutive_gaps"], list(range(max(2, site["site"]), 17)))

    def test_hyperbolic_growth_and_periodic_point(self):
        row = cat_map()
        self.assertEqual(row["matrix"], [[2, 1], [1, 1]])
        self.assertAlmostEqual(row["late20_log_per_sweep"], math.log((3 + math.sqrt(5)) / 2), places=13)
        self.assertEqual(row["zero_mode_orbit_return_ticks"], 6)
        u = Updater(Shift(2))
        images = {grid_vector(u.run(u.initial(phases=(F(a, 8), F(b, 8))), 2).phases)
                  for a, b in itertools.product(range(8), repeat=2)}
        self.assertEqual(len(images), 64)


if __name__ == "__main__":
    unittest.main()
