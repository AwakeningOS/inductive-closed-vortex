"""Invariant and specificity checks for the five peer-review experiments."""

import copy
import math
import unittest
from fractions import Fraction

import numpy as np
import torch

from src.astra_model.model import Updater
from src.inductive_universe import InductiveClosedVortex, UniverseConfig
from src.revision_experiments.endurance import (ALLOCATIONS, PRECISIONS, REF, SIGMAS, Arithmetic,
                                                endurance_path, energy, isolated_reads, itinerary, local_bound,
                                                phase_error, radii)
from src.revision_experiments.evolution import (RevisionUniverse, block, digest_arrays, mode_arrays,
                                                paired, probe_policy)
from src.revision_experiments.fibers import birth_state, neighborhood, phased_birth, END, FOLLOW
from src.revision_experiments.grammar import RuleTable, compose
from src.revision_experiments.refine_fibers import common_law


def setUpModule():
    torch.set_num_threads(1)


def covariance():
    return torch.tensor([[0,0,3,0,0], [0,0,0,2,0], [0,0,0,0,1]], dtype=torch.float64)


class ProposalTests(unittest.TestCase):
    def test_historical_arms_keep_source_behavior(self):
        for arm, mode in (("icv_fixed_G","icv_fixed_G"),("icv_param_G_long","icv_full")):
            parent = InductiveClosedVortex(UniverseConfig(mode=mode,max_dim=165,seed=22,sat_warmup_steps=32))
            child = RevisionUniverse(arm,22,32)
            for _ in range(128):
                parent.step()
                child.step()
            self.assertTrue(torch.equal(parent.x, child.x))
            self.assertEqual(parent.meta_gen.history, child.meta_gen.history)

    def test_random_operator_is_independent_of_residual_orientation(self):
        cov = covariance()
        other = cov.roll(1,dims=0).clone()
        other[:,2:] = cov[:,2:].roll(1,dims=1)
        for arm, invariant in (("icv_random_proposal",True),("cov_aligned",False)):
            hashes = []
            for cov_i in (cov,other):
                u = RevisionUniverse(arm,33,32)
                u._spawn_candidate_mode(cov_i,0.77,0.2)
                hashes.append(digest_arrays(*mode_arrays(u.modes[-1])))
            self.assertEqual(hashes[0] == hashes[1],invariant)

    def test_matched_frames_gains_frequencies_and_skew(self):
        outputs = []
        for arm in ("icv_random_proposal","cov_aligned"):
            u = RevisionUniverse(arm,33,32)
            u._spawn_candidate_mode(covariance(),0.71,0.2)
            m, e = u.modes[-1],u.events_log[-1]
            self.assertLess(e["frame_gram_error"],1e-14)
            self.assertAlmostEqual(e["gate_norm"],1)
            for mat in (m.back_skew_1,m.back_skew_2):
                self.assertTrue(torch.equal(mat,-mat.T))
                self.assertEqual(float(mat[:2].abs().max()),0)
                self.assertAlmostEqual(float(mat.norm()),math.sqrt(2)*e["backreaction_gain"])
            outputs.append([m.omega,m.energy_cap,e["portal_gain"],*e["feedback_norms"]])
            if arm == "cov_aligned":
                self.assertAlmostEqual(e["portal_empirical_overlap"],1)
        np.testing.assert_allclose(*outputs,rtol=1e-14)

    def test_typed_operator_composition_and_invariants(self):
        u = RevisionUniverse("icv_syntactic_G",11,32)
        u._spawn_candidate_mode(covariance(),0.5,0.2)
        m, recipe = u.modes[-1],u._pending_recipe
        old = copy.deepcopy(m)
        word = (("gate",1),("feedback",-1),("frequency",1),("portal",1))
        compose(m,word,recipe)
        self.assertNotEqual(digest_arrays(*mode_arrays(old)),digest_arrays(*mode_arrays(m)))
        self.assertAlmostEqual(float(m.gate_vec.norm()),1)
        for skew in (m.back_skew_1,m.back_skew_2):
            self.assertLess(float((skew+skew.T).abs().max()),1e-14)
        self.assertAlmostEqual(float(m.portal_mat.norm()),float(old.portal_mat.norm()))
        self.assertTrue(torch.equal(m.portal_mat[:2],torch.zeros_like(m.portal_mat[:2])))
        compose(m,tuple((p,-s) for p,s in reversed(word)),recipe)
        for v,w in zip(mode_arrays(old),mode_arrays(m)):
            np.testing.assert_allclose(v,w,rtol=1e-14,atol=1e-14)

    def test_graded_outcomes_grow_split_and_retire_rules(self):
        table = RuleTable(18)
        initial = table.structure()
        for i in range(1,161):
            x = 0.1 if i%2 else 0.9
            idx,word = table.select(x)
            reward = (0.2 if x > 0.5 else -0.4) if not word else -0.8
            table.record(idx,word,x,reward,reward>0,i)
        self.assertEqual(initial["trie_nodes"],1)
        edits = {e["edit"] for e in table.edits}
        self.assertEqual(edits,{"extend","retire","split"})
        self.assertGreater(table.structure()["max_word_length"],1)
        self.assertGreater(table.structure()["regimes"],1)

    def test_generator_replay_and_sham(self):
        u = RevisionUniverse("icv_syntactic_G",55,32)
        u.capture_trial = 1
        u._spawn_candidate_mode(covariance(),0.6,0.2)
        table = RuleTable(11)
        for i in range(1,5):
            idx,word = table.select(0.5)
            table.record(idx,word,0.5,0.25,True,i)
        result = probe_policy(u.probe,table,draws=2,steps=24)
        self.assertEqual(result["sham_max_distance"],0)
        self.assertTrue(all(r["operator_l2"] > 0 and r["max_base_distance"] > 0 for r in result["draws"]))
        self.assertEqual(u.probe[0].dim,5)

    def test_seed_level_statistic_and_block_denominator(self):
        p = paired([1,1,1,1])
        self.assertEqual(p["sign_flip_two_sided_p"],2/16)
        self.assertEqual(paired([0]*8)["sign_flip_two_sided_p"],1)
        result = block([dict(survived=bool(i),mdl_fitness=i,pred_gain=i/2) for i in (0,1)])
        self.assertEqual((result["retention"],result["fitness"],result["delta_nmse"]),(0.5,0.5,0.25))


class FiberTests(unittest.TestCase):
    def test_same_law_phase_replay_changes_only_the_pair(self):
        a = common_law((0.,0.),0.)
        self.assertEqual(a["initial_base_distance"],0)
        self.assertLess(a["initial_norm2_difference"],1e-14)
        self.assertEqual(len(a["base_distance_series"]),FOLLOW)
        self.assertGreater(max(a["base_distance_series"]),1e-5)

    def test_chart_has_constant_energy_and_common_stream(self):
        a = birth_state(0,0)
        for p in ((0.1,0.),(-0.4,0.2),(0.,1e-6)):
            b = birth_state(*p)
            self.assertAlmostEqual(float(b.x[2:].square().sum()),0.75,places=14)
            self.assertTrue(torch.equal(a.x[:2],b.x[:2]))
            self.assertTrue(torch.equal(a.rng.get_state(),b.rng.get_state()))
            self.assertTrue(torch.equal(a.meta_gen.rng.get_state(),b.meta_gen.rng.get_state()))

    def test_circle_preserves_base_protected_component_and_exact_replay(self):
        u = birth_state(0,0)
        u._spawn_candidate_mode(covariance(),0.61,0.2)
        x = []
        for angle in (0,math.pi,0):
            v = copy.deepcopy(u)
            audit = phased_birth(v,0.01,angle)
            self.assertLess(audit["energy_event_error"],1e-14)
            self.assertEqual(audit["protected_event_error"],0)
            x.append(v.x.clone())
        self.assertTrue(torch.equal(x[0][:-2],x[1][:-2]))
        self.assertAlmostEqual(float((x[0]-x[1]).norm()),0.02)
        self.assertTrue(torch.equal(x[0],x[2]))
        with self.assertRaises(ValueError):
            phased_birth(u,2,0)

    def test_neighborhood_excludes_different_births_small_amplitudes_and_pending_modes(self):
        def row(i,phase,mode,r=0.1):
            x = [0.5,0,i*0.001,0,0,r*math.cos(phase),r*math.sin(phase)]
            future = list(x)
            future[2] = i*0.1
            return {"chart":[i,0],"times": {str(END):{"x":x,"retained_id":mode,"events":[]},
                                            str(END+FOLLOW):{"x":future}}}
        r = neighborhood([row(0,0,1),row(1,math.pi,1),row(2,math.pi,2),
                          row(3,0,1,1e-5),row(4,0,None)])
        self.assertEqual(r["radii"][0.01]["future_separated"],1)
        self.assertEqual(r["radii"][0.0001]["within"],0)


class SpotlightTests(unittest.TestCase):
    def test_stage_schedule_and_shear_are_the_exact_model(self):
        plan = itinerary(11,8)
        self.assertEqual([t.stage for t in plan if t.first_read_turn is not None],list(range(2,9)))
        self.assertTrue(any(t.weight > 1 for t in plan))
        self.assertEqual(plan[0].first_read_turn,Fraction(1,2))
        self.assertEqual(Updater().initial().law.successors[0],plan[0].dst)
        self.assertEqual(plan, itinerary(11,8))

    def test_finite_sums_reserve_and_asymptotics(self):
        for a in ALLOCATIONS:
            q,h,res = radii(a,40)
            for n in (2,7,40):
                self.assertLess(abs(REF.fsum(z*z for z in q[:n])+res[n-1]**2-1),REF.mpf("1e-60"))
                self.assertLess(abs(h[n-1]**2-q[n-1]**2-1),REF.mpf("1e-60"))
                self.assertGreater(res[n-1],0)
        self.assertAlmostEqual(float(energy(20,"polynomial")/energy(40,"polynomial")),4)
        self.assertAlmostEqual(float(energy(20,"exponential")/energy(40,"exponential")),2**20)

    def test_single_read_bound_handles_censoring_and_tangent_direction(self):
        for a in ALLOCATIONS:
            for sigma in SIGMAS:
                obs = isolated_reads(a,sigma)
                g = local_bound(sigma,a)
                predicted = g["first_unguaranteed_stage"]
                self.assertEqual(obs["first_measured_failure"],predicted if predicted and predicted <= 40 else None)
                self.assertLess(max(abs(v["worst_rad_theory"]-v["worst_rad_measured"]) for v in obs["rows"]),1e-12)
        self.assertEqual(local_bound(1e-6,"exponential")["first_unguaranteed_stage"],39)

    def test_four_actual_arithmetics_and_exact_reference(self):
        maxima = []
        for p in PRECISIONS:
            ar = Arithmetic(p)
            v = ar.polar(ar.cast(1),ar.pi)
            if p != "mp128":
                self.assertEqual(v[0].dtype.name,p)
            else:
                self.assertEqual(v[0].context.prec,128)
            r = endurance_path(22,"exponential",p,0,last=5)
            self.assertEqual(len(r["stages"]),4)
            maxima.append(max(s["phase_error_rad"] for s in r["stages"]))
        self.assertTrue(all(a>b for a,b in zip(maxima,maxima[1:])))
        self.assertLess(maxima[-1],1e-30)
        self.assertAlmostEqual(phase_error((0.,-1.),Fraction(1,4)),math.pi)

    def test_identical_branch_tape_under_both_allocations_and_noise(self):
        a = endurance_path(33,"exponential","float64",0,last=7)
        b = endurance_path(33,"polynomial","float64",1e-4,last=7)
        self.assertEqual([r["exact_turn"] for r in a["stages"]],[r["exact_turn"] for r in b["stages"]])
        self.assertGreater(b["stages"][0]["phase_error_rad"],a["stages"][0]["phase_error_rad"])
        self.assertLess(max(a["max_norm2_error"],b["max_norm2_error"]),1e-14)


if __name__ == "__main__":
    unittest.main()
