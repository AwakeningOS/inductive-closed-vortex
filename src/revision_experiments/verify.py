"""Check the assembled primary record against the equations, pairings and local source bytes."""

from __future__ import annotations

import argparse
import json
import math
from itertools import product

import numpy as np

from .endurance import ALLOCATIONS, PRECISIONS, SIGMAS
from .evolution import ARMS, BLOCKS, SEEDS, block, comparisons
from .fibers import FOLLOW, WINDOW, mesh, neighborhood, axes
from .run import OLD_ASTRA, OLD_ICV, OUT, ROOT, sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(primary):
    d = json.loads(primary.read_text())
    hashes = d["source_sha256"]
    for path, value in hashes.items():
        require(sha(ROOT/path) == value, path)
    baseline = {OLD_ICV: "43b6a45a6c49b456dbd448d6fa0d008d37b2f475b63c9565ba2220fe6db643c1",
                OLD_ASTRA: "155e47f252443328a682ae0cf0e8eb4f1be472b8e7e011af9453452a0f2874b0"}
    for path,value in baseline.items():
        require(hashes[path] == value,path)
    icv = json.loads((ROOT/OLD_ICV).read_text())
    for path,value in icv["source_sha256"].items():
        require(hashes["src/"+path] == value,path)
    astra = json.loads((ROOT/OLD_ASTRA).read_text())
    for path,value in astra["sha256_of_executed_sources"].items():
        require(hashes[path] == value,path)
    for stage in d["stages"].values():
        require(all(hashes[p] == h for p,h in stage["source_sha256"].items()),stage["stage"])

    e = d["S2_A1_A2"]
    lookup = {(r["seed"],r["arm"]): r for r in e["runs"]}
    require(len(lookup) == len(e["runs"]) and set(lookup) == set(product(SEEDS,ARMS)),"arm grid")
    for seed in SEEDS:
        common = lookup[seed,ARMS[0]]["initial"]
        for arm in ARMS:
            r = lookup[seed,arm]
            require(r["initial"] == common and len(r["history"]) == 80, (seed,arm))
            require(r["windows"] >= 160 and not r["capacity_windows"],"run denominator")
            require(r["final_dim"] == 5+2*sum(v["survived"] for v in r["history"]), "final dimension")
            for k,(lo,hi) in BLOCKS.items():
                require(block(r["history"][lo:hi]) == r["blocks"][k],"block")
            for i,(h,b,g) in enumerate(zip(r["history"],r["births"],r["grades"],strict=True),1):
                old,new = h["heldout_nmse_without_pair"],h["heldout_nmse_with_pair"]
                gain = math.log((old+1e-10)/(new+1e-10))/2
                require(h["proposal_idx"] == b["mode_id"] == g["mode_id"] == i,"proposal ID")
                require(abs((gain-0.076)-h["mdl_fitness"]) < 1e-13 and h["pred_gain"] == old-new,"MDL")
                gates = []
                if h["mode_energy_ratio"] < 1e-4:
                    gates.append("low_activity")
                if h["realized_base_coupling"] < 0.01:
                    gates.append("weak_coupling")
                # The FFT peak-bin guard is applied in the source and covered by the archived tests.
                if "near_1_to_1_lock" in h["eligibility_failures"]:
                    require(h["mode_peak_concentration"] >= .90 and h["frontier_peak_gap_bins"] <= .5,"lock")
                    gates.append("near_1_to_1_lock")
                require(gates == h["eligibility_failures"],"eligibility")
                require(h["survived"] == (not gates and h["mdl_fitness"] > 0) == (g["event"] == "consolidate"),
                        "trial decision")
            for key,value in r["invariants"].items():
                require(value < (1e-12 if key == "energy_drift" else 1e-13),(arm,seed,key,value))
        a,b = (lookup[seed,k]["births"] for k in ("cov_aligned","icv_random_proposal"))
        for x,y in zip(a,b,strict=True):
            for k in ("raw_latent","portal_gain","backreaction_gain","freq_detuning","energy_cap_share","omega"):
                require(x[k] == y[k],("A1 matching",seed,k))
            require(x["cov_alignment"] == 1 and y["cov_alignment"] == 0,"frame treatment")
            require(np.allclose(x["feedback_norms"],y["feedback_norms"],atol=1e-13,rtol=0),"feedback norms")
        probe = lookup[seed,"icv_syntactic_G"]["intervention"]
        require(probe["trial"] == 41 and probe["sham_max_distance"] == 0 and len(probe["draws"]) == 8,"sham")
    require(comparisons(e["runs"]) == e["contrasts"],"seed contrasts")
    require(len(e["archived_prefixes"]) == 10 and all(r["history_exact"] for r in e["archived_prefixes"]),
            "historical prefix")

    f = d["S1"]
    points = {tuple(r["chart"]):r for r in f["trajectories"]}
    require(set(points) == set(mesh()),"initial chart coverage")
    for r in points.values():
        require(abs(np.dot(r["initial"][2:],r["initial"][2:])-.75) < 1e-14 and
                r["max_energy_drift"] < 1e-12 and r["max_core_error"] < 1e-13,"ensemble invariant")
    a,b = axes()
    grids = {"curve": [points[x,0.] for x in a],"patch":[points[x,y] for x in a[::4] for y in b]}
    for k,g in grids.items():
        require(json.loads(json.dumps(neighborhood(g))) == f["families"][k],"neighborhood recount")
    branch = f["branch"]
    circles = [v for v in branch["rows"] if isinstance(v["label"],int)]
    require(len(circles) == 32 and branch["fixed_replay_identical"] and branch["base_diameter_at_birth"] == 0 and
            math.isclose(branch["pair_diameter_at_birth"],2*branch["epsilon"],abs_tol=1e-14),"relation")
    for v in branch["rows"]:
        require(v["energy_event_error"] < 1e-14 and v["protected_event_error"] < 1e-14 and
                v["max_energy_drift"] < 1e-12,"phase birth invariant")
        require(v["kept"] == (v["trace"][str(WINDOW)]["retained_id"] == 5),"phase retention")
    for r in f.get("refinement",[]):
        a,b = r["endpoints"]
        end = r["trace"][-1]
        residual = np.linalg.norm(np.asarray(a["x"][2:5])-b["x"][2:5])
        require(abs(residual-end["distance"]) < 1e-14 and end["phase_gap"] >= math.pi/2 and
                end["future_distance"] > max(.02,2*residual),"refined natural pair")
        require(all(q["initial_base_distance"] == 0 and q["initial_norm2_difference"] < 1e-14 and
                    q["unrotated_endpoint_error"] < 1e-12 and len(q["base_distance_series"]) == FOLLOW
                    for q in r["common_law_phase_replays"]),"common-law replay")

    a3 = d["A3"]
    paths = a3["trajectories"]
    keys = {(p["seed"],p["allocation"],p["precision"],p["sigma"]) for p in paths}
    require(len(paths) == len(keys) and keys == set(product(SEEDS,ALLOCATIONS,PRECISIONS,SIGMAS)),"A3 grid")
    schedules = {}
    for p in paths:
        rows = p["stages"]
        require([r["n"] for r in rows] == list(range(2,41)),"stage coverage")
        signature = [(r["tick"],r["exact_turn"]) for r in rows]
        require(schedules.setdefault(p["seed"],signature) == signature,"paired exact reference")
        fail = [r["n"] for r in rows if r["phase_error_rad"] > a3["phase_tolerance_rad"]]
        require(p["first_failure"] == (fail[0] if fail else None) and p["failed_reads"] == len(fail),"horizon")
        require(p["max_norm2_error"] < 8*2**(1-a3["precision_bits"][p["precision"]]),"Cartesian norm")
    for a in ALLOCATIONS:
        for record in a3["isolated"][a].values():
            require(max(abs(r["worst_rad_measured"]-r["worst_rad_theory"]) for r in record["rows"]) < 1e-12,
                    "isolated bound")
            predicted = record["guarantee"]["first_unguaranteed_stage"]
            require(record["first_measured_failure"] == (predicted if predicted and predicted <= 40 else None),
                    "isolated horizon")
    return {"source_digests": len(hashes), "archived_prefixes": 10, "evolution_runs": len(lookup),
            "graded_trials": sum(len(r["history"]) for r in e["runs"]), "chart_points": len(points),
            "circle_successors": len(circles), "endurance_paths": len(paths),
            "first_reads": sum(len(p["stages"]) for p in paths), "primary_sha256": sha(primary)}


if __name__ == "__main__":
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path, nargs="?", default=OUT/"revision_experiments_results.json")
    print(json.dumps(verify(parser.parse_args().primary),indent=2))
