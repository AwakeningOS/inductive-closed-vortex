"""Refine the closest qualifying grid pair in each family and replay both learned laws."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
import multiprocessing
import platform
import time

import numpy as np
from scipy.optimize import lsq_linear
import scipy

from .fibers import END, FOLLOW, birth_state, trajectory
from .run import OUT, ROOT, hashes, save, sha, worker_init


def phase(x):
    return math.atan2(x[6],x[5])


def common_law(point, other_phase):
    u = birth_state(*point)
    for _ in range(END):
        u.step()
    original = u.x.numpy()
    altered = original.copy()
    radius = np.linalg.norm(original[-2:])
    altered[-2:] = radius*np.array([math.cos(other_phase),math.sin(other_phase)])
    state = np.stack((original,altered))
    distances = []
    for _ in range(FOLLOW):
        state = u.flow.step(state,u.cfg.dt)
        distances.append(float(np.linalg.norm(state[0,2:5]-state[1,2:5])))
    return {"initial_base_distance": float(np.linalg.norm(original[2:5]-altered[2:5])),
            "initial_norm2_difference": abs(float(original@original-altered@altered)),
            "base_distance_series": distances, "unrotated_final_base": state[0,2:5].tolist()}


def refine(args):
    family, witness = args
    m = 1 if family == "curve" else 2
    initial = np.asarray(witness["initial_chart"])[:,:m].ravel()
    lower = np.tile([-.6,-.45][:m],2)
    upper = -lower
    lower,upper = np.maximum(lower,initial-.02),np.minimum(upper,initial+.02)
    evaluations = []

    @lru_cache(maxsize=None)
    def simulate(a,b):
        row = trajectory(a,b)
        end, future = row["times"][str(END)],row["times"][str(END+FOLLOW)]
        item = {"chart": [a,b], "x": end["x"], "events": end["events"], "id": end["retained_id"],
                "future_z": future["x"][2:5]}
        evaluations.append(item)
        return item

    def pair(v):
        return [simulate(float(p[0]),float(p[1]) if m == 2 else 0.) for p in v.reshape(2,m)]

    start = pair(initial)
    def evaluate(v):
        rows = pair(v)
        if any(r["id"] != witness["mode_id"] or r["events"] != s["events"] for r,s in zip(rows,start)):
            return None
        x,y = [np.asarray(r["x"]) for r in rows]
        distance = x[2:5]-y[2:5]
        gap = abs(math.remainder(phase(x)-phase(y),math.tau))
        future = np.linalg.norm(np.asarray(rows[0]["future_z"])-rows[1]["future_z"])
        qualifies = (min(np.linalg.norm(x[-2:]),np.linalg.norm(y[-2:])) >= .01 and gap >= math.pi/2
                     and future > max(.02,2*np.linalg.norm(distance)))
        return distance,gap,float(future),bool(qualifies)

    v = initial.copy()
    history = []
    reason = "iteration budget"
    for iteration in range(9):
        diff,gap,future,valid = evaluate(v)
        if not valid:
            raise RuntimeError("accepted pair no longer meets the grid criterion")
        norm = float(np.linalg.norm(diff))
        history.append({"iteration": iteration,"params": v.tolist(),"distance": norm,
                        "phase_gap":gap,"future_distance":future})
        if norm <= 1e-8 or iteration == 8:
            reason = "target reached" if norm <= 1e-8 else reason
            break
        columns = []
        for j in range(len(v)):
            h = 1e-7 if v[j]+1e-7 <= upper[j] else -1e-7
            test = v.copy()
            test[j] += h
            val = evaluate(test)
            if val is None:
                break
            columns.append((val[0]-diff)/h)
        if len(columns) != len(v):
            reason = "finite difference changed event itinerary"
            break
        jac = np.column_stack(columns)
        history[-1]["jacobian_singular_values"] = np.linalg.svd(jac,compute_uv=False).tolist()
        step = lsq_linear(jac,-diff,bounds=(np.maximum(lower-v,-.005),np.minimum(upper-v,.005))).x
        for scale in (1.,.5,.25,.125,.0625):
            test = np.clip(v + scale*step,lower,upper)
            val = evaluate(test)
            if val is not None and val[3] and np.linalg.norm(val[0]) < norm:
                v = test
                break
        else:
            reason = "no qualifying descent in bounded line search"
            break
    final = pair(v)
    replays = [common_law(r["chart"],phase(other["x"])) for r,other in (final,final[::-1])]
    for replay,r in zip(replays,final):
        replay["unrotated_endpoint_error"] = float(np.linalg.norm(np.asarray(replay["unrotated_final_base"])-r["future_z"]))
    return {"family":family, "start_witness":witness, "trace":history, "endpoints":final,
            "reason":reason, "all_evaluations":evaluations, "common_law_phase_replays":replays}


def main():
    path = OUT/"revision_experiments_results.json"
    data = json.loads(path.read_text())
    if "refinement" in data["S1"]:
        raise SystemExit("Primary record already contains the refinement")
    inputs = hashes([ROOT/"src/revision_experiments"/f for f in ("fibers.py","refine_fibers.py","run.py")])
    if any(data["source_sha256"].get(k) != v for k,v in inputs.items()):
        raise ValueError("Reassemble the three completed stages with the current refinement source")
    starts = []
    for group,rows in data["S1"]["families"].items():
        eligible = [r["witness"] for r in rows["radii"].values() if r["witness"]]
        if eligible:
            starts.append((group,min(eligible,key=lambda w:w["base_distance"])))
    pre_hash = sha(path)
    started = time.monotonic()
    with ProcessPoolExecutor(2,initializer=worker_init,mp_context=multiprocessing.get_context("fork")) as pool:
        rows = list(pool.map(refine, starts))
    data["S1"]["refinement"] = rows
    data["stages"]["fiber_refinement"] = {"stage":"fiber_refinement","host":platform.node(),"jobs":len(starts),
                                         "workers":2,"seconds":time.monotonic()-started,"scipy":scipy.__version__,
                                         "source_sha256":inputs,"input_primary_sha256":pre_hash}
    save(path,data)
    for r in rows:
        print(r["family"],r["reason"],r["trace"][-1],flush=True)
    print(sha(path),path)


if __name__ == "__main__":
    main()
