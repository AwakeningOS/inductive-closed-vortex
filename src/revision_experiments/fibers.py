"""Pointwise hybrid trajectories from one smooth chart, and a circle-valued birth relation."""

from __future__ import annotations

from itertools import combinations
import math

import numpy as np
import torch

from src.inductive_universe import InductiveClosedVortex, UniverseConfig


SEED, WINDOW, END, FOLLOW = 55, 384, 3840, 48
EPS_B = 0.01
H = (1e-6, 5e-7, 2.5e-7)
DELTAS = (0.10, 0.05, 0.02, 0.01, 0.005, 0.001, 0.0001)


def axes():
    a = np.linspace(-0.6, 0.6, 65)
    b = np.linspace(-0.45, 0.45, 13)
    return a, b


def mesh():
    a, b = axes()
    points = {(float(x), 0.) for x in a}
    points.update((float(x), float(y)) for x in a[::4] for y in b)
    points.update((s*h, 0.) for h in H for s in (-1,1))
    points.update((0., s*h) for h in H for s in (-1,1))
    return sorted(points)


def birth_state(a, b):
    u = InductiveClosedVortex(UniverseConfig(mode="icv_fixed_G", seed=SEED, max_dim=7))
    y = u.x[2:].numpy()
    if a or b:
        n = y / np.linalg.norm(y)
        e = np.cross(n, [0,0,1.])
        e /= np.linalg.norm(e)
        v = n + a*e + b*np.cross(n,e)
        u.x[2:] = torch.from_numpy(math.sqrt(0.75)*v/np.linalg.norm(v))
    u.initial_state = u.x.clone()
    u.initial_energy = float(u.x.square().sum())
    return u


def state_record(u):
    events = [(e["step"], e["event"], e["mode_id"]) for e in u.events_log]
    return {"x": u.x.tolist(), "events": events,
            "retained_id": u.modes[0].mode_id if u.modes and u.modes[0].consolidated else None,
            "pending": u.has_pending_trial}


def trajectory(a, b):
    u = birth_state(a,b)
    result = {"chart": [a,b], "initial": u.x.tolist(), "times": {}}
    for step in range(1, END + FOLLOW + 1):
        u.step()
        if step in (WINDOW, 2*WINDOW, END, END+FOLLOW):
            result["times"][str(step)] = state_record(u)
    result["max_energy_drift"] = u.max_energy_drift
    result["max_core_error"] = u.max_core_trajectory_error
    return result


def phased_birth(u, epsilon, angle):
    if not u.has_pending_trial or float(u.x[-2:].norm()) != 0:
        raise ValueError("requires the actual zero-embedded birth")
    free = u.core_proj.project_perp_vec(u.x)
    power = float(free.square().sum())
    if not 0 <= epsilon**2 < power:
        raise ValueError("insufficient free energy")
    protected = u.core_proj.u_basis.T @ u.x
    before = float(u.x.square().sum())
    u.x = u.x + (math.sqrt(1-epsilon**2/power)-1)*free
    u.x[-2:] = u.x.new_tensor([epsilon*math.cos(angle), epsilon*math.sin(angle)])
    return {"energy_event_error": abs(float(u.x.square().sum())-before),
            "protected_event_error": float((u.core_proj.u_basis.T @ u.x - protected).abs().max())}


def branch_phases():
    return ["audited_zero", "fixed_0", "repeat_fixed_0", *range(32)]


def branch_run(p):
    u = birth_state(0,0)
    while u.step_count < 9*WINDOW:
        u.step()
    if not u.has_pending_trial or u.modes[-1].mode_id != 5 or u.dim != 7:
        raise RuntimeError("historical first retained candidate not reached")
    eps = 0 if p == "audited_zero" else EPS_B
    angle = math.tau*p/32 if isinstance(p,int) else 0.
    row = {"label": p, "eta": angle, "epsilon": eps, "pre_birth_old": u.x[:-2].tolist(),
           **phased_birth(u, eps, angle), "at_birth": u.x.tolist(), "trace": {}}
    # Same actual operator, predictor, stream and prehistory in every branch.
    for i in range(1,WINDOW+FOLLOW+1):
        u.step()
        if i in (1, 24, 48, WINDOW, WINDOW+FOLLOW):
            row["trace"][str(i)] = state_record(u)
    row.update(fitness=u.meta_gen.history[-1]["mdl_fitness"], kept=u.meta_gen.history[-1]["survived"],
               max_energy_drift=u.max_energy_drift, max_core_error=u.max_core_trajectory_error)
    return row


def neighborhood(rows):
    eligible = [r for r in rows if r["times"][str(END)]["retained_id"] is not None and
                np.linalg.norm(r["times"][str(END)]["x"][-2:]) >= 0.01]
    by_delta = {d: {"within": 0, "phase_separated": 0, "future_separated": 0, "witness": None} for d in DELTAS}
    for a,b in combinations(eligible,2):
        t, f = str(END), str(END+FOLLOW)
        x, y = a["times"][t], b["times"][t]
        if x["retained_id"] != y["retained_id"]:
            continue
        xx, yy = np.asarray(x["x"]), np.asarray(y["x"])
        distance = float(np.linalg.norm(xx[2:5]-yy[2:5]))
        phase = abs(math.remainder(math.atan2(xx[6],xx[5])-math.atan2(yy[6],yy[5]), math.tau))
        future = float(np.linalg.norm(np.asarray(a["times"][f]["x"][2:5])-b["times"][f]["x"][2:5]))
        for d, counts in by_delta.items():
            if distance >= d:
                continue
            counts["within"] += 1
            if phase < math.pi/2:
                continue
            counts["phase_separated"] += 1
            if future <= max(0.02, 2*distance):
                continue
            counts["future_separated"] += 1
            if counts["witness"] is None or distance < counts["witness"]["base_distance"]:
                counts["witness"] = {"initial_chart": [a["chart"],b["chart"]], "mode_id": x["retained_id"],
                                     "z_star": xx[2:5].tolist(), "base_distance": distance,
                                     "phase_gap_rad": phase, "amplitudes": [float(np.linalg.norm(v[-2:])) for v in (xx,yy)],
                                     "future_distance": future, "same_event_itinerary": x["events"] == y["events"]}
    return {"n": len(rows), "retained": sum(r["times"][str(END)]["retained_id"] is not None for r in rows),
            "amplitude_eligible": len(eligible), "radii": by_delta}


def tangent(points, m, t):
    # Compare both first derivatives and normal residuals at successive parameter scales.
    center = points[0.,0.]["times"][str(t)]
    x = np.asarray(center["x"])
    rows = []
    last = None
    for h in H:
        columns, second = [], []
        for axis in range(m):
            a = (h,0.) if axis == 0 else (0.,h)
            p = points[a]["times"][str(t)]
            q = points[-a[0],-a[1]]["times"][str(t)]
            if p["events"] == q["events"] == center["events"]:
                plus, minus = np.asarray(p["x"]), np.asarray(q["x"])
                columns.append((plus-minus)/(2*h))
                second.append((plus+minus)/2-x)
        row = {"h": h, "same_itinerary": len(columns) == m}
        if row["same_itinerary"]:
            jac = np.column_stack(columns)
            basis, s, _ = np.linalg.svd(jac, full_matrices=False)
            normal = np.column_stack(second)
            row.update(singular_values=s.tolist(), base_singular_values=np.linalg.svd(jac[2:5],compute_uv=False).tolist(),
                       max_normal_remainder=float(np.linalg.norm(normal-basis @ (basis.T @ normal),axis=0).max()),
                       derivative_change=None if last is None else float(np.linalg.norm(jac-last)))
            last = jac
        rows.append(row)
    return rows


def summarize(rows):
    grid = [r for r in rows if "chart" in r]
    branches = [r for r in rows if "label" in r]
    points = {tuple(r["chart"]):r for r in grid}
    a,b = axes()
    families = {"curve": [points[x,0.] for x in a], "patch": [points[x,y] for x in a[::4] for y in b]}
    circle = [r for r in branches if isinstance(r["label"],int)]
    def diameter(states, part):
        return max(float(np.linalg.norm(np.asarray(x[part])-y[part])) for x,y in combinations(states,2))
    times = {str(t): diameter([r["trace"][str(t)]["x"] for r in circle], slice(2,5))
             for t in (1,24,48,WINDOW,WINDOW+FOLLOW)}
    replicas = [r for r in branches if r["label"] in ("fixed_0","repeat_fixed_0",0)]
    return {"seed": SEED, "end_step": END, "future_steps": FOLLOW, "window": WINDOW,
            "phase_threshold_rad": math.pi/2, "minimum_amplitude": 0.01, "deltas": DELTAS,
            "families": {k: neighborhood(v) for k,v in families.items()},
            "tangents": {str(m): {str(t): tangent(points,m,t) for t in (WINDOW,2*WINDOW,END)} for m in (1,2)},
            "branch": {"birth_step": 9*WINDOW, "epsilon": EPS_B, "n": len(circle),
                       "base_diameter_at_birth": diameter([r["at_birth"] for r in circle], slice(2,5)),
                       "pair_diameter_at_birth": diameter([r["at_birth"] for r in circle],slice(5,7)),
                       "base_diameters_after": times, "retained": sum(r["kept"] for r in circle),
                       "fixed_replay_identical": all(r["at_birth"] == replicas[0]["at_birth"] and
                                                     r["trace"] == replicas[0]["trace"] for r in replicas),
                       "rows": branches},
            "trajectories": grid}
