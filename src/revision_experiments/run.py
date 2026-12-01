"""Run each revision experiment on mini and assemble source-bound primary evidence."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys
import time

import mpmath
import numpy as np
import torch

from .evolution import ARMS, SEEDS, comparisons, run_arm


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/revision_experiments"
OLD_ICV = "results/icv_5way_final/icv_falsification_results.json"
OLD_ASTRA = "results/astra_section6/astra_section6_results.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def protected_files():
    return sorted([*ROOT.glob("src/*.py"), *ROOT.glob("src/astra_model/*.py"),
                   ROOT / "tests/test_icv_invariants.py", ROOT / "tests/test_astra_section6.py",
                   ROOT / OLD_ICV, ROOT / OLD_ASTRA])


def hashes(paths):
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(obj, f, indent=1, allow_nan=False)
        f.write("\n")


def worker_init():
    torch.set_num_threads(1)


def execute(kind, args):
    if kind == "evolution":
        return run_arm(*args)
    if kind == "fibers":
        from .fibers import trajectory
        return trajectory(*args)
    if kind == "branch":
        from .fibers import branch_run
        return branch_run(*args)
    if kind == "endurance":
        from .endurance import endurance_path
        return endurance_path(*args)
    raise ValueError(kind)


def stage(name, workers, out):
    if name == "evolution":
        jobs = [("evolution", (a,s)) for s in SEEDS for a in ARMS]
        files = ["evolution.py", "grammar.py"]
    elif name == "fibers":
        from .fibers import mesh, branch_phases
        jobs = [("fibers", xy) for xy in mesh()] + [("branch", (p,)) for p in branch_phases()]
        files = ["fibers.py"]
    else:
        from .endurance import ALLOCATIONS, PRECISIONS, SIGMAS
        jobs = [("endurance", (s,a,p,sigma)) for s in SEEDS for a in ALLOCATIONS
                for p in PRECISIONS for sigma in SIGMAS]
        files = ["endurance.py"]
    module = Path(__file__).resolve().parent
    inputs = hashes([*protected_files(), module / "__init__.py", module / "run.py",
                     *(module / f for f in files)])
    started = time.monotonic()
    rows = [None] * len(jobs)
    print(f"{name}: {len(jobs)} jobs, {workers} workers on {platform.node()}", flush=True)
    with ProcessPoolExecutor(workers, initializer=worker_init, mp_context=multiprocessing.get_context("fork")) as pool:
        pending = {pool.submit(execute, k, args): i for i,(k,args) in enumerate(jobs)}
        for count, done in enumerate(as_completed(pending), 1):
            rows[pending[done]] = done.result()
            if count == 1 or count == len(jobs) or count % max(10, len(jobs)//4) == 0:
                print(f"{name}: {count}/{len(jobs)} completed", flush=True)
    if name == "fibers":
        from .fibers import summarize
        rows = summarize(rows)
    elif name == "endurance":
        from .endurance import summarize
        rows = summarize(rows)
    if any(sha(ROOT / p) != h for p,h in inputs.items()):
        raise RuntimeError(f"inputs changed during {name}")
    path = out / "parts" / (name+".json")
    save(path, {"stage": name, "source_sha256": inputs, "workers": workers, "jobs": len(jobs),
                "host": platform.node(), "seconds": time.monotonic()-started, "data": rows})
    print(f"{path} {sha(path)}", flush=True)


def assemble(out):
    manifest = hashes([*protected_files(), *(ROOT / "src/revision_experiments").glob("*.py"),
                       ROOT / "tests/test_revision_experiments.py", ROOT / "CODEX_ASTRA_REVISION_EXP_BRIEF.md"])
    stages = {}
    data = {}
    for name in ("fibers", "evolution", "endurance"):
        path = out / "parts" / (name+".json")
        part = json.loads(path.read_text())
        if part["host"] != platform.node() or any(manifest[k] != v for k,v in part["source_sha256"].items()):
            raise ValueError(f"stale {name} inputs")
        data[name] = part.pop("data")
        stages[name] = {**part, "part_sha256": sha(path)}
    runs = data["evolution"]
    if [(r["seed"],r["arm"]) for r in runs] != [(s,a) for s in SEEDS for a in ARMS]:
        raise ValueError("incomplete arm grid")
    historical = json.loads((ROOT / OLD_ICV).read_text())["runs"]
    prefixes = []
    for old in historical:
        arm = {"icv_fixed_G": "icv_fixed_G", "icv_full": "icv_param_G_long"}.get(old["condition"])
        if arm:
            new = next(r for r in runs if r["arm"] == arm and r["seed"] == old["seed"])
            old_h, new_h = old["proposal_history"], new["history"][:20]
            prefixes.append({"seed": old["seed"], "arm": arm, "n": len(old_h),
                             "history_exact": old_h == new_h, "old_kept": sum(v["survived"] for v in old_h),
                             "new_kept": sum(v["survived"] for v in new_h),
                             "max_fitness_difference": max(abs(a["mdl_fitness"]-b["mdl_fitness"])
                                                           for a,b in zip(old_h,new_h,strict=True))})
    final = {"schema_version": 1, "git_reference": "0ef4479c996ff469813635c2eb54c152b238bb88",
             "environment": {"host": platform.node(), "platform": platform.platform(), "python": sys.version,
                             "executable": sys.executable, "torch": str(torch.__version__), "numpy": np.__version__,
                             "mpmath": mpmath.__version__, "cwd": os.getcwd(),
                             "thread_env": {k: os.getenv(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")}},
             "seeds": SEEDS, "source_sha256": manifest, "stages": stages, "S1": data["fibers"],
             "S2_A1_A2": {"runs": runs, "contrasts": comparisons(runs), "archived_prefixes": prefixes},
             "A3": data["endurance"]}
    path = out / "revision_experiments_results.json"
    save(path, final)
    print(f"{sha(path)}  {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("evolution","fibers","endurance","assemble"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=OUT)
    args = parser.parse_args()
    worker_init()
    if args.stage == "assemble":
        assemble(args.out_dir)
    else:
        stage(args.stage, args.workers, args.out_dir)


if __name__ == "__main__":
    main()
