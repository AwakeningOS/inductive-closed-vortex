"""Run the Section 6 falsification tests and write their deterministic primary data."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

from .model import Updater
from .observables import causal_pairs, physical_trace, rule_tables, winding
from .reachability import enumerate_witnesses, finite_bits, regularity_witnesses, relation_grid
from .shifts import cat_map, shift_controls


def measure() -> dict:
    updater = Updater()
    exact, seeds, targets = enumerate_witnesses(updater)
    source = Path(__file__).resolve().parent
    test = source.parents[1] / "tests/test_astra_section6.py"
    files = [*sorted(source.glob("*.py")), test]
    return {
        "schema": 1, "environment": {"host": platform.node(), "python": platform.python_version(),
                                    "implementation": platform.python_implementation(),
                                    "float_mant_dig": sys.float_info.mant_dig, "device": "CPU"},
        "sha256_of_executed_sources": {str(p.relative_to(source.parents[1])):
                                       hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "parameters": {"C": 1, "B": 1, "W": 1, "kappa": "pi/6", "angle_unit": "turn",
                       "default_initial_site_turns": ["1/8", "3/8"], "default_initial_u": [1, 0],
                       "float_epsilon": sys.float_info.epsilon, "time_unit": "one site update"},
        "conservation": physical_trace(updater), "phase_interventions": causal_pairs(updater),
        "independent_phases": exact, "local_lipschitz_ratios_at_zero": regularity_witnesses(),
        "finite_bits": finite_bits(updater, seeds, targets),
        "automata": rule_tables(updater), "winding": winding(updater),
        "shifts": shift_controls(), "two_site_chaos": cat_map(),
        "closed_relation": relation_grid(updater, targets),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path("results/astra_section6/astra_section6_results.json"))
    parser.add_argument("--check", action="store_true", help="rerun and compare existing bytes")
    args = parser.parse_args()
    data = measure()
    raw = (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if args.check:
        if args.output.read_bytes() != raw:
            raise SystemExit("recomputed JSON differs")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(raw)
    print(f"{hashlib.sha256(raw).hexdigest()}  {args.output}")


if __name__ == "__main__":
    main()
