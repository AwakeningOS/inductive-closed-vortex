# Inductive Closed Vortex

Inductive Closed Vortex is a CPU simulation of an autonomous skew flow that can add and prune two-coordinate oscillators. The simulation predicts its own frontier velocity, proposes couplings from its residuals, and evaluates each new pair on held-out samples. A two-dimensional birth oscillator has an invariant trajectory and predictor throughout the evolution.

Five conditions compare the fixed Euler frontier, a quadratic observable lift, growth without pruning, growth with a fixed proposal grammar, and growth with an adapting grammar. The [mathematical audit](docs/MATHEMATICAL_AUDIT_AND_RESULTS.md) gives the derivations, numerical checks, per-seed tables, and limits of inference. The [primary results JSON](results/icv_5way_final/icv_falsification_results.json) contains every proposal, structural event, counterfactual, and frozen-flow diagnostic.

## Five-seed results

- All 25 runs passed the numerical invariant checks. The worst squared-norm drift was $6.62\times10^{-14}$, and the worst core trajectory and predictor differences were $7.11\times10^{-15}$ and $6.88\times10^{-15}$.
- All 14 snapshots with autonomous pairs responded to a same-base phase intervention and to an intervention on the base generator feedback. The polynomial probe explained the slaved coordinates to within $1.1\times10^{-8}$ unexplained variance.
- The longer timestep study supported sustained positive growth in five unpruned seeds, four frozen-grammar seeds and one evolving-grammar seed. Two evolving-grammar seeds had persistent frontier spectra consistent with quasiperiodicity. The evidence is finite-time.
- The evolving grammar changed its parameters and retained 6/100 proposals at mean fitness −0.247. The frozen grammar retained 8/100 at −0.183.

## Reproduce on mini

The audit used Python 3.14.4, NumPy 2.5.2 and CPU PyTorch 2.14.1 on mini. From this directory, synchronize the source and tests to the experiment workspace and run both commands through SSH.

```bash
ssh mini 'mkdir -p /mnt/hdd1t/inductive_closed_vortex_20261202/audit'
rsync -a src/ mini:/mnt/hdd1t/inductive_closed_vortex_20261202/audit/src/
rsync -a tests/ mini:/mnt/hdd1t/inductive_closed_vortex_20261202/audit/tests/
ssh mini 'cd /mnt/hdd1t/inductive_closed_vortex_20261202/audit &&
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 &&
  /mnt/hdd1t/EMBEDDINGGEMMA2_EXPERIMENT_SEARCH_20261007/venv/bin/python -m unittest discover -s tests -v &&
  /mnt/hdd1t/EMBEDDINGGEMMA2_EXPERIMENT_SEARCH_20261007/venv/bin/python -m src.run_icv_experiments \
    --seeds 11 22 33 44 55 --steps 15360 --warmup-steps 384 --max-dim 25 \
    --audit-steps 12000 --workers 12 --extended-audit --out-dir ../results/icv_5way_final'
mkdir -p results/icv_5way_final
rsync -a mini:/mnt/hdd1t/inductive_closed_vortex_20261202/results/icv_5way_final/icv_falsification_results.json \
  results/icv_5way_final/
```
