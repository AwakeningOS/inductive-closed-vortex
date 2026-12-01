# Inductive Closed Vortex

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24733257.svg)](https://doi.org/10.5281/zenodo.24733257)

**Preprint (Zenodo)**: [https://doi.org/10.5281/zenodo.24733257](https://doi.org/10.5281/zenodo.24733257) · **Author**: Yusuke Maeda

Inductive Closed Vortex is a CPU simulation and mathematical framework investigating impossibility bounds and constructive models of open-ended structural growth in autonomous dynamical systems without external inputs under squared-norm conservation.

## Paper Manuscripts (8-Section Preprint)

- **Preprint PDF (English, 15 pages)**: [paper/Inductive_Closed_Vortex_Preprint_EN.pdf](paper/Inductive_Closed_Vortex_Preprint_EN.pdf)
- **English Manuscript (Markdown)**: [paper/PAPER_EN.md](paper/PAPER_EN.md)
- **Japanese Manuscript (日本語論文原稿)**: [paper/PAPER_JA.md](paper/PAPER_JA.md)
- **LaTeX Source (Overleaf / arXiv / Zenodo ready)**: [paper/main.tex](paper/main.tex)

## Citation

```bibtex
@misc{maeda2026icv,
  author       = {Maeda, Yusuke},
  title        = {Inductive Closed Vortex: Impossibility Bounds and Constructive Models of Open-Ended Structural Growth in Closed Dynamical Systems},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24733257},
  url          = {https://doi.org/10.5281/zenodo.24733257}
}
```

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

## Theoretical No-Go boundaries & Astra Section 6 exact verification

The theoretical monograph [ASTRA_CLOSED_INFINITE_THEORY.md](docs/ASTRA_CLOSED_INFINITE_THEORY.md) establishes the No-Go boundaries for closed-system open-ended unfolding (finite-bit determinism vs continuum / endogenous nondeterministic branching, and finite-energy revisit time $L \ge d\varepsilon^2 / E_0$) and constructs an exact falsifiable closed model in `src/astra_model/`.

- **Verification report**: [ASTRA_SECTION6_VERIFICATION.md](docs/ASTRA_SECTION6_VERIFICATION.md)
- **Primary JSON**: [astra_section6_results.json](results/astra_section6/astra_section6_results.json) (15/15 unit tests PASS on `mini`; `512/512` collision-free independent phases via exact ternary Cantor surjection, finite-bit rounding collapse, `G_4` vs `G_8` winding numbers `4` vs `1`, and `0` births on the $M=2$ hyperbolic cat-map ring with measured Lyapunov exponent `0.9624236501192069`).

```bash
PYTHONPATH=. python3 -m unittest tests/test_astra_section6.py -v
PYTHONPATH=. python3 -m src.astra_model.verify --out results/astra_section6/astra_section6_results.json
```

## Peer-Review Revision Experiments (`S1, S2, A1, A2, A3`)

Additional theory-and-empirical experiments implemented in `src/revision_experiments/` (`42/42` total unit tests passing across the repository):

- **Full audit & per-seed tables**: [REVISION_EXPERIMENTS_AUDIT.md](docs/REVISION_EXPERIMENTS_AUDIT.md)
- **Primary JSON**: [revision_experiments_results.json](results/revision_experiments/revision_experiments_results.json) (SHA-256 `910e0b84bc264e98c33f41068c5e76080af42a0db1a225d6b6e0743d42818f98`)
- **Checksum manifest**: [SHA256SUMS](results/revision_experiments/SHA256SUMS) (`sha256sum -c results/revision_experiments/SHA256SUMS`)
