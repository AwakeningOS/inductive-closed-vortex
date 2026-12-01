# Codex Implementation & Audit Brief: `inductive-closed-vortex`

## Goal
Audit, refine, verify, and benchmark the pure closed-system multi-stage self-expanding dynamical engine (`inductive-closed-vortex`) in `/home/youthk/.gemini/antigravity/scratch/inductive-closed-vortex`, testing all 6 research questions honestly and rigorously.

## Strict Operating Constraints
1. **Main GPU is currently occupied by another job (`RTX 3090` 99%). DO NOT touch CUDA/GPU on Main or run heavy CPU jobs on Main.**
2. Execute all CPU tests and multi-seed experiments on **`ssh mini`** inside `/mnt/hdd1t/inductive_closed_vortex_20261202` using `/mnt/hdd1t/EMBEDDINGGEMMA2_EXPERIMENT_SEARCH_20261007/venv/bin/python`. Sync code with `rsync -a` (NEVER `--delete`, and do not delete existing user files). Copy final JSON artifacts back into `/home/youthk/.gemini/antigravity/scratch/inductive-closed-vortex/results/`.
3. Do NOT spawn subagents inside Codex (`R009`). Follow `/home/youthk/.codex-clean/context/CURRENT_RULES.json` (`R001`-`R010`) and `/home/youthk/.codex-clean/skills/experiment-research-check/SKILL.md` (do not cripple baselines to manufacture wins; report all positive and negative findings honestly from primary JSON logs).

## Mathematical & Numerical Refinements Needed in Existing Prototype (`src/`)
We observed three concrete numerical issues in an initial smoke test of `src/`:
1. **Unconditional Stability of Orthogonal-Complement Plasticity (`src/inductive_universe.py`)**:
   - Raw Euler LMS `w_plastic += dt * lr * outer(err_v, p_perp_x)` overshot (`NMSE -> 78`) when `dim` grew to `25`.
   - Replace with **Normalized LMS (NLMS)** in the orthogonal complement (`step = lr_plastic / (1.0 + p_perp_x.square().sum())` or exact damped recursive ridge / NLMS) while strictly preserving right-multiplication by `P_k^perp` (`w_plastic @ u == 0` for all `u in span(U_k)`) so `unpruned_tape` and high-dimensional runs never suffer numerical step-size blowup.
2. **Accurate Lyapunov & Integrable Base Measurement (`src/diagnostics.py`)**:
   - On `fixed_closed` (`d_0 = 5`: 2D harmonic core `C_0` + 3D integrable Euler top on `S^2`), the analytical Largest Lyapunov Exponent on `S^2` is strictly `0.0` (periodic Jacobi elliptic closed orbits), yet a short `1000`-step finite-time Benettin estimate reported `+0.02..+0.04` due to initial linear shear along adjacent periodic orbits of different periods (`dT/dH != 0` gives algebraic `O(t)` growth `log(t)/t`, NOT exponential `exp(lambda t)`!).
   - Use longer integration / regression of `log ||delta(t)||` slope after transient (or two-window slope / longer renormalization horizon) AND frequency-peak / quasiperiodicity / phase-space torus diagnostics so linear shear `O(t)` on integrable `S^2` (`slope -> 0`) is cleanly distinguished from genuine exponential chaos (`lambda_max > 0`) and multi-frequency torus breakout after symplectic expansion!
3. **Meaningful Endogenous MDL Selection & Level-4 Grammar Evolution (`src/meta_generator.py`, `src/inductive_universe.py`)**:
   - Ensure the MDL cost & trial evaluation genuinely prune unhelpful, weakly coupled, or near-1:1 resonant Koopman-like candidate modes (with `reclaim_mode_energy_orthogonally` preserving `||x||^2 = E_0` to `~1e-14` and `CoreErr` to `~1e-15`), rather than letting `10/10` pass trivially.
   - Test honestly over sufficient proposal generations (e.g., 5 seeds `[11, 22, 33, 44, 55]`, enough windows for ~14-20 candidate proposals per run) whether `icv_full` (4-level loop `x <-> d <-> J <-> G_t`) improves proposal survival rate / MDL fitness / dynamical richness over `icv_fixed_G` (3-level loop with frozen initial `G_0`).

## Required 6 Verification Questions & 5-Condition Comparison
Compare `fixed_closed`, `koopman_slaved`, `unpruned_tape`, `icv_fixed_G`, and `icv_full` across 5 seeds (`11, 22, 33, 44, 55`), answering with primary metrics:
1. Do new axes acquire **independent dynamical state** beyond polynomial/Koopman functions of base state (`1 - R^2_poly3`, `D_PR`, `Takens_x3`)?
2. Does generated structure **causally alter base generator `J`** (`causal_j_backreaction_div`) while preserving **protected core `C_0` full trajectory & predictor invariance** (`< 1e-13`)?
3. Do **previously non-existent dynamical phenomena** (incommensurate multi-frequency spectra, higher-dimensional tori, or true positive Lyapunov chaos) emerge from the integrable `S^2` birth system?
4. Do **birth, shock-free consolidation, and energy-reclaiming MDL pruning** chain endogenously with discrete-time Cayley norm drift `< 1e-12`?
5. Does **meta-grammar `G_t` self-modification** (`icv_full` vs `icv_fixed_G`) measurably evolve?
6. Are interactions discovered **without any human-prescribed feature function `psi(x)`** (autonomous velocity self-prediction)?

## Deliverables
1. Audited, clean Python modules in `src/` and unit/invariant tests in `tests/test_icv_invariants.py` (all passing on `mini`).
2. Primary multi-seed results JSON in `results/icv_5way_final/icv_falsification_results.json`.
3. Clear, honest documentation in `README.md` and `docs/MATHEMATICAL_AUDIT_AND_RESULTS.md` summarizing formulas, all 5-seed tables, verified invariants, and honest limitations.
