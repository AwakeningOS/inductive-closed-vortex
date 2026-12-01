# Astra Additional Experiments Brief (Peer-Review Priority S & A)

## Context
A rigorous peer review of commit `0ef4479` (`paper/PAPER_EN.md`, `paper/PAPER_JA.md`, `paper/main.tex`, `docs/ASTRA_CLOSED_INFINITE_THEORY.md`, `docs/ASTRA_SECTION6_VERIFICATION.md`, `docs/MATHEMATICAL_AUDIT_AND_RESULTS.md`) requested Major Revision and prioritized five decisive additional experiments (Priority S and Priority A) before finalizing the revised 8-section manuscript.

## Strict Operating Rules
1. **DO NOT modify or delete existing audited files**:
   - Keep `src/*.py` (Sol's 9 modules), `src/astra_model/*.py` (Astra's 7 modules), `tests/test_icv_invariants.py`, `tests/test_astra_section6.py`, `results/icv_5way_final/icv_falsification_results.json`, and `results/astra_section6/astra_section6_results.json` **100% untouched** so all existing SHA-256 hashes remain valid!
   - Put all new code in `src/revision_experiments/`, new unit tests in `tests/test_revision_experiments.py`, new primary JSON results in `results/revision_experiments/`, and a complete primary report in `docs/REVISION_EXPERIMENTS_AUDIT.md`.
2. **Main GPU is off-limits**: Do NOT run GPU jobs or heavy CPU jobs on Main. Run all tests and multi-process CPU experiments on **`ssh mini`** inside `/mnt/hdd1t/inductive_closed_vortex_20261202` using `/mnt/hdd1t/EMBEDDINGGEMMA2_EXPERIMENT_SEARCH_20261007/venv/bin/python` (16 CPU cores, 29 GiB available RAM; `mpmath 1.3.0`, `numpy`, `torch` CPU installed). Sync with `rsync -a` (NEVER `--delete`; never delete files).
3. **No subagents** (`R009`), and follow `/home/youthk/.codex-clean/skills/experiment-research-check/SKILL.md`: design natural, un-crippled mechanisms and fair controls, and report **all positive, mixed, and negative results with 100% honesty** from primary JSON logs.

---

## Required Additional Experiments (Design, Implement, Test, and Run on `mini`)

### Experiment S1 — Reachable-Fiber Verification from Initial Ensembles in Continuous-Hybrid ICV
**Question resolved (Major 6)**: In Sol's audit, rotating a retained autonomous pair proved it is a *causally active autonomous state variable*, but did NOT test what happens along **naturally reached trajectories** starting from an initial state family $A \subset \mathbb{R}^5$.
- Analyze theoretically AND test numerically on ICV:
  1. Under deterministic hybrid ICV evolution from a smooth $m$-dimensional initial family $A_m$ on the birth frontier sphere (e.g., a 1D curve $m=1$ and 2D patch $m=2$ on $\|z\|^2 = 0.75$, fixed seed/noise stream vs endogenous branching at birth), does the reachable set $R_t$ obey Proposition 1's piecewise-Lipschitz Hausdorff bound ($\dim R_t \le m$ when transitions are deterministic & piecewise Lipschitz away from threshold boundaries), AND do trajectories from $A_m$ naturally populate **non-degenerate fibers $R_t \cap \pi_z^{-1}(z_*)$** (i.e., arrive near the *same* base frontier neighborhood $\|z(t) - z_*\| < \delta$ with genuinely distinct retained-pair phases $w$ that subsequently diverge in future base motion)?
  2. Compare deterministic fixed-stream birth vs **endogenous nondeterministic phase branching at birth** ($w_{\text{birth}}$ initialized on a tiny norm-conserving circle $\varepsilon_b (\cos\eta, \sin\eta)$ reclaimed from free $z_f$, with $\eta \in \mathbb{T}$) from a **single** initial point $x_0$, directly testing both sides of the boundary!

### Experiment S2 — Integrating Residual-Driven Continuous ICV with Syntactic / Structural Self-Rewriting of $G_t$
**Question resolved (Major 5 & Section 5 Priority S — "本研究の次の本命")**:
Why did `icv_full` (`6/100` retained) fail to beat `icv_fixed_G` (`8/100`)? Because `icv_full` only nudged a Gaussian mean in a fixed 5-parameter box over 20 noisy trials, whereas Astra's discrete $G_p \to G_{2p}$ rewrote its own rule structure.
- Design and evaluate **`icv_syntactic_G`** (syntactic/compositional self-rewriting generator inside residual-driven continuous ICV) against matched controls (`icv_fixed_G`, `icv_param_G_long`, `icv_random_proposal`) across **multiple seeds (e.g., 5–8 seeds)** and a **longer evolutionary horizon (e.g., 80 graded trials / 160 windows, `max_dim` raised appropriately e.g. `33` or allowing turnover)**:
  - Make $G_t$ a genuine **compositional / self-modifying discrete-structural grammar** over operator primitives (for example: an evolving typed rule table / operator-composition DAG / adaptive frequency-rationality & residual-subspace operator library that **adds new composite synthesis rules, splits states/regimes, Eliminates consistently failing rule branches such as 1:1 resonant locks or weak-coupling motifs, and grows its own minimal description/automaton state count** based on graded trial outcomes, WITHOUT hardcoding the winning parameter values at $t=0$!).
  - Measure honestly across early vs middle vs late trial blocks:
    1. Trial retention rate & mean predictive code-length proxy fitness $F$
    2. Structural rule complexity / minimal state or rule-graph growth of $G_t$
    3. Causal sensitivity test on $G_t$: place early $G_0$ vs evolved $G_T$ on the **exact same mid-run snapshot** and test whether they synthesize measurably different operators and downstream trajectories!

### Experiment A1 — Residual-Covariance Discovery vs Pure-Random Proposal Ablation
**Question resolved (Major 6 & Section 5 Priority A)**:
Does proposing portals/gates from empirical velocity-residual cross-covariance $\operatorname{Cov}(e, P_k^\perp x)$ actually beat **pure random orthogonal proposals** (`cov_alignment = 0.0`, matched norm/gain/frequency distributions) under the exact same predictive code-length selection?
- Run a clean paired multi-seed comparison (`cov_aligned` vs `pure_random_subspace` vs `syntactic_G`) and report exact retention rates, held-out $\Delta\mathrm{NMSE}$, fitness $F$, and statistical differences.

### Experiment A2 — Longer-Horizon Parametric Policy Adaptation (`20` vs `80` Trials)
**Question resolved (Section 5 Priority A)**:
Test whether Sol's continuous score-function policy `icv_param_G` improves when given 80 graded trials instead of 20, or whether it still fails to surpass `icv_fixed_G` / `icv_syntactic_G`.

### Experiment A3 — Fixed-Noise & Finite-Mantissa Multi-Stage Endurance of Astra's Exact Spotlight Model
**Question resolved (Section 5 Priority A & Astra Section 5.5)**:
In Astra's exact model (`src/astra_model/`), quiescent mode energy decays as $w_j = W 2^{-j}$, so reading site $j$ back up to $w_j + B$ amplifies noise by $\sqrt{1 + B/w_j} \sim 2^{j/2}$.
- Quantify analytically AND measure numerically across stages $n = 2 \dots 40$:
  1. Exact phase-retention horizon $n_{\text{crit}}(\sigma)$ under additive complex state noise of amplitude $\sigma \in \{0, 10^{-12}, 10^{-9}, 10^{-6}, 10^{-4}\}$ (re-normalizing onto $\|x\|^2 = 3$ or phase noise) AND under finite-mantissa floating point (`float16` / `float32` / `float64` / `mpmath` 128-bit)!
  2. Test a norm-conserving **polynomial quiescent allocation** $w_j \propto j^{-2}$ (since $\sum_{j=1}^\infty j^{-2} = \pi^2/6 < \infty$, polynomial $w_j$ STILL sums to a finite budget $W$ while reducing the noise amplification wall from exponential $2^{j/2}$ to linear $O(j)$!!): compare exponential $2^{-j}$ vs polynomial $j^{-2}$ endurance under identical noise $\sigma$ and identical conserved norm $\|x\|^2 = 3$!

---

## Deliverables
1. Clean modular Python code in `src/revision_experiments/` and comprehensive unit/invariant tests in `tests/test_revision_experiments.py` (all passing on `mini`, plus confirming original `tests/test_icv_invariants.py` and `tests/test_astra_section6.py` still pass unchanged).
2. Verified primary JSON output in `results/revision_experiments/revision_experiments_results.json` (copied back from `mini`, with recorded SHA-256 and source hashes).
3. Detailed, completely honest audit report in `docs/REVISION_EXPERIMENTS_AUDIT.md` with per-seed tables, exact equations, verified invariants, and clear separation of what succeeded vs what remained negative or bounded.
