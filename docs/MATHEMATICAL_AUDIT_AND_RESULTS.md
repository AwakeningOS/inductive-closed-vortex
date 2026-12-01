# Mathematical audit and results

## Findings

1. **Independent state.** The observable control reached dimension 25 in every seed and had held-out $1-R^2$ between $1.18\times10^{-9}$ and $1.09\times10^{-8}$. All 14 final snapshots that retained autonomous pairs had a positive held-out residual ranging from 0.079 to 1.268. Rotating a pair at fixed base coordinates and fixed squared norm produced a different continuation in every one of those snapshots. Mean $D_{\rm PR}$ was 1.86 for the fixed frontier, 1.89 for the observable control, 18.07 for unpruned growth, 5.52 for fixed-grammar selection and 3.72 for evolving-grammar selection. The delay participation ratio varied in both directions relative to the fixed frontier.
2. **Feedback and core.** Removing explicit mode-to-$J$ feedback changed the original generator block and the counterfactual frontier trajectory in every snapshot with an autonomous pair. Maximum divergence was 1.527. Both controls and the final fixed-grammar snapshot without surviving pairs gave zero under this intervention. On the actual evolving trajectories, the core projection and its predictor had zero measured error. The independent pure-core check found worst trajectory and predictor differences of $7.11\times10^{-15}$ and $6.88\times10^{-15}$.
3. **New motion.** Across the fixed seeds, short rates of 0.0091–0.0479 decayed to last-third slopes of 0.00167–0.00171, with fitted shear powers of 0.989–1.006. The fixed and observable controls showed a single harmonic clock. Their maximum frozen Hamiltonian drift was $5.39\times10^{-13}$. The primary positive-growth screen held for 3/5 `unpruned_tape`, 4/5 `icv_fixed_G` and 0/5 `icv_full` seeds. The longer bounded-shear comparison supported 5/5, 4/5 and 1/5 respectively. The latter case was `icv_full` seed 55, with tail estimates 0.1780 and 0.2145. Full seeds 11 and 22 had positive late growth at the finer timestep and small primary late slopes, so their classification remains unresolved.

   Full seeds 33 and 44 showed persistent frontier frequencies beyond one low-order harmonic clock at both resolutions. On the extended trajectory the primary two frontier lines were approximately 0.18587 and 0.25372 cycles per time unit for seed 33, and 0.24817 and 0.28721 for seed 44. The seed-33 pair also passed the all-noncore spectral check at the finer timestep. Both late growth rates decayed as expected under shear. These observations support quasiperiodic interpretations, especially for seed 33. Their torus topology remains unresolved.
4. **Structural chain.** The selecting arms each completed 100 trials and reclaimed energy on 186 rejected trials combined. Nine of those rejections cleared the predictive cost and were screened out by near-1:1 locking. No selected-arm trial crossed the weak-coupling or low-activity rejection floor in this sample. Synthetic tests exercise both gates. The selecting arms made five actual predictor transfers, three with the frozen grammar and two with the evolving grammar. Over all measured runs, maximum squared-norm drift was $6.62\times10^{-14}$, a prune changed squared norm by at most $4.44\times10^{-16}$, and any predictor transfer changed its operator entries by at most $4.44\times10^{-16}$. The unpruned arm still reached a worst retrospective window NMSE of 28.86. Its maximum plastic weight norm was 3.02, and the largest frozen weight norm was 2.25 after the stabilization changes.
5. **Grammar adaptation.** The evolving grammar’s mean parameter displacement was 1.004 in a combined weight-and-bias norm. The frozen grammar’s displacement was zero. Evolving selection retained 6/100 against 8/100 and had mean trial fitness of −0.247 against −0.183. Its mean fitness rose from −0.259 to −0.236 across halves while retention fell from 8% to 4%. The frozen policy had 10% late retention and mean late fitness of −0.204. The evolving arm had lower mean $D_{\rm PR}$ and fewer strong growth cases, with higher mean delay participation and slightly larger mean $J$-intervention divergence. The five paired seeds give mixed local outcomes and favor the frozen policy on aggregate survival and fitness.
6. **Interaction discovery.** The active arms learned a linear map of raw projected state against their own generated velocities. The accepted proposals drew on residual cross-covariance directions with leading singular values from 0.0675 to 0.4503. The polynomial probe was applied during audit only. The skew pair template, gating function, covariance rule and proposal ranges are designed priors. The comparison establishes data-dependent coupling discovery within that template. The relative benefit of covariance alignment over pure exploration is outside this comparison.

## Experimental design

The system starts at dimension five. The first two coordinates form a protected harmonic oscillator $C_0$. The other three form a fixed-radius Euler frontier. Birth appends a zero-valued pair. A candidate survives if it clears a predictive description-length test and the activity, coupling and frequency checks below. The online velocity model and the proposal generator are part of the closed system. The seed initializes the state and internal random streams.

| Condition | Dynamics and retention | Proposal policy |
|---|---|---|
| `fixed_closed` | Five-dimensional birth dynamics with the same online velocity learner | No proposals |
| `koopman_slaved` | Exact quadratic observables of the frozen-dimension latent frontier. Retain every pair. | Frozen $G_0$ |
| `unpruned_tape` | Autonomous oscillator pairs with portals and backreaction. Retain every pair. | Frozen $G_0$ |
| `icv_fixed_G` | Same autonomous pairs with predictive selection and energy reclamation | Frozen $G_0$ |
| `icv_full` | Same autonomous pairs and selection | Update $G_t$ after each graded trial |

Each condition uses seeds 11, 22, 33, 44 and 55, float64 state, $dt=0.06$, 15,360 evolutionary steps, 384 steps per structural window, and a dimension ceiling of 25. This gives 40 windows and up to 20 trial decisions. The first paired trial in the two ICV arms is identical for each seed. Prediction quality is measured against each arm’s own generated velocities. Arms with independent state can change their velocity target and its scale, so the comparison of NMSE is a comparison of self-prediction within each system.

After evolution the audit freezes structure, predictor and grammar for 12,000 more steps, or 720 time units. It excludes $C_0$ from the richness diagnostics, since the input already contains that oscillator. The five-way comparison asks about autonomous state, explicit feedback, new motion, conservation under structural change, the effect of grammar adaptation, and the source of the learned interactions.

## State evolution and invariants

Write $x=(c,z,w)$, where $c\in C_0$, $z\in\mathbb R^3$ and $w$ contains the retained pairs. The birth frontier is
$$
\dot z = \nabla H(z)\times z,\qquad
H(z)=1.1\,z^\top A z+b^\top z,\qquad
A=\operatorname{diag}(0.75,1.45,2.35),\quad b=(0.25,0.15,0.35).
$$
The flow conserves $H$ and $\|z\|^2$. A connected compact regular level of $H$ on the sphere is a closed curve, with periodic flow and zero asymptotic largest exponent on regular orbits. Neighboring orbits at different levels can have different periods. A transverse perturbation therefore accumulates phase separation proportional to $t$, giving an apparent finite-time rate of order $\log(t)/t$.

At each step, the engine solves $m=x_n+(dt/2)J(m)m$ by fixed-point iteration to an absolute tolerance of $2\times10^{-15}$ in the frontier, with a 40-iteration limit. It applies
$$
x_{n+1}=(I-\tfrac{dt}{2}J(m))^{-1}(I+\tfrac{dt}{2}J(m))x_n.
$$
The algebraic Cayley map for the selected skew matrix is orthogonal. Converging the midpoint also preserves the quadratic-plus-linear $H$ of the birth frontier up to solve error. The isolated two-component Cayley rotation is evaluated with extended-precision intermediates on mini and rounded to float64 each step. [Hairer and Vilmart, *Preprocessed Discrete Moser–Veselov Algorithm for the Rigid Body*](https://www.unige.ch/~vilmart/rigidbodySpringer.pdf).

For pair $w_i$, the portal inserts blocks $-B_i,+B_i^\top$ and the feedback contributes $w_{i1}S_{i1}+w_{i2}S_{i2}$ to the older skew block. With $a_i=\tanh(g_i^\top x_{<i})$, the portal is $B_i=a_i\max(0,1-\|w_i\|^2/E_i)B_i^0$ and the pair rotates at $\omega_i(1+0.25a_i)$. All portal and feedback entries touching $C_0$ vanish. Norm conservation follows from skew symmetry. A Hamiltonian symplectic form for the expanded system, and preservation of phase volume, remain unverified.

The observable control advances a latent three-vector $u$ by the birth Cayley map. It writes $z=r\hat u$ and $w_i=z^\top Q_i z-\|u\|^2 o_i$, using an energy-anchored offset $o_i$ to start each new coordinate at zero. The positive root of $r^2+\|w\|^2=\|u\|^2$ determines $r$. The inverse rescales the direction of $z$ to the total noncore radius. On a fixed energy shell the extra coordinates are quadratic functions of the physical $z$, and the latent frontier follows the same trajectory as `fixed_closed`. The physical radius of $z$ can vary to accommodate the lift. The control adds observables with no independent phase, a distinction used in Koopman formulations. [Brunton et al., *Koopman Invariant Subspaces and Finite Linear Representations of Nonlinear Dynamical Systems for Control*](https://doi.org/10.1371/journal.pone.0150171).

## Predictor and structural selection

Let $U_k$ contain orthonormal protected predictor directions and let $P=I-U_kU_k^\top$. The predictor is $\hat v=(M_f+WP)x$. Training targets the simulation’s own discrete secant velocity $(x_{n+1}-x_n)/dt$ on the three original frontier rows. The two core rows keep the original continuous oscillator generator. With $p=Px$, $e$ the residual with zeros on those two rows, and $\alpha=\eta/(1+\|p\|^2)$, the update is
$$
W^+=\big[(1-\alpha\gamma)W+\alpha e p^\top\big]P,
\qquad \eta=0.85,\quad\gamma=0.04.
$$
The affine update on the free coordinates has homogeneous factors $1-\alpha\gamma$ and $1-\alpha(\gamma+\|p\|^2)$. With the configured parameters both lie in $[0,1)$. The explicit right projection suppresses accumulation of roundoff on $U_k$. This is a single-update bound with fixed targets. Long-run prediction error also depends on excitation, consolidation and the generated dynamics. [Slock, *On the Convergence Behavior of the LMS and the Normalized LMS Algorithms*](https://www.eurecom.fr/publication/573/download/cm-slocdi-930901.pdf).

A residual NMSE above 0.015 triggers a trial when capacity is available. The proposal uses the leading singular directions of the centered empirical cross-covariance between residual velocity and $Px$, blended with seeded exploration. The grammar specifies the blend, portal gain, oscillator detuning, feedback gain and portal taper scale. For a trial, the first eighth of the window is discarded. Two regularized linear predictors are then fit to the first half of the remaining block against the same frozen offset, one using all free coordinates and one excluding the new pair. The later half is held out. We scale columns by their training RMS with a floor of 0.03 and use a ridge coefficient of 0.02 per fit sample.

The score in nats per scalar target is
$$
F=\tfrac12\log\left(\frac{\mathrm{NMSE}_{\mathrm{without}}+10^{-10}}
                              {\mathrm{NMSE}_{\mathrm{with}}+10^{-10}}\right)-2(0.038).
$$
This predictive code-length proxy charges for the added coordinates under a common Gaussian error model. It leaves out a full encoding of the oscillator recipe, adaptive search and trial dependence. A candidate in a selecting arm must have $F>0$, mean pair energy of at least $10^{-4}E_0$, and RMS instantaneous contribution to the original frontier velocity of at least 1% of that target’s RMS. A narrow pair peak containing at least 90% of pair power within two neighboring bins on either side flags a near-1:1 lock if its center lies within half a bin of the dominant birth-frontier peak. This screen resolves only strong locks within the trial’s frequency resolution. The two forced-retention controls record the same score and bypass the selection decision. [Rissanen, *Modeling by Shortest Data Description*](https://doi.org/10.1016/0005-1098(78)90005-5).

A retained pair is committed to the flow. A predictor direction $q$ may also be consolidated if it is well excited on the held-out block and a snapshot taken before that block shows directional benefit there. The current coefficient must still improve prediction on that block. The gates are directional energy $\geq0.005E_0$, snapshot NMSE benefit $>0.0005$, and current benefit $>0$. Transfer $Wqq^\top$ to $M_f$ and append $q$ to $U_k$. The identity $M_f+WP=M_f'+W'P'$ holds at the transfer for every $x$. Later learning in the remaining complement preserves the frozen direction’s prediction.

If the pair fails selection, decompose the retained state as $z_{\mathrm{ret}}=z_c+z_f$ relative to the retained $U_k$. Replace $z_f$ by $\sqrt{\|z_f\|^2+\|w\|^2}\,z_f/\|z_f\|$, using a deterministic free direction when $z_f$ vanishes. This preserves $U_k^\top x$ and total squared norm. It can change the unprotected frontier abruptly and thus change the birth Hamiltonian. Predictor consolidation concerns the whole predictor operator at transfer. Trajectory protection concerns the birth core $C_0$.

In `icv_full`, the grammar’s Gaussian mean $W_G c+b_G$ uses normalized dimension, current residual NMSE, velocity spectral entropy, free energy and recent pruning rate. Both ICV arms use the same initial mean and exploration width of 0.70. In `icv_full`, a bounded score-function update to $W_G,b_G$ uses the realized fitness, eligibility penalties and a running reward baseline. In `icv_fixed_G`, proposals still explore from the same initial distribution. The experiment tests adaptation of a numeric proposal policy inside a fixed rule family.

## Frozen-flow diagnostics

- **Independent state.** Train the 20-term degree-three polynomial probe on the first half and score the second half against its own variance. Held-out $1-R^2$ may exceed one. The comparison is limited to that feature family on these trajectories. A separate intervention rotates the most energetic final autonomous pair by 0.3 radians while holding the original coordinates and total norm fixed. It tests whether the same base state admits distinct pair phases in the implemented dynamics.
- **Causal feedback.** At the same starting state, remove only the explicit mode-to-$J$ feedback terms for a 200-step rollout. Report the largest Euclidean divergence of the original three frontier coordinates and the Frobenius difference in their $3\times3$ generator block on identical reference states. Portals stay active.
- **Dynamical richness.** $D_{\mathrm{PR}}=(\operatorname{tr}\Sigma)^2/\operatorname{tr}(\Sigma^2)$ is a covariance participation ratio of all noncore coordinates. $\mathrm{Takens}_{x_3}$ is the same statistic for 12 delay coordinates with lag four steps. Both depend on the observables and time scales. The return section interpolates oriented crossings of a plane through the starting frontier point, normal to the initial motion. It measures return spread and modal phase variation. [Takens, *Detecting Strange Attractors in Turbulence*](https://doi.org/10.1007/BFb0091924).
- **Frequency evidence.** Hann spectra are evaluated on the original frontier and on all noncore channels. A persistent peak exceeds 2% of the maximum power, has at least four cycles per half, is concentrated in three neighboring bins, and agrees across halves to 0.6 of a frequency bin. The strongest persistent line and its low-order subharmonics are tested as a common clock up to order 12. Persistent lines outside that fit and a spread in section returns are finite-time evidence consistent with quasiperiodicity when exponential growth is unsupported. Exact irrational frequency ratios and torus topology require stronger evidence. [Laskar, *Frequency Map Analysis and Quasiperiodic Decompositions*](https://arxiv.org/abs/math/0305364).
- **Lyapunov growth.** Follow a perturbed state on the same noncore energy sphere, leaving the core fixed. For the observable control, perturb the latent sphere. Every 20 steps, renormalize to $10^{-6}$ and accumulate the logarithmic stretches. Compare regression slopes over the middle and last thirds and compare exponential against power-law fits over the final two thirds. The primary exponential screen requires both slopes above $\max(0.006,4/T)$ and a smaller residual in the time fit than in the log-time fit. A frozen autonomous run that clears the screen is repeated at $dt/2$ with $10^{-7}$ separation and a second perturbation direction. The repeated trajectory must clear the same screen with a tail rate within a factor of 2.5. Reported exponents are finite-time estimates of the frozen flow. [Benettin et al., *Lyapunov Characteristic Exponents … Part 2*](https://doi.org/10.1007/BF02128237).

The follow-up uses 48,000 steps at $dt=0.03$ for every snapshot with a retained autonomous pair. This doubles the physical horizon to 1,440 and uses a third perturbation direction. The primary screen allows a power law of any order, which can fit a finite interval even when its fitted power is far above the Euler-shear prediction of one. The sensitivity screen compares the exponential fit with power laws bounded by $|p|\leq2$ in $t^p$. It requires the middle and late rates to clear the same positive floor and agree within a factor of 2.5 on both the primary and extended horizons. The two tail rates must also agree within that factor. The original screen, the sensitivity screen and the longer spectra are all recorded.

## Prototype discrepancies

- The prototype described the fixed frontier as a free Euler top conserving the unshifted rotational energy. The implemented constant precession adds $b^\top z$ to the invariant. The exact unshifted Euler formulas apply to the free Euler equations.
- The prototype’s slaved feedback was a relaxation implemented by skew exchanges. Those exchanges directly move the base point and leave the added coordinates as free initial values. The observable lift makes slaving exact on its graph.
- The previous two-correction Cayley step preserves squared norm for its selected generator. Exact time symmetry and preservation of the birth Hamiltonian require a converged midpoint.
- Dimension growth cannot alone make the original Euler LMS step overshoot at the default $\eta\,dt=0.051$, since $\|Px\|^2\le E_0\simeq1$. A validation run using normalized LMS and unconditional freezing still produced large plastic and frozen weights. Ridge damping and evidence-based consolidation address that observed failure. Prediction error on poorly excited trajectories is reported separately from the one-step stability result.
- The prototype scored a post-fit coefficient mask and gave positive credit for unexplained degree-two variance. The current score compares refitted nested predictors on future samples of each trial and uses a frequency screen. The degree-three polynomial probe is used only in the audit.
- The prototype’s naming called each pair symplectic and treated a portal taper as a hard energy cap. Skew pairing guarantees a squared-norm invariant. A pair can also receive energy through other links, and the expanded model’s symplecticity is unverified.
- The original projector docstring extended dynamical trajectory protection to all learned directions. The generator isolates $C_0$. The other directions constrain the predictor, and pruning protects their coordinates at the event by rescaling the free complement. The pruning operation reduces dimension.
- The original grammar exposed a contextual weight matrix with zero initialization and updated only its bias. Its default proposal failure fraction was a comment. Both the weights and bias now receive outcome-dependent updates in `icv_full`.
- The optional archived smoke files on mini include some six-dimensional birth systems and different windows. The five-way results below use the local prototype’s $2+3$ birth dimensions throughout.

## Results by seed

A dash denotes a quantity with no applicable trial, mode or refinement. NMSE on the frozen trajectory uses each system’s own frontier velocity scale. The phase intervention column is the largest base divergence after rotating a retained autonomous pair.

| Condition | Seed | Final dimension | Retained / graded | Frozen NMSE | Pair energy | D_PR | Takens x₃ | Held-out 1−R² | Phase intervention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_closed` | 11 | 5 | — | 0.323 | 0.000 | 1.852 | 2.052 | — | — |
| `fixed_closed` | 22 | 5 | — | 0.236 | 0.000 | 1.856 | 2.027 | — | — |
| `fixed_closed` | 33 | 5 | — | 0.308 | 0.000 | 1.840 | 2.119 | — | — |
| `fixed_closed` | 44 | 5 | — | 0.244 | 0.000 | 1.879 | 1.968 | — | — |
| `fixed_closed` | 55 | 5 | — | 0.372 | 0.000 | 1.885 | 2.007 | — | — |
| `koopman_slaved` | 11 | 25 | 10/10 | 0.258 | 0.018 | 1.878 | 2.044 | 1.74e-09 | — |
| `koopman_slaved` | 22 | 25 | 10/10 | 0.405 | 0.030 | 1.884 | 2.025 | 1.18e-09 | — |
| `koopman_slaved` | 33 | 25 | 10/10 | 0.778 | 0.024 | 1.879 | 2.117 | 1.79e-09 | — |
| `koopman_slaved` | 44 | 25 | 10/10 | 0.133 | 0.024 | 1.911 | 1.969 | 3.86e-09 | — |
| `koopman_slaved` | 55 | 25 | 10/10 | 0.218 | 0.023 | 1.903 | 2.007 | 1.09e-08 | — |
| `unpruned_tape` | 11 | 25 | 10/10 | 2.009 | 0.655 | 17.753 | 1.211 | 1.077 | 0.036 |
| `unpruned_tape` | 22 | 25 | 10/10 | 1.130 | 0.657 | 20.529 | 1.431 | 1.071 | 0.047 |
| `unpruned_tape` | 33 | 25 | 10/10 | 0.853 | 0.681 | 16.960 | 1.464 | 1.006 | 0.016 |
| `unpruned_tape` | 44 | 25 | 10/10 | 1.276 | 0.664 | 18.380 | 1.194 | 1.025 | 0.017 |
| `unpruned_tape` | 55 | 25 | 10/10 | 2.578 | 0.689 | 16.725 | 1.504 | 1.022 | 0.017 |
| `icv_fixed_G` | 11 | 5 | 0/20 | 2.056 | 0.000 | 2.678 | 1.608 | — | — |
| `icv_fixed_G` | 22 | 7 | 1/20 | 1.281 | 0.268 | 4.933 | 1.605 | 1.043 | 1.211 |
| `icv_fixed_G` | 33 | 9 | 2/20 | 1.344 | 0.425 | 6.513 | 1.466 | 1.025 | 0.337 |
| `icv_fixed_G` | 44 | 9 | 2/20 | 0.989 | 0.478 | 5.895 | 1.707 | 1.003 | 0.146 |
| `icv_fixed_G` | 55 | 11 | 3/20 | 5.195 | 0.566 | 7.571 | 1.445 | 1.268 | 0.022 |
| `icv_full` | 11 | 9 | 2/20 | 4.554 | 0.314 | 6.145 | 1.234 | 0.982 | 0.221 |
| `icv_full` | 22 | 7 | 1/20 | 1.407 | 0.099 | 3.364 | 1.275 | 0.161 | 0.504 |
| `icv_full` | 33 | 7 | 1/20 | 1.668 | 0.616 | 2.205 | 2.017 | 0.551 | 0.060 |
| `icv_full` | 44 | 7 | 1/20 | 0.506 | 0.381 | 2.023 | 2.643 | 0.079 | 0.147 |
| `icv_full` | 55 | 7 | 1/20 | 1.018 | 0.311 | 4.849 | 1.921 | 0.965 | 0.474 |

The short rate uses 12–60 time units. Tail slopes fit the final two thirds, with middle and late windows screened separately. Frontier and noncore lines count persistent peaks outside the fitted common harmonic clock. Each frequency count shows the primary value followed by the extended one when available.

| Condition | Seed | Short rate | Last third | Tail slope | Half dt | Extended half dt | Positive growth supported | Frontier lines | Noncore lines | Causal J divergence | J block Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_closed` | 11 | 0.0439 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `fixed_closed` | 22 | 0.0091 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `fixed_closed` | 33 | 0.0479 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `fixed_closed` | 44 | 0.0246 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `fixed_closed` | 55 | 0.0346 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `koopman_slaved` | 11 | 0.0439 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `koopman_slaved` | 22 | 0.0091 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `koopman_slaved` | 33 | 0.0479 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `koopman_slaved` | 44 | 0.0246 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `koopman_slaved` | 55 | 0.0346 | 0.0017 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `unpruned_tape` | 11 | 0.0808 | 0.0864 | 0.0558 | 0.0936 | 0.0786 | primary and extended | 0 → 0 | 0 → 0 | 0.516 | 0.243 |
| `unpruned_tape` | 22 | 0.1042 | 0.1157 | 0.1006 | 0.0607 | 0.0730 | primary and extended | 0 → 0 | 0 → 0 | 0.173 | 0.540 |
| `unpruned_tape` | 33 | 0.1468 | 0.0407 | 0.0638 | — | 0.0800 | extended | 0 → 0 | 0 → 0 | 0.194 | 0.291 |
| `unpruned_tape` | 44 | 0.0674 | 0.0514 | 0.0490 | 0.0628 | 0.0420 | primary and extended | 0 → 0 | 0 → 0 | 0.227 | 0.108 |
| `unpruned_tape` | 55 | 0.0439 | 0.0337 | 0.0502 | — | 0.0466 | extended | 0 → 0 | 0 → 0 | 0.273 | 0.403 |
| `icv_fixed_G` | 11 | 0.0293 | 0.0018 | 0.0022 | — | — | — | 0 | 0 | 0.000 | 0.000 |
| `icv_fixed_G` | 22 | 0.2000 | 0.2195 | 0.1932 | 0.2223 | 0.2166 | primary and extended | 0 → 0 | 0 → 0 | 1.240 | 0.404 |
| `icv_fixed_G` | 33 | 0.0650 | 0.1003 | 0.1227 | 0.1502 | 0.1567 | primary and extended | 0 → 0 | 0 → 0 | 0.719 | 0.763 |
| `icv_fixed_G` | 44 | 0.1155 | 0.1679 | 0.1492 | 0.1443 | 0.1794 | primary and extended | 0 → 0 | 0 → 0 | 0.959 | 0.798 |
| `icv_fixed_G` | 55 | 0.0375 | 0.1372 | 0.1450 | 0.1388 | 0.1358 | primary and extended | 0 → 0 | 0 → 0 | 1.114 | 0.270 |
| `icv_full` | 11 | 0.1520 | 0.0027 | 0.0510 | — | 0.1221 | — | 0 → 0 | 0 → 0 | 1.186 | 0.422 |
| `icv_full` | 22 | 0.0801 | 0.0021 | 0.0029 | — | 0.1882 | — | 0 → 0 | 0 → 0 | 1.527 | 0.532 |
| `icv_full` | 33 | 0.0344 | 0.0016 | 0.0023 | — | 0.0011 | — | 1 → 1 | 0 → 1 | 0.095 | 0.333 |
| `icv_full` | 44 | 0.0144 | 0.0017 | 0.0022 | — | 0.0011 | — | 1 → 1 | 0 → 0 | 0.492 | 0.919 |
| `icv_full` | 55 | 0.1656 | 0.1487 | 0.1780 | — | 0.2145 | extended | 0 → 0 | 0 → 0 | 1.270 | 0.831 |

### Paired grammar outcomes

Early and late rates use ten evaluated proposals each. Fitness is measured in nats per scalar target. Parameter drift is the combined Euclidean change in the weights and bias from their initial values.

| Seed | Retained out of 20 | Early retention | Late retention | Mean fitness | Early fitness | Late fitness | Full parameter drift |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 0/2 | 0%/10% | 0%/10% | -0.167/-0.254 | -0.222/-0.307 | -0.112/-0.202 | 1.612 |
| 22 | 1/1 | 0%/10% | 10%/0% | -0.176/-0.338 | -0.100/-0.443 | -0.253/-0.234 | 0.676 |
| 33 | 2/1 | 10%/10% | 10%/0% | -0.142/-0.247 | -0.155/-0.225 | -0.129/-0.268 | 1.257 |
| 44 | 2/1 | 10%/0% | 10%/10% | -0.173/-0.179 | -0.107/-0.139 | -0.240/-0.219 | 0.866 |
| 55 | 3/1 | 10%/10% | 20%/0% | -0.256/-0.217 | -0.225/-0.179 | -0.288/-0.255 | 0.610 |

Paired cells list fixed grammar followed by evolving grammar.

### Invariants

Each row gives the worst absolute observed error over its five seeds and the total number of predictor transfers. Squared-norm drift is measured from birth, including structural events. The pure-core probe uses an independent Torch Cayley solve as the reference.

| Condition | Evolution drift | Primary drift | Extended drift | Core trajectory | Core predictor | Prune Δ norm² | Prune Δ protected coordinates | Plastic leakage | Consolidation shock | Transfers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fixed_closed` | 2.18e-14 | 2.78e-14 | — | 7.11e-15 | 6.88e-15 | — | — | 0.00e+00 | — | 0 |
| `koopman_slaved` | 2.95e-14 | 5.20e-14 | — | 7.11e-15 | 6.88e-15 | — | — | 5.65e-16 | 4.44e-16 | 19 |
| `unpruned_tape` | 2.70e-14 | 3.70e-14 | 5.17e-14 | 7.11e-15 | 6.88e-15 | — | — | 2.22e-16 | 2.22e-16 | 10 |
| `icv_fixed_G` | 3.06e-14 | 2.61e-14 | 5.03e-14 | 7.11e-15 | 6.88e-15 | 4.44e-16 | 1.11e-16 | 2.22e-16 | 2.22e-16 | 3 |
| `icv_full` | 2.89e-14 | 4.17e-14 | 6.62e-14 | 7.11e-15 | 6.88e-15 | 4.44e-16 | 1.11e-16 | 3.33e-16 | 2.22e-16 | 2 |

## Verified record

The final run took 102.4 seconds on mini with 12 CPU workers. Eleven unit and invariant tests passed. The primary observations and structural event logs exactly match the earlier run without the extended audit. The final JSON includes the source hashes and both refinement horizons.

SHA-256 of the JSON is `43b6a45a6c49b456dbd448d6fa0d008d37b2f475b63c9565ba2220fe6db643c1`.
