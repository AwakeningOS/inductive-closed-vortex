# Revision experiments audit

Eight paired seeds and 3,200 graded ICV trials gave no measured retention advantage to syntactic rewriting, the long parametric policy, or fully covariance-aligned proposals over their respective controls. The syntactic generator nevertheless changed the operator and the future base trajectory at six of eight identical-state interventions. A separate reachability experiment found natural finite-radius encounters on both initial families. Making birth explicitly circle-valued produced an exact same-base fiber from one initial point. In Astra’s spotlight model, polynomial storage substantially improved the single-read noise guarantee. Repeated transport still lost phase accuracy early under both allocations.

| Experiment | Result | Scope |
| --- | --- | --- |
| S1, reachable fibers | Closest qualifying natural base gaps were 0.01972 on the curve and 0.01319 on the patch after refinement. The relational birth gave 32/32 retained phases at exactly the same base. | The natural matches have finite radius. The exact circle is a property of the specified birth relation. |
| S2, self-rewriting grammar | 75/640 retained for the syntactic grammar and 87/640 for the fixed policy. Six seeds showed a same-snapshot operator effect. | Structural and causal changes were measurable. The proposed grammar did not improve aggregate retention or mean fitness. |
| A1, residual covariance | 70/640 fully empirical versus 89/640 fully random. Paired retention difference −2.969 percentage points, two-sided $p=0.28125$. | Matched scalar recipes and operator norms. Eight seed pairs leave considerable uncertainty. |
| A2, longer adaptation | Parametric retention rose from 9/160 in trials 1–20 to 68/480 in trials 21–80. The fixed policy also improved. | Over all 80 trials the parametric policy retained 77/640, the fixed policy 87/640 and the syntactic policy 75/640. |
| A3, spotlight endurance | At $\sigma=10^{-4}$, the first stage without a worst-case single-read guarantee was 26 for exponential storage and analytically 5,514 for polynomial storage. | The simulation covered stages 2–40. With this noise, full float64 trajectories first crossed the tolerance at stages 6–8. |

The primary record contains the initial states, trial proposals, selection scores, event identities, rule edits, intervention draws, reachability samples, stagewise phase errors and SHA-256 source manifest. Tables below round displayed means. The JSON retains the underlying values. [Primary results](../results/revision_experiments/revision_experiments_results.json) · [Checksum manifest](../results/revision_experiments/SHA256SUMS)

## S1. From a smooth initial family to a retained pair

The base observable is the three-component physical frontier $z=x_{2:5}$ in zero-based Python indexing. The protected core starts at $(0.5,0)$. Let $n$ be the normalized seed-55 frontier of the audited engine, $e_1=(n\times e_z)/\|n\times e_z\|$ and $e_2=n\times e_1$. The initial chart is

$$
z_0(a,b)=\sqrt{0.75}\,\frac{n+a e_1+b e_2}{\|n+a e_1+b e_2\|}.
$$

The curve uses 65 equally spaced $a\in[-0.6,0.6]$ with $b=0$. The patch uses 17 by 13 points on the same $a$ interval and $b\in[-0.45,0.45]$. Seventeen points are shared. Twelve additional small displacements about the center support the tangent check. Every trajectory starts from five physical coordinates and uses the same two seeded random streams, initial predictor and fixed grammar. Each trajectory computes its own covariances, operators and grading decisions. A ceiling of seven coordinates keeps the retained pair identifiable. A rejected candidate frees the two slots for a later trial.

**The dimension bound.** Regard the history, predictor, generator and random-stream position as part of the hybrid state. Their initial values are fixed or smooth functions of the chart. On a regular event itinerary, finite compositions of locally Lipschitz flow and event maps are locally Lipschitz. A cover of diameter $r_i$ has image diameters at most $Lr_i$ on each Lipschitz piece. Countable stability of Hausdorff dimension then gives $\dim_H R_t\le m$ for the covered pieces, also after projection to physical coordinates. Threshold ties, singular-vector degeneracies or sign changes, and vanishing normalization denominators require their own pieces or separate boundary analysis. This argument neither requires nor establishes injectivity of the base projection. The measurement concerns finite times and the sampled regular neighborhoods. [Proposition 1 and proof](../paper/PAPER_EN.md)

At the chart center we used centered differences at $h=10^{-6},5\times10^{-7},2.5\times10^{-7}$. All stencils had the center’s recorded event itinerary. For each parameter axis we projected $(X(+h)+X(-h))/2-X(0)$ onto the normal space of the fitted tangent plane. The table gives the largest of those lengths and the singular values at the finest scale. The physical map includes every coordinate present at that time.

| m | Step | Physical singular values | Base singular values | Normal remainder, first → last scale |
| --- | --- | --- | --- | --- |
| 1 | 384 | 6.05881 | 6.05881 | 3.95e-11 → 2.47e-12 |
| 1 | 768 | 3.58827 | 3.58827 | 1.37e-11 → 8.67e-13 |
| 1 | 3840 | 186.169 | 145.348 | 9.87e-08 → 6.17e-09 |
| 2 | 384 | 19.7685, 0.0379479 | 19.7685, 0.0379479 | 2.04e-10 → 1.28e-11 |
| 2 | 768 | 16.8109, 0.265899 | 16.8109, 0.265899 | 1.56e-10 → 9.73e-12 |
| 2 | 3840 | 657.899, 0.000442653 | 513.643, 6.03926e-05 | 8.82e-07 → 1.94e-08 |

The curve’s normal remainder at step 3,840 falls by about four on each halving, as expected for local curvature. The patch has a very weak second singular direction at that time. Its projected small singular value changes substantially across scales. These are local smoothness checks. A finite point cloud cannot certify a global Hausdorff dimension or settle behavior at event boundaries.

**Natural near-fiber search.** At step 3,840 the curve retained a pair in 40/65 samples and the patch in 144/221. Each pair comparison requires the same surviving birth ID and amplitude at least 0.01 in each world. The first endpoint supplies $z_*$. Counts in each cell give all pairs with $\|z_1-z_2\|<\delta$, those also separated by at least $\pi/2$ in circular phase, and those also satisfying $\|z_1(t+48)-z_2(t+48)\|>\max(0.02,2\|z_1(t)-z_2(t)\|)$. The radii are nested and pairs can share endpoints.

| Base radius δ | Curve, pairs | Patch, pairs |
| --- | --- | --- |
| 0.1 | 17 / 6 / 5 | 98 / 27 / 23 |
| 0.05 | 9 / 3 / 3 | 30 / 7 / 7 |
| 0.02 | 2 / 1 / 1 | 6 / 1 / 1 |
| 0.01 | 0 / 0 / 0 | 1 / 0 / 0 |
| 0.005 | 0 / 0 / 0 | 0 / 0 / 0 |
| 0.001 | 0 / 0 / 0 | 0 / 0 / 0 |
| 0.0001 | 0 / 0 / 0 | 0 / 0 / 0 |

The closest qualifying curve pair started at $a=0.3375,0.39375$. Its frontier gap was 0.0197232, its phase gap 1.84572 rad, and its gap 48 steps later 0.286495. The two amplitudes were 0.31190 and 0.32841. The closest qualifying patch grid pair started at $(0.45,-0.30)$ and $(0.60,-0.45)$. Its gaps were 0.0135265, 1.57938 rad and 0.166434, with amplitudes 0.29066 and 0.30674. Both examples retained birth 5 with identical event IDs and times. Their initial points generated their own operator coefficients, so their natural future separation can include an operator difference.

After inspecting the grid, we also refined its nearest qualifying pair in each family. The bounded least-squares search used $10^{-7}$ forward or backward differences, a per-coordinate neighborhood of 0.02, at most eight updates and the original phase, itinerary and future-distance conditions. All 14 curve and 30 patch endpoint evaluations are logged. The curve accepted no update. The patch reached 0.0131880 with phase gap 1.57290 rad and future base gap 0.165359. Both searches stopped when the bounded line search found no qualifying decrease. The $10^{-8}$ target was unresolved. These observations support naturally reached, distinguishable phases near a common base neighborhood. Exact deterministic coincidence and positive-dimensional deterministic fibers remain open.

A second intervention held each refined endpoint’s own base, predictor, operator and pair radius fixed, and substituted the other endpoint’s phase. The peak base changes over 48 steps were 0.38403 and 0.36325 for the two curve endpoints, and 0.26243 and 0.22082 for the patch. Each replay had zero initial base and norm difference. Replaying the unrotated endpoint reproduced the natural future base within $1.34\times10^{-15}$. This isolates phase sensitivity under either learned law. The rotated starting points are interventions.

**One initial point and two birth laws.** We chose the chart center and proposal 5 before the ensemble run because it was the first retained proposal in the archived fixed-policy seed-55 trajectory. This is a conditional test at a known active birth. The first four proposals and their pruning proceed naturally. At step 3,456 the standard birth appends zeros. For the circle-valued alternative, with $z_f=P^\perp x_{\rm old}$ and $z_c=x_{\rm old}-z_f$, the successor is

$$
\left(z_c+\sqrt{1-\varepsilon_b^2/\|z_f\|^2}\,z_f,\quad
\varepsilon_b\cos\eta,\ \varepsilon_b\sin\eta\right),\qquad \varepsilon_b=0.01.
$$

Every $\eta$ has the same old coordinates, protected projection and total squared norm. At birth the full relation therefore contains a circle in a single base fiber. Fixing $\eta=0$ gives a single deterministic successor. Two fixed-phase runs and the zero-angle element of the 32-point grid agreed exactly through the follow-up. The audited zero embedding also retained this proposal with $F=0.03371$. The fixed nonzero phase had $F=0.01343$.

The 32 relational successors had zero base diameter and pair diameter 0.0200000 at birth. Base diameters after 1, 24, 48, 384 and 432 steps were 0.0007763, 0.024225, 0.041834, 0.227157 and 0.304616. All 32 passed the ordinary selector, with $F$ from 0.00463 to 0.06288. This finite grid verifies sampled retention. The analytic fiber statement applies at birth, before any grading. The data support no retention rate for unsampled births. Worst ensemble norm-squared drift was $2.665\times10^{-14}$, worst branching drift $9.326\times10^{-15}$, worst birth jump $1.111\times10^{-16}$, and the protected birth-coordinate error was zero. [Trajectory and branching implementation](../src/revision_experiments/fibers.py) · [Bounded refinement and replays](../src/revision_experiments/refine_fibers.py)

## Shared experiment for S2, A1 and A2

The five arms ran on seeds 11, 22, 33, 44, 55, 66, 77 and 88. Every arm graded 80 candidates in exactly 160 windows of 384 steps, or 61,440 steps at $dt=0.06$. The ceiling of 165 accommodates even 80 consecutive retentions. The largest observed dimension was 49, and no window stalled at capacity. Sharing these trajectories across the three questions preserves pairing. The first 20 trial histories for the two historical policies matched the original JSON field for field on all five original seeds, including 8/100 fixed and 6/100 parametric retentions.

A proposal requires the original window residual NMSE to exceed 0.015. The centered discovery covariance is $C=W^{-1}\sum_i(e_i-\bar e)(P^\perp x_i-\overline{P^\perp x})^\top$, with $W=384$ and $e_i$ the velocity residual against the current predictor at window end. The subsequent grading window discards its first 48 steps. The old and expanded ridge predictors fit on the next 168 samples and score the same last 168 samples against the velocity residual after subtracting the frozen predictor. Regression columns use their training RMS with floor 0.03 and ridge 0.02 per fit sample. Both NMSE denominators use the held-out mean squared frontier velocity plus $10^{-12}$.

$$
\Delta\mathrm{NMSE}=\mathrm{NMSE}_{\rm old}-\mathrm{NMSE}_{\rm new},\qquad
F=\tfrac12\log\!\frac{\mathrm{NMSE}_{\rm old}+10^{-10}}
                         {\mathrm{NMSE}_{\rm new}+10^{-10}}-0.076 .
$$

Positive values favor the expanded predictor. Retention requires $F>0$, held-out pair energy at least $10^{-4}E_0$, relative base coupling at least 0.01, and passage of the original frontier-lock screen. The latter compares Hann-tapered pair and **three-coordinate frontier** peaks, both at bin 2 or higher. Concentration at least 0.90 in the peak ±2 bins and an interpolated gap at most half a bin flag a lock. $F$ measures a predictive code-length proxy. The common cost charges two coordinates, leaving the grammar’s storage and search costs outside the score. Each arm generates its own later targets as its trajectory evolves. [Audited grading code](../src/selection.py) · [Audited engine](../src/inductive_universe.py)

| Table name | Executable arm | Proposal mechanism |
| --- | --- | --- |
| Fixed | `icv_fixed_G` | Original mixed empirical/random portals, empirical gate and feedback anchors, frozen contextual Gaussian parameters |
| Parametric | `icv_param_G_long` | Original `icv_full` with its score-function weight and bias updates for 80 trials |
| Syntactic | `icv_syntactic_G` | Same initial fixed scalar recipe and operator, then outcome-rewritten context table and composed operator primitives |
| Empirical | `cov_aligned` | Leading two right singular vectors of the noncore covariance define the entire frame |
| Random | `icv_random_proposal`, the `pure_random_subspace` control | The entire frame comes from an independent isotropic Gaussian draw and orthonormalization |

Each results cell gives **retained/graded · mean $F$ · mean held-out $\Delta\mathrm{NMSE}$** over all graded candidates, including rejections. Averages of absolute NMSE differences can be sensitive to high-error trials.

| Arm | 1–20 | 21–60 | 61–80 | 1–80 |
| --- | --- | --- | --- | --- |
| Fixed | 16/160 · -0.1845 · -0.5547 | 42/320 · -0.1562 · -0.3690 | 29/160 · -0.0896 · +0.4938 | 87/640 · -0.1466 · -0.1997 |
| Parametric | 9/160 · -0.2340 · -0.5107 | 42/320 · -0.1704 · -0.2150 | 26/160 · -0.1199 · -0.2408 | 77/640 · -0.1737 · -0.2954 |
| Syntactic | 9/160 · -0.1969 · -0.5516 | 39/320 · -0.1706 · -0.4757 | 27/160 · -0.1248 · +0.1475 | 75/640 · -0.1657 · -0.3388 |
| Empirical | 10/160 · -0.2116 · -0.6127 | 39/320 · -0.1641 · -0.7982 | 21/160 · -0.0959 · -0.0265 | 70/640 · -0.1590 · -0.5589 |
| Random | 13/160 · -0.1942 · -0.7013 | 46/320 · -0.1614 · -0.6279 | 30/160 · -0.1071 · -0.2405 | 89/640 · -0.1561 · -0.5494 |

## S2. Structural rewriting and causal sensitivity

The syntactic generator starts with one context leaf and one identity production. It builds words over four typed transformations of an actual candidate oscillator. `portal` rotates the two portal columns, `gate` rotates the gate in the portal plane, `feedback` rotates the two skew feedback matrices as a pair, and `frequency` multiplies the intrinsic frequency. Signed rotations use $\alpha=(\pi/3)\operatorname{sigmoid}(\ell_0)$ from the current sampled latent. A signed frequency operation multiplies by $\exp(\pm0.25\operatorname{sigmoid}(\ell_1))$. Rotation, skew pairing and the common frontier integrator preserve the core isolation and norm mechanism. The identity at trial 1 uses the archived proposal without prescribing any winning word or parameter value.

A leaf chooses an untried word first, then uses $\bar r+0.45\sqrt{\log(1+N)/n}$, where $N$ and $n$ count leaf and word uses. The bounded reward is $r=\tanh(r_{\rm sel}/0.20)$. The archived $r_{\rm sel}$ equals $F$ for an eligible trial and $\min(0,F)-0.05k$ for $k$ eligibility failures. Every fourth leaf observation can extend one of the two highest-scoring eligible parent words by a signed primitive. A used nonidentity word with at least three failures, zero retentions and mean reward below −0.25 is retired. The identity remains available. A median split on normalized trigger residual $e/(1+e)$ requires at least 16 observations, six on each side and a mean reward difference of at least 0.15. The leaves inherit their own observed rewards. The implementation allows two leaves, eight active productions per leaf and five primitives per word. It can express and retire new compositions within those finite bounds. [Grammar implementation](../src/revision_experiments/grammar.py)

The regimes, productions and prefix-trie node counts below are measured after trials **20/60/80**. Every seed starts at 1/1/1 across those three measures. Distinct prefixes share nodes. Different words can implement equivalent operators, so these counts describe the stored rule graph. Minimal-automaton complexity and unbounded grammar growth would require additional arguments.

| Seed | Regimes | Productions | Trie nodes | Final depth | Add/retire/split | Changed | Max operator Δ | Max base Δ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | 2/2/2 | 10/13/13 | 5/10/10 | 5 | 16/9/1 | 8/8 | 0.41209 | 0.24918 |
| 22 | 2/2/2 | 8/15/15 | 4/11/11 | 3 | 13/3/1 | 8/8 | 0.23888 | 0.02650 |
| 33 | 2/2/2 | 6/11/11 | 3/9/9 | 3 | 12/5/1 | 8/8 | 0.41119 | 0.02796 |
| 44 | 2/2/2 | 9/14/15 | 5/12/13 | 3 | 15/5/1 | 8/8 | 0.21463 | 0.04936 |
| 55 | 1/1/1 | 2/1/1 | 2/1/1 | 0 | 8/8/0 | 0/8 | 0.00000 | 0.00000 |
| 66 | 2/2/2 | 4/7/4 | 3/6/3 | 1 | 16/15/1 | 0/8 | 0.00000 | 0.00000 |
| 77 | 2/2/2 | 9/15/16 | 5/12/13 | 4 | 16/5/1 | 8/8 | 2.32464 | 0.08589 |
| 88 | 1/2/2 | 2/5/5 | 2/4/4 | 2 | 11/9/1 | 8/8 | 0.54485 | 1.61512 |

For each seed we captured the complete pre-proposal state for trial 41, at step 31,104. We installed the initial or trial-80 table on copies of this snapshot, issued identical Gaussian and spatial innovations, and rolled out the resulting operators for 96 steps. The first draw uses the saved random streams. Seven more paired draws vary the innovations. The comparison holds physical state, operators already present, predictor, protected basis, residual covariance and current context fixed. The coefficient distance flattens the portal, gate, two feedback matrices, frequency and energy cap. Base distance is Euclidean in the three original frontier coordinates. The all-initial sham reproduced the same operator and trajectory exactly on every seed.

The intervention changed 48/64 operators and produced a nonzero downstream base change in those same 48 draws. These 64 probes share eight snapshots. Seed 55 retired all its added words. Seed 66 retained a larger rule graph but selected the identity at the tested context. The largest base change, 1.61512, occurred on seed 88. In the full runs, syntactic retention was 11.719% versus 13.594% for the fixed policy. The syntactic grammar produced 65 lock flags and eight weak-coupling flags across its trials, compared with 47 and 11 for the fixed policy. Rule retirement and observed causal sensitivity coexist with worse aggregate retention and fitness.

## A1. Empirical directions and a fully random ablation

Simply setting the original recipe’s `cov_alignment` to zero leaves its gate and feedback anchors tied to the empirical singular vectors. To remove that path, both A1 arms use an explicit orthonormal noncore frame $(a,b)$. In the empirical arm these are the leading right singular vectors. In the random arm they form an isotropic random frame independent of covariance orientation. The portal is $g[a,b]$, the gate is $a$, and each feedback matrix is $s(pq^\top-qp^\top)$, where $q=a$ or $b$ and $p$ is a normalized independent Gaussian direction projected orthogonal to its anchor. Both matrices therefore have Frobenius norm $\sqrt2s$. The protected core entries vanish. Physical random directions span the noncore space, consistent with the original engine’s admissible directions. Predictor-consolidated axes can lie in that space.

Across all 640 paired trial indices the two arms had identical scalar latent draws, portal and feedback gains, detuning, frequency and energy-cap share. Realized feedback norms agreed within $10^{-13}$. An independent unit test changed the covariance orientation on the same snapshot and obtained the identical full random operator. The syntactic arm is an additional system comparison and shares the common selection and trial budget. Its original mixed directions and evolving programs differ from both controlled frame arms.

The table gives the mean paired difference and two-sided sign-flip $p$ in parentheses. The statistical unit is the seed. We enumerated all $2^8=256$ sign assignments of the eight seed-level differences. These nominal tests use sign exchangeability under the null. Across the several arms and metrics they are exploratory. A zero crossing in a significance test cannot establish equivalence.

| Arm difference | Retention, pp (p) | Mean F (p) | Mean ΔNMSE (p) |
| --- | --- | --- | --- |
| Empirical − Random | -2.9687 (0.2812) | -0.0029 (0.9062) | -0.0095 (0.9688) |
| Syntactic − Fixed | -1.8750 (0.6250) | -0.0191 (0.3438) | -0.1391 (0.5625) |
| Syntactic − Random | -2.1875 (0.5312) | -0.0097 (0.5469) | +0.2106 (0.2344) |
| Syntactic − Empirical | +0.7812 (0.7812) | -0.0068 (0.7812) | +0.2201 (0.5156) |
| Syntactic − Parametric | -0.3125 (0.9688) | +0.0079 (0.8047) | -0.0435 (0.9844) |
| Parametric − Fixed | -1.5625 (0.7734) | -0.0270 (0.3203) | -0.0956 (0.7188) |

The empirical arm retained 10.938% and the random arm 13.906%. For the prespecified empirical-minus-random contrast, the three unadjusted $p$ values are 0.28125, 0.90625 and 0.96875. Holm adjustment across just these three endpoints gives 0.84375, 1 and 1. The empirical arm registered 104 weak-coupling and 96 low-activity flags. The random arm registered nine weak-coupling flags and zero low-activity flags. Flags can overlap. This identifies an observed route to rejection. It does not identify a universal optimal proposal orientation. [Matched arm and intervention code](../src/revision_experiments/evolution.py)

## A2. What the extra 60 grades changed

The parametric arm uses the original five-feature Gaussian policy, width 0.70, learning rate 0.14, and bounded score-function updates to both its weight matrix and bias. Completed runs displaced the combined parameter vector by 1.315–2.632 in Euclidean norm. Trials 1–20 are the actual stopping prefix. Trials 21–80 give a disjoint later observation of the same evolving worlds. A cumulative 1–80 comparison reuses the first 20 observations.

| Arm | Compared with 1–20 | Retention, pp (p) | Mean F (p) |
| --- | --- | --- | --- |
| Fixed | 21–80 | +4.7917 (0.1562) | +0.0505 (0.1328) |
| Parametric | 21–80 | +8.5417 (0.0312) | +0.0805 (0.0234) |
| Syntactic | 21–80 | +8.1250 (0.0078) | +0.0416 (0.2266) |
| Parametric trend − fixed trend | 21–80 | +3.7500 (0.4219) | +0.0299 (0.5391) |
| Fixed | 61–80 | +8.1250 (0.2969) | +0.0949 (0.0391) |
| Parametric | 61–80 | +10.6250 (0.0703) | +0.1141 (0.0078) |
| Syntactic | 61–80 | +11.2500 (0.0312) | +0.0721 (0.1406) |
| Parametric trend − fixed trend | 61–80 | +2.5000 (0.7656) | +0.0192 (0.6953) |
| Fixed | 1–80 | +3.5937 (0.1562) | +0.0379 (0.1328) |
| Parametric | 1–80 | +6.4062 (0.0312) | +0.0603 (0.0234) |
| Syntactic | 1–80 | +6.0938 (0.0078) | +0.0312 (0.2266) |
| Parametric trend − fixed trend | 1–80 | +2.8125 (0.4219) | +0.0225 (0.5391) |

Parametric retention rose from 5.625% to 14.167% over the disjoint periods, while mean $F$ rose from −0.2340 to −0.1536. The frozen policy also rose, from 10.000% to 14.792%. Their difference in retention improvement was +3.75 percentage points, with $p=0.4219$. The difference in fitness improvement was +0.0299, with $p=0.5391$. These time contrasts describe ordered adaptive trajectories. Policies, retained modes and frontier states have all had longer to evolve. Over 80 trials the parametric arm retained two more candidates than the syntactic arm but had lower mean $F$. The fixed arm exceeded both parametric aggregate endpoints.

### Per-seed results for S2, A1 and A2

Each cell uses the same retained/graded · mean $F$ · mean held-out $\Delta\mathrm{NMSE}$ convention as the aggregate table.

| Arm | Seed | 1–20 | 21–60 | 61–80 | 1–80 |
| --- | --- | --- | --- | --- | --- |
| Fixed | 11 | 0/20 · -0.1673 · -0.0453 | 2/40 · -0.2162 · -0.3848 | 1/20 · -0.1645 · -0.1971 | 3/80 · -0.1910 · -0.2530 |
| Fixed | 22 | 1/20 · -0.1764 · -0.3849 | 2/40 · -0.2158 · -1.2974 | 8/20 · -0.0214 · +0.4560 | 11/80 · -0.1574 · -0.6309 |
| Fixed | 33 | 2/20 · -0.1419 · -0.3072 | 4/40 · -0.1907 · -0.7753 | 4/20 · -0.0563 · +0.3309 | 10/80 · -0.1449 · -0.3817 |
| Fixed | 44 | 2/20 · -0.1734 · -0.5069 | 8/40 · -0.1210 · -0.4847 | 3/20 · -0.0678 · +0.3101 | 13/80 · -0.1208 · -0.2916 |
| Fixed | 55 | 3/20 · -0.2565 · -1.3121 | 11/40 · -0.0922 · +0.7947 | 3/20 · -0.0794 · +0.1729 | 17/80 · -0.1301 · +0.1126 |
| Fixed | 66 | 5/20 · -0.1420 · -0.3455 | 7/40 · -0.1020 · -0.0863 | 2/20 · -0.1074 · -0.1054 | 14/80 · -0.1134 · -0.1558 |
| Fixed | 77 | 2/20 · -0.2335 · -1.3318 | 7/40 · -0.1035 · -0.4438 | 8/20 · +0.0038 · +3.6734 | 17/80 · -0.1092 · +0.3635 |
| Fixed | 88 | 1/20 · -0.1852 · -0.2040 | 1/40 · -0.2083 · -0.2747 | 0/20 · -0.2237 · -0.6901 | 2/80 · -0.2064 · -0.3609 |
| Parametric | 11 | 2/20 · -0.2542 · -1.0687 | 11/40 · -0.0686 · +2.2442 | 8/20 · -0.0410 · +0.5569 | 21/80 · -0.1081 · +0.9942 |
| Parametric | 22 | 1/20 · -0.3385 · -1.3874 | 2/40 · -0.2083 · -0.3939 | 4/20 · -0.1625 · -0.1515 | 7/80 · -0.2294 · -0.5817 |
| Parametric | 33 | 1/20 · -0.2469 · -0.4913 | 2/40 · -0.2431 · -0.5223 | 0/20 · -0.2226 · -0.7080 | 3/80 · -0.2389 · -0.5610 |
| Parametric | 44 | 1/20 · -0.1790 · -0.1450 | 11/40 · -0.0721 · -0.0002 | 3/20 · -0.0790 · +0.0137 | 15/80 · -0.1005 · -0.0329 |
| Parametric | 55 | 1/20 · -0.2171 · -0.0608 | 2/40 · -0.1873 · -0.5446 | 0/20 · -0.1870 · -1.1831 | 3/80 · -0.1947 · -0.5833 |
| Parametric | 66 | 0/20 · -0.2158 · -0.1239 | 2/40 · -0.2704 · -0.8769 | 1/20 · -0.1469 · -0.2661 | 3/80 · -0.2259 · -0.5359 |
| Parametric | 77 | 2/20 · -0.1895 · -0.2398 | 3/40 · -0.1915 · -1.0155 | 7/20 · -0.0545 · -0.0498 | 12/80 · -0.1568 · -0.5801 |
| Parametric | 88 | 1/20 · -0.2314 · -0.5689 | 9/40 · -0.1219 · -0.6105 | 3/20 · -0.0659 · -0.1382 | 13/80 · -0.1353 · -0.4820 |
| Syntactic | 11 | 1/20 · -0.3043 · -2.1621 | 3/40 · -0.2896 · -2.4693 | 6/20 · -0.0751 · +1.3281 | 10/80 · -0.2397 · -1.4432 |
| Syntactic | 22 | 3/20 · -0.1222 · -0.0726 | 5/40 · -0.1547 · -0.8939 | 6/20 · -0.0333 · +0.8589 | 14/80 · -0.1162 · -0.2504 |
| Syntactic | 33 | 1/20 · -0.2645 · -1.0761 | 12/40 · -0.0847 · +0.9074 | 4/20 · -0.0657 · +1.3029 | 17/80 · -0.1249 · +0.5104 |
| Syntactic | 44 | 1/20 · -0.1980 · -0.3198 | 6/40 · -0.1393 · -0.2085 | 4/20 · -0.0483 · +0.1028 | 11/80 · -0.1312 · -0.1585 |
| Syntactic | 55 | 0/20 · -0.1488 · -0.0965 | 3/40 · -0.2388 · -0.4860 | 1/20 · -0.2027 · -0.9261 | 4/80 · -0.2073 · -0.4986 |
| Syntactic | 66 | 0/20 · -0.2127 · -0.0898 | 2/40 · -0.1940 · -0.2918 | 0/20 · -0.2696 · -0.8157 | 2/80 · -0.2176 · -0.3723 |
| Syntactic | 77 | 3/20 · -0.1521 · -0.5228 | 7/40 · -0.0894 · -0.2338 | 3/20 · -0.0802 · +0.1326 | 13/80 · -0.1028 · -0.2144 |
| Syntactic | 88 | 0/20 · -0.1726 · -0.0728 | 1/40 · -0.1746 · -0.1294 | 3/20 · -0.2233 · -0.8034 | 4/80 · -0.1863 · -0.2837 |
| Empirical | 11 | 0/20 · -0.2450 · -0.1582 | 0/40 · -0.0699 · +0.0025 | 0/20 · -0.0760 · +0.0000 | 0/80 · -0.1152 · -0.0383 |
| Empirical | 22 | 1/20 · -0.2360 · -1.6339 | 3/40 · -0.2030 · -3.4237 | 7/20 · -0.0816 · +0.7179 | 11/80 · -0.1809 · -1.9409 |
| Empirical | 33 | 2/20 · -0.1386 · -0.0684 | 11/40 · -0.1058 · +1.1824 | 4/20 · -0.0469 · +0.8189 | 17/80 · -0.0993 · +0.7788 |
| Empirical | 44 | 1/20 · -0.2258 · -0.7839 | 5/40 · -0.1503 · -0.5527 | 3/20 · -0.1257 · -2.1351 | 9/80 · -0.1630 · -1.0061 |
| Empirical | 55 | 1/20 · -0.2003 · -0.8388 | 4/40 · -0.1914 · -1.6484 | 3/20 · -0.1123 · +0.4958 | 8/80 · -0.1739 · -0.9099 |
| Empirical | 66 | 1/20 · -0.2225 · -0.0472 | 0/40 · -0.3109 · -0.0058 | 0/20 · -0.1693 · -0.0013 | 1/80 · -0.2534 · -0.0150 |
| Empirical | 77 | 2/20 · -0.2259 · -0.1267 | 8/40 · -0.1317 · -0.6405 | 3/20 · -0.0786 · -0.0322 | 13/80 · -0.1420 · -0.3600 |
| Empirical | 88 | 2/20 · -0.1986 · -1.2443 | 8/40 · -0.1501 · -1.2997 | 1/20 · -0.0771 · -0.0756 | 11/80 · -0.1440 · -0.9799 |
| Random | 11 | 1/20 · -0.2343 · -0.9295 | 4/40 · -0.2320 · -0.7424 | 1/20 · -0.1486 · -0.8689 | 6/80 · -0.2117 · -0.8208 |
| Random | 22 | 1/20 · -0.1484 · -0.2268 | 2/40 · -0.1853 · -0.5009 | 4/20 · -0.1656 · -0.6707 | 7/80 · -0.1712 · -0.4748 |
| Random | 33 | 2/20 · -0.2399 · -0.3263 | 7/40 · -0.1005 · -0.1780 | 4/20 · -0.0974 · +0.1105 | 13/80 · -0.1346 · -0.1430 |
| Random | 44 | 1/20 · -0.2689 · -0.9465 | 3/40 · -0.1710 · -0.6374 | 5/20 · -0.0826 · -0.0311 | 9/80 · -0.1734 · -0.5631 |
| Random | 55 | 1/20 · -0.3212 · -2.9179 | 6/40 · -0.1779 · -1.4461 | 3/20 · -0.1086 · -0.0180 | 10/80 · -0.1964 · -1.4570 |
| Random | 66 | 2/20 · -0.1514 · -0.2065 | 6/40 · -0.2155 · -0.5885 | 5/20 · -0.0794 · -0.1316 | 13/80 · -0.1655 · -0.3787 |
| Random | 77 | 3/20 · -0.0806 · +0.0964 | 9/40 · -0.0802 · -0.0214 | 4/20 · -0.0709 · -0.0137 | 16/80 · -0.0780 · +0.0100 |
| Random | 88 | 2/20 · -0.1092 · -0.1534 | 9/40 · -0.1291 · -0.9088 | 4/20 · -0.1037 · -0.3000 | 15/80 · -0.1178 · -0.5677 |

## A3. Endurance of the spotlight memory

We used $C=B=W=1$ and the audited ring transport, shear weights, stage clock and rule double covers. The exponential allocation uses $w_j=2^{-j}$. Its polynomial counterpart uses $w_j=6/(\pi^2j^2)$. The reserve is $R_n=1-\sum_{j\le n}w_j>0$ with either allocation. The old oscillator, reserve and sites then satisfy

$$
C+R_n+\sum_{j=1}^{n}\bigl(w_j+B\,\mathbf1_{j=h}\bigr)=3 .
$$

Define a successful read by wrapped angular error at most $\tau=\pi/4$. This explicitly chosen resolution makes a finite-stage endurance comparison reproducible. With arbitrary nonzero noise, exact equality of a continuous phase already lacks a universal guarantee at the first disturbed read.

**An isolated read has an exact worst-case bound.** A memory of radius $r=\sqrt{w_j}$ receives one additive complex perturbation of magnitude at most $\sigma$. For $\sigma<r$, the tangent from the origin to the perturbation disk gives worst angular error $\arcsin(\sigma/r)$. At $\sigma=r$ erasure is possible, and for $\sigma>r$ reversal is possible. Restoring the read radius $\sqrt{w_j+B}$ preserves the angle. The tangential gain is $g_j=\sqrt{1+B/w_j}$. A uniform guarantee at the chosen tolerance requires $\sigma\le\sqrt{w_j}\sin\tau$. For $\sigma>0$, the last guaranteed indices under the two allocations are

$$
j_{\rm exp}=\left\lfloor\log_2(W\sin^2\tau/\sigma^2)\right\rfloor,\qquad
j_{\rm poly}=\left\lfloor\sqrt{6W}\sin\tau/(\pi\sigma)\right\rfloor.
$$

The following table gives the **first unguaranteed stage**, one beyond each index above. The numeric column uses 256 equally spaced error directions plus the analytic tangent and opposite direction, with radial restoration. “>40” means all sampled stages passed.

| σ | Exponential, analytic | Exponential, measured | Polynomial, analytic | Polynomial, measured |
| --- | ---: | ---: | ---: | ---: |
| 0 | Unbounded | >40 | Unbounded | >40 |
| $10^{-12}$ | 79 | >40 | 551,328,895,422 | >40 |
| $10^{-9}$ | 59 | >40 | 551,328,896 | >40 |
| $10^{-6}$ | 39 | 39 | 551,329 | >40 |
| $10^{-4}$ | 26 | 26 | 5,514 | >40 |

At stage 40 the read gain was 1,048,576.0000 for exponential storage and 51.3117 for polynomial storage. The largest measured angular disagreement with the isolated formula across the grid was $2.67\times10^{-15}$ rad. The entries beyond stage 40 are analytic predictions.

**A complete trajectory repeatedly shears earlier errors into later reads.** We followed every tick from the original two-site initial phases $1/8,3/8$ through the first read of site 40 at tick 818. At each birth the exact relational updater receives a seeded dyadic turn from a 32-bit grid. The resulting route, weights and birth phases are shared across all arithmetic types, noise settings and allocations for each seed. An exact Fraction trajectory supplies the reference first-read phases. This protocol measures physical memory conditional on a common symbolic itinerary and leaves precision loss in a deterministic Cantor address outside the experiment.

At each tick the *incoming quiescent target* receives one additive complex kick of fixed modulus $\sigma$ and seeded isotropic direction on a 32-bit angular grid. The numerical model reads both Cartesian phases, applies $\theta_k^+=\arg(z_k+\xi)+c_h\arg(z_h)$ modulo $2\pi$, moves the spotlight, and updates the old oscillator by $\pi/2+(\pi/6)\cos(\arg z_h)$. It restores the addressed radii to their allocated values. All other sites preserve their stored Cartesian components. Thus one target is disturbed per tick. Each seed uses the same sequence of kick directions under either allocation.

Both Cartesian components, the angle arithmetic and trigonometric evaluations use the named precision. Float16 and float32 external kicks are applied before rounding the sum back to storage. Known radii and new-birth angles are supplied as correctly resolved model inputs rounded to the working type. Mpmath uses 128 **binary** significand bits, with a 220-bit context for reference-angle comparisons and allocation constants. The integer addresses, discrete rules and birth inputs stay exact. The first failed stage is the first newest-site read with error exceeding $\pi/4$. An individual later read can agree again after a first failure.

| Arithmetic | σ | Exponential, seeds 11–88 | Polynomial, seeds 11–88 |
| --- | --- | --- | --- |
| float16 | 0 | 6, 7, 7, 6, 6, 7, 6, 7 | 6, 7, 7, 6, 6, 7, 6, 7 |
| float16 | 1e-12 | 6, 7, 7, 6, 6, 7, 6, 7 | 6, 7, 7, 6, 6, 7, 6, 7 |
| float16 | 1e-09 | 6, 7, 7, 6, 6, 7, 6, 7 | 6, 7, 7, 6, 6, 7, 6, 7 |
| float16 | 1e-06 | 6, 7, 7, 6, 6, 7, 6, 7 | 6, 7, 7, 6, 6, 7, 6, 7 |
| float16 | 1e-04 | 6, 7, 7, 6, 6, 7, 6, 6 | 6, 7, 7, 7, 6, 7, 6, 7 |
| float32 | 0 | 9, 9, 9, 9, 9, 9, 9, 9 | 9, 9, 9, 9, 9, 9, 9, 9 |
| float32 | 1e-12 | 9, 9, 9, 9, 9, 9, 9, 9 | 9, 9, 9, 9, 9, 9, 9, 9 |
| float32 | 1e-09 | 9, 9, 9, 9, 9, 9, 9, 9 | 9, 9, 9, 9, 9, 9, 9, 9 |
| float32 | 1e-06 | 9, 8, 9, 8, 8, 8, 8, 8 | 9, 8, 9, 8, 8, 8, 8, 8 |
| float32 | 1e-04 | 7, 6, 7, 6, 7, 6, 6, 6 | 7, 6, 8, 6, 6, 6, 6, 6 |
| float64 | 0 | 14, 13, 13, 14, 15, 13, 14, 13 | 14, 14, 14, 15, 14, 14, 14, 14 |
| float64 | 1e-12 | 12, 11, 12, 11, 12, 11, 11, 11 | 12, 11, 14, 11, 11, 11, 11, 11 |
| float64 | 1e-09 | 10, 10, 10, 10, 10, 10, 10, 10 | 10, 10, 10, 11, 11, 10, 10, 10 |
| float64 | 1e-06 | 9, 8, 9, 8, 8, 8, 8, 8 | 9, 8, 8, 8, 8, 8, 8, 8 |
| float64 | 1e-04 | 7, 6, 7, 6, 7, 6, 6, 6 | 7, 6, 8, 6, 6, 6, 6, 6 |
| mp128 | 0 | 22, 22, 23, 22, 23, 24, 23, 22 | 22, 22, 22, 22, 22, 23, 23, 22 |
| mp128 | 1e-12 | 12, 11, 12, 11, 12, 11, 11, 11 | 12, 11, 13, 11, 11, 11, 11, 11 |
| mp128 | 1e-09 | 10, 10, 10, 10, 10, 10, 10, 10 | 10, 10, 10, 11, 11, 10, 10, 10 |
| mp128 | 1e-06 | 9, 8, 9, 8, 8, 8, 8, 8 | 9, 8, 8, 8, 8, 8, 8, 8 |
| mp128 | 1e-04 | 7, 6, 7, 6, 7, 6, 6, 6 | 7, 6, 8, 6, 6, 6, 6, 6 |

All 320 trajectories supplied all 39 first reads, giving 12,480 observations. No noisy input became the zero complex number. Worst observed norm-squared errors were 0.003238 in float16, $4.238\times10^{-7}$ in float32, $8.882\times10^{-16}$ in float64 and $2.351\times10^{-38}$ at 128 bits. Representable arithmetic preserves the budget to its own rounding scale.

With zero injected noise, float16 crossed the tolerance at stage 6 or 7. Float64 lasted to first failures at stages 13–15, and 128-bit arithmetic to stages 22–24 across the two allocations. A local, unwrapped error satisfies approximately $e_k^+=e_k+c_h e_h+\delta_k$, with new kick and roundoff error in $\delta_k$. The repeated shears allow earlier errors to reach later sites even while every energy budget is accurate. The polynomial allocation changes the isolated gain from $O(2^{j/2})$ to $O(j)$. Its effect on the full trajectory was mixed, including seeds with earlier first failures as well as later ones. A universal finite-mantissa horizon would require fixing the arithmetic, itinerary, perturbation protocol and accuracy criterion. [Endurance implementation](../src/revision_experiments/endurance.py) · [Exact updater](../src/astra_model/model.py)

## Checks, provenance and reproduction

All **42 tests** passed on `ssh mini` using the named interpreter, including the 11 original ICV invariants, 15 original Astra tests and 16 revision tests. The primary verifier also recomputed every trial’s score and decision from its logged NMSE and eligibility fields, all block means and paired statistics, chart counts and neighborhood witnesses, analytic versus measured local horizons, first-failure counts, source hashes and proof-of-pairing checks. The unchanged-policy 20-trial prefixes independently reproduce the archived trajectories. [Revision tests](../tests/test_revision_experiments.py) · [Primary verifier](../src/revision_experiments/verify.py)

| Invariant across the 40 long ICV runs | Worst absolute error |
| --- | ---: |
| Squared norm from birth | $8.8374\times10^{-14}$ |
| Core trajectory against the isolated core kernel | 0 |
| Core predictor on the live states | 0 |
| Plastic operator leakage onto the protected basis | $7.2951\times10^{-16}$ |
| Squared-norm jump at birth / pruning | $2.2205\times10^{-16}$ / $6.6614\times10^{-16}$ |
| Protected-coordinate change at pruning | $3.3307\times10^{-16}$ |
| Predictor consolidation shock | $6.6614\times10^{-16}$ |
| Unit portal-frame Gram error | $1.7764\times10^{-15}$ |

All tests, scientific computation, independent validation and SHA-256 calculations ran on mini. The project’s top-level mini source directory contained an older prototype, including only seven of the nine audited top-level modules. A fresh `revision_0ef4479` subdirectory under `/mnt/hdd1t/inductive_closed_vortex_20261202` received the working inputs with `rsync -a`. Each of the 20 protected files agreed byte for byte with Git commit `0ef4479c996ff469813635c2eb54c152b238bb88` under SHA-256. The primary record has 30 source, input and test digests. It records the actual worker counts, host, interpreter, timing and stage digests. The mini environment used CPU PyTorch 2.14.1, NumPy 2.5.2, Python 3.14.4 and mpmath 1.3.0, with one numerical-library thread per worker.

| Artifact | SHA-256 |
| --- | --- |
| Revision primary JSON, 17,261,653 bytes | `910e0b84bc264e98c33f41068c5e76080af42a0db1a225d6b6e0743d42818f98` |
| Original ICV primary JSON | `43b6a45a6c49b456dbd448d6fa0d008d37b2f475b63c9565ba2220fe6db643c1` |
| Original Astra primary JSON | `155e47f252443328a682ae0cf0e8eb4f1be472b8e7e011af9453452a0f2874b0` |

The following commands run from the staged project on mini. `assemble` builds the record from the three completed base stages. `refine_fibers` adds the bounded S1 follow-up. The JSON includes wall-clock timings, so a fresh run can reproduce the scientific values with a different whole-file digest.

```bash
cd /mnt/hdd1t/inductive_closed_vortex_20261202/revision_0ef4479
REV_PY=/mnt/hdd1t/EMBEDDINGGEMMA2_EXPERIMENT_SEARCH_20261007/venv/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$REV_PY" -m unittest discover -v -s tests -p 'test_*.py'
"$REV_PY" -m src.revision_experiments.run evolution --workers 12
"$REV_PY" -m src.revision_experiments.run fibers --workers 7
"$REV_PY" -m src.revision_experiments.run endurance --workers 6
"$REV_PY" -m src.revision_experiments.run assemble
"$REV_PY" -m src.revision_experiments.refine_fibers
"$REV_PY" -m src.revision_experiments.verify
```

To check the **delivered** files before rerunning, use `sha256sum -c results/revision_experiments/SHA256SUMS` from the project root. The manifest also covers this report and both original primary JSON files.

**Source reconciliation.** In addition to the covariance paths described under A1, the manuscript’s “birth clock” wording can suggest the protected oscillator, whereas the lock detector reads coordinates 2–4 of the frontier. The brief’s shorthand about nudging a mean encompasses actual updates to both the contextual weight matrix and bias. Table 2 of the English manuscript assigns worst norm drifts of $6.62\times10^{-14}$ and $4.26\times10^{-14}$ to fixed and adaptive ICV. The archived primary gives $5.03\times10^{-14}$ and $6.62\times10^{-14}$, respectively, when all three audited horizons are included. The revision uses the executable definitions and primary records throughout. [English manuscript, sections 4–5](../paper/PAPER_EN.md) · [Original numerical audit](MATHEMATICAL_AUDIT_AND_RESULTS.md)

**Research context.** The comparison was motivated by work on score-function estimators and on genetic programs that alter their own structure. Search terms included “score-function reinforcement,” “architecture-altering operations,” “Hausdorff dimension Lipschitz maps” and “floating point relative error underflow.” Those results supply mechanisms and regularity principles. The retention rates, same-snapshot responses, finite-radius encounters and multi-stage horizons above are specific to these implementations and experiments. [Williams, 1992](https://doi.org/10.1007/BF00992696) · [Koza, 1995](https://ijcai.org/proceedings/1995/96)
