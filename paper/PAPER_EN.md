# Inductive Closed Vortex: Impossibility Bounds and Constructive Models of Open-Ended Structural Growth in Closed Dynamical Systems

**Author:** Yusuke Maeda

## Abstract

Can an autonomous dynamical system without external inputs, supervisory targets, or exogenous resource injections continually expand its state space, alter its governing equations through newly created variables, and rewrite its internal rules for generating future structure? Naive autonomous constructions fail through dissipative decay to rest, recurrence under a finite invariant measure, Goodhart-like "polar-sink" collapse that minimizes prediction error by draining state norm into an idle coordinate, dependent observable lifting (Koopman or Carleman graphs), amplitude dilution across growing coordinates under a conserved quadratic budget, or unselective "time-tape" growth proportional to elapsed time.

We study this problem across two complementary mathematical and computational models, separating conserved Euclidean squared norm $\|x\|_2^2 = E_0$ on continuous state coordinates from the unmodeled physical cost of storing discrete rule structures or arbitrary-precision numbers. First, we establish sharp impossibility bounds for autonomous unfolding. Under countably piecewise locally Lipschitz deterministic maps from an $m$-dimensional smooth manifold, the Hausdorff dimension of the reachable set satisfies $\dim_{\mathrm{H}} R_t \le m$. Under deterministic evolution from a complete initial state ensemble distinguishable by $b$ bits, reaching $Q^k$ quantized phase states at a fixed time requires $b \ge k \log_2 Q$—a bound on the supply of independent alternative states at fixed time that leaves sequential generation of unbounded structures or growing rule descriptions with expanding memory intact. Furthermore, under any global invariant probability distribution, monotone dimension growth $d(F(Z)) \ge d(Z)$ forces almost every trajectory to keep strictly constant dimension from $t = 0$ onward, and a conserved quadratic budget $\sum_j |x_j(t)|^2 = E_0$ simultaneously bounds $\varepsilon$-active coordinates by $E_0/\varepsilon^2$ and forces the revisit interval across $d$ active coordinates to satisfy $L \ge d\varepsilon^2 / E_0$.

Within the complement of these bounds, we prove **Theorem 1**: an autonomous discrete-time spotlight-automaton system conserving $\|x\|_2^2 = C + W + B = 3$ sequentially actualizes built-in unilateral-shift potential ($S e_j = e_{j+1}$) so that its reachable set after $k$ births satisfies $R_{t_k} \cong [0, 1] \times \mathbb{T}^k$ ($\dim_{\mathrm{top}} R_{t_k} = k + 1$) as a single initial scalar $s_0 \in [0, 1]$ varies under a non-Lipschitz ternary Cantor surjection, whereas replacing the Cantor map by an endogenous nondeterministic birth relation from a single fixed initial state yields $\mathbb{T}^k$ ($\dim_{\mathrm{top}} = k$). Simultaneously, a self-rewriting cyclic automaton $G_p \to G_{2p}$ produces unbounded minimal-DFA state counts ($p = 2, 4, 8, 16, \dots$) and distinct phase-response winding numbers ($4$ versus $1$) at identical dimension. Computational audits confirm all $8^3 = 512$ collision-free phase vectors, separate the $b < 9$ information ceiling from $b = 9$ uniform-quantization sensitivity, confirm zero spurious births on a chaotic cat-map ring ($\lambda = 0.9624236501192069$ per two-site sweep), and show that switching quiescent storage weights from $2^{-j}$ to $6/(\pi^2 j^2)$ raises the analytic worst-case single-read $\pi/4$ noise horizon at $\sigma = 10^{-4}$ from stage $26$ to stage $5{,}514$ (verified through stage $40$), while under shared pre-generated birth itineraries, repeated shear transport still drives cumulative multi-stage trajectories past $\pi/4$ at stages $6\text{--}8$ under $\sigma = 10^{-4}$ and stages $13\text{--}15$ in noiseless float64.

Second, we formulate **Inductive Closed Vortex (ICV)**, a hybrid dynamical system combining converged midpoint-Cayley skew-symmetric integration, orthogonal-complement velocity learning, predictive code-length proxy selection, norm-preserving pruning, and exact protection of a birth core $C_0$. We prove analytically that a minimal Lie-derivative manifold lock retains at least $93.75\%$ of base squared norm ($\|z(t)\|_2^2 \ge 0.9375$), preventing polar-sink collapse while confining motion to a Koopman graph. Across a 25-run baseline audit and 40 extended 80-trial runs (`3,200` graded trials) plus ensemble reachability experiments, squared-norm drift never exceeds $8.84 \times 10^{-14}$ (`5.03e-14` for baseline `icv_fixed_G`, `6.62e-14` for `icv_full`). Retained oscillator pairs act as causally active autonomous state variables that alter the base generator up to Euclidean divergence $1.527$ and generate chaotic and two-frequency regimes from an integrable Euler top. Along smooth initial curves and patches, deterministic trajectories naturally reach phase-separated near-fibers down to base gap $0.01319$ (confirmed causally via fixed-operator phase swaps of $0.221\text{--}0.384$), while circle-valued relational birth yields an exact birth circle whose 32 sampled phases all survive selection. Finally, embedding a bounded compositional self-rewriting grammar into ICV alters operators and downstream base trajectories on $6/8$ identical mid-run snapshots, and extending parametric adaptation to 80 trials raises late retention from $5.6\%$ to $14.2\%$; however, across 8 paired seeds all 95% confidence intervals span zero—showing no statistically supported selection gain for syntactic rewriting (`75/640`), 80-trial parametric adaptation (`77/640`), or covariance-aligned frames (`70/640`) over frozen mixed exploration (`87/640`) or isotropic random frames (`89/640`), and isolating experience-driven improvement of generative capability as the central open problem.

---

## 1. Introduction

Models of open-ended evolution and continual learning ordinarily rely on open system boundaries: an agent or population absorbs external free energy and novel environmental observations, adapts internal parameters, and exports entropy. When external inputs are absent—whether in cosmological models of a self-contained universe or in autonomous computational substrates evolving under fixed outer laws—every state transition, structural expansion, and rule modification must arise from internal state alone.

Let $Z = (x, d, J, G, h)$ denote the abstract state of an autonomous system without external inputs, where $x$ is a continuous state vector in an active space of dimension $d$, $J$ is the dynamical operator governing state evolution, $G$ is the internal generative-and-selective rule governing coordinate birth, coupling, and pruning, and $h$ collects all remaining internal discrete or continuous registers that codetermine future transitions. In concrete adaptive implementations such as ICV (Section 6), the complete state $Z_t$ governing $Z_{t+1} = F(Z_t)$ explicitly includes frozen and plastic predictor weights $(M_{f,t}, W_t)$, the protected orthonormal basis $U_t$, the finite trial-window history buffer $H_t$, and the internal pseudorandom generator state $\rho_t$:
$$Z_t = (x_t, d_t, J_t, G_t, M_{f,t}, W_t, U_t, H_t, \rho_t, h_t).$$
Throughout this paper, we distinguish **autonomous dynamics without external inputs** ($Z^+ = F(Z)$) from thermodynamic closure of all physical implementation costs. Specifically, our models enforce **squared-norm conservation** $\|x\|_2^2 = E_0$—referred to below as a **conserved quadratic budget**—across continuous state coordinates, whereas auxiliary components of $Z_t$ (growing automaton transition tables, online predictor matrices, history buffers, stream counters, or arbitrary-precision rational addresses) are tracked explicitly without being charged against $\|x\|_2^2$. If each discrete structural symbol or mode required a positive minimum physical energy $e_* > 0$ drawn from $E_0$, total dimension would be bounded immediately by $d \le E_0 / e_*$.

Achieving four-level self-updating—state motion in $x$, structural expansion and contraction in $d$, causal backreaction of new coordinates onto $J$, and semantic evolution of $G$—requires overcoming six distinct failure modes:

1. **Dissipative equilibration**: trajectories contract onto attractors where motion ceases.
2. **Measure-preserving recurrence in fixed dimension**: if dynamics on a fixed-dimensional state space preserve a finite invariant measure (note that compactness and norm conservation $\dot{x} = J(x)x$ with state-dependent skew-symmetric $J(x)$ do not by themselves imply phase-volume preservation; Poincaré recurrence requires a finite invariant measure), almost every point in any positive-measure set returns infinitely often without expanding structural capacity.
3. **Polar-sink ("dark-room") collapse**: when coordinate birth is driven by minimizing internal prediction error without bounding norm transfer, a skew-symmetric portal can drain quadratic norm from active base coordinates into a newly spawned coordinate where base velocities vanish, reducing prediction error by extinguishing base motion.
4. **Dependent observable lifting (Koopman/Carleman graphs)**: appending continuous functions $y = \phi(z)$ of existing coordinates $z$ increases ambient vector dimension while leaving the reachable set homeomorphic to the domain.
5. **Quadratic-budget dilution**: under $\sum_{j=1}^d |x_j(t)|^2 = E_0$, simultaneous uniform excitation of $d \to \infty$ orthogonal coordinates forces root-mean-square amplitude below $\sqrt{E_0 / d} \to 0$.
6. **Time-tape memorization**: indiscriminate expansion thresholds convert chaotic fluctuations or elapsed time into monotone coordinate accumulation ($d \propto t$) without structural compression.

Pursuing open-ended development in an autonomous norm-conserving system decomposes into a chain of six distinct mathematical problems:
$$\text{Supply of independent information} \;\longrightarrow\; \text{Realization of new degrees of freedom} \;\longrightarrow\; \text{Maintenance under a finite quadratic budget}$$
$$\longrightarrow\; \text{Causal feedback onto base dynamics} \;\longrightarrow\; \text{Rewriting of generative rules} \;\longrightarrow\; \text{Acquisition of superior generative capability}.$$

This paper establishes rigorous boundaries and constructive realizations across the first five links of this chain, and empirically diagnoses why the sixth link remains open:

- **Impossibility bounds (Section 3)**: We separate post-state branching, reachable-fiber dimension, and causal observability, proving exact bounds from piecewise Lipschitz regularity ($\dim_{\mathrm{H}} R_t \le m$), $b$-bit initial distinguishability ($b \ge k \log_2 Q$), stationary probability measures, and conserved quadratic budgets ($L \ge d\varepsilon^2 / E_0$), while carefully distinguishing fixed-time choice multiplicity from sequential deterministic structure generation.
- **Exact spotlight-automaton construction and complete proof (Section 4)**: We present a complete six-step topological proof of **Theorem 1** ($R_{t_k} \cong [0, 1] \times \mathbb{T}^k$ deterministically from $[0, 1]$, and $\mathbb{T}^k$ relationally from a single point), paired with double-cover automaton rewriting $G_p \to G_{2p}$ and explicit accounting of the structural potential built into the unilateral shift $S$ and initial continuum $s_0$.
- **Exact verification and finite-precision endurance (Section 5)**: We verify all exact predictions computationally and quantify single-read versus cumulative multi-stage phase endurance across `float16`, `float32`, `float64`, and 128-bit arithmetic under both exponential ($2^{-j}$) and polynomial ($6/(\pi^2 j^2)$) quiescent allocations.
- **Inductive Closed Vortex and analytic polar-sink prevention (Section 6)**: We prove analytically that a minimal Lie-derivative lock preserves $\|z(t)\|_2^2 \ge 0.9375$ globally, and formulate ICV as an autonomous hybrid dynamical system with midpoint-Cayley integration, core subspace protection, predictive code-length proxy selection, and norm-preserving pruning.
- **Baseline and extended empirical audits (Section 7)**: Across 25 baseline runs, smooth-ensemble reachability scans, and 40 paired 80-trial evolutionary runs (`3,200` graded trials), we establish causally active autonomous state variables, finite-radius natural near-fibers versus exact relational birth fibers, causal snapshot sensitivity of a self-rewriting syntactic grammar (`6/8` seeds), and negative selection-rate gains for syntactic, 80-trial parametric, and covariance-aligned proposals relative to frozen and isotropic controls.

---

## 2. Related Work

### 2.1 Open-Ended Evolution, State-Space Growth, and Self-Modifying Rules

Open-ended evolution (OEE) investigates how autonomous or evolutionary systems sustain ongoing novelty without saturating on fixed optima. Stepney (2012) articulated the need for unconventional computational frameworks in which the state space itself grows dynamically under explicit meta-dynamics and self-reference rather than evolving trajectories inside a pre-fixed phase space. Banzhaf et al. (2016) formalized a three-tier taxonomy distinguishing *variation* within an existing state space, *innovation* that changes the dimensionality or structure of the model, and *emergence* that alters meta-level organization—a hierarchy closely aligned with our separation of state trajectories ($x$), dimension changes ($d$), generator backreaction ($J$), and rule rewriting ($G$). Taylor (2019) similarly separated exploratory search within a fixed possibility space from transformative expansions of the possibility space itself.

From a dynamical-systems standpoint, Adams et al. (2017a) defined unbounded evolution and innovation via state-dependent transition rules between subsystem and environment, demonstrating that strict open-endedness in finite discrete state spaces requires effective openness or growing state spaces, and Adams et al. (2017b) connected physical universality to state-dependent dynamical laws in which states and governing constraints co-evolve—directly motivating our $x \to J \to G$ coupling. Using algorithmic information theory, Hernández-Orozco et al. (2018) analyzed undecidability and irreducibility conditions for open-ended emergence, highlighting how deterministic computable systems remain bounded by initial algorithmic information unless coupled to new information sources. On the constructive side, Koza (1995) introduced architecture-altering operations in genetic programming, and Christen (2024) metamodeled open-ended systems through self-modifying code that edits its own transition rules during execution. At a conceptual cosmological level, Langan (2002) proposed the Cognitive-Theoretic Model of the Universe (CTMU), viewing reality as a closed "self-configuring, self-processing language" (SCSPL).

Table 1 summarizes what our framework inherits from prior OEE research versus what it contributes specifically: rather than inventing state-dependent rules or self-modifying syntax in isolation, our contribution lies in unifying exact reachable-dimension topology, explicit information and quadratic-budget bounds, stage-uniform causal backreaction, multi-stage noise/transport limits, and residual-driven hybrid selection within one falsifiable framework.

| Research Dimension | Relation to Prior Work and Present Contribution |
| --- | --- |
| State-dependent rule updates ($x \to J$) | Inherited conceptually from state-dependent OEE dynamics (Stepney, 2012; Adams et al., 2017a, 2017b) |
| Syntactic self-rewriting ($G_t \to G_{t+1}$) | Inherited conceptually from self-modifying programs (Koza, 1995; Christen, 2024) |
| Exact topological reachable-dimension growth | **Specific constructive proof here** ($R_{t_k}^{\mathrm{det}} \cong [0,1]\times\mathbb{T}^k$, $R_{t_k}^{\mathrm{rel}} \cong \mathbb{T}^k$; Theorem 1) |
| Revisit-time bound under conserved quadratic budget | **Integrated constraint analysis here** ($L \ge d\varepsilon^2 / E_0$; Proposition 3) |
| Stage-uniform causal phase response onto base motion | **Constructive feature here** ($\|u^+_{\theta=0} - u^+_{\theta=\pi}\| = 2\sqrt{C}\sin\kappa$ independent of $n$) |
| Multi-stage noise storage vs. shear-propagation limits | **Empirical & analytic separation here** (polynomial $O(j)$ gain vs. cumulative shear; `Experiment A3`) |
| Residual-driven hybrid dynamics + syntactic rewriting | **Implemented & audited here** (`icv_syntactic_G` snapshot causality vs. selection bounds; `Experiments S1–A2`) |

### 2.2 Observable Linearization, Subspace Continual Learning, and Structure-Preserving Integration

In nonlinear dynamics, Koopman operator theory (Koopman, 1931; Brunton et al., 2016b) and Carleman linearization embed finite-dimensional nonlinear flows into higher-dimensional spaces of observables $y = \phi(z)$, while SINDy (Brunton et al., 2016a) regresses sparse vector fields over predefined candidate libraries. Because observable lifts remain deterministic functions of base coordinates, they serve in our study as a critical negative control (`koopman_slaved`) against genuine autonomous degrees of freedom.

To prevent newly added couplings from corrupting existing dynamics or learned predictors, ICV draws on orthogonal-projection continual learning—specifically Orthogonal Weight Modification (OWM; Zeng et al., 2019) and Orthogonal Gradient Descent (OGD; Farajtabar et al., 2020)—together with Normalized LMS stability theory (Slock, 1993) and Minimum Description Length (MDL) model selection principles (Rissanen, 1978). Numerically, our dimension-changing skew-symmetric integration connects to dynamical low-rank approximation (Koch & Lubich, 2007), rank-adaptive robust integrators that augment and truncate orthonormal bases without step-size instability (Ceruti et al., 2022), and discrete Moser–Veselov / Cayley integrators for rigid-body flows (Hairer & Vilmart, 2006). Policy updates in our continuous baseline follow score-function reinforcement (Williams, 1992).

---

## 3. Mathematical Framework and Impossibility Results

Let $Z = (x, d, J, G, h)$ evolve under an autonomous law without external inputs, written deterministically as $Z^+ = F(Z)$ (or relationally as $Z \rightsquigarrow \mathcal{F}(Z)$), from an admissible initial set $A$, with time-$t$ reachable set $R_t = F^t(A)$. At any coordinate-addition event, let $\pi$ denote the projection that forgets newly appended coordinates while retaining pre-existing base coordinates $z$. Evaluating whether genuinely new degrees of freedom have been created requires distinguishing three questions:

| Question | Mathematical Criterion |
| --- | --- |
| **Post-state branching** | Dimension or cardinality of admissible successors from a *single* complete state $Z$ |
| **Reachable-fiber dimension** | Topological ($\dim_{\mathrm{top}}$) or Hausdorff ($\dim_{\mathrm{H}}$) dimension of the fiber $R_t \cap \pi^{-1}(z)$ over fixed current base coordinates $z$ |
| **Causal observability** | Whether two states in $R_t \cap \pi^{-1}(z)$ induce a bounded-below separation in future base observables |

**Continuous Graph Observation (Topological vs. Hausdorff Dimension).** Suppose an expansion appends continuous functions of current base variables, $\Gamma(z) = (z, \phi_1(z), \dots, \phi_m(z))$ on a domain $D \subset \mathbb{R}^m$. Because $\Gamma$ is continuous and $\pi \circ \Gamma = \mathrm{id}_D$ is continuous on $\Gamma(D)$, $\Gamma: D \to \Gamma(D)$ is a homeomorphism; hence $\dim_{\mathrm{top}} \Gamma(D) = \dim_{\mathrm{top}} D$ regardless of polynomial degree or linear covariance rank (for example, $(\cos\theta, \sin\theta)$ has covariance rank $2$ on $\mathbb{R}^2$ but $\dim_{\mathrm{top}} = 1$). By contrast, **Hausdorff dimension** behaves differently: if $\phi$ is locally Lipschitz, $\dim_{\mathrm{H}} \Gamma(D) = \dim_{\mathrm{H}} D$, whereas the graph of a nowhere-differentiable Hölder-continuous function (such as a Weierstrass function) is still topologically homeomorphic to $D$ ($\dim_{\mathrm{top}} = 1$) while having $\dim_{\mathrm{H}} \Gamma(D) > 1$. Thus, raising *topological* dimension deterministically cannot be achieved by appending continuous readouts to preserved coordinates.

### Proposition 1 (Determinism, Piecewise Lipschitz Regularity, and Finite-Bit Supply Bound)

1. **Zero single-state branching**: Under any deterministic update $Z^+ = F(Z)$, the successor set $\{F(Z)\}$ of a completely specified state $Z$ is a singleton of dimension zero, independent of continuous versus discrete time, norm bounds, or computability.
2. **Piecewise Lipschitz Hausdorff bound**: If $A$ is contained in an $m$-dimensional smooth manifold and the finite-time map $F^t$ is locally Lipschitz on countably many measurable pieces $A = \bigcup_{i=1}^\infty A_i$, then
   $$\dim_{\mathrm{H}} R_t \le m.$$
   *Proof.* On each piece $A_i$ where $F^t|_{A_i}$ has Lipschitz constant $L_i$, every $\delta$-cover $\{U_\alpha\}$ of $A_i$ maps to a $(L_i \delta)$-cover $\{F^t(U_\alpha \cap A_i)\}$ with $\sum_\alpha \operatorname{diam}(F^t(U_\alpha \cap A_i))^s \le L_i^s \sum_\alpha \operatorname{diam}(U_\alpha)^s$ for all $s \ge 0$, whence $\dim_{\mathrm{H}} F^t(A_i) \le \dim_{\mathrm{H}} A_i \le m$. By countable stability of Hausdorff dimension, $\dim_{\mathrm{H}} R_t = \sup_i \dim_{\mathrm{H}} F^t(A_i) \le m$. Complete smooth finite-dimensional ODEs further generate diffeomorphisms that preserve $\dim_{\mathrm{top}}$ as well. $\square$
3. **Finite-bit distinguishability and Kolmogorov bound**: For computable deterministic $F$ and finite binary description of the **complete** initial state $Z_0$ (including any internal predictor, history buffer, and pseudorandom seed state $\rho_0$), prefix Kolmogorov complexity satisfies
   $$K(Z_t) \le K(Z_0) + K(F) + K(t) + O(1),$$
   because $Z_t$ can be computed by running $F$ for $t$ steps from $Z_0$. Furthermore, if an admissible initial ensemble $A_b$ contains at most $2^b$ complete states distinguishable by $b$ bits, any fixed deterministic map $F^t$ satisfies $|F^t(A_b)| \le |A_b| \le 2^b$. Reaching all $Q^k$ distinct $Q$-ary configurations across $k$ newly created coordinates at a fixed time $t$ therefore requires $Q^k \le 2^b$, i.e.,
   $$b \ge k \log_2 Q.$$

**Scope of Proposition 1 (Preventing Over-Interpretation).** Proposition 1 bounds the *supply of independent alternative states at a fixed time*, not sequential structural generation. In a deterministic system with growing memory (such as an expanding tape or growing discrete graph), a finite initial program can enumerate infinitely many prime numbers, construct unboundedly large rule tables, and increase structural size over time. Table 2 separates what finite-initial-bit determinism permits from what it forbids.

| Capability | Deterministic System with Finite Initial Bits $b$ (and Growing Memory) |
| --- | --- |
| Sequentially generate infinitely many distinct structures over $t \to \infty$ (e.g., primes) | **Possible** |
| Increase the description size or minimal-DFA state count of internal rules over time | **Possible** |
| Increase structural or computational complexity along a single trajectory | **Possible** |
| Realize $> 2^b$ independent alternative configurations at a **fixed** time $t$ | **Impossible** ($Q^k \le 2^b$) |
| Realize multiple distinct futures from one **identical** complete initial state $Z_0$ | **Impossible** |

### Proposition 2 (Finite Invariant Measure and Almost-Sure Constant Dimension)

By the Poincaré recurrence theorem, a dynamical system preserving a **finite invariant measure** $\mu$ returns $\mu$-almost every point of any positive-measure set $E$ to $E$ infinitely often (Hochman, 2012). Compactness of energy spheres alone does not imply recurrence, because state-dependent skew-symmetric flows $\dot{x} = J(x)x$ conserve $\|x\|_2^2$ without necessarily preserving Lebesgue surface measure.

For monotone dimension growth, an even stronger measure-theoretic obstruction holds without topological assumptions: suppose an integer-valued dimension function satisfies $d(F(Z)) \ge d(Z)$ for all $Z$, and let $\mu$ be any $F$-invariant probability measure on the state space. Setting the bounded strictly increasing function $\beta(d) = 1 - 2^{-d} \in [0, 1)$, invariance of $\mu$ gives
$$\int \big[\beta(d(F(Z))) - \beta(d(Z))\big]\, d\mu(Z) = 0.$$
Since $d(F(Z)) \ge d(Z)$ implies $\beta(d(F(Z))) - \beta(d(Z)) \ge 0$ everywhere, $\beta(d(F(Z))) = \beta(d(Z))$ and hence $d(F(Z)) = d(Z)$ hold $\mu$-almost everywhere. Applying $F$-invariance inductively to each step $t \in \mathbb{N}_0$ gives $\mu(\{Z : d(F^{t+1}(Z)) = d(F^t(Z))\}) = 1$ for every $t \ge 0$; taking the countable intersection over all $t \ge 0$ yields
$$\mu\!\left(\big\{Z : d(F^t(Z)) = d(Z) \;\;\forall t \in \mathbb{N}\big\}\right) = 1.$$
Thus, under any global stationary probability distribution, $\mu$-almost every trajectory does not merely stop growing eventually—its dimension is **strictly constant from $t = 0$ onward**.

### Proposition 3 (Conserved Quadratic Budget: Simultaneous Dilution and Linear Revisit Bound)

Suppose orthogonal coordinates satisfy the conserved quadratic budget $\sum_{j=1}^d |x_j(t)|^2 = E_0$. For every amplitude threshold $\varepsilon > 0$:

1. **Simultaneous excitation ceiling**:
   $$\#\{j : |x_j(t)| \ge \varepsilon\} \le \frac{E_0}{\varepsilon^2}, \qquad \left(\frac{1}{d}\sum_{j=1}^d |x_j(t)|^2\right)^{1/2} \le \sqrt{\frac{E_0}{d}}.$$
   Hence $d \to \infty$ orthogonal modes cannot maintain uniformly positive simultaneous root-mean-square amplitude.
2. **Linear time-sharing revisit bound**: If each of $d$ designated modes attains $|x_j(s_j)| \ge \varepsilon$ at least once within a discrete window $s_j \in \{t, \dots, t + L - 1\}$, summing those threshold contributions gives
   $$d\varepsilon^2 \le \sum_{j=1}^d |x_j(s_j)|^2 \le \sum_{s=t}^{t+L-1} \sum_{j=1}^d |x_j(s)|^2 = L E_0 \quad\Longrightarrow\quad L \ge \frac{d\varepsilon^2}{E_0}.$$
   Keeping readout amplitude bounded away from zero under a conserved quadratic budget forces the cycle time to revisit all $d$ modes to grow at least linearly with $d$.

### Proposition 4 (Internal Rule Rewriting under a Fixed Meta-Map)

Collecting all finite-stage spaces into the disjoint union $\mathcal{Z} = \coprod_{d, J, G, h} M_{d, J, G, h}$ embeds modifications of $J$ and $G$ inside a single fixed outer map $F: \mathcal{Z} \to \mathcal{Z}$. While stepping outside $F$ itself is undefined within autonomous dynamics, nontrivial internal evolution of $G$ is operationally testable when (i) the minimal deterministic finite automaton (DFA) or rule-graph state count of $G_t$ grows along trajectories, and (ii) placing two evolved generators $G^{(1)} \neq G^{(2)}$ onto identical state snapshots produces distinct coupling operators and distinct downstream physical observables. Note that unbounded minimal-DFA state growth of $G_t$ can be driven by a compact meta-rule inside $F$, and therefore does not imply unbounded Kolmogorov complexity growth of the outer law.

---

## 4. Exact Construction of Unbounded Reachable-Dimension Growth

To demonstrate that all compatible conditions can hold simultaneously, we construct an autonomous discrete-time spotlight-automaton system and give the complete topological proof of its reachable-dimension growth.

### 4.1 State Space, Conserved Quadratic Budget, and Spotlight Dynamics

Let $\mathbb{T} = \mathbb{R} / (2\pi\mathbb{Z})$. At stage $n \ge 2$, the system maintains a base-world complex oscillator $u \in \mathbb{C}$, an internal scalar $s \in [0, 1]$, active mode phases $\theta_1, \dots, \theta_n \in \mathbb{T}$, and a cyclic readout pointer $h \in \{1, \dots, n\}$. Choose positive budget constants $C, B, W > 0$ and any positive summable quiescent weight sequence $\{w_j\}_{j=1}^\infty$ with $\sum_{j=1}^\infty w_j = W$ and positive tail reserve $R_n = W - \sum_{j=1}^n w_j > 0$ (in our baseline configuration, $w_j = W 2^{-j}$ so $R_n = W 2^{-n}$; in Section 5.2 we also evaluate the polynomial sequence $w_j = 6W / (\pi^2 j^2)$). Define the continuous state $x = (u, b_n, z_1, z_2, \dots) \in \ell^2(\mathbb{C})$ by
$$|u|^2 = C, \qquad b_n = \sqrt{R_n}\, e^{i\pi s}, \qquad z_j = \sqrt{w_j + B\,\mathbf{1}_{\{j=h\}}}\, e^{i\theta_j} \;\;(1 \le j \le n), \qquad z_{j > n} = 0.$$
Notice two structural choices: first, the factor $\pi s \in [0, \pi]$ (rather than $2\pi s$) makes $s \mapsto b_n$ **injective** on the closed interval $[0, 1]$; second, across every tick and every dimension birth $n \to n + 1$ (which splits $R_n = w_{n+1} + R_{n+1}$), the Euclidean squared norm is conserved identically:
$$\|x\|_2^2 = |u|^2 + |b_n|^2 + \sum_{j=1}^n |z_j|^2 = C + R_n + \sum_{j=1}^n w_j + B = C + W + B = E_0.$$
As noted in Section 1, this identity conserves the quadratic budget of $x \in \ell^2(\mathbb{C})$ while leaving the discrete storage of $J_n, G_p, h$ and arbitrary-precision rationals outside $E_0$.

At stage $n$, the dynamical rule $J_n = (\sigma_n, c_1, \dots, c_n)$ consists of the cyclic permutation $\sigma_n = (1\; 2\; \cdots\; n)$ and integer coupling weights $c_j \in \mathbb{Z}_{>0}$. One discrete tick updates $u$ and $\theta_{\sigma_n(h)}$ from pre-tick values via
$$u^+ = u \exp\!\left[i\left(\frac{\pi}{2} + \kappa \cos\theta_h\right)\right] \quad \left(0 < \kappa < \frac{\pi}{4}\right), \qquad \theta_{\sigma_n(h)}^+ = \theta_{\sigma_n(h)} + c_h \theta_h \pmod{2\pi},$$
leaves all other phases $\theta_{j \neq \sigma_n(h)}$ unchanged, and advances $h$. Because $n \ge 2$ implies $\sigma_n(h) \neq h$, each phase update is an invertible shear on $\mathbb{T}^n$, and base-world motion is uniformly bounded away from rest:
$$|u^+ - u| \ge 2\sqrt{C}\,\sin\!\left(\frac{\pi/2 - \kappa}{2}\right) > 0.$$

### 4.2 Rank-Deficiency Trigger and Self-Rewriting Cyclic Automaton $G_p \to G_{2p}$

Let $S$ be a prescribed linear structural operator on the canonical basis $\{e_j\}_{j \ge 1}$ and $P_n$ the orthogonal projection onto $V_n = \operatorname{span}(e_1, \dots, e_n)$. At the end of each full sweep ($h = n$), the system evaluates the subspace closure defect
$$D_n = \operatorname{rank}\!\big((I - P_n) S P_n\big).$$
If $D_n = 0$, stage $n$ repeats with $h \leftarrow 1$ and no coordinate is spawned. If $D_n > 0$, one new coordinate $z_{n+1}$ is spawned and stage $n + 1$ begins at $h = 1$, completing stage $n$ at cumulative tick $t_n = \sum_{m=2}^n m = \frac{n(n+1)}{2} - 1$ (so $n = \Theta(\sqrt{t})$). Under a finite cyclic ring $S e_1 = e_2, \dots, S e_M = e_1$, $D_M = 0$ halts coordinate creation permanently at $n = M$ regardless of how chaotic the torus dynamics are. Under the infinite unilateral shift $S e_j = e_{j+1}$, $D_n = 1$ holds at every $n \ge 2$.

At birth $n \to n + 1$, the internal generator $G_p$ is an explicit $p$-state deterministic cyclic automaton reading the unary sweep word $1^n$ (initialized at $n = p = 2$, $c_1 = c_2 = 1$):
$$(c_{n+1}, G^+) = \begin{cases} (p, G_{2p}) & \text{if } p \mid n, \\ (1, G_p) & \text{if } p \nmid n. \end{cases}$$
When $p \mid n$, $G_p$ rewrites its own $p$-state transition table into its $2p$-state double cover $G_{2p}$. Because for any $0 \le r_1 < r_2 < p$ the suffix $1^{p - r_1}$ sends $1^{r_1}$ to an accepting multiple of $p$ while sending $1^{r_2}$ to a non-multiple, all $p$ residue classes modulo $p$ are pairwise Myhill–Nerode distinguishable; thus the minimal DFA recognizing $\{1^m : p \mid m\}$ has **strictly $p$ states** ($p = 2, 4, 8, 16, \dots$). Furthermore, placing $G_4$ versus $G_8$ on identical stage $n = 4$ assigns $c_5 = 4$ versus $c_5 = 1$, yielding winding numbers $4$ versus $1$ in the physical response $\theta_5 \mapsto \theta_1^+ - \theta_1 = c_5 \theta_5 \bmod 2\pi$.

### 4.3 Theorem 1: Unbounded Reachable-Dimension Growth and Complete Proof

Proposition 1(2) shows that raising reachable Hausdorff dimension deterministically from a one-dimensional interval $[0, 1]$ requires breaking countably piecewise local Lipschitz regularity. In the continuous-surjection construction below, we also adopt the design condition of overwriting $s \mapsto s^+$ at each birth so that the joint state does not collapse onto a one-dimensional continuous graph $(s, \phi(s))$ (we do not claim a general theorem that every conceivable deterministic construction must overwrite old variables).

**Theorem 1 (Exact Reachable-Set Homeomorphism and Relational Counterpart).** *Fix initial values $u_0 \in \mathbb{C}$ ($|u_0|^2 = C$), $(\theta_{1,0}, \theta_{2,0}) \in \mathbb{T}^2$, $J_2 = (\sigma_2, 1, 1)$, $G_2$, $h_0 = 1$, and unilateral shift $S e_j = e_{j+1}$. Let $t_k$ denote the instant immediately after the $k$-th coordinate birth ($n = 2 + k$, prior to stage-$(2+k)$ ticks).*

*(a) **Deterministic Continuum Model**: There exists an explicit continuous surjection $P: [0, 1] \to [0, 1]^2$ such that if each birth updates $(s^+, v) = P(s)$ and $\theta_{\mathrm{new}} = 2\pi v \bmod 2\pi$ as $s_0$ ranges over $A_{\mathrm{det}} = [0, 1]$, the time-$t_k$ reachable set of continuous states in $\ell^2(\mathbb{C})$ satisfies*
$$R_{t_k}^{\mathrm{det}} \;\cong\; [0, 1] \times \mathbb{T}^k, \qquad \dim_{\mathrm{top}} R_{t_k}^{\mathrm{det}} = k + 1.$$

*(b) **Fixed-Point Nondeterministic Relational Model**: If $P$ is omitted, $s \equiv 0$ is held fixed at a single initial state $Z_0$, and each birth applies the autonomous closed relation $Z \rightsquigarrow \{(Z_{\mathrm{updated}}(\eta)) : \eta \in \mathbb{T}\}$ setting $\theta_{\mathrm{new}} = \eta$, then the time-$t_k$ reachable set from $\{Z_0\}$ satisfies*
$$R_{t_k}^{\mathrm{rel}}(\{Z_0\}) \;\cong\; \mathbb{T}^k, \qquad \dim_{\mathrm{top}} R_{t_k}^{\mathrm{rel}}(\{Z_0\}) = k.$$

*Proof.* We establish all six steps explicitly.

1. **Binary digit de-interleaving on the ternary Cantor set.** Let $\mathcal{C} \subset [0, 1]$ denote the middle-third Cantor set consisting of all real numbers admitting a ternary expansion with digits in $\{0, 2\}$:
   $$s = \sum_{m=1}^\infty \frac{2\beta_m}{3^m}, \qquad \beta_m \in \{0, 1\}.$$
   Because base-$3$ expansions using digits $\{0, 2\}$ are unique on $\mathcal{C}$, each $s \in \mathcal{C}$ uniquely determines $(\beta_1, \beta_2, \dots) \in \{0, 1\}^{\mathbb{N}}$. Define $P_{\mathcal{C}}: \mathcal{C} \to [0, 1]^2$ by separating odd- and even-indexed bits:
   $$P_{\mathcal{C}}(s) = \left(\sum_{r=1}^\infty \beta_{2r-1} 2^{-r},\; \sum_{r=1}^\infty \beta_{2r} 2^{-r}\right).$$
   If $s, s' \in \mathcal{C}$ satisfy $|s - s'| < 3^{-2N}$, their $\{0, 2\}$-ternary digits agree for $1 \le m \le 2N$ (since any two Cantor points differing first at index $m \le 2N$ are separated by at least $2 \cdot 3^{-m} - \sum_{j > m} 2 \cdot 3^{-j} = 3^{-m} \ge 3^{-2N}$). Hence both coordinates of $P_{\mathcal{C}}(s)$ and $P_{\mathcal{C}}(s')$ agree in their first $N$ binary digits and differ by at most $2^{-N}$, proving uniform continuity of $P_{\mathcal{C}}$ on $\mathcal{C}$ (while local difference quotients scale as $(2^{-r}) / (2 \cdot 3^{-2r}) = \frac{1}{2}(9/2)^r \to \infty$, breaking local Lipschitz continuity).

2. **Surjectivity onto $[0, 1]^2$.** Given any target pair $(u_1, u_2) \in [0, 1]^2$, choose binary expansions $u_1 = \sum_{r=1}^\infty \alpha_r 2^{-r}$ and $u_2 = \sum_{r=1}^\infty \gamma_r 2^{-r}$ with $\alpha_r, \gamma_r \in \{0, 1\}$. Interleaving $\beta_{2r-1} = \alpha_r$ and $\beta_{2r} = \gamma_r$ defines $s = \sum_{m=1}^\infty 2\beta_m 3^{-m} \in \mathcal{C}$ satisfying $P_{\mathcal{C}}(s) = (u_1, u_2)$. Thus $P_{\mathcal{C}}(\mathcal{C}) = [0, 1]^2$.

3. **Continuous affine extension across complementary open intervals.** Since $\mathcal{C}$ is closed and $0, 1 \in \mathcal{C}$, its complement $[0, 1] \setminus \mathcal{C} = \bigsqcup_{\ell=1}^\infty (a_\ell, b_\ell)$ is a countable disjoint union of open middle-third intervals with endpoints $a_\ell, b_\ell \in \mathcal{C}$. Extending $P_{\mathcal{C}}$ to $P: [0, 1] \to [0, 1]^2$ via affine interpolation on each gap,
   $$P\big((1 - \lambda) a_\ell + \lambda b_\ell\big) = (1 - \lambda) P_{\mathcal{C}}(a_\ell) + \lambda P_{\mathcal{C}}(b_\ell), \qquad \lambda \in (0, 1),$$
   preserves $[0, 1]^2$ convexity and uniform continuity of $P_{\mathcal{C}}$: for any $\varepsilon > 0$, choosing $\delta = 3^{-2N}$ with $\sqrt{2} \cdot 2^{-N} < \varepsilon$ ensures that on both $\mathcal{C}$ and any interpolated gap of length $< \delta$ (whose endpoints lie in $\mathcal{C}$ within $\delta$), variations of $P$ stay below $\varepsilon$. Thus $P: [0, 1] \to [0, 1]^2$ is a continuous surjection.

4. **Iterated preimage realization and well-defined forward parameter map.** Notice that during sweeps between births, $s$ is untouched and only $(u, \theta_1, \dots, \theta_m)$ evolve; furthermore, at the $j$-th birth, the spawned coordinate $\theta_{2+j} = 2\pi v_j \bmod 2\pi \in \mathbb{T}$ depends on $v_j$ solely through the circle angle $\eta_j = [2\pi v_j] \in \mathbb{T}$. Consequently, for fixed initial $(u_0, \theta_{1,0}, \theta_{2,0}, J_2, G_2)$, the state $x(t_k) \in \ell^2(\mathbb{C})$ immediately after the $k$-th birth is a well-defined function $\Phi_k(s_k, \eta_1, \dots, \eta_k)$ of the terminal reservoir $s_k \in [0, 1]$ and the birth-angle tuple $(\eta_1, \dots, \eta_k) \in \mathbb{T}^k$: each sweep applies finitely many continuous unit-modulus rotations $u \mapsto u e^{i(\pi/2 + \kappa\cos\theta_h)}$ and continuous torus shears, and the terminal state embeds $(s_k, \theta_1, \dots, \theta_{2+k})$ continuously into $\ell^2(\mathbb{C})$ via $b_{2+k} = \sqrt{R_{2+k}} e^{i\pi s_k}$ and $z_j = \sqrt{w_j + B\mathbf{1}_{\{j=1\}}} e^{i\theta_j}$. Hence $\Phi_k: [0, 1] \times \mathbb{T}^k \to \ell^2(\mathbb{C})$ is continuous, and every $s_0 \in [0, 1]$ generates $x(t_k) = \Phi_k(s_k, \eta_1, \dots, \eta_k)$, so $R_{t_k}^{\mathrm{det}} \subset \Phi_k([0, 1] \times \mathbb{T}^k)$. Conversely, given *any* $(s_k, \eta_1, \dots, \eta_k) \in [0, 1] \times \mathbb{T}^k$, pick representatives $v_j \in [0, 1)$ with $2\pi v_j \equiv \eta_j \pmod{2\pi}$ and inductively choose $s_{j-1} \in P^{-1}(s_j, v_j)$ for $j = k, k-1, \dots, 1$ by Step 2. Evolving from $s_0$ visits $s_1, \dots, s_k$ with birth phases $\eta_1, \dots, \eta_k$, proving $R_{t_k}^{\mathrm{det}} = \Phi_k([0, 1] \times \mathbb{T}^k)$.

5. **Step-by-step invertibility of torus shears and history recovery.** Suppose $\Phi_k(s_k, \eta_1, \dots, \eta_k) = \Phi_k(s_k', \eta_1', \dots, \eta_k') = x(t_k)$. Because $R_{2+k} > 0$ and $\pi s \in [0, \pi]$ has no wrap-around on $[0, 1]$, $b_{2+k} = \sqrt{R_{2+k}} e^{i\pi s_k}$ uniquely determines $s_k = s_k'$. Because coordinate $z_{2+k}$ has just been spawned with positive amplitude $\sqrt{w_{2+k}} > 0$ and has not yet undergone any sweep tick, its argument uniquely determines $\eta_k = \eta_k' \in \mathbb{T}$, while $(u, \theta_1, \dots, \theta_{1+k})$ equals the state at the end of stage $1 + k$. Furthermore, the integer sequence $(c_1, \dots, c_{1+k})$ is deterministic (fixed solely by $n = 2, \dots, 1+k$). Applying the exact inverse of each tick in reverse order $h = 1+k, k, \dots, 1$—first restoring $\theta_{\sigma_{1+k}(h)} \leftarrow \theta_{\sigma_{1+k}(h)} - c_h \theta_h \bmod 2\pi$ (valid since $\sigma_{1+k}(h) \neq h$ leaves $\theta_h$ unaltered during tick $h$) and then restoring $u \leftarrow u \exp[-i(\pi/2 + \kappa\cos\theta_h)]$—uniquely reconstructs the pre-sweep state at $t_{k-1}$, from which $\eta_{k-1}$ is read off $z_{1+k}$. Repeating down to $j = 1$ yields $(\eta_1, \dots, \eta_k) = (\eta_1', \dots, \eta_k')$, proving that $\Phi_k$ is injective.

6. **Homeomorphism from compactness and Hausdorffness.** The domain $[0, 1] \times \mathbb{T}^k$ is compact, $\ell^2(\mathbb{C})$ is metric and therefore Hausdorff, and Steps 4–5 establish that $\Phi_k: [0, 1] \times \mathbb{T}^k \to R_{t_k}^{\mathrm{det}}$ is a continuous bijection. Every continuous bijection from a compact space onto a Hausdorff space is a homeomorphism; hence $R_{t_k}^{\mathrm{det}} \cong [0, 1] \times \mathbb{T}^k$ and $\dim_{\mathrm{top}} R_{t_k}^{\mathrm{det}} = k + 1$, proving (a). For (b), fixing $s \equiv 0$ and branching via $\eta_j \in \mathbb{T}$ restricts the exact same continuous injection $\Phi_k$ to the compact subspace $\{0\} \times \mathbb{T}^k \cong \mathbb{T}^k$, yielding $R_{t_k}^{\mathrm{rel}}(\{Z_0\}) \cong \mathbb{T}^k$ with $\dim_{\mathrm{top}} = k$. $\square$

### 4.4 Structural Scope: Actualization of Built-In Potential

Theorem 1 requires careful physical and philosophical interpretation. Unbounded coordinate creation in this construction is guaranteed because the infinite unilateral shift $S e_j = e_{j+1}$ ($D_n = 1$) is built into the initial law, and in Part (a) all future independent birth angles are already encoded in the uncountable initial precision of $s_0 \in [0, 1]$ (while $G_p \to G_{2p}$ executes a fixed doubling meta-rule). Accordingly, **Theorem 1 proves that an autonomous norm-conserving system possessing built-in infinite structural potential can sequentially actualize that potential into reachable topological dimensions and couple every newly actualized variable back into base dynamics with a stage-independent lower bound** ($|u^+_{\theta=0} - u^+_{\theta=\pi}| = 2\sqrt{C}\sin\kappa$, the Euclidean chord distance between post-tick complex states of fixed modulus $|u^+| = \sqrt{C}$). It does *not* claim that a system with strictly finite structural potential generates infinite potential ex nihilo.

---

## 5. Computational Verification and Finite-Precision Endurance of the Exact Model

### 5.1 Exact Arithmetic and Baseline Falsification Audit

We implemented the exact model in `src/astra_model/` using exact rationals (`Fraction`), exact ternary Cantor address arithmetic, and IEEE-754 float64 observables at $C = B = W = 1, \kappa = \pi/6$ (`15/15` unit tests passing; `results/astra_section6/astra_section6_results.json`, SHA-256 `155e47f2...`). Table 3 summarizes the primary verification results.

| Test Category | Theoretical Prediction | Measured Result |
| --- | --- | --- |
| **Norm & Base Motion** ($n = 2 \to 20$, 209 ticks) | $\|x\|_2^2 = 3$, $\|u^+ - u\| \ge 1$, $\|z_h\|^2 \ge 1$ | Max norm² error `1.332e-15`; min chord `1.0`; min $\|z_h\|^2 = 1.000000954$ |
| **Non-Compactness & Causal Lower Bound** | First-read separation $\ge 1$; $\|u^+_{\theta=0} - u^+_{\theta=\pi}\| = 1.0$ | Min first-read distance `1.6303`; causal action error `3.33e-16` ($n = 2\dots 20$) |
| **Exact Reachable Phases** ($Q = 8, k = 3$ births) | $8^3 = 512$ collision-free vectors from $s_0$ alone | `512 / 512` distinct vectors (`0` collisions); 100% history recovery via inverse shear |
| **Automaton Rewriting $G_p \to G_{2p}$** | Minimal DFA states $2, 4, 8, 16$; winding $4$ vs $1$ ($n=4$) | Myhill–Nerode pairs `1, 6, 28, 120` $= \binom{p}{2}$; exact winding `4` vs `1` |
| **Anti-Tape Chaos Control** ($M = 2$ ring, 8,384 ticks) | $0$ births despite cat-map $\lambda_{\mathrm{sweep}} = \log\frac{3+\sqrt{5}}{2}$ | `0` births ($n = 2$); $\hat{\lambda}_{\mathrm{sweep}} = 0.9624236501192069$ (`0.481211825` per tick) |
| **Finite Rings vs. Unilateral Shift** (8,384 ticks) | Exact stop at $n = M$; shift grows as $n = \Theta(\sqrt{t})$ | $M = 3, 4, 5 \to 3, 4, 5$; shift reaches $n = 130$ (128 births, log-slope `0.4954`) |
| **Nondeterministic Relation** ($k = 1, 2, 3$ births) | $8 \to 64 \to 512$ states from one fixed initial point | `8` (tick 2) $\to$ `64` (tick 5) $\to$ `512` (tick 9), matching deterministic mode set |

Note the time unit on the $M = 2$ chaotic control: one complete two-site sweep applies the Arnold cat-map matrix $\begin{psmallmatrix}2 & 1 \\ 1 & 1\end{psmallmatrix}$ on $\mathbb{T}^2$, whose exact Lyapunov exponent is $\log\frac{3+\sqrt{5}}{2} = 0.9624236501192069$ **per two-site sweep** (equivalently $0.48121182505960347$ **per single-site tick**). Despite 16-digit agreement with strong hyperbolic chaos, $D_2 = 0$ prevents even one spurious dimension birth.

**Finite-Bit Quantization Breakdown: Universal Bound vs. Encoding Sensitivity.** To test Proposition 1(3) cleanly, Table 4 reports both rounding the 512 exact Cantor preimages to a uniform $b$-bit binary grid and exhaustively scanning all $2^b$ uniform $b$-bit initial codes across $k = 3$ births ($Q = 8$, $Q^k = 512$, $k \log_2 Q = 9$ bits).

| Bit Width $b$ | Distinct Mode Vectors from Rounded 512 Preimages | Distinct Mode Vectors Across All $2^b$ Uniform Codes | Exact Target-Fiber Hits ($s_3 = 0$) Across All $2^b$ Codes |
| ---: | ---: | ---: | ---: |
| `3` | `3 / 512` | `7 / 8` | `1` |
| `6` | `10 / 512` | `54 / 64` | `2` |
| `8` | `21 / 512` | `231 / 256` | `1` |
| `9` | `24 / 512` | `508 / 512` | `1` |

Table 4 separates two distinct phenomena. For $b \in \{3, 6, 8\}$, $2^b < 512$ enforces a **universal information-theoretic impossibility**: no encoding or decoder of $b$ bits can surject deterministically onto $512$ outcomes. At $b = 9$ ($2^9 = 512$), the universal cardinality bound is met, yet uniform binary quantization (`m / 512`) still collapses the 512 exact ternary Cantor preimages to `24` vectors and misses `4` of the `512` mode states globally (`508 / 512`, with only `1` exact $s_3 = 0$ fiber hit), demonstrating the extreme **numerical resolution sensitivity** of coupling a base-$3$ non-Lipschitz surjection (whose origin-adjacent slope ratios reach $9/4$ at depth $1$, $6561/32$ at depth $4$, and $3^{64}/2^{33} \approx 4.0 \times 10^{20}$ at depth $32$) to uniform base-$2$ rounding.

### 5.2 Multi-Stage Noise and Finite-Mantissa Endurance (`Experiment A3`)

As noted in Section 4.1, quiescent storage at radius $\sqrt{w_j}$ amplifies tangential perturbations by $g_j = \sqrt{1 + B / w_j}$ upon spotlight readout ($O(2^{j/2})$ under $w_j = W 2^{-j}$ versus $O(j)$ under $w_j = 6W / (\pi^2 j^2)$). Under additive complex perturbations of magnitude $\le \sigma < \sqrt{w_j}$, the worst-case single-read angular error is $\arcsin(\sigma / \sqrt{w_j})$. Guaranteeing angular error $\le \tau = \pi/4$ on an isolated read requires $\sigma \le \sqrt{w_j} \sin\tau$, yielding exact last-guaranteed mode indices:
$$j_{\mathrm{exp}} = \left\lfloor \log_2\!\left(\frac{W \sin^2\tau}{\sigma^2}\right) \right\rfloor, \qquad j_{\mathrm{poly}} = \left\lfloor \frac{\sqrt{6W}\,\sin\tau}{\pi \sigma} \right\rfloor.$$
At stage $40$ ($C = B = W = 1$), polynomial allocation reduces the readout amplification factor $g_{40}$ from $1{,}048{,}576.0$ to $51.3117$.

To test whether single-read endurance translates to full multi-stage trajectories, `src/revision_experiments/endurance.py` (`results/revision_experiments/revision_experiments_results.json`, SHA-256 `910e0b84...`) evaluates both isolated worst-case reads across stages $2 \dots 40$ (entries beyond stage $40$, such as `5,514`, are exact analytic bounds) and full 818-tick trajectories ($n = 2 \to 40$) across $8 \text{ shared relational birth itineraries} \times 4 \text{ precisions (\texttt{float16}, \texttt{float32}, \texttt{float64}, and 128-bit \texttt{mpmath})} \times 5 \text{ noise amplitudes } \sigma \in \{0, 10^{-12}, 10^{-9}, 10^{-6}, 10^{-4}\} \times 2 \text{ quiescent allocations (exponential vs. polynomial)} = 320 \text{ trajectories}$ (`12,480` first-site reads). Because all precisions and allocations receive the same pre-generated dyadic relational birth angles (rounded to working precision), `Experiment A3` isolates **physical phase retention and shear propagation**, leaving finite-mantissa corruption of deterministic Cantor address decoding to Table 4. Table 5 compares the first stage losing its isolated $\pi/4$ guarantee against the observed range of first trajectory failures across the 8 seeds.

| Noise $\sigma$ | Exp. Isolated Fail Stage (Analytic / Meas.) | Poly. Isolated Fail Stage (Analytic / Meas.) | Full Trajectory First Fail (`float64`, Exp. / Poly.) | Full Trajectory First Fail (`mp128`, Exp. / Poly.) |
| --- | :---: | :---: | :---: | :---: |
| `0` | Unbounded / `>40` | Unbounded / `>40` | `13–15` / `14–15` | `22–24` / `22–23` |
| `1e-12` | `79` / `>40` | `551,328,895,422` / `>40` | `11–12` / `11–14` | `11–12` / `11–13` |
| `1e-09` | `59` / `>40` | `551,328,896` / `>40` | `10` / `10–11` | `10` / `10–11` |
| `1e-06` | `39` / `39` | `551,329` / `>40` | `8–9` / `8–9` | `8–9` / `8–9` |
| `1e-04` | `26` / `26` | `5,514` / `>40` | `6–7` / `6–8` | `6–7` / `6–8` |

*(In `float16`, noiseless trajectories fail first at stages `6–7` with max norm² error `3.24e-3`; in `float32`, noiseless trajectories fail at stage `9` with max norm² error `4.24e-7`; max norm² errors in `float64` and `mp128` are `8.88e-16` and `2.35e-38`.)*

Experiment `A3` demonstrates that **maintaining structural slots** (solved via squared-norm conservation), **maintaining locally stored phase information** (dramatically improved from stage `26` to analytic stage `5,514` at $\sigma = 10^{-4}$ via polynomial weights), and **maintaining recursive inter-mode signal propagation** are three distinct engineering problems: along complete trajectories, repeated integer torus shears propagate earlier perturbations via $e_k^+ \approx e_k + c_h e_h + \delta_k$ (compounded by growing couplings $c_h \in \{1, 2, 4, 8, \dots\}$), driving phase error past $\pi/4$ at stages `6–8` ($\sigma = 10^{-4}$) and stages `13–15` (noiseless `float64`) under *both* allocations even while squared norm stays exact to machine precision.

---

## 6. Inductive Closed Vortex (ICV)

Whereas the discrete spotlight model actualizes a pre-built unilateral shift $S$, physical and neural systems typically evolve without pre-built Cantor decoders or algebraic shift matrices. We formulate **Inductive Closed Vortex (ICV)** as an autonomous **hybrid dynamical system**—combining piecewise continuous skew-symmetric differential flows (with non-smooth $\max(0, \cdot)$ amplitude tapers) and discrete structural birth, consolidation, and norm-preserving pruning jumps—driven online by its own velocity prediction residuals.

### 6.1 Polar-Sink Collapse and Analytic Non-Collapse Proof for Lie-Derivative Locking

Consider a minimal three-variable testbed $x = (z_1, z_2, y)^\top \in \mathbb{R}^3$ with unit quadratic budget $\|x(0)\|_2^2 = 1$, base harmonic rotation $J_0 = \begin{psmallmatrix} 0 & -\omega \\ \omega & 0 \end{psmallmatrix}$ ($\omega = 1.3$) on $z = (z_1, z_2)^\top$, internal readout weight $\dot{w}_3 = \eta(\psi(z) - w_3 y) y$ targeting $\psi(z) = z_1 z_2$, and skew-symmetric portal
$$J_1(x) = \begin{bmatrix} J_0 & -b(x) \\ b(x)^\top & 0 \end{bmatrix}, \qquad \dot{x} = J_1(x) x.$$
Under a naive residual-gradient portal $b(x) = \gamma(z_1 z_2 - w_3 y)[z_2, z_1]^\top$, the poles $[0, 0, \pm 1]^\top$ satisfy $z = 0 \implies b(x) = 0$, forming absorbing sinks. Integrating 4,000 RK4 steps ($\Delta t = 0.01, \gamma = 2.5, \eta = 0.8$) reduces apparent MSE from $0.1226$ to $8.05 \times 10^{-5}$ with norm error $1.74 \times 10^{-9}$, yet drives the state to $x = [-0.062, 0.138, 0.989]^\top$ with $w_3 = 0.0014$: $97.7\%$ of the quadratic budget drains into $y$ so $\psi(z) \to -0.0085$.

To eliminate polar absorption, replace $b(x)$ by the Lie-derivative manifold-locking connection for $\phi(z) = \alpha z_1 z_2$:
$$b(x) = \frac{\nabla\phi(z)^\top J_0 z - \kappa(y - \phi(z))}{D(z, y)}\, z, \qquad D(z, y) = \|z\|_2^2 + y\,\nabla\phi(z)^\top z.$$

**Proposition 5 (Global Well-Posedness and Base Norm Lower Bound of the Minimal Lie Lock).** *Let $\|x(0)\|_2^2 = 1$, $\phi(z) = \alpha z_1 z_2$ with $\alpha = 0.25$, $\kappa > 0$, and initial tracking residual $|\delta(0)| = |y(0) - \phi(z(0))| \le 0.125$. Then for all $t \ge 0$, the denominator satisfies $D(z(t), y(t)) \ge 0.75\,\|z(t)\|_2^2 \ge 0.703125 > 0$, $\delta(t) = \delta(0) e^{-\kappa t}$, and at least $93.75\%$ of the quadratic budget remains in the base plane:*
$$\|z(t)\|_2^2 \ge 0.9375.$$

*Proof.* Because $J_1(x)^\top = -J_1(x)$ wherever $D > 0$, $\|z(t)\|_2^2 + y(t)^2 = 1$ holds on the maximal interval $[0, T_{\max})$ where $D > 0$. By Euler's homogeneous function theorem on the quadratic form $\phi(z) = \alpha z_1 z_2$, $\nabla\phi(z)^\top z = 2\phi(z) = 2\alpha z_1 z_2$, and $2|z_1 z_2| \le \|z\|_2^2$ implies $|\phi(z)| \le \frac{\alpha}{2}\|z\|_2^2 \le 0.125\,\|z\|_2^2 \le 0.125$. Differentiating $\delta = y - \phi(z)$ along $\dot{z} = J_0 z - y b(x)$ and $\dot{y} = b(x)^\top z$ gives
$$\dot{\delta} = b(x)^\top z - \nabla\phi(z)^\top \big(J_0 z - y b(x)\big) = \frac{D(z, y)\, b(x)^\top z}{\|z\|_2^2} - \nabla\phi(z)^\top J_0 z = -\kappa\delta,$$
provided $\|z\|_2^2 > 0$ and $D > 0$ (indeed, $\dot{y} - \nabla\phi^\top \dot{z} = \big(1 + y \frac{\nabla\phi^\top z}{\|z\|_2^2}\big) b^\top z - \nabla\phi^\top J_0 z = \frac{D}{\|z\|_2^2} b^\top z - \nabla\phi^\top J_0 z = -\kappa\delta$). Hence $|\delta(t)| = |\delta(0)| e^{-\kappa t} \le 0.125$ on $[0, T_{\max})$, which bounds
$$|y(t)| \le |\phi(z(t))| + |\delta(t)| \le 0.125 + 0.125 = 0.25 \quad\Longrightarrow\quad \|z(t)\|_2^2 = 1 - y(t)^2 \ge 1 - 0.0625 = 0.9375.$$
Using $2|z_1 z_2| \le \|z\|_2^2$ again yields
$$D(z(t), y(t)) = \|z(t)\|_2^2 + 2\alpha y(t) z_1 z_2 \ge \big(1 - \alpha |y(t)|\big)\|z(t)\|_2^2 \ge 0.9375\,\|z(t)\|_2^2 > 0.75 \times 0.9375 = 0.703125 > 0$$
uniformly, precluding finite-time blowup ($T_{\max} = \infty$). Numerically, $w_3 \to 3.999955$ ($1/\alpha = 4$) with MSE $1.52 \times 10^{-11}$ and active base power $\overline{\psi^2} = 0.1216$. $\square$

### 6.2 Hybrid Architecture of Inductive Closed Vortex

While Proposition 5 prevents polar collapse, locking $y \to \phi(z)$ confines trajectories to a Koopman graph. To create causally active variables without prescribed targets $\psi(z)$, ICV combines four mechanisms:

1. **Birth Space ($d_0 = 2 + 3 = 5$) and Converged Midpoint-Cayley Flow**:
   Write $x = (c, z, w)$ with protected harmonic core $c \in C_0 \cong \mathbb{R}^2$ ($\omega_{\mathrm{core}} = 1.0, \|c\|_2^2 = 0.25$) and three-component frontier $z \in \mathbb{R}^3$ ($\|z\|_2^2 = 0.75$) governed at birth by the integrable shifted Euler rigid-body flow
   $$\dot{z} = \nabla H(z) \times z, \qquad H(z) = 1.1\, z^\top \operatorname{diag}(0.75, 1.45, 2.35) z + (0.25, 0.15, 0.35)^\top z.$$
   Regular connected level sets of $H$ on the sphere are periodic closed curves with zero asymptotic Lyapunov exponent (period shear across levels produces algebraic separation $O(t)$, giving finite-time log-slope $O(\log t / t)$). Each step solves $m = x_n + \frac{dt}{2} J(m)m$ to $2 \times 10^{-15}$ frontier tolerance and applies the algebraically orthogonal Cayley transform
   $$x_{n+1} = \left(I - \frac{dt}{2} J(m)\right)^{-1} \left(I + \frac{dt}{2} J(m)\right) x_n.$$

2. **Tapered Autonomous Oscillator Pairs and $J$-Backreaction**:
   Each candidate birth appends a two-coordinate pair $w_i = (w_{i1}, w_{i2}) \in \mathbb{R}^2$ initialized at zero (or on a small norm-preserving circle in relational `S1` tests). With gate activation $a_i = \tanh(g_i^\top x_{<i})$, $w_i$ couples to older non-core coordinates via skew blocks $\mp B_i(x)$ where
   $$B_i(x) = a_i \max\!\left(0,\, 1 - \frac{\|w_i\|_2^2}{E_i}\right) B_i^0,$$
   rotates at modulated frequency $\omega_i (1 + 0.25 a_i)$, and injects skew-symmetric feedback $w_{i1} S_{i1} + w_{i2} S_{i2}$ directly into the upper-left generator block of older non-core coordinates. All entries of $B_i^0, g_i, S_{i1}, S_{i2}$ touching $C_0$ are identically zero, isolating $C_0$ exactly while leaving global symplectic structure of the expanded skew flow unassumed.

3. **Orthogonal-Complement Velocity Self-Prediction and Shock-Free Consolidation**:
   With orthonormal protected basis $U_k$ ($U_0$ spanning $C_0$) and complement projector $P_k^\perp = I - U_k U_k^\top$, an online predictor $\hat{v} = (M_f + W P_k^\perp) x$ tracks discrete secant velocities $(x_{n+1} - x_n)/dt$ on the three frontier coordinates $z$ via ridge-damped Normalized LMS:
   $$W^+ = \big[(1 - \alpha\gamma) W + \alpha e p^\top\big] P_k^\perp, \qquad p = P_k^\perp x, \quad \alpha = \frac{\eta}{1 + \|p\|_2^2} \quad (\eta = 0.85, \gamma = 0.04).$$
   Directions $q$ exceeding excitation ($0.005 E_0$) and held-out directional benefit ($> 0.0005$) transfer rank-1 components $M_f \leftarrow M_f + W q q^\top$ and $U_k \leftarrow [U_k, q]$, preserving $M_f + W P_k^\perp$ identically at transfer.

4. **Predictive Code-Length Proxy Selection and Norm-Preserving Pruning**:
   When window velocity NMSE exceeds $0.015$, $G_t$ proposes a candidate pair over a 384-step grading window. Discarding the first 48 transient steps, nested ridge predictors (with and without $w_i$) are fit on the next 168 steps and evaluated on the held-out final 168 steps via the **predictive code-length proxy**
   $$F = \frac{1}{2}\log\!\left(\frac{\mathrm{NMSE}_{\mathrm{without}} + 10^{-10}}{\mathrm{NMSE}_{\mathrm{with}} + 10^{-10}}\right) - 2\lambda_{\mathrm{proxy}} \qquad (\lambda_{\mathrm{proxy}} = 0.038, \;\; 2\lambda_{\mathrm{proxy}} = 0.076).$$
   Unlike an exact MDL code—which would also encode operator entries, adaptive search, and grammar state—$F$ charges a fixed Gaussian two-coordinate complexity penalty against held-out self-prediction gain. Retention requires $F > 0$, held-out pair norm $\ge 10^{-4} E_0$, instantaneous frontier-velocity contribution $\ge 1\%$ RMS, and absence of narrowband 1:1 frequency locking ($\ge 90\%$ power within $\pm 2$ Hann bins and peak gap $\le 0.5$ bin) against the dominant spectral peak of the **three-coordinate base frontier** $z$. If rejected, **norm-preserving pruning** decomposes retained coordinates into $z_c + z_f$ relative to $U_k$ and rescales $z_f \mapsto \sqrt{\|z_f\|_2^2 + \|w_i\|_2^2}\, z_f / \|z_f\|_2$ before truncating $w_i$, preserving both $\|x\|_2^2 = E_0$ and $U_k^\top x$ to machine precision.

---

## 7. Empirical Evaluation of Inductive Closed Vortex

### 7.1 Five-Condition Baseline Audit (25 Runs)

Our baseline audit (`results/icv_5way_final/icv_falsification_results.json`, SHA-256 `43b6a45a...`, `11/11` invariant tests passing) compares five architectures across seeds `11, 22, 33, 44, 55` ($dt = 0.06$, $15{,}360$ evolutionary steps $= 40$ windows, up to 20 graded trials, ceiling $d_{\max} = 25$), followed by $12{,}000$ frozen-structure primary audit steps and $48{,}000$ half-timestep ($dt = 0.03$) extended audit steps: `fixed_closed` (5D birth flow), `koopman_slaved` (exact norm-preserving quadratic lift $w_i = z^\top Q_i z - \|u\|^2 o_i$, retaining all 10 pairs), `unpruned_tape` (autonomous pairs without pruning), `icv_fixed_G` (autonomous pairs + pruning under frozen contextual Gaussian policy $G_0$), and `icv_full` (updating $G_t$'s weight matrix and bias via bounded score-function updates). Table 6 reports the verified 5-seed aggregates and worst-case numerical invariants across all three horizons (correcting an earlier transposition between `icv_fixed_G` and `icv_full` extended norm drifts).

| Condition | Mean Final $d$ | Retained / Graded | Held-Out $1 - R^2_{\mathrm{poly3}}$ | Mean $D_{\mathrm{PR}}$ | Mean Causal $J$ Div. | Chaos Supported (Pri. / Ext.) | Worst Norm² Drift (All Horizons) | Worst Core Traj. Err | Worst Prune $\Delta\text{Norm}^2$ |
| --- | ---: | ---: | --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `fixed_closed` | 5.0 | — | — | 1.86 | 0.000 | 0/5 / — | `2.78e-14` | `7.11e-15` | — |
| `koopman_slaved` | 25.0 | 50 / 50 | `1.18e-9 – 1.09e-8` | 1.89 | 0.000 | 0/5 / — | `5.20e-14` | `7.11e-15` | — |
| `unpruned_tape` | 25.0 | 50 / 50 | `1.006 – 1.077` | 18.07 | 0.277 | 3/5 / 5/5 | `5.17e-14` | `7.11e-15` | — |
| `icv_fixed_G` | 8.2 | 8 / 100 | `1.003 – 1.268` | 5.52 | 0.806 | 4/5 / 4/5 | `5.03e-14` | `7.11e-15` | `4.44e-16` |
| `icv_full` | 7.4 | 6 / 100 | `0.079 – 0.982` | 3.72 | 0.914 | 0/5 / 1/5 | `6.62e-14` | `7.11e-15` | `4.44e-16` |

Key baseline findings:
1. **Causally active autonomous state variables vs. Koopman lifts**: `koopman_slaved` reaches $d = 25$ in every seed yet has $1 - R^2_{\mathrm{poly3}} \le 1.09 \times 10^{-8}$ under a 20-term degree-3 polynomial of $z$ and zero dynamical effect on $z$. In all 14 final snapshots with surviving pairs across `unpruned_tape`, `icv_fixed_G`, and `icv_full`, held-out $1 - R^2_{\mathrm{poly3}}$ ranges from $0.079$ to $1.268$ (which rules out low-degree static polynomial graphs, though not arbitrary higher-order or history functionals), and rotating the most energetic pair by $0.3\text{ rad}$ at fixed base $z$ and fixed $\|x\|_2^2$ diverges subsequent base motion in $14/14$ cases, establishing **causally active autonomous state variables**.
2. **Causal $J$-feedback and core isolation**: Removing explicit mode-to-$J$ feedback diverges the 200-step base rollout up to $1.527$ (`icv_full` seed 22), while $C_0$ stays isolated within $7.11 \times 10^{-15}$ and 186 rejected candidates reclaim quadratic norm within $4.44 \times 10^{-16}$ (avoiding `unpruned_tape`'s $28.86$ retrospective NMSE spike).
3. **Chaotic and multi-frequency emergence**: From the integrable birth frontier (where `fixed_closed` and `koopman_slaved` decay to tail slope $0.0017$ with shear power $t^{0.989\text{–}1.006}$), 4/5 `icv_fixed_G` seeds (`0.136–0.217`), 5/5 extended `unpruned_tape` seeds (`0.042–0.080`), and `icv_full` seed 55 (`0.215`) support positive exponential separation, while non-chaotic `icv_full` seeds 33 and 44 develop persistent second frontier frequencies ($0.18587, 0.25372$ and $0.24817, 0.28721$ cycles/time). Over 20 trials, however, `icv_full` (`6/100`, mean $F = -0.247$) trails `icv_fixed_G` (`8/100`, $-0.183$).

### 7.2 Ensemble Reachability and Natural Near-Fiber Evaluation (`Experiment S1`)

Because rotating a pair in Section 7.1 is an external state intervention, Experiment `S1` (`src/revision_experiments/fibers.py`, `refine_fibers.py`) tests what trajectories naturally reach from smooth $m$-dimensional initial families $z_0(a, b) = \sqrt{0.75}\,(n + a e_1 + b e_2)/\|n + a e_1 + b e_2\|_2$ around the seed-55 frontier ($m = 1$ curve: 65 points on $a \in [-0.6, 0.6], b = 0$; $m = 2$ patch: $17 \times 13 = 221$ points on $a \in [-0.6, 0.6], b \in [-0.45, 0.45]$; $d_{\max} = 7$, identical seeded streams, step $3{,}840$).

1. **Local piecewise-Lipschitz smoothness**: On fixed event itineraries around the chart center ($h \in \{10^{-6}, 5 \times 10^{-7}, 2.5 \times 10^{-7}\}$), normal curvature remainders at step $3{,}840$ drop from $9.87 \times 10^{-8}$ to $6.17 \times 10^{-9}$ ($\sim 4\times$ per halving) on the curve and $8.82 \times 10^{-7}$ to $1.94 \times 10^{-8}$ on the patch, consistent with Proposition 1(2)'s piecewise-Lipschitz bound $\dim_{\mathrm{H}} R_t \le m$ away from switching boundaries.
2. **Natural near-fiber encounters, phase-swap causal isolation, and relational birth fibers**: At step $3{,}840$, `40/65` curve runs and `144/221` patch runs retain a pair. Requiring identical birth event ID, pair amplitude $\ge 0.01$, circular phase separation $\ge \pi/2$, and 48-step future base divergence $> \max(0.02, 2\|z_1 - z_2\|_2)$ yields `5` curve pairs and `23` patch pairs within base radius $\delta = 0.10$, `3` and `7` within $\delta = 0.05$, and `1` each within $\delta = 0.02$. Bounded least-squares refinement reaches minimum frontier gap **`0.01972`** on the curve ($\Delta\phi = 1.846\text{ rad}$, 48-step future base gap `0.2865`) and **`0.01319`** on the patch ($\Delta\phi = 1.573\text{ rad}$, future base gap `0.1654`), with `0` pairs below $\delta = 0.01$ (leaving exact zero-gap deterministic coincidence open). Because two trajectories starting from distinct parameters $(a, b)$ also learn their own predictor weights and coupling operators $J$, natural future separation mixes phase differences with operator differences. To isolate the pure phase effect on these naturally reached endpoints, a second-stage **phase-swap intervention** holds each refined endpoint's own base $z$, predictor, operator $J$, and pair radius fixed while substituting the partner endpoint's phase: 48-step base trajectories diverge by **`0.3633–0.3840`** on the curve endpoints and **`0.2208–0.2624`** on the patch endpoints (unrotated replay agrees within $1.34 \times 10^{-15}$). Conversely, replacing zero-initialization at active birth 5 (step $3{,}456$) from the single chart center by the norm-preserving circle relation $(z_c + \sqrt{1 - \varepsilon_b^2 / \|z_f\|_2^2}\, z_f,\; \varepsilon_b \cos\eta, \varepsilon_b \sin\eta)$ ($\varepsilon_b = 0.01$) analytically embeds an **exact continuous circle fiber at the birth instant** (initial base diameter `0.0`); empirically, all **32/32** sampled angles survive ordinary selection ($F \in [0.00463, 0.06288]$, max norm² drift `9.33e-15`; analytic survival of the entire uncountable circle is not claimed), expanding in base diameter to `0.0418` (48 steps) and `0.3046` (432 steps). Table 7 summarizes all six `S1` benchmarks.

| `Experiment S1` Benchmark | Measured Result |
| --- | --- |
| Minimum natural base distance on 1D curve ($m = 1$, refined) | `0.01972` ($\Delta\phi = 1.846\text{ rad}$, 48-step gap `0.2865`) |
| Minimum natural base distance on 2D patch ($m = 2$, refined) | `0.01319` ($\Delta\phi = 1.573\text{ rad}$, 48-step gap `0.1654`) |
| Fixed-operator phase-swap base divergence on curve endpoints (48 steps) | `0.363–0.384` (unrotated replay $\le 1.34 \times 10^{-15}$) |
| Fixed-operator phase-swap base divergence on patch endpoints (48 steps) | `0.221–0.262` (unrotated replay $\le 1.34 \times 10^{-15}$) |
| Relational circle-birth initial base diameter (analytic & 32-point grid) | `0.0` (pair diameter `0.02000`) |
| Relational circle-birth base diameter 432 steps later (`32/32` sampled survive) | `0.3046` ($F \in [0.00463, 0.06288]$) |

### 7.3 Self-Rewriting Grammar, Residual-Covariance Ablation, and 80-Trial Adaptation (`Experiments S2, A1, A2`)

To test whether syntactic rule rewriting (`S2`), empirical residual-covariance alignment (`A1`), or a $4\times$ longer horizon (`A2`) yields a statistically supported improvement in structural selection inside continuous-hybrid ICV, `src/revision_experiments/evolution.py` evaluates five paired arms across **8 seeds** (`11–88`), **80 graded trials** per run (`160` windows $= 61{,}440$ steps, $d_{\max} = 165$; **40 runs, 3,200 graded trials**, worst norm² drift $8.84 \times 10^{-14}$, core trajectory/predictor error `0`):
- **Fixed (`icv_fixed_G`)**: Original mixed empirical/random portals with frozen policy $G_0$.
- **Parametric (`icv_param_G_long`)**: Score-function weight-and-bias adaptation of $G_t$ extended to 80 trials.
- **Syntactic (`icv_syntactic_G`)**: Compositional self-rewriting grammar within a bounded finite syntax space—at most **2 context regimes** (split on normalized residual $e/(1+e)$), **8 active productions per regime** (`16` total), and **word depth $\le 5$** over **4 predefined typed primitives** (`portal` plane rotation, `gate` rotation, paired skew `feedback` rotation, signed `frequency` scaling)—adding extensions via UCB bandit selection and retiring zero-retention words ($\le -0.25$ mean reward over $\ge 3$ failures).
- **Empirical (`cov_aligned`)**: Entire noncore frame $(a, b)$—portals, gate, and feedback anchors—defined strictly by the top two right singular vectors of $\operatorname{Cov}(e, P_k^\perp x)$ (eliminating hidden empirical anchors left in `cov_alignment=0` of the prototype).
- **Random (`icv_random_proposal`)**: Matched scalar recipes and operator Frobenius norms, but $(a, b)$ drawn from an independent isotropic random orthonormal frame.

*(Trials 1–20 of `Fixed` and `Parametric` on seeds `11–55` match the baseline 25-run JSON field-for-field.)* Taking the **8 paired seeds** as the statistical unit, Table 8 reports all 3,200 graded trials alongside reference seed-level $t$-distribution 95% confidence intervals ($df = 7$) and exact two-sided sign-flip $p$-values ($2^8 = 256$ permutations).

| Arm | Trials 1–20 (Kept / Mean $F$) | Trials 21–60 (Kept / Mean $F$) | Trials 61–80 (Kept / Mean $F$) | All 1–80 Kept (`%`) | All 1–80 Mean $F$ | All 1–80 Mean $\Delta\mathrm{NMSE}$ | Paired Difference vs. Control (95% CI pp; sign-flip $p$) |
| --- | :---: | :---: | :---: | :---: | ---: | ---: | --- |
| **Fixed** (`icv_fixed_G`) | `16/160` / `-0.1845` | `42/320` / `-0.1562` | `29/160` / `-0.0896` | **`87/640` (`13.59%`)** | **`-0.1466`** | **`-0.1997`** | Baseline control |
| **Parametric** (`icv_param_G_long`) | `9/160` / `-0.2340` | `42/320` / `-0.1704` | `26/160` / `-0.1199` | `77/640` (`12.03%`) | `-0.1737` | `-0.2954` | vs. Fixed: `-1.56 pp` (`[-13.03, +9.91]`; $p = 0.7734$) |
| **Syntactic** (`icv_syntactic_G`) | `9/160` / `-0.1969` | `39/320` / `-0.1706` | `27/160` / `-0.1248` | `75/640` (`11.72%`) | `-0.1657` | `-0.3388` | vs. Fixed: `-1.88 pp` (`[-10.03, +6.28]`; $p = 0.6250$) |
| **Empirical** (`cov_aligned`) | `10/160` / `-0.2116` | `39/320` / `-0.1641` | `21/160` / `-0.0959` | `70/640` (`10.94%`) | `-0.1590` | `-0.5589` | vs. Random: `-2.97 pp` (`[-8.50, +2.56]`; $p = 0.2813$) |
| **Random** (`icv_random_proposal`) | `13/160` / `-0.1942` | `46/320` / `-0.1614` | `30/160` / `-0.1071` | **`89/640` (`13.91%`)** | `-0.1561` | `-0.5494` | Isotropic frame control |

Three careful empirical conclusions follow from Experiments `S2`, `A1`, and `A2`:
1. **What `S2` establishes and leaves open at Level 4**: Installing initial $G_0$ versus evolved $G_{80}$ onto the **identical pre-proposal snapshot at trial 41** (step $31{,}104$, 8 paired draws per seed = 64 probes) alters synthesized operators and 96-step downstream base trajectories in **`6/8` seeds (`48/64` draws)**, with base divergence up to `1.6151` (seed 88). Note two exact scope boundaries: first, `icv_syntactic_G` adapts within a **finite bounded grammar space** ($\le 2$ regimes, $\le 16$ active rules, depth $\le 5$); second, replacing $G_0$ with $G_{80}$ swaps both the **rewritten rule trie** and the **learned UCB reward/selection statistics**, so syntactic graph topology is not isolated from internal policy-state statistics. Table 9 separates the achieved and unachieved sub-properties of Level 4.

| Level-4 Sub-Property in `Experiment S2` | Verification Status |
| --- | --- |
| Internal rule representation changes online | **Achieved** (up to 2 regimes, 16 productions, 13 trie nodes) |
| New composite operator words are synthesized | **Achieved** (up to composition depth 5) |
| Failing rule branches are pruned/retired | **Achieved** (3–15 retired productions per seed) |
| Rule changes causally alter future base trajectories from an identical snapshot | **Achieved** (`6/8` seeds, `48/64` paired draws) |
| Rule adaptation improves aggregate structural selection rate or fitness | **Not observed** (`75/640` vs. `87/640` Fixed) |
| Grammar expressiveness expands without finite bound | **Not demonstrated** (bounded primitives & depth) |

2. **Statistical non-superiority vs. equivalence (`S2, A1, A2`)**: Because all 8-seed 95% confidence intervals in Table 8 span zero with substantial uncertainty, the rigorous statistical conclusion is that **under the tested conditions, none of the adaptive or empirical mechanisms achieved a statistically supported performance improvement over its control**—establishing neither inherent inferiority of adaptive rules nor statistical equivalence with frozen exploration. In `A1`, purely empirical singular frames (`70/640`) incur **`104` weak-coupling and `96` low-activity rejections** versus **`9` and `0`** for matched isotropic frames (`89/640`, Holm-adjusted $p = 0.84375$), identifying an observed rejection pathway without proving a universal optimal proposal orientation.
3. **Concurrent co-evolution across longer horizons (`A2`)**: Extending `Parametric` from trials 1–20 to 21–80 raises its retention from `5.63%` to `14.17%` ($+8.54\text{ pp}$, within-arm $p = 0.0312$; `Syntactic` rises $+8.13\text{ pp}$, $p = 0.0078$), while `Fixed` also rises from `10.00%` to `14.79%` ($+4.79\text{ pp}$; differential trend $+3.75\text{ pp}$, $p = 0.4219$). Because policy parameters, retained modes, active dimension, predictor weights, and frontier state all evolve simultaneously over time, late-stage gains cannot be attributed cleanly to policy learning alone, nor is trajectory maturation isolated as the sole cause.

---

## 8. Discussion and Conclusion

Putting the exact discrete-continuous model (Sections 4–5) and hybrid continuous ICV (Sections 6–7) side by side clarifies the gap between **mathematically valid self-expansion** and **computationally or physically sustainable open-ended development**:

1. **Complementarity of the Two Models and Three Distinct Persistence Problems**: The spotlight-automaton construction resolves the exact mathematical existence problem ($R_{t_k}^{\mathrm{det}} \cong [0, 1] \times \mathbb{T}^k$, $R_{t_k}^{\mathrm{rel}} \cong \mathbb{T}^k$, minimal-DFA growth $G_p \to G_{2p}$, and stage-uniform causal chord response), while `Experiment A3` exposes three distinct persistence challenges: (i) *maintaining structural coordinates* (solved by squared-norm conservation), (ii) *maintaining locally stored phase information* (improved from exponential $O(2^{j/2})$ to linear $O(j)$ gain via polynomial weights), and (iii) *maintaining recursive inter-mode signal propagation* (still limited by cumulative shear error amplification). Conversely, hybrid ICV operates in standard `float64` arithmetic without Cantor decoders, achieving machine-precision norm conservation, core isolation, analytic polar-sink prevention (Proposition 5), causally active autonomous state variables, finite-radius near-fibers (`Experiment S1`), and bounded syntactic rule causality (`Experiment S2`).
2. **Candidate Explanations for Unimproved Generative Performance (`S2, A1, A2`)**: Experiments `S2`, `A1`, and `A2` show that enabling $G_t$ to rewrite its internal syntax and causally alter trajectories does not automatically improve structural selection. Why adaptive rules failed to surpass frozen or isotropic controls remains **an open empirical question** with several plausible, non-exclusive hypotheses for future testing: (i) *myopic single-window credit assignment* when each retained mode non-stationarily alters $J(x)$; (ii) *limited expressiveness* of the four predefined operator primitives; (iii) *insufficient context representation* in the low-dimensional summary features; (iv) *mismatch between UCB/score-function exploration rules and non-stationary dynamics*; (v) *limitations of the predictive code-length proxy $F$* as a measure of long-term dynamical utility; and (vi) *poor knowledge transfer* across regime shifts after dimension changes. Testing multi-window credit assignment, richer operator algebras, and excitation-aware exploration against these alternatives defines the next experimental program—moving from updating rules to **evolving the capacity for self-recursion itself**.
3. **Overall Attainment Status and Physical Substrate Implications**: Table 10 summarizes which aspects of autonomous self-expansion this study has established and which remain open. Finally, Proposition 1(3) bounds the **supply of fixed-time independent choices** ($b \ge k \log_2 Q$) rather than deterministic sequential complexity: finite-initial-bit deterministic substrates with growing memory can generate unbounded sequences of structures and growing rule descriptions, whereas realizing unbounded fixed-time state-space branching requires open environmental coupling, non-Lipschitz continuum sensitivity, or endogenous physical branching integrated into structural rewriting.

| Research Goal | Status in Present Study |
| --- | --- |
| Sustained non-dissipative internal activity | **Achieved** (exact chord lower bound & active Euler/oscillator frontier) |
| Structure generation under a conserved quadratic budget | **Achieved** ($\|x\|_2^2 = E_0$ preserved to machine precision across births) |
| Structural selection and norm-preserving resource reclamation | **Achieved** (`186` baseline + `2,802` extended rejections reclaimed to $\le 6.66 \times 10^{-16}$) |
| Causal feedback from new variables onto base dynamics $J$ | **Achieved** (stage-uniform chord bound & ICV $J$-removal divergence up to `1.527`) |
| Structural self-rewriting of generative rule $G_t$ | **Achieved** ($G_p \to G_{2p}$ unbounded minimal DFA; bounded `icv_syntactic_G` snapshot causality) |
| Unbounded reachable topological-dimension growth | **Achieved in exact mathematical construction** (Theorem 1: $[0,1]\times\mathbb{T}^k$ and $\mathbb{T}^k$) |
| Unbounded phase-information maintenance under finite precision/noise | **Unachieved** (cumulative shear transport crosses $\pi/4$ at finite stage; `Experiment A3`) |
| Experience-driven improvement of future generative capability | **Unachieved** (no statistically supported gain over frozen/random controls; `S2, A1, A2`) |
| Endogenous creation of unbounded potential from strictly finite rules | **Unachieved** (Theorem 1 actualizes potential built into $S$ and $s_0$) |
| Emergence of subjectivity or free will | **Unverified / outside mathematical scope** |

---

## Reproducibility

All source modules (`src/`, `src/astra_model/`, `src/revision_experiments/`), all **42 unit and invariant tests** (`tests/test_icv_invariants.py`, `tests/test_astra_section6.py`, `tests/test_revision_experiments.py` — independently re-executed and passing in `7.20s`), independent primary-JSON re-verifier (`python -m src.revision_experiments.verify`, re-aggregating all `3,200` trials, `298` chart trajectories, `32` relational branches, `320` endurance paths, and `30` source digests), audit reports (`docs/`), and SHA-256 verified primary JSON records (`results/icv_5way_final/icv_falsification_results.json`: `43b6a45a...`; `results/astra_section6/astra_section6_results.json`: `155e47f2...`; `results/revision_experiments/revision_experiments_results.json`: `910e0b84...`; manifest `results/revision_experiments/SHA256SUMS`) are archived in the repository.

## References

- Adams, A. M., Zenil, H., Davies, P. C. W., & Walker, S. I. (2017a). Formal definitions of unbounded evolution and innovation reveal universal mechanisms for open-ended evolution in dynamical systems. *Scientific Reports*, 7, 997.
- Adams, A. M., Berner, A., Davies, P. C. W., & Walker, S. I. (2017b). Physical universality, state-dependent dynamical laws and open-ended novelty. *Entropy*, 19(9), 461.
- Banzhaf, W., Baumgaertner, B., Beslon, G., Doursat, R., Foster, J. A., McMullin, B., de Melo, V. V., Miconi, T., Spector, L., Stepney, S., & White, R. (2016). Defining and simulating open-ended novelty: requirements, guidelines, and challenges. *Theory in Biosciences*, 135(3), 131–161.
- Benettin, G., Galgani, L., Giorgilli, A., & Strelcyn, J.-M. (1980). Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. *Meccanica*, 15, 9–30.
- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016a). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *Proceedings of the National Academy of Sciences*, 113(15), 3932–3937.
- Brunton, S. L., Brunton, B. W., Proctor, J. L., & Kutz, J. N. (2016b). Koopman invariant subspaces and finite linear representations of nonlinear dynamical systems for control. *PLOS ONE*, 11(2), e0150171.
- Ceruti, G., Kusch, J., & Lubich, C. (2022). A rank-adaptive robust integrator for dynamical low-rank approximation. *BIT Numerical Mathematics*, 62, 1149–1174.
- Christen, P. (2024). System metamodeling of open-ended evolution implemented with self-modifying code. *Complex Systems*, 32(4), 353–380.
- Farajtabar, M., Azizan, N., Mott, A., & Li, A. (2020). Orthogonal gradient descent for continual learning. *Proceedings of AISTATS*, 3762–3773.
- Hairer, E., & Vilmart, G. (2006). Preprocessed discrete Moser–Veselov algorithm for the rigid body. *Journal of Physics A: Mathematical and General*, 39(42), 13225–13235.
- Hernández-Orozco, S., Hernández-Quiroz, F., & Zenil, H. (2018). Undecidability and irreducibility conditions for open-ended evolution and emergence. *Artificial Life*, 24(1), 56–70.
- Hochman, M. (2012). *Notes on Ergodic Theory*. Lecture notes, Hebrew University of Jerusalem.
- Koch, O., & Lubich, C. (2007). Dynamical low-rank approximation. *SIAM Journal on Matrix Analysis and Applications*, 29(2), 434–454.
- Koopman, B. O. (1931). Hamiltonian systems and transformation in Hilbert space. *Proceedings of the National Academy of Sciences*, 17(5), 315–318.
- Koza, J. R. (1995). Evolving the architecture of a multi-part program in genetic programming using architecture-altering operations. *Proceedings of IJCAI-95*, 795–803.
- Langan, C. M. (2002). The Cognitive-Theoretic Model of the Universe: A new kind of reality theory. *Progress in Complexity, Information, and Design*, 1(2–3), 1–55.
- Laskar, J. (2003). Frequency map analysis and quasiperiodic decompositions. *arXiv:math/0305364*.
- Rissanen, J. (1978). Modeling by shortest data description. *Automatica*, 14(5), 465–471.
- Slock, D. T. M. (1993). On the convergence behavior of the LMS and the normalized LMS algorithms. *IEEE Transactions on Signal Processing*, 41(9), 2811–2825.
- Stepney, S. (2012). Programming unconventional computers: Dynamics, development, self-reference. *Entropy*, 14(10), 1939–1952.
- Takens, F. (1981). Detecting strange attractors in turbulence. *Lecture Notes in Mathematics*, 898, 366–381.
- Taylor, T. (2019). Evolutionary innovations and where to find them: Routes to open-ended evolution in natural and artificial systems. *Artificial Life*, 25(2), 207–224.
- Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.
- Zeng, G., Chen, Y., Cui, B., & Yu, S. (2019). Continual learning of context-dependent processing in neural networks. *Nature Machine Intelligence*, 1(8), 364–372.
