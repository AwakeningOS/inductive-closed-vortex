# Open-Ended Structural Unfolding in Closed Energy-Conserving Systems: Impossibility Boundaries, Exact Reachable-Dimension Growth, and Inductive Skew-Symmetric Dynamics

## Abstract

Can a strictly closed dynamical system—receiving no external inputs, supervisory signals, or energy injections—continually expand its effective state space, modify its own governing equations, and revise its rules for generating new structure? Naive closed constructions fail through one of six mechanisms: dissipative decay to equilibrium, Poincaré recurrence in a compact fixed-dimensional space, Goodhart-like collapse in which prediction error is minimized by draining energy out of active degrees of freedom ("polar-sink collapse"), dependent observable lifting that adds coordinates without increasing intrinsic dimension (Koopman or Carleman graphs), amplitude dilution across infinitely many modes under finite energy, or unselective memorization that appends coordinates proportional to elapsed time ("time-tape" growth).

We address this problem in two complementary parts. First, we establish sharp impossibility boundaries for closed unfolding. Under deterministic, piecewise locally Lipschitz evolution from an $m$-dimensional initial manifold, the Hausdorff dimension of the reachable set cannot exceed $m$, and any finite-precision deterministic state obeys a strict Kolmogorov and $k \log_2 Q$-bit ceiling on independent phase creation. Moreover, monotone dimension growth is incompatible with any global invariant probability measure, and finite total energy $\sum_j |x_j(t)|^2 = E_0$ simultaneously bounds the number of modes above amplitude $\varepsilon$ by $E_0/\varepsilon^2$ and forces the worst-case revisit interval across $d$ active modes to grow at least linearly ($L \ge d\varepsilon^2/E_0$). Within the complement of these No-Go theorems, we construct an exact discrete-time closed system with conserved energy $\|x\|^2 = 3$ that achieves a reachable-set homeomorphism $R_{t_k} \cong [0, 1] \times \mathbb{T}^k$ ($\dim_{\mathrm{top}} = k + 1$) either deterministically—by unpacking a continuum scalar $s_0 \in [0, 1]$ through a non-Lipschitz ternary Cantor surjection—or relationally from a single point via endogenous nondeterministic branching, while rewriting its own cyclic selection automaton $G_p \to G_{2p}$ to produce unbounded Myhill–Nerode state growth and physically distinct winding numbers. Exact arithmetic and floating-point audits confirm all $8^3 = 512$ collision-free phase configurations, quantify finite-bit rounding collapse, verify winding numbers $4$ versus $1$ at identical dimension, and show zero spurious dimension births on a strongly chaotic hyperbolic torus automorphism ($\lambda = \log\frac{3+\sqrt{5}}{2} \approx 0.9624$).

Second, we investigate whether a smooth, autonomous skew-symmetric differential flow $\dot{x} = J_k(x)x$ can discover new degrees of freedom online solely from its own velocity self-prediction residuals, without prescribed nonlinear feature maps, while protecting an existing invariant core subspace $C_0$ to machine precision. Using converged midpoint Cayley integration, orthogonal-complement projection $P_k^\perp = I - U_k U_k^\top$, shock-free operator consolidation, and lossless orthogonal energy reclamation upon Minimum Description Length (MDL) pruning, we compare five controlled architectures across five seeds (25 runs, 15,360 evolutionary steps plus up to 48,000 frozen-flow audit steps). Across all 25 runs, squared-norm drift never exceeds $6.62 \times 10^{-14}$, and protected-core trajectory and predictor errors stay below $7.11 \times 10^{-15}$. Quadratic Koopman observable lifts expand to dimension 25 with at most $1.09 \times 10^{-8}$ held-out unexplained variance and zero dynamical effect, whereas retained autonomous oscillator pairs exhibit genuine phase independence, causal backreaction on the base generator up to Euclidean divergence $1.527$, lossless energy reclamation across 186 rejected trials, and finite-time emergence of positive exponential separation and persistent non-harmonic spectral lines out of an integrable Euler-top birth frontier. At the fourth level, however, 20-trial score-function adaptation of a continuous proposal policy (`6/100` retained, mean fitness $-0.247$) does not outperform the frozen baseline distribution (`8/100`, $-0.183$), isolating the structural gap between finite-horizon parametric tuning and discrete syntactic rule rewriting.

---

## 1. Introduction

Open-ended evolution in physical and computational systems is usually modeled as a consequence of open boundaries: a system absorbs free energy and novel information from an external environment, updates its internal parameters, and discards entropy outward. When the system boundary is closed—whether in cosmological models of a self-contained universe with no exterior or in autonomous computational substrates isolated from external data streams—sustaining genuine structural novelty becomes far more restrictive.

To pose the question mathematically, consider a closed system whose complete state $Z = (x, d, J, G, h)$ comprises a continuous state vector $x$ in an active space of dimension $d$, a dynamical generator $J$ governing state motion, an internal generative-and-selective rule $G$ governing when new coordinates are spawned or pruned and how they couple to existing coordinates, and any discrete internal readout pointer $h$. A system exhibits four-level self-updating when trajectories evolve under $J$, unresolved internal dynamics trigger expansions or contractions of $d$, newly materialized coordinates feed back into $J$ to alter future motion, and $G$ itself changes so that identical structural states later induce measurably different couplings.

Achieving such four-level dynamics in a closed setting requires simultaneously avoiding six distinct failure modes:

1. **Dissipative equilibration**: trajectories contract onto fixed points, exhausting motion.
2. **Compact fixed-dimensional recurrence**: energy conservation on a fixed sphere $S^{d-1}$ confines motion to a compact manifold where finite-dimensional linear self-models saturate.
3. **Polar-sink ("dark-room") collapse**: if coordinate creation is driven by minimizing internal prediction error without bounding energy transfer, a conservative portal can drain kinetic energy out of the base space into a newly added coordinate where the base dynamics vanish, eliminating prediction error by extinguishing the phenomenon itself.
4. **Dependent observable lifting (Koopman/Carleman trap)**: appending smooth functions $y = \phi(z)$ of existing coordinates $z$ increases ambient vector length while leaving the reachable manifold homeomorphic to the original base space.
5. **Energy dilution**: under a conserved Euclidean norm $\|x\|_2^2 = E_0$, simultaneous uniform excitation of $d \to \infty$ orthogonal axes drives per-axis root-mean-square amplitude below $\sqrt{E_0 / d} \to 0$.
6. **Time-tape memorization**: lowering expansion thresholds indiscriminately converts transient fluctuations or chaotic trajectories into linear dimension growth $d \propto t$ without structural compression.

### 1.1 Relation to Prior Work

Individual building blocks of our framework connect to established lines of research across dynamical systems, numerical analysis, and continual learning, yet none of those lines resolves all six failure modes in a closed setting:

- **Observable linearization**: Koopman operator theory (Koopman, 1931; Brunton et al., 2016b) and Carleman linearization lift nonlinear finite-dimensional dynamics into higher- or infinite-dimensional spaces of observables. Because those added coordinates remain deterministic functions of the underlying state $z$, they do not add independent phases or alter the base vector field.
- **Sparse equation discovery**: SINDy (Brunton et al., 2016a) identifies parsimonious nonlinear governing equations from trajectories using predefined candidate libraries and external regression, rather than evolving the phase space and vector field endogenously under norm conservation.
- **Orthogonal subspace protection**: Orthogonal Weight Modification (OWM; Zeng et al., 2019) and Orthogonal Gradient Descent (OGD; Farajtabar et al., 2020) protect previously learned mappings by projecting parameter updates onto the orthogonal complement of past input subspaces. Here we combine exact orthogonal-complement projection with inductive dimension expansion, shock-free rank-1 operator transfer, and energy-reclaiming dimension pruning.
- **Geometric integration and low-rank dynamics**: Dynamical low-rank approximation (Koch & Lubich, 2007) adapts subspace rank to residual flow, while Cayley-transform integrators preserve quadratic invariants of skew-symmetric and rigid-body flows in discrete time (Hairer & Vilmart, 2006).
- **Description-length selection and self-configuring formalisms**: Minimum Description Length (MDL; Rissanen, 1978) penalizes model dimension unless predictive compression exceeds structural cost. At a foundational level, Langan (2002) proposed the Cognitive-Theoretic Model of the Universe (CTMU), conceptualizing reality as a closed, self-configuring, self-processing language (SCSPL) that expands endogenously without external input. Translating that philosophical premise into falsifiable mathematics immediately exposes a sharp tension with classical determinism and finite information—a tension we resolve by proving exact No-Go theorems alongside constructive realizations.

### 1.2 Summary of Contributions

1. **Sharp No-Go theorems for closed unfolding (Section 2)**: We distinguish branching dimension, reachable-fiber dimension, and observable causal impact, proving that finite-bit deterministic closed systems cannot generate infinitely many independent degrees of freedom, that piecewise locally Lipschitz maps cannot raise Hausdorff dimension, that monotone dimension growth precludes global invariant probability measures, and that conserved energy enforces $L \ge d\varepsilon^2 / E_0$ revisit times.
2. **Exact discrete-continuous constructive model and computational falsification (Section 3)**: We construct a closed, norm-conserving model ($\|x\|^2 = 3$) combining spotlight energy allocation, reversible torus shear, rank-deficiency structural detection, double-cover automaton rewriting $G_p \to G_{2p}$, and either a ternary Cantor surjection or relational branching. Computational audits verify $512/512$ collision-free independent phase states, exact finite-bit rounding collapse, causal winding numbers $4$ versus $1$, and exact halting on chaotic finite rings.
3. **Polar-sink diagnosis and the Inductive Closed Vortex (ICV) continuous engine (Sections 4–5)**: We demonstrate numerically how naive skew-symmetric residual portals trigger polar-sink collapse ($97.7\%$ energy drained into a single idle coordinate), and we build an autonomous midpoint-Cayley skew-symmetric engine with residual-covariance proposals, MDL pruning, and exact core protection. A 25-run, 5-condition audit confirms machine-precision invariants ($\le 6.62 \times 10^{-14}$ norm drift, $\le 7.11 \times 10^{-15}$ core error), separates autonomous phase pairs from exact Koopman lifts ($\le 1.09 \times 10^{-8}$ unexplained variance), demonstrates finite-time chaotic and multi-frequency emergence from an integrable Euler top, and documents a negative result on short-horizon continuous grammar adaptation.

---

## 2. Impossibility Boundaries for Closed Unfolding

Let $Z = (x, d, J, G, h)$ denote the complete state of a closed autonomous system with update law $Z^+ = F(Z)$, admissible initial set $A$, and time-$t$ reachable set $R_t = F^t(A)$. At any expansion event, let $\pi$ denote the projection that forgets newly appended coordinates. Whether "new degrees of freedom" have emerged depends on three distinct mathematical criteria:

| Criterion | Mathematical Definition |
| --- | --- |
| **Post-state branching** | Dimension of the set of admissible successors from a single fixed complete predecessor $Z$ |
| **Reachable-fiber dimension** | Topological or Hausdorff dimension of $R_t \cap \pi^{-1}(z)$ when current base variables $z$ are held fixed |
| **Physical observability** | Whether two states in the same fiber $R_t \cap \pi^{-1}(z)$ produce a bounded-below difference in future base observables |

Under any continuous feature map $z \mapsto (z, \phi_1(z), \dots, \phi_m(z))$, projection $\pi$ is a continuous inverse on the image; the reachable graph remains homeomorphic to the domain regardless of polynomial degree or covariance matrix rank (for instance, $(\cos\theta, \sin\theta)$ spans rank 2 in $\mathbb{R}^2$ while remaining a one-dimensional manifold).

### Proposition 1 (Determinism, Regularity, and Finite Precision)

1. Under deterministic evolution $Z^+ = F(Z)$, the successor set $\{F(Z)\}$ of any fixed complete state $Z$ has dimension zero, independent of energy, computability, or continuous versus discrete time.
2. If $A$ lies in an $m$-dimensional smooth manifold and each finite-time map $F^t$ is locally Lipschitz on countably many pieces, then
   $$\dim_{\mathrm{H}} R_t \le m.$$
   *Proof.* A map with Lipschitz constant $L$ sends cover elements of diameter $r$ to sets of diameter at most $L r$, so Hausdorff dimension cannot increase on any piece; countable stability of Hausdorff dimension preserves the upper bound $\dim_{\mathrm{H}} R_t \le m$. Smooth complete ODEs on finite-dimensional manifolds further induce diffeomorphisms that preserve topological dimension. $\square$
3. Under computable deterministic dynamics $F$ from a finite-bit initial description $Z_0$, prefix Kolmogorov complexity satisfies
   $$K(Z_t) \le K(Z_0) + K(F) + K(t) + O(1).$$
   In particular, distinguishing $Q^k$ independent quantized phase configurations across $k$ newly created coordinates requires at least $k \log_2 Q$ bits of discriminative precision in $Z_0$. Rounding $Z_0$ to any fixed bit width imposes a hard ceiling on independent coordinate creation.

*Remark (The Continuum Non-Lipschitz Loophole).* Continuity alone does not preserve dimension: Peano- and Cantor-type surjections map $[0, 1]$ continuously onto $[0, 1]^2$. However, if the old scalar $s$ were retained alongside a continuous readout, the joint image would remain a one-dimensional graph. Achieving $\dim_{\mathrm{top}} R_{t_k} = k + 1$ deterministically from $[0, 1]$ therefore requires **destructively overwriting** $s \mapsto s^+$ via a non-locally-Lipschitz continuous surjection $(s^+, v) = P(s)$ backed by infinite initial precision—or relaxing determinism in favor of an endogenous branching relation.

### Proposition 2 (Incompatibility with Invariant Probability Measures)

Suppose an integer-valued dimension coordinate satisfies $d(F(Z)) \ge d(Z)$ everywhere under a $F$-invariant probability measure $\mu$. Taking the bounded strictly increasing function $b(d) = 1 - 2^{-d}$ yields
$$\int \big[b(d(F(Z))) - b(d(Z))\big]\, d\mu(Z) = 0.$$
Because the integrand is non-negative everywhere, $d(F(Z)) = d(Z)$ holds $\mu$-almost everywhere. Consequently, unbounded monotone dimension growth along typical trajectories cannot coexist with a global stationary probability distribution, although each finite-dimensional stage may itself remain compact.

### Proposition 3 (Finite-Energy Dilution and Revisit-Time Lower Bound)

Let orthogonal modes satisfy $\sum_{j=1}^d |x_j(t)|^2 = E_0$. For any threshold $\varepsilon > 0$:

1. **Simultaneous excitation bound**:
   $$\#\{j : |x_j(t)| \ge \varepsilon\} \le \frac{E_0}{\varepsilon^2}, \qquad \left(\frac{1}{d}\sum_{j=1}^d |x_j(t)|^2\right)^{1/2} \le \sqrt{\frac{E_0}{d}}.$$
   Requiring all $d \to \infty$ modes to maintain uniformly positive simultaneous root-mean-square amplitude is therefore impossible.
2. **Time-sharing revisit bound**: If every one of $d$ designated modes reaches amplitude $|x_j(s)| \ge \varepsilon$ at least once within a discrete window of $L$ steps, summing the threshold contributions at each mode's active step gives $d\varepsilon^2 \le \sum_{s=t}^{t+L-1} \sum_j |x_j(s)|^2 = L E_0$, hence
   $$L \ge \frac{d\varepsilon^2}{E_0}.$$
   Maintaining bounded readout amplitude under conserved total energy forces the cycle time required to revisit all acquired degrees of freedom to grow at least linearly with $d$.

### Proposition 4 (Internal Rule Evolution under a Fixed Meta-Law)

Embedding all stage configurations into the disjoint union $\mathcal{Z} = \coprod_{d, J, G, h} M_{d, J, G, h}$ allows rewrites of both $J$ and $G$ to be executed by a single fixed autonomous map $F$. While escaping the outer mathematical relation $F$ itself is unobservable, genuine semantic evolution of the internal generator $G$ is falsifiably testable in two ways: (i) unbounded growth in the minimal deterministic automaton state count of $G$, and (ii) distinct physical invariants (such as phase-response winding numbers) when two evolved instances $G_p \neq G_q$ act on identical state dimension $d$.

---

## 3. Exact Constructive Closed Model and Computational Verification

To prove that the intersection of all admissible axioms is non-empty, we construct a closed discrete-time model that satisfies every non-contradictory condition simultaneously and admits exact integer and arbitrary-precision verification.

### 3.1 Architecture of the Constructive Spotlight-Automaton Model

At stage $n \ge 2$, the state comprises a complex base-world oscillator $u \in \mathbb{C}$, an internal continuum reservoir $s \in [0, 1]$, mode phases $\theta_1, \dots, \theta_n \in \mathbb{T} = \mathbb{R}/(2\pi\mathbb{Z})$, and a cyclic spotlight pointer $h \in \{1, \dots, n\}$. For positive constants $C, B, W > 0$, set
$$|u|^2 = C, \qquad b_n = \sqrt{W 2^{-n}}\, e^{i\pi s}, \qquad w_j = W 2^{-j}, \qquad z_j = \sqrt{w_j + B\,\mathbf{1}_{\{j=h\}}}\, e^{i\theta_j},$$
with unspawned coordinates $z_{j > n} = 0$. The total $\ell^2$ norm is conserved identically across all steps and across every dimension birth $n \to n+1$:
$$\|x\|_2^2 = C + W 2^{-n} + \sum_{j=1}^n W 2^{-j} + B = C + W + B = E_0.$$

Here $C$ sustains base-world motion, $B$ is a mobile spotlight quantum raising the currently addressed mode $z_h$ to finite readout energy $w_h + B \ge B$, and $W$ Geometric-series weights store quiescent phases alongside the unborn reservoir $b_n$.

1. **Dynamics $J_n = (\sigma_n, c_1, \dots, c_n)$**: With cyclic shift $\sigma_n = (1\; 2\; \cdots\; n)$ and positive integer couplings $c_j \in \mathbb{Z}_{>0}$, one tick updates
   $$u^+ = u \exp\!\left[i\left(\frac{\pi}{2} + \kappa \cos\theta_h\right)\right] \quad \left(0 < \kappa < \frac{\pi}{4}\right), \qquad \theta_{\sigma_n(h)}^+ = \theta_{\sigma_n(h)} + c_h \theta_h \pmod{2\pi},$$
   and advances $h$. Because $n \ge 2$, the phase map is an invertible torus shear, and base motion satisfies $|u^+ - u| \ge 2\sqrt{C}\sin\big((\pi/2 - \kappa)/2\big) > 0$ at every step.
2. **Structural trigger and anti-tape invariance**: Let $S$ be an internal structural shift operator and $P_n$ the orthogonal projector onto $V_n = \operatorname{span}(e_1, \dots, e_n)$. At the end of each sweep ($h = n$), the system evaluates the closure defect
   $$D_n = \operatorname{rank}\!\big((I - P_n) S P_n\big).$$
   If $D_n = 0$, no coordinate is added; if $D_n > 0$, stage $n \to n+1$ fires. Under the unilateral shift $S e_j = e_{j+1}$, $D_n = 1$ for all $n \ge 2$, yielding $n = \Theta(\sqrt{t})$. Under a finite cyclic ring of length $M$ ($S e_M = e_1$), $D_M = 0$ halts expansion permanently at $n = M$—even when the induced phase map on $\mathbb{T}^M$ is strongly chaotic.
3. **Self-rewriting selection automaton $G_p \to G_{2p}$**: Starting at $n = p = 2$ with $c_1 = c_2 = 1$, $G_p$ is an explicit $p$-state deterministic cyclic automaton reading the unary sweep length $1^n$. Upon expansion:
   $$(c_{n+1}, G^+) = \begin{cases} (p, G_{2p}) & \text{if } p \mid n, \\ (1, G_p) & \text{if } p \nmid n, \end{cases}$$
   where acceptance rewrites $G_p$'s transition table into its $2p$-state double cover. By Myhill–Nerode distinguishability, $\{1^m : p \mid m\}$ requires exactly $p$ minimal states ($p = 2, 4, 8, 16, \dots$). Moreover, placing $G_4$ versus $G_8$ at identical dimension $n = 4$ assigns $c_5 = 4$ versus $c_5 = 1$, producing physically distinct winding numbers $4$ versus $1$ in the response $\theta_5 \mapsto \theta_1^+ - \theta_1$.
4. **Phase birth via Cantor surjection vs. relational branching**: In the deterministic variant, birth applies a continuous surjection $(s^+, v) = P(s)$ constructed by de-interleaving odd and even binary digits on the ternary Cantor set $s = \sum_{m \ge 1} 2\beta_m 3^{-m}$ and interpolating linearly across complementary open gaps, setting $\theta_{n+1} = 2\pi v \bmod 2\pi$. Varying $s_0 \in [0, 1]$ alone yields the exact topological homeomorphism
   $$R_{t_k} \cong [0, 1] \times \mathbb{T}^k, \qquad \dim_{\mathrm{top}} R_{t_k} = k + 1.$$
   In the nondeterministic closed-relation variant, removing $P$ and defining birth as $Z \rightsquigarrow \{(Z_{\mathrm{updated}}, \eta) : \eta \in \mathbb{T}\}$ yields reachable set $\mathbb{T}^k$ from a *single* fixed initial point.

### 3.2 Computational Verification Results

We implemented the model in `src/astra_model/` using exact arbitrary-precision rationals (`Fraction`), exact base-9/ternary Cantor addresses, and IEEE-754 float64 observables ($C = B = W = 1, \kappa = \pi/6$). All 15 unit tests pass in $0.392\text{ s}$. Table 1 summarizes the primary falsification audit (`results/astra_section6/astra_section6_results.json`, SHA-256 `155e47f2...`).

| Test Category | Theoretical Prediction | Measured Result |
| --- | --- | --- |
| **Energy & Base Motion** ($n = 2 \to 20$, 209 ticks) | $\|x\|^2 = 3$, $\|u^+ - u\| \ge 1$, $\|z_h\|^2 \ge 1$ | Max norm² error `1.332e-15`; min chord `1.0`; min active $\|z_h\|^2 = 1.000000954$ |
| **Non-Compactness & Uniform Causal Action** | First-read state separation $\ge 1$; $\Delta u(\theta=0 \text{ vs } \pi) = 1.0$ | Min first-read distance `1.6303`; causal action error `3.33e-16` across $n=2\dots 20$ |
| **Exact Reachable Phases** ($Q = 8, k = 3$ births) | $8^3 = 512$ collision-free vectors from $s_0$ alone | `512 / 512` distinct vectors (`collisions = 0`); 100% history recovery via inverse shear |
| **Finite-Bit No-Go Collapse** ($b = 3, 6, 8, 9$ bits) | Fixed-bit rounding destroys full fiber reachability | Rounded 512 preimages yield only `3, 10, 21, 24` vectors; full $2^b$ grid hits $s_3=0$ fiber `1–2` times |
| **Self-Rewriting Rule $G_p \to G_{2p}$** | Minimal DFA states $2, 4, 8, 16$; winding $4$ vs $1$ at $n=4$ | Myhill–Nerode distinguishable pairs `1, 6, 28, 120` $= \binom{p}{2}$; exact winding `4` vs `1` |
| **Anti-Tape Chaos Control** ($M = 2$ ring, 8,384 ticks) | $0$ births despite cat-map chaos $\lambda = \log\frac{3+\sqrt{5}}{2}$ | `0` births ($n = 2$ forever); measured Lyapunov `0.9624236501192069` (16-digit match) |
| **Finite Rings vs. Unilateral Shift** (8,384 ticks) | Exact stop at $n = M$; shift grows as $n = \Theta(\sqrt{t})$ | $M = 3, 4, 5$ stop at `3, 4, 5`; shift reaches $n = 130$ with log-slope `0.4954` |
| **Nondeterministic Closed Relation** ($k = 1, 2, 3$) | $8, 64, 512$ states from one fixed initial point | `8` (tick 2) $\to$ `64` (tick 5) $\to$ `512` (tick 9), matching deterministic mode set |

---

## 4. Autonomous Continuous Skew-Symmetric Inductive Vortex (ICV)

While the model of Section 3 proves exact reachable-dimension growth via an explicit Cantor surjection and discrete shift defect $D_n$, physical and neural dynamical systems typically evolve under smooth differential flows without pre-built Cantor decoders or algebraic shift matrices. We therefore construct **Inductive Closed Vortex (ICV)** to test how far a smooth, autonomous skew-symmetric system $\dot{x} = J_k(x)x$ can self-expand using only its own trajectory prediction residuals.

### 4.1 Polar-Sink Collapse in Naive Residual Portals

Consider first a minimal warning example in $\mathbb{R}^2 \hookrightarrow \mathbb{R}^3$. Suppose $U_0 = I_2$ protects two base coordinates evolving under linear rotation $J_0 = \begin{bmatrix} 0 & -\omega \\ \omega & 0 \end{bmatrix}$ ($\omega = 1.3$) with unit energy $\|x(0)\|_2^2 = 1$, and suppose an internal model $M_1 = [0, 0, w_3]$ attempts to predict the quadratic interaction $\psi(x) = x_1 x_2$ by opening a skew-symmetric portal
$$J_1(x) = \begin{bmatrix} J_0 & -b(x) \\ b(x)^\top & 0 \end{bmatrix}, \qquad \dot{x} = J_1(x) x, \qquad \dot{w}_3 = \eta \big(x_1 x_2 - w_3 x_3\big) x_3.$$
Under a naive residual-gradient portal $b(x) = \gamma (x_1 x_2 - w_3 x_3) [x_2, x_1]^\top$, the poles $[0, 0, \pm 1]^\top$ satisfy $x_1 = x_2 = 0 \implies b = 0$, forming spurious absorbing equilibria. Integrating 4,000 RK4 steps ($\Delta t = 0.01, \gamma = 2.5, \eta = 0.8$) reduces apparent MSE from $0.1226$ to $8.05 \times 10^{-5}$ while conserving $\|x\|_2^2 = 1$ to $1.74 \times 10^{-9}$—yet inspection of the terminal state reveals $x = [-0.062, 0.138, 0.989]^\top$, $\psi(x) = -0.0085$, and $w_3 = 0.0014$. Rather than learning $w_3$, the system drains $97.7\%$ of the universe's energy into $x_3$ to extinguish $\psi(x_1, x_2) \to 0$.

Replacing the naive portal with a Lie-derivative manifold-locking connection
$$b(x) = \frac{\nabla\phi(x_{1:2})^\top J_0 x_{1:2} - \kappa(x_3 - \phi(x_{1:2}))}{\|x_{1:2}\|_2^2 + x_3 \nabla\phi(x_{1:2})^\top x_{1:2}}\, x_{1:2}, \qquad \phi(x_{1:2}) = \alpha x_1 x_2 \quad (\alpha = 0.25)$$
preserves exact skew-symmetry $J_1^\top = -J_1$, enforces exponential convergence $\dot{\delta} = -\kappa\delta$ onto $\delta = x_3 - \phi(x_{1:2}) \to 0$, keeps base power active ($\overline{\psi^2} = 0.1216$), and drives $w_3 \to 3.999955$ ($1/\alpha = 4.0$) with MSE $1.52 \times 10^{-11}$. However, as established in Proposition 1, slaving $x_3 = \phi(x_{1:2})$ confines trajectories to a two-dimensional Koopman graph with zero independent phase.

### 4.2 Full ICV Formulation: Autonomous Pairs, Core Protection, and Lossless MDL Pruning

To achieve genuine autonomous degrees of freedom without polar-sink collapse or external feature targets $\psi(x)$, ICV pairs each newly spawned subspace as a **two-coordinate autonomous oscillator** $w_i \in \mathbb{R}^2$ with bounded energy taper and explicit backreaction onto $J$:

1. **Birth Space ($d_0 = 2 + 3 = 5$) and Converged Midpoint Cayley Step**:
   Write $x = (c, z, w)$ with $c \in C_0 \cong \mathbb{R}^2$ (a protected reference harmonic oscillator $\omega_{\mathrm{core}} = 1.0$, $\|c\|^2 = 0.25$) and $z \in \mathbb{R}^3$ evolving on the sphere $\|z\|^2 = 0.75$ under a shifted Euler rigid-body flow:
   $$\dot{z} = \nabla H(z) \times z, \qquad H(z) = 1.1\, z^\top \operatorname{diag}(0.75, 1.45, 2.35) z + (0.25, 0.15, 0.35)^\top z.$$
   Because the birth frontier conserves both $H(z)$ and $\|z\|^2$ on $S^2$, every regular connected level set is a closed periodic curve with zero asymptotic Lyapunov exponent (transverse perturbations grow only linearly as $O(t)$ due to period shear $dT/dH \neq 0$). Time advances via the implicit midpoint Cayley map ($m = x_n + \frac{dt}{2} J(m)m$ solved to $2 \times 10^{-15}$ tolerance):
   $$x_{n+1} = \left(I - \frac{dt}{2} J(m)\right)^{-1} \left(I + \frac{dt}{2} J(m)\right) x_n,$$
   which is algebraically orthogonal for every skew-symmetric $J(m)^\top = -J(m)$.

2. **Portal Coupling, Intrinsic Rotation, and $J$-Backreaction**:
   Each spawned pair $w_i = (w_{i1}, w_{i2}) \in \mathbb{R}^2$ couples to older non-core coordinates $x_{<i}$ via skew blocks $\mp B_i$, rotates at modulated intrinsic frequency $\omega_i (1 + 0.25 a_i)$ where $a_i = \tanh(g_i^\top x_{<i})$, and injects skew-symmetric backreaction $w_{i1} S_{i1} + w_{i2} S_{i2}$ into the upper-left generator block:
   $$B_i(x) = a_i \max\!\left(0,\, 1 - \frac{\|w_i\|_2^2}{E_i}\right) B_i^0.$$
   All rows and columns of $B_i^0, g_i, S_{i1}, S_{i2}$ touching $C_0$ are identically zero, guaranteeing exact trajectory invariance on $C_0$.

3. **Orthogonal-Complement Self-Prediction and Consolidation**:
   Without prescribed features $\psi(x)$, an online linear model $\hat{v} = (M_f + W P_k^\perp) x$ ($P_k^\perp = I - U_k U_k^\top$) predicts the system's own discrete secant velocity $(x_{n+1} - x_n)/dt$ on the three base frontier coordinates via ridge-damped Normalized LMS:
   $$W^+ = \big[(1 - \alpha\gamma) W + \alpha e p^\top\big] P_k^\perp, \qquad p = P_k^\perp x, \quad \alpha = \frac{\eta}{1 + \|p\|_2^2} \quad (\eta = 0.85, \gamma = 0.04).$$
   Well-excited directions that improve held-out prediction are consolidated via $M_f \leftarrow M_f + W q q^\top$ and $U_k \leftarrow [U_k, q]$, preserving $M_f + W P_k^\perp$ identically everywhere at transfer.

4. **Held-Out MDL Selection and Lossless Energy Reclamation**:
   When velocity NMSE exceeds $0.015$, a proposal blends the leading singular vectors of the empirical cross-covariance $\operatorname{Cov}(e, P_k^\perp x)$ with exploration under policy $G_t$. Over a 384-step trial window, nested ridge predictors (with and without the new pair) are fit on the first post-transient half and scored on the held-out second half:
   $$F = \frac{1}{2}\log\!\left(\frac{\mathrm{NMSE}_{\mathrm{without}} + 10^{-10}}{\mathrm{NMSE}_{\mathrm{with}} + 10^{-10}}\right) - 2\lambda_{\mathrm{MDL}} \qquad (\lambda_{\mathrm{MDL}} = 0.038).$$
   Survival requires $F > 0$, pair energy $\ge 10^{-4} E_0$, velocity contribution $\ge 1\%$ RMS, and absence of narrowband 1:1 frequency locking to the birth clock. Rejected pairs return their kinetic energy $\|w\|^2$ orthogonally into the unprotected free complement $z_f \mapsto \sqrt{\|z_f\|^2 + \|w\|^2}\, z_f / \|z_f\|$, preserving both $\|x\|_2^2 = E_0$ and $U_k^\top x$ to machine precision before truncating dimension by 2.

---

## 5. Five-Condition Empirical Audit

We compare five controlled architectures across five seeds (`11, 22, 33, 44, 55`, float64, $dt = 0.06$, $15{,}360$ evolutionary steps $= 40$ windows, ceiling $d_{\max} = 25$), followed by $12{,}000$ frozen-structure audit steps and a $48{,}000$-step half-timestep ($dt = 0.03$) extended sensitivity check (`results/icv_5way_final/icv_falsification_results.json`, SHA-256 `43b6a45a...`):

- `fixed_closed`: 5D birth dynamics with online velocity learner, no proposals.
- `koopman_slaved`: Exact energy-preserving quadratic observable lift of the latent birth frontier ($w_i = z^\top Q_i z - \|u\|^2 o_i$); retains all 10 pairs ($d = 25$) with zero independent phase.
- `unpruned_tape`: Autonomous pairs with portals and $J$-backreaction, bypassing MDL pruning ($d = 25$).
- `icv_fixed_G`: Autonomous pairs with held-out MDL pruning and frozen proposal distribution $G_0$.
- `icv_full`: Same as `icv_fixed_G`, updating $G_t$'s weight matrix and bias via bounded score-function reinforcement after each graded trial.

### 5.1 Aggregate Comparison and Machine-Precision Invariants

Table 2 summarizes the 5-seed aggregate outcomes alongside worst-case numerical invariants across all 25 runs.

| Condition | Mean Final $d$ | Retained / Graded | Held-Out $1 - R^2_{\mathrm{poly3}}$ | Mean $D_{\mathrm{PR}}$ | Mean Causal $J$ Div. | Chaos Supported (Primary / Ext.) | Worst Norm² Drift | Worst Core Traj. Err | Worst Prune $\Delta\text{Norm}^2$ |
| --- | ---: | ---: | --- | ---: | ---: | :---: | ---: | ---: | ---: |
| `fixed_closed` | 5.0 | — | — | 1.86 | 0.000 | 0/5 / — | `2.78e-14` | `7.11e-15` | — |
| `koopman_slaved` | 25.0 | 50 / 50 | `1.18e-9 – 1.09e-8` | 1.89 | 0.000 | 0/5 / — | `5.20e-14` | `7.11e-15` | — |
| `unpruned_tape` | 25.0 | 50 / 50 | `1.006 – 1.077` | 18.07 | 0.277 | 3/5 / 5/5 | `5.17e-14` | `7.11e-15` | — |
| `icv_fixed_G` | 8.2 | 8 / 100 | `1.003 – 1.268` | 5.52 | 0.806 | 4/5 / 4/5 | `6.62e-14` | `7.11e-15` | `4.44e-16` |
| `icv_full` | 7.4 | 6 / 100 | `0.079 – 0.982` | 3.72 | 0.914 | 0/5 / 1/5 | `4.26e-14` | `7.11e-15` | `4.44e-16` |

### 5.2 Key Empirical Findings

1. **Koopman Observables vs. Autonomous Dynamical State**: Every `koopman_slaved` run expands to $d = 25$, yet a 20-term degree-3 polynomial of the three base coordinates explains $99.999999\%$ of its held-out variance ($1 - R^2 \le 1.09 \times 10^{-8}$), leaving covariance participation nearly unchanged ($D_{\mathrm{PR}} = 1.89$ vs. $1.86$). Conversely, all 14 final snapshots retaining autonomous pairs (`unpruned_tape`, `icv_fixed_G`, `icv_full`) exhibit substantial non-polynomial variance ($0.079$ to $1.268$) and diverge onto distinct base-frontier trajectories whenever a retained pair's phase is rotated by $0.3\text{ rad}$ at fixed base state and norm.
2. **Causal Modification of $J$ with Exact Core Isolation**: Zeroing out only the explicit mode-to-$J$ feedback blocks alters the $3 \times 3$ base generator and diverges the frontier rollout in all 14 snapshots with surviving pairs (up to $1.527$ Euclidean divergence in `icv_full` seed 22), while leaving the protected birth oscillator $C_0$ invariant within $7.11 \times 10^{-15}$ across all 25 runs.
3. **Emergence of Chaotic and Multi-Frequency Regimes from an Integrable Birth Flow**: On `fixed_closed` and `koopman_slaved`, short-horizon separation rates ($0.0091\text{–}0.0479$) decay to $0.0017$ in the final third with fitted algebraic shear exponents $t^{0.989\text{–}1.006}$ and zero non-harmonic spectral peaks, matching integrable Euler shear. After autonomous expansion, sustained exponential divergence holds across both primary and 48,000-step half-$dt$ horizons in 4/5 `icv_fixed_G` seeds (tail rates $0.136\text{–}0.217$), all 5 `unpruned_tape` seeds on the extended check, and `icv_full` seed 55 ($0.178$ primary, $0.215$ extended). Meanwhile, `icv_full` seeds 33 and 44 remain non-chaotic (extended tail rate $0.0011$) while developing persistent second frontier frequencies ($0.18587$ & $0.25372$ cycles/time in seed 33; $0.24817$ & $0.28721$ in seed 44) incompatible with any single low-order harmonic clock, supporting finite-time quasiperiodicity.
4. **Lossless MDL Selection vs. Unpruned Accumulation**: Across 200 graded trials in the two selecting arms, 186 candidates are rejected and reclaimed with squared-norm jumps $\le 4.44 \times 10^{-16}$ (including 9 candidates that passed predictive error reduction but were caught by the near-1:1 lock screen), whereas `unpruned_tape` incurs worst-window retrospective NMSE spikes up to $28.86$.
5. **Negative Result on Short-Horizon Parametric Grammar Adaptation**: Although `icv_full` displaces its policy parameters by a mean Euclidean norm of $1.004$ and improves mean trial fitness from $-0.259$ (first 10 trials) to $-0.236$ (second 10 trials), its overall retention (`6/100`, mean fitness $-0.247$) trails frozen `icv_fixed_G` (`8/100`, mean fitness $-0.183$). Single-sample score-function updates over 20 noisy trials inside a fixed five-parameter Gaussian template do not outperform stationary exploration.

---

## 6. Discussion and Implications

Taken together, our theoretical and numerical results draw a precise boundary around closed-system self-unfolding:

1. **Where Closed Systems Succeed**: Within finite-precision continuous simulation, levels 1 through 3—energy-conserving motion ($x$), lossless inductive expansion and MDL pruning ($d$), and causal modification of governing laws ($J$) with machine-precision core protection—operate cohesively without external inputs or prescribed feature libraries, generating non-Koopman degrees of freedom and breaking birth integrability.
2. **Why Level-4 Grammar Evolution Diverged Between Part I and Part II**: In the discrete-continuous model of Section 3, rule evolution $G_p \to G_{2p}$ succeeded unequivocally because $G$ was represented as an **explicit self-rewriting syntactic transition table** whose state capacity doubled upon structural resonance. In the smooth ICV engine of Section 5, $G_t$ was restricted to shifting a Gaussian mean inside a fixed five-dimensional hyperparameter box over 20 trials. Genuine open-ended evolution at the fourth level requires compositional or syntactic rule growth rather than low-sample policy-gradient drift within a fixed parametric family.
3. **Implications for Autonomous Intelligence and Physical Substrates**: Proposition 1 proves that any substrate engineered to enforce finite-bit deterministic state transitions—such as idealized digital logic isolated from external inputs—cannot endlessly originate independent degrees of freedom from within. Crossing that ceiling requires at least one of three physical resources: (i) persistent coupling to an open external environment, (ii) non-Lipschitz continuum dynamics drawing on unquantized physical degrees of freedom, or (iii) endogenous nondeterministic branching (such as mid-circuit quantum measurement or physical symmetry-breaking events) integrated directly into irreversible structural rewriting.

---

## Reproducibility

All source code, unit tests (`11/11` ICV invariant tests and `15/15` constructive No-Go/Cantor tests), SHA-256 verified primary JSON logs, and reproduction commands are archived in the accompanying repository (`src/`, `tests/`, `docs/`, and `results/`).

## References

- Benettin, G., Galgani, L., Giorgilli, A., & Strelcyn, J.-M. (1980). Lyapunov characteristic exponents for smooth dynamical systems and for Hamiltonian systems; a method for computing all of them. *Meccanica*, 15, 9–30.
- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016a). Discovering governing equations from data by sparse identification of nonlinear dynamical systems. *Proceedings of the National Academy of Sciences*, 113(15), 3932–3937.
- Brunton, S. L., Brunton, B. W., Proctor, J. L., & Kutz, J. N. (2016b). Koopman invariant subspaces and finite linear representations of nonlinear dynamical systems for control. *PLOS ONE*, 11(2), e0150171.
- Farajtabar, M., Azizan, N., Mott, A., & Li, A. (2020). Orthogonal gradient descent for continual learning. *Proceedings of AISTATS*, 3762–3773.
- Hairer, E., & Vilmart, G. (2006). Preprocessed discrete Moser–Veselov algorithm for the rigid body. *Journal of Physics A: Mathematical and General*, 39(42), 13225–13235.
- Koch, O., & Lubich, C. (2007). Dynamical low-rank approximation. *SIAM Journal on Matrix Analysis and Applications*, 29(2), 434–454.
- Koopman, B. O. (1931). Hamiltonian systems and transformation in Hilbert space. *Proceedings of the National Academy of Sciences*, 17(5), 315–318.
- Langan, C. M. (2002). The Cognitive-Theoretic Model of the Universe: A new kind of reality theory. *Progress in Complexity, Information, and Design*, 1(2–3), 1–55.
- Laskar, J. (2003). Frequency map analysis and quasiperiodic decompositions. *arXiv:math/0305364*.
- Rissanen, J. (1978). Modeling by shortest data description. *Automatica*, 14(5), 465–471.
- Slock, D. T. M. (1993). On the convergence behavior of the LMS and the normalized LMS algorithms. *IEEE Transactions on Signal Processing*, 41(9), 2811–2825.
- Takens, F. (1981). Detecting strange attractors in turbulence. *Lecture Notes in Mathematics*, 898, 366–381.
- Zeng, G., Chen, Y., Cui, B., & Yu, S. (2019). Continual learning of context-dependent processing in neural networks. *Nature Machine Intelligence*, 1(8), 364–372.
