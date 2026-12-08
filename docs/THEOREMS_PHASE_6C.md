# Phase 6C Formal Theoretical Analysis: Theorems 1–3

> **Role in Architecture:** Provides the formal mathematical proofs, exact spectral/Byzantine/behavioral thresholds, and theoretical caveats backing the Phase 6C empirical sweeps (`scripts/benchmark_phase6c.py`) across [`src/routing/frank_wolfe.py`](../src/routing/frank_wolfe.py), [`src/routing/multi_origin_frank_wolfe.py`](../src/routing/multi_origin_frank_wolfe.py), [`src/routing/adversarial_defense.py`](../src/routing/adversarial_defense.py), [`src/simulation/agents.py`](../src/simulation/agents.py), and [`src/simulation/model.py`](../src/simulation/model.py).

---

## 1. Theorem 1 — Multi-Origin Wardrop Equilibrium Existence, Monotonicity Dichotomy & Pairwise Frank-Wolfe Convergence

### 1.1 Problem Formulation (Variational Inequality)

Consider $O \ge 1$ agricultural production origins with supply volumes $V_o > 0$ dispatching to $M \ge 1$ candidate APMC terminal mandis. Let $X \in \mathbb{R}_{\ge 0}^{O \times M}$ denote the origin-destination tonnage matrix on the compact convex Cartesian product of simplices:
$$\mathcal{K} = \prod_{o=1}^{O} \left\{ x_o \in \mathbb{R}_{\ge 0}^M : \sum_{j=1}^M x_{oj} = V_o \right\}.$$

For each destination $j \in \{1,\dots,M\}$, let $b_j \ge 0$ be exogenous rogue-herder background volume, $y_j(X) = b_j + \sum_{o=1}^O X_{oj}$ be total arriving tonnage, $C_j > 0$ be baseline mandi capacity, $P_{0,j} > 0$ be expected pre-congestion baseline price, and $r_j \ge 0$ be the closed-loop crash-risk penalty. Under piecewise-exponential inverse demand with RBI congestion sensitivity $\gamma > 0$:
$$P_j(y_j) = P_{0,j} \exp\!\left(-\gamma \max\!\left(0, \frac{y_j}{C_j} - 1\right)\right).$$

Each corridor $(o, j)$ incurs per-tonne freight cost $\tau_{oj} > 0$, transit spoilage factor $s_{oj} = \mathrm{clip}\!\left(1 - \frac{d_{oj}}{\bar{v}}\delta, 0, 1\right)$ (`compute_spoilage_factor`), and statutory APMC fee $f \in [0, 1)$, giving net retention multiplier $m_{oj} = s_{oj}(1 - f) \in [0, 1]$. The corridor unit cost operator (negative net payoff per tonne) is:
$$F_{oj}(X) = \tau_{oj} + r_j - m_{oj} P_j(y_j(X)).$$

An allocation $X^* \in \mathcal{K}$ is a **Multi-Origin Wardrop User Equilibrium** (no farmer at any origin $o$ can strictly increase net payoff by unilaterally switching destination) if and only if $X^*$ solves the **Variational Inequality (VI)**:
$$\langle F(X^*), X - X^* \rangle = \sum_{o=1}^O \sum_{j=1}^M F_{oj}(X^*)(X_{oj} - X_{oj}^*) \ge 0 \qquad \forall X \in \mathcal{K}.$$

---

### 1.2 Statement of Theorem 1

**Theorem 1 (Existence, Monotonicity Dichotomy & Convergence).**
1. **(Existence):** For arbitrary $O, M \ge 1$, $\gamma > 0$, and heterogeneous spoilage multipliers $m_{oj} \in [0, 1]$, at least one Wardrop equilibrium $X^* \in \mathcal{K}$ solving the VI exists.
2. **(Single-Origin / Uniform-Spoilage Potential & Strict Congested Monotonicity):** If $O = 1$ or $m_{oj} \equiv m_j$ is independent of origin $o$, then $F(X) = -\nabla \Phi(X)$ is the negative gradient of the concave Beckmann potential:
   $$\Phi(X) = \sum_{j=1}^M m_j \int_{0}^{y_j(X)} P_j(w)\,dw - \sum_{o=1}^O \sum_{j=1}^M (\tau_{oj} + r_j) X_{oj}.$$
   Consequently, $F$ is **globally monotone** on $\mathcal{K}$ and **strictly monotone in aggregate congested destination flows** $\{y_j : y_j > C_j\}$, guaranteeing unique equilibrium clearing prices $P_j(y_j^*)$ on all congested terminals. Furthermore, on any congested interior face with $y_j \in (C_j, y_{\max, j}]$ where $y_{\max, j} = b_j + \sum_o V_o$, $-\Phi$ is $\mu$-strongly convex and $L$-smooth in $y$ with constants:
   $$\mu = \min_{j : y_j > C_j} \frac{m_j \gamma P_{0,j}}{C_j}\exp\!\left(-\gamma\left(\frac{y_{\max,j}}{C_j}-1\right)\right) > 0, \qquad L = \max_j \frac{m_j \gamma P_{0,j}}{C_j},$$
   so Pairwise Frank-Wolfe (`compute_wardrop_equilibrium`) achieves linear convergence in duality gap once the active support stabilizes, whereas open-loop $2/(k+2)$ Frank-Wolfe converges at $O(1/k)$.
3. **(Heterogeneous Multi-Origin Asymmetry & Exact Hypomonotonicity Bound):** When $m_{oj}$ varies across origins $o$ ($\delta > 0$, heterogeneous corridor distances $d_{oj}$), potential-function symmetry breaks ($\partial F_{oj}/\partial X_{o'j} \neq \partial F_{o'j}/\partial X_{oj}$), so no Beckmann potential exists and a VI formulation is strictly necessary. Moreover, $F$ is **not globally monotone** in $X$: at any congested terminal $j$ ($y_j > C_j$), letting $\kappa_j = \frac{\gamma}{C_j} P_j(y_j)$, $\bar{m}_j = \frac{1}{O}\sum_{o=1}^O m_{oj}$, and $\mathrm{CV}_j = \sigma(m_{\cdot j}) / \bar{m}_j$, the symmetric part of the $O \times O$ Jacobian block $J_j = \kappa_j \mathbf{m}_{\cdot j}\mathbf{1}_O^\top$ has exact minimum eigenvalue:
   $$\lambda_{\min}\!\left(\frac{J_j + J_j^\top}{2}\right) = \frac{O \kappa_j \bar{m}_j}{2}\left(1 - \sqrt{1 + \mathrm{CV}_j^2}\right) \approx -\frac{O \kappa_j \bar{m}_j}{4}\mathrm{CV}_j^2 \le 0.$$
   Hence $F$ is **$\rho$-hypomonotone** with hypomonotonicity modulus bounded by $\max_j |\lambda_{\min}(\frac{J_j + J_j^\top}{2})| = O(\mathrm{CV}_j^2)$.

---

### 1.3 Proof

1. **Existence:** For each origin $o$, $V_o \Delta_{M-1}$ is nonempty, closed, bounded, and convex in $\mathbb{R}^M$; hence the Cartesian product $\mathcal{K} \subset \mathbb{R}^{O \times M}$ is nonempty, compact, and convex. At the capacity threshold $y_j = C_j$, $\lim_{y_j \to C_j^-} P_j(y_j) = P_{0,j} = \lim_{y_j \to C_j^+} P_j(y_j)$, so $P_j$ is continuous on $[0, \infty)$ and $F$ is continuous on $\mathcal{K}$. By the **Hartman–Stampacchia Theorem** (equivalently Brouwer's fixed-point theorem applied to $\Pi_{\mathcal{K}}(X - F(X))$), the VI admits at least one solution $X^* \in \mathcal{K}$.

2. **Uniform-Spoilage Potential & Strong Concavity:** When $m_{oj} \equiv m_j$, differentiating $\Phi(X)$ with respect to $X_{oj}$ yields:
   $$\frac{\partial \Phi}{\partial X_{oj}} = m_j P_j(y_j(X)) - (\tau_{oj} + r_j) = -F_{oj}(X).$$
   Since $P_j(w)$ is continuous and non-increasing in $w$, its antiderivative $I_j(y_j) = \int_0^{y_j} P_j(w)\,dw$ is concave on $[0, \infty)$ (with $I_j''(y_j) = 0$ for $y_j < C_j$ and $I_j''(y_j) = -\frac{\gamma}{C_j}P_j(y_j) < 0$ for $y_j > C_j$). Thus $-\Phi(X)$ is convex on $\mathcal{K}$ and $\langle F(X') - F(X), X' - X \rangle \ge 0$ globally. On any congested terminal $y_j > C_j$, $I_j''(y_j) \in [-L, -\mu]$ with $\mu > 0$, establishing strict monotonicity of $y_j \mapsto -m_j P_j(y_j)$ and unique congested equilibrium destination totals $y_j^*$. Since $\mathcal{K}$ is a polytope and Pairwise FW only moves mass between active atoms $X_{o,\text{away}}$ and $X_{o,\text{best}}$ (eliminating zig-zagging toward boundary facets), Lacoste-Julien & Jaggi (2015) establish linear convergence in the Frank-Wolfe gap once the active support stabilizes. (Note that on strictly uncongested regions $y_j < C_j$, $P_j'(y_j) = 0$, so strict monotonicity does *not* hold without congestion.)

3. **Heterogeneous Multi-Origin Spectral Bound:** For $y_j > C_j$, differentiating $F_{oj}(X)$ with respect to $X_{o'j'}$ gives:
   $$\frac{\partial F_{oj}}{\partial X_{o'j'}} = \begin{cases} m_{oj} \kappa_j, & j' = j, \\ 0, & j' \neq j, \end{cases}$$
   where $\kappa_j = \frac{\gamma}{C_j}P_j(y_j) > 0$. Across destinations, the full Jacobian is block-diagonal (up to column-major permutation) with $O \times O$ blocks $J_j = \kappa_j \mathbf{m}_{\cdot j} \mathbf{1}_O^\top$. Since $J_j$ has rank 1 whenever $\mathbf{m}_{\cdot j} \neq \mathbf{0}$, its symmetrization $S_j = \frac{1}{2}(J_j + J_j^\top) = \frac{\kappa_j}{2}(\mathbf{m}_{\cdot j}\mathbf{1}_O^\top + \mathbf{1}_O \mathbf{m}_{\cdot j}^\top)$ has image $\mathrm{span}(\mathbf{m}_{\cdot j}, \mathbf{1}_O)$ of dimension at most 2, so $O - 2$ eigenvalues are $0$. On the 2D subspace, the trace and squared Frobenius norm of $S_j$ yield:
   $$\lambda_1 + \lambda_O = \mathrm{tr}(S_j) = \kappa_j \sum_{o=1}^O m_{oj} = O \kappa_j \bar{m}_j,$$
   $$\lambda_1 - \lambda_O = \kappa_j \|\mathbf{m}_{\cdot j}\|_2 \|\mathbf{1}_O\|_2 = \kappa_j \sqrt{O \sum_{o=1}^O m_{oj}^2} = O \kappa_j \bar{m}_j \sqrt{1 + \mathrm{CV}_j^2}.$$
   Subtracting gives $\lambda_O = \lambda_{\min}(S_j) = \frac{O\kappa_j\bar{m}_j}{2}(1 - \sqrt{1 + \mathrm{CV}_j^2}) < 0$ whenever $\mathrm{CV}_j > 0$. Because the Auslender–Fukushima VI merit gap $g_{\mathrm{VI}}(X) = \max_{S \in \mathcal{K}} \langle F(X), X - S \rangle = \sum_o \sum_j F_{oj}(X)(X_{oj} - S_{\mathrm{FW},oj})$ vanishes if and only if $X$ solves the VI, `compute_multi_origin_wardrop_equilibrium` tracks $g_{\mathrm{VI}}(X)$ across outer sweeps and applies Gauss-Seidel origin-block Pairwise Frank-Wolfe updates (holding $X_{-o}$ fixed so each origin's 1D line search reduces to a strictly monotone single-origin potential root, eliminating simultaneous multi-origin step-size coupling oscillations). $\blacksquare$

---

## 2. Theorem 2 — Byzantine Breakdown Point of Two-Pass Spatial Consensus

### 2.1 Setup & Notation

Let $G = (\mathcal{V}, W)$ be the $N$-mandi spatial network with nonnegative weights $W_{ij} \ge 0$ and zero self-weights ($W_{ii} = 0$, enforced in `CartelAnomalyDetector.evaluate_spatial_consensus`). Partition $\mathcal{V}$ into honest mandis $\mathcal{H}$ and colluding cartel mandis $\mathcal{C} = \mathcal{V} \setminus \mathcal{H}$:
- Honest prices lie in $[p_{\min}^H, p_{\max}^H]$ with honest relative spread $\Delta_H = \frac{p_{\max}^H - p_{\min}^H}{p_{\min}^H} \le \tau$ (where $\tau = \text{divergence\_threshold}$, default `0.35`).
- Colluding nodes report upward-spoofed prices $p_c^{\mathrm{spoof}} > (1 + \tau) p_{\max}^H$ for all $c \in \mathcal{C}$.
- For any node $i \in \mathcal{V}$ with positive neighbor weight $W_i^{\mathrm{tot}} = \sum_{j \neq i} W_{ij} > 0$, define its **corrupted neighbor weight fraction**:
  $$\alpha_i = \frac{\sum_{j \in \mathcal{C} \setminus \{i\}} W_{ij}}{\sum_{j \neq i} W_{ij}} \in [0, 1].$$

### 2.2 Statement of Theorem 2

**Theorem 2 (Weighted-Median Breakdown Point & Exact Pass-2 Recovery).**
1. **(Pass-1 Immunity Bound):** For every node $i \in \mathcal{V}$ whose corrupted neighbor weight fraction satisfies $\alpha_i \le 0.5$ (strictly $\alpha_i < 0.5$ under arbitrary tie-breaking; $\alpha_i \le 0.5$ under left-closed `np.searchsorted` cumulative weight indexing), the Pass-1 weighted median $\tilde{p}_i^{(1)}$ satisfies:
   $$p_{\min}^H \le \tilde{p}_i^{(1)} \le p_{\max}^H,$$
   regardless of the adversarial spoofing amplitude $\max_{c \in \mathcal{C}} p_c^{\mathrm{spoof}} \to +\infty$.
2. **(Exact Cartel Isolation & Zero-Contamination Pass-2 Consensus):** Suppose $\alpha_c \le 0.5$ for all cartel nodes $c \in \mathcal{C}$, $\alpha_h < 1$ for all honest nodes $h \in \mathcal{H}$, $\Delta_H \le \tau$, and $\frac{p_c^{\mathrm{spoof}} - p_{\max}^H}{p_{\max}^H} > \tau$ for all $c \in \mathcal{C}$. Then:
   - Pass 1 achieves **100% Recall and 0% False Positive Rate**: $\text{suspect\_mask}[c] = \text{True} \ \forall c \in \mathcal{C}$ and $\text{suspect\_mask}[h] = \text{False} \ \forall h \in \mathcal{H}$.
   - Pass 2 computes the **exact uncorrupted honest spatial weighted mean** at every node $i \in \mathcal{V}$:
     $$\bar{p}_i^{(2)} = \frac{\sum_{j \in \mathcal{H} \setminus \{i\}} W_{ij} p_j}{\sum_{j \in \mathcal{H} \setminus \{i\}} W_{ij}} \in [p_{\min}^H, p_{\max}^H],$$
     and sanitizes every cartel quote to $(1 + 0.15\tau)\bar{p}_c^{(2)}$.
3. **(Sharp Phase Transition Above $0.5$):** Whenever $\alpha_c > 0.5$ at a cartel node $c \in \mathcal{C}$ (for a uniform complete graph of $N$ nodes, this occurs precisely when $|\mathcal{C}| = k > \frac{N + 1}{2}$, i.e., $\frac{k-1}{N-1} > 0.5$), $\tilde{p}_c^{(1)}$ jumps into $[p_{\min}^{\mathrm{spoof}}, p_{\max}^{\mathrm{spoof}}]$, causing $(p_c^{\mathrm{spoof}} - \tilde{p}_c^{(1)}) / \tilde{p}_c^{(1)} \le \tau$ (assuming homogeneous cartel quotes) so $c$ evades Pass-1 flagging and contaminates Pass-2 consensus.

### 2.3 Proof

1. In `_weighted_median(prices, W[i])`, valid neighbors $j \neq i$ are sorted in ascending order of $p_j$. Because $p_h \le p_{\max}^H < (1 + \tau)p_{\max}^H < p_c^{\mathrm{spoof}}$ for every $h \in \mathcal{H}, c \in \mathcal{C}$, all honest neighbors strictly precede all cartel neighbors in the sorted permutation. Let $r_H$ be the index of the last honest neighbor. The cumulative weight at index $r_H$ is:
   $$\mathrm{cum\_w}[r_H] = \sum_{j \in \mathcal{H} \setminus \{i\}} W_{ij} = (1 - \alpha_i) W_i^{\mathrm{tot}}.$$
   The cutoff is $0.5 W_i^{\mathrm{tot}}$. Whenever $\alpha_i \le 0.5$, $(1 - \alpha_i) W_i^{\mathrm{tot}} \ge 0.5 W_i^{\mathrm{tot}}$, so `np.searchsorted(cum_w, cutoff)` (which uses `side='left'`, returning the smallest index with $\mathrm{cum\_w}[r] \ge \mathrm{cutoff}$) returns an index $r^* \le r_H$, guaranteeing $\tilde{p}_i^{(1)} \in [p_{\min}^H, p_{\max}^H]$.

2. For any cartel node $c \in \mathcal{C}$ with $\alpha_c \le 0.5$, part (1) gives $\tilde{p}_c^{(1)} \le p_{\max}^H$, hence:
   $$\frac{p_c^{\mathrm{spoof}} - \tilde{p}_c^{(1)}}{\tilde{p}_c^{(1)}} \ge \frac{p_c^{\mathrm{spoof}} - p_{\max}^H}{p_{\max}^H} > \tau,$$
   so `suspect_mask[c] = True`. Conversely, for any honest node $h \in \mathcal{H}$ with $\alpha_h \le 0.5$, $\tilde{p}_h^{(1)} \ge p_{\min}^H$, so $\frac{p_h - \tilde{p}_h^{(1)}}{\tilde{p}_h^{(1)}} \le \frac{p_{\max}^H - p_{\min}^H}{p_{\min}^H} = \Delta_H \le \tau$; if instead $\alpha_h > 0.5$, then $\tilde{p}_h^{(1)} > p_{\max}^H \ge p_h$, making the divergence negative ($< 0 \le \tau$). In both cases `suspect_mask[h] = False`. Setting `W_clean[:, suspect_mask] = 0.0` removes $\mathcal{C}$ entirely from all rows, leaving strictly $\mathcal{H} \setminus \{i\}$ with positive remaining weight ($\alpha_h < 1$ and $\alpha_c \le 0.5 < 1$), yielding exact honest consensus $\bar{p}_i^{(2)}$.

3. If $\alpha_c > 0.5$, then $\mathrm{cum\_w}[r_H] = (1 - \alpha_c) W_c^{\mathrm{tot}} < 0.5 W_c^{\mathrm{tot}}$, so `np.searchsorted` advances to index $r^* > r_H$, returning a spoofed cartel price $\tilde{p}_c^{(1)} \ge p_{\min}^{\mathrm{spoof}}$. When cartel members coordinate around a common spoof level ($\frac{p_c^{\mathrm{spoof}} - \tilde{p}_c^{(1)}}{\tilde{p}_c^{(1)}} \le \tau$), `suspect_mask[c]` becomes `False`, inducing Byzantine breakdown. On a uniform $N$-node graph, $c$ has $N-1$ neighbors of which $k-1$ are cartel, so $\alpha_c = \frac{k-1}{N-1} > 0.5 \iff k > \frac{N+1}{2}$. $\blacksquare$

---

## 3. Theorem 3 — Behavioral Compliance Stability Under Prospect Theory & Economic Comparative Statics

### 3.1 Prospect-Theoretic Trust Dynamics

Consider a farmer population with initial compliance $\theta_0 \in (\theta_{\min}, \theta_{\max})$ governed by Kahneman–Tversky Prospect Theory loss aversion $\lambda \in [1.0, 3.0]$ and diminishing sensitivity exponent $\beta = 0.88$. On each trading day $t \ge 0$, the forecasting pipeline produces an accurate recommendation with precision probability $q \in (0, 1)$, generating normalized relative net-margin gain $g > 0$ over the local/static reference payoff $\pi_{\mathrm{ref}}$, or triggers a false-alarm misrouting event with probability $1 - q$, generating normalized relative loss $\ell > 0$.

The daily Prospect Theory utility signal is:
$$v(\Delta r_t) = \begin{cases} g^{0.88} & \text{with probability } q, \\ -\lambda \ell^{0.88} & \text{with probability } 1 - q, \end{cases}$$
and population adherence evolves via bounded projected stochastic approximation:
$$\theta_{t+1} = \mathrm{clip}\!\left(\theta_t + \eta \, v(\Delta r_t),\, \theta_{\min},\, \theta_{\max}\right), \qquad \eta > 0.$$

### 3.2 Statement of Theorem 3

**Theorem 3 (Prospect-Theoretic Trust Phase Boundary & Comparative Statics).**
1. **(Critical Precision Threshold $q^*(\lambda)$):** Define the Prospect-Theoretic break-even precision:
   $$q^*(\lambda) = \frac{\lambda (\ell / g)^{0.88}}{1 + \lambda (\ell / g)^{0.88}}.$$
   - **(Regime I — Trust Collapse / Abandonment):** If $q < q^*(\lambda)$, then $\mu_{\mathrm{PT}} = \mathbb{E}[v(\Delta r_t)] < 0$, and the unconstrained trust random walk drifts almost surely to $-\infty$, collapsing $\theta_t$ to the abandonment floor $\theta_{\min}$ in expected hitting time $O((\theta_0 - \theta_{\min}) / (\eta |\mu_{\mathrm{PT}}|))$. Crucially, whenever $q \in \left(\frac{\ell}{g + \ell},\, q^*(\lambda)\right)$, farmers abandon the AI system **even though its expected monetary return $q g - (1 - q)\ell$ is strictly positive**.
   - **(Regime II — Stable High Compliance):** If $q > q^*(\lambda)$, then $\mu_{\mathrm{PT}} > 0$, and compliance converges toward the high-adherence ceiling $\theta_{\max}$, preserving equilibrium PDI suppression.
2. **(RBI Congestion Sensitivity $\gamma$ Comparative Statics):** On the congested equilibrium manifold ($y_j^* > C_j$), increasing $\gamma$ increases the marginal congestion penalty $\frac{\partial F_{oj}}{\partial y_j} = m_{oj}\frac{\gamma}{C_j}P_j(y_j)$, flattening equilibrium clearing price gaps across active destinations (decreasing equilibrium PDI) while lowering aggregate welfare when total supply exceeds aggregate capacity ($V > \sum_j C_j$).
3. **(NABCONS Spoilage $\delta$ Comparative Statics):** Increasing $\delta$ decreases net retention $m_{oj} = (1 - \frac{d_{oj}}{\bar{v}}\delta)(1 - f)$ linearly in corridor distance $d_{oj}$, acting as a multiplicative distance tariff that shifts equilibrium flow away from distant high-price mandis toward nearby terminals and lowers the diesel bifurcation threshold $D^*$.

### 3.3 Proof

1. Taking expectation over the i.i.d. Bernoulli accuracy indicator:
   $$\mu_{\mathrm{PT}}(q, \lambda) = \mathbb{E}[v(\Delta r_t)] = q g^{0.88} - (1 - q)\lambda \ell^{0.88}.$$
   Setting $\mu_{\mathrm{PT}}(q, \lambda) > 0$ yields $q g^{0.88} > (1 - q)\lambda \ell^{0.88} \iff \frac{q}{1 - q} > \lambda (\ell / g)^{0.88} \iff q > q^*(\lambda)$. By the Strong Law of Large Numbers, the unconstrained sum $S_T = \sum_{t=0}^{T-1} \eta v(\Delta r_t)$ satisfies $S_T / T \to \eta \mu_{\mathrm{PT}}$ almost surely. Because the Skorokhod reflection map onto $[\theta_{\min}, \theta_{\max}]$ keeps $\theta_t$ at the lower boundary whenever drift is strictly negative (with exponential tail bound on excursions above $\theta_{\min}$), $q < q^*(\lambda)$ yields abandonment whereas $q > q^*(\lambda)$ yields convergence toward $\theta_{\max}$. When $\lambda > 1$ and $(\ell/g)^{0.88} \ge \ell/g$ (or even for $\ell = g$, where $q^*(\lambda) = \frac{\lambda}{1+\lambda} > 0.5$), the gap $\left(\frac{\ell}{g+\ell}, q^*(\lambda)\right)$ is non-empty—for canonical $\lambda = 2.25$ and symmetric $\ell = g$, $q^*(2.25) = \frac{2.25}{3.25} = 69.23\%$ despite $50\%$ being monetarily break-even.

2. At an interior Wardrop equilibrium across active congested mandis $\mathcal{A}$, every active mandi $j \in \mathcal{A}$ satisfies $m_j P_{0,j} \exp(-\gamma(y_j^*/C_j - 1)) - \tau_j - r_j = \nu^*$. Differentiating with respect to $\gamma$ shows that mandis with higher utilization excess $(y_j^*/C_j - 1)$ suffer faster exponential price erosion, shifting flow to lower-utilization mandis and reducing equilibrium dispersion $\mathrm{PDI} = \sigma(P^*) / \mu(P^*)$. Simultaneously, for fixed $y_j > C_j$, $\partial P_j / \partial \gamma = -(y_j/C_j - 1)P_j < 0$, so aggregate welfare strictly decreases in $\gamma$ under surplus load.

3. Differentiating corridor net payoff $\pi_{oj} = (1 - \frac{d_{oj}}{\bar{v}}\delta)(1 - f) P_j(y_j) - \tau_{oj} - r_j$ with respect to $\delta$ yields $\frac{\partial \pi_{oj}}{\partial \delta} = -\frac{d_{oj}}{\bar{v}}(1 - f) P_j(y_j)$, whose magnitude scales directly with distance $d_{oj}$. Thus distant mandis lose marginal attractiveness faster than local mandis as $\delta$ rises, shifting the indifference condition $\pi_{o,\text{distant}} = \pi_{o,\text{local}}$ to a strictly lower diesel tariff $D^*(\delta)$. $\blacksquare$
