# Methodology Draft: Physics-Constrained, Sensitivity-Guided Hybrid Reasoning–Trust-Region Calibration for Battery Digital Twins

> [!NOTE]
> 本文档与已实现的 [sim_core.py](file:///d:/research/BatteryAgent/.claude/skills/battery-inverse/scripts/sim_core.py)、[physics_ops.py](file:///d:/research/BatteryAgent/.claude/skills/battery-inverse/scripts/physics_ops.py)、[sensitivity_diag.py](file:///d:/research/BatteryAgent/.claude/skills/battery-inverse/scripts/sensitivity_diag.py)、[trust_region_step.py](file:///d:/research/BatteryAgent/.claude/skills/battery-inverse/scripts/trust_region_step.py) 及 [SKILL.md](file:///d:/research/BatteryAgent/.claude/skills/battery-inverse/SKILL.md) 保持 **1:1 符号与公式对齐**，可直接作为能源/电池顶刊（*Nature Communications* / *Joule* / *EES* / *Applied Energy*）的 **Methods** 章节主体草稿。

---

## 1. Notation Summary

| Symbol | Domain / Dimension | Physical & Mathematical Meaning |
|---|---|---|
| $\theta \in \mathbb{R}_+^d$ | $d = 9$ | Microscopic electrochemical & geometric DFN parameter vector |
| $\theta_0 \in \mathbb{R}_+^d$ | $d = 9$ | Literature prior / nominal chemistry parameter vector |
| $z \in \mathbb{R}^d$ | $z_i = \log(\theta_i / \theta_{i,0})$ | Scale-invariant log-ratio parameter vector |
| $\mathcal{C} \subset \mathbb{R}^d$ | $\prod_{i=1}^d [z_{i,\min}, z_{i,\max}]$ | Explicit coordinate-wise physical feasibility box in log-space |
| $\Omega_{\text{DAE}} \subseteq \mathcal{C}$ | Unknown implicit set | DAE solver convergence & physical singularity-free domain |
| $\Pi_{\mathcal{C}}(\cdot)$ | $\mathbb{R}^d \to \mathcal{C}$ | Hard feasibility projection operator |
| $Y^{\text{obs}}, Y^{\text{sim}}(z)$ | $(t, I, V, Q)$ | Observed and simulated macroscopic cycling trajectories |
| $\Phi(Y) \in \mathbb{R}^m$ | $m = 9$ | Disaggregated electrochemical diagnostic feature vector |
| $r(z) \in \mathbb{R}^m$ | $(\Phi(Y^{\text{sim}}) - \Phi(Y^{\text{obs}})) \oslash s_\Phi$ | Scale-normalized electrochemical feature residual vector |
| $\mathcal{L}(z) \in \mathbb{R}_+$ | $\text{MAPE}_Q + \text{MAPE}_I + \text{MAPE}_V$ | Composite trajectory calibration loss |
| $\mathcal{D}_t$ | $\{(z_k, r_k, \mathcal{L}_k, c_k)\}_{k=1}^t$ | Persistent evaluation ledger ($c_k \in \{0,1\}$ solver success) |
| $z_t^{\text{best}}$ | $\arg\min_{k \le t, c_k=1} \mathcal{L}_k$ | Strict feasible incumbent at evaluation $t$ |
| $\hat{J}_t \in \mathbb{R}^{m \times d}$ | Local Jacobian | Gaussian-weighted ridge-regularized empirical Jacobian at $z_t^{\text{best}}$ |
| $F_t \in \mathbb{R}^{d \times d}$ | $\hat{J}_t^\top \hat{J}_t$ | Empirical Fisher Information Matrix (FIM) |
| $S_t \subseteq \{1,\dots,d\}$ | $\|S_t\| \le 3$ | Active physical parameter subspace selected at iteration $t$ |
| $\Delta_t > 0$ | Scalar | Adaptive trust-region radius in log-ratio space |

---

## 2. Problem Formulation: Crash-Aware Inverse Calibration in Log-Ratio Space

Calibrating a physics-based Doyle–Fuller–Newman (DFN) digital twin requires recovering $d$ hidden microscopic parameters $\theta \in \mathbb{R}_+^d$ (particle radii, electrode thicknesses, porosities, Bruggeman tortuosity exponents, and separator thickness) from macroscopic terminal observations $Y^{\text{obs}} = \{t, I(t), V(t), Q(t)\}$ under a specified charge–discharge protocol $p \in \mathcal{P}$.

Prevailing black-box optimization (BBO) and pure LLM-agent formulations treat the simulator as a globally defined oracle over a raw Euclidean box $[\ell, u]$. This overlooks three structural pathologies of DFN inverse problems:

1. **Multi-scale ill-conditioning**: Physical parameters span six orders of magnitude (e.g., particle radius $\sim 10^{-6}\text{ m}$ vs. Bruggeman exponent $\sim 1.5$), and realistic manufacturing or aging deviations act multiplicatively ($\theta_i \in [0.5\theta_{i,0}, 2.0\theta_{i,0}]$).
2. **Implicit DAE crash boundaries**: Certain parameter combinations induce solid-phase concentration depletion, stoichiometry singularities, or Butler–Volmer stiffness, causing the differential-algebraic equation (DAE) solver to diverge and return no trajectory feedback (sparse reward).
3. **Strong parameter coupling and equifinality**: Multiple microscopic combinations produce nearly indistinguishable single-protocol curves, causing unguided single-trajectory LLM updates to drift or even degrade below the prior $\theta_0$.

To address these pathologies directly, we reparameterize the search space into **scale-invariant log-ratio coordinates**:
$$z_i = \log\!\left(\frac{\theta_i}{\theta_{i,0}}\right), \qquad \theta(z) = \theta_0 \odot \exp(z), \quad i = 1,\dots,d.$$
Multiplicative perturbations $[0.5\times, 2.0\times]$ map to symmetric intervals $[-\ln 2, +\ln 2]$, equalizing step geometry across heterogeneous physical units. We formulate calibration as a **doubly constrained inverse problem**:
$$z^\star = \arg\min_{z \in \mathcal{C} \cap \Omega_{\text{DAE}}} \mathcal{L}(z), \qquad \mathcal{C} = \prod_{i=1}^{d} \big[z_{i,\min},\; z_{i,\max}\big],$$
where $\mathcal{C}$ encodes explicit physical admissibility bounds (strictly positive thicknesses and particle radii, $\varepsilon_e \in [0.05, 0.85]$, Bruggeman exponent $\in [1.0, 4.0]$, temperature $\in [273.15, 343.15]\text{ K}$) enforced via exact Euclidean box projection $\Pi_{\mathcal{C}}(z) = \operatorname{clip}(z, z_{\min}, z_{\max})$, and $\Omega_{\text{DAE}} \subseteq \mathcal{C}$ denotes the unknown implicit domain in which the DFN DAE solver converges.

---

## 3. Methodology: Hybrid Reasoning–Trust-Region Architecture

Rather than relying on ungrounded multi-agent dialogue or hand-coded chemistry heuristics, our framework pairs a **single LLM physical reasoner** with **three deterministic mathematical operators** (plus an optional fourth operator for active multi-protocol design).

```mermaid
flowchart LR
    A["LLM Physical Reasoner<br/>Causal Attribution & Subspace S_t"] -->|Select S_t & Mode| B["Operator 3: Trust-Region Refiner<br/>LM / Quadratic Surrogate / Escape / Backtrack"]
    B -->|Projected Candidate z| C["Operator 1: Feasibility Gate & Ledger<br/>Hard Projection Π_C + PyBaMM + No-Harm Incumbent"]
    C -->|Ledger D_t & Residuals r_t| D["Operator 2: Empirical Jacobian & FIM<br/>Weighted Ridge J_hat_t, F_t, Collinearity"]
    D -->|Structured Diagnostic Report| A
    D -.->|Optional Phase 2| E["Operator 4: Active Protocol Selector<br/>D-Optimal log det(F_t + ΔF(p))"]
```

### 3.1 Electrochemical Feature Mapping $\Phi(Y)$ and Normalized Residuals

To bridge the modality gap between raw time-series trajectories and causal physical reasoning, we map any simulated or observed cycle $Y$ into an interpretable $m$-dimensional electrochemical feature vector $\Phi(Y) \in \mathbb{R}^9$:
$$\Phi(Y) = \begin{bmatrix} Q_{\text{dis}} \\ t_{\text{CC}} \\ t_{\text{CV}} \\ t_{\text{dis}} \\ \rho_{\text{CC}} \\ V_{\text{CC}}^{\text{mid}} \\ V_{\text{dis}}^{\text{mid}} \\ \Delta V_{\text{dis}}^{\text{end}} \\ I_{\text{CV}}^{\text{mid}} \end{bmatrix},$$
where:
- $Q_{\text{dis}}$ is the total discharge capacity $[\text{Ah}]$;
- $t_{\text{CC}}, t_{\text{CV}}, t_{\text{dis}}$ are the durations $[\text{s}]$ of the constant-current charge, constant-voltage hold, and constant-current discharge stages;
- $\rho_{\text{CC}} = \frac{t_{\text{CC}}}{t_{\text{CC}} + t_{\text{CV}}}$ is the dimensionless CC charge fraction (a direct indicator of charge polarization and transport limitation);
- $V_{\text{CC}}^{\text{mid}}$ and $V_{\text{dis}}^{\text{mid}}$ are midpoint terminal voltages $[\text{V}]$ during CC charge and discharge (capturing ohmic and kinetic overpotential shifts);
- $\Delta V_{\text{dis}}^{\text{end}} = V_{\text{dis}}(0.85\,t_{\text{dis}}) - V_{\text{dis}}(t_{\text{dis}})$ is the terminal 15% discharge voltage knee drop $[\text{V}]$ (sensitive to solid-phase diffusion / particle radius and electrolyte depletion);
- $I_{\text{CV}}^{\text{mid}}$ is the midpoint current magnitude $[\text{A}]$ during CV hold.

Given scale vector $s_\Phi \in \mathbb{R}_+^m$ (derived solely from observed target magnitudes with safety floors), the normalized feature residual vector is:
$$r(z) = \big(\Phi(Y^{\text{sim}}(z)) - \Phi(Y^{\text{obs}})\big) \oslash s_\Phi \in \mathbb{R}^m.$$
For multi-cycle long-horizon SEI degradation tasks (evaluated over sampled cycle indices $\mathcal{K} = \{1, 49, 99, 149, 199\}$), $\Phi(Y)$ generalizes seamlessly to $\Phi_{\text{deg}}(Y)$, concatenating per-cycle $(Q_{\text{dis}}^{(c)}, t_{\text{CC}}^{(c)}, t_{\text{dis}}^{(c)}, V_{\text{dis}}^{\text{mid},(c)})$ for $c \in \mathcal{K}$ together with global capacity fade $\Delta Q_{\text{fade}} = Q_{\text{dis}}^{(c_1)} - Q_{\text{dis}}^{(c_{|\mathcal{K}|})}$ and retention ratio $Q_{\text{dis}}^{(c_{|\mathcal{K}|})} / Q_{\text{dis}}^{(c_1)}$.

### 3.2 Online Empirical Jacobian $\hat{J}_t$ and Fisher Identifiability Diagnostics

To eliminate brittle, chemistry-specific prompt rules, we estimate the local sensitivity landscape directly from the persistent ledger $\mathcal{D}_t$ of all valid evaluations around the current incumbent $z_t^{\text{best}}$.

For every valid historical point $k \in \mathcal{D}_t^{\text{valid}}$ with $\Delta z_k = z_k - z_t^{\text{best}} \neq 0$ and $\Delta r_k = r_k - r_t^{\text{best}}$, we assign a Gaussian locality weight:
$$w_k = \exp\!\left(-\frac{\|\Delta z_k\|_2^2}{2\sigma_t^2}\right), \qquad \sigma_t = \max\!\Big(0.25,\; \operatorname{median}_k \|\Delta z_k\|_2\Big).$$
The local empirical Jacobian $\hat{J}_t \in \mathbb{R}^{m \times d}$ is obtained in closed form via weighted ridge regression:
$$\hat{J}_t = \arg\min_{J \in \mathbb{R}^{m \times d}} \sum_{k} w_k \big\|\Delta r_k - J \Delta z_k\big\|_2^2 + \lambda \|J\|_F^2 = \Big(\Delta R^\top W \Delta Z\Big)\Big(\Delta Z^\top W \Delta Z + \lambda I_d\Big)^{-1},$$
with $\lambda = 10^{-3}$. From $\hat{J}_t$, we compute four diagnostic quantities that guide both the LLM reasoner and numerical refiner:

1. **Empirical Fisher Information Matrix (FIM) & Identifiability**:
   $$F_t = \hat{J}_t^\top \hat{J}_t, \qquad \kappa(\hat{J}_t) = \frac{\sigma_{\max}(\hat{J}_t)}{\sigma_{\min}(\hat{J}_t)}, \qquad \text{rank}_{\text{eff}}(\hat{J}_t) = \big|\{i : \sigma_i(\hat{J}_t) > \max(10^{-3},\; 0.05\,\sigma_{\max}(\hat{J}_t))\}\big|.$$
2. **Directional Residual Alignment & Direct Warm-up Leverage**:
   $$a_{t,j} = -\hat{J}_{t,:,j}^\top r_t^{\text{best}}, \qquad j = 1,\dots,d.$$
   The sign of $a_{t,j}$ indicates whether increasing or decreasing parameter $j$ reduces the current multi-feature residual, automatically adapting to anode-limited vs. cathode-limited chemistries. Alongside $a_{t,j}$, Operator 2 reports each parameter's best single-coordinate warm-up loss (`warmup_best_mape`) to guard against local equifinality traps when large single-parameter perturbations exist.
3. **Collinearity / Equifinality Detection**:
   Pairs $(i, j)$ satisfying $\left|\frac{\hat{J}_{t,:,i}^\top \hat{J}_{t,:,j}}{\|\hat{J}_{t,:,i}\|_2 \|\hat{J}_{t,:,j}\|_2}\right| \ge 0.88$ are flagged as **confounded pairs**, warning the reasoner that single-protocol trade-offs exist between $\theta_i$ and $\theta_j$.
4. **Regime Classification**:
   Based on recent crash count, post-warmup stagnation count $\tau_t$, and incumbent error $\mathcal{L}(z_t^{\text{best}})$, the diagnostic assigns the optimization state to `CRASH_PRONE`, `STAGNATED`, `HIGH_RESIDUAL`, or `LOCAL_REFINEMENT`.

### 3.3 Subspace Trust-Region Optimization, Crash Backtracking, and Orthogonal Escape

Given an active physical subspace $S_t \subseteq \{1,\dots,d\}$ ($|S_t| \le 3$) selected by the LLM reasoner from $\hat{J}_t$ and $r_t^{\text{best}}$, Operator 3 generates deduplicated, feasibility-projected proposals within trust-region radius $\Delta_t$:

1. **Subspace Levenberg–Marquardt (Damped Gauss–Newton) Step**:
   $$\Delta z_{S_t}^{\text{LM}}(\mu) = -\Big(\hat{J}_{t, S_t}^\top \hat{J}_{t, S_t} + \mu I_{|S_t|}\Big)^{-1} \hat{J}_{t, S_t}^\top r_t^{\text{best}},$$
   followed by Euclidean trust-region clipping and hard box projection:
   $$\tilde{\Delta} z_{S_t} = \min\!\left(1,\, \frac{\Delta_t}{\|\Delta z_{S_t}^{\text{LM}}\|_2}\right) \Delta z_{S_t}^{\text{LM}}, \qquad z^{\text{cand}} = \Pi_{\mathcal{C}}\!\big(z_t^{\text{best}} + E_{S_t}\tilde{\Delta} z_{S_t}\big),$$
   where $E_{S_t} \in \mathbb{R}^{d \times |S_t|}$ embeds the subspace into $\mathbb{R}^d$. Evaluating both an aggressive damping ($\mu = 0.05$) and a conservative damping ($\mu = 0.5$) balances fast descent and stability.

2. **Direct Log-MAPE Local Quadratic Surrogate**:
   Because $\mathcal{L}(z)$ (composite Q/I/V MAPE) can exhibit nonlinear sensitivity near small denominators (e.g., CV tail current), we also fit a local weighted diagonal quadratic model directly to $y(z) = \log(1 + \mathcal{L}(z))$ over $S_t$:
   $$y(z_t^{\text{best}} + E_{S_t}\Delta z_{S_t}) - y(z_t^{\text{best}}) \approx g_{S_t}^\top \Delta z_{S_t} + \frac{1}{2}\Delta z_{S_t}^\top \operatorname{diag}(h_{S_t}) \Delta z_{S_t},$$
   yielding a safeguarded Newton step $\Delta z_{S_t}^{\text{surr}} = -\operatorname{diag}(\max(h_{S_t}, h_{\min}))^{-1} g_{S_t}$ clipped to $\Delta_t$ and projected onto $\mathcal{C}$.

3. **DAE Crash Bisection Backtracking**:
   Whenever a proposal $z_{\text{fail}} \notin \Omega_{\text{DAE}}$ triggers a PyBaMM solver crash, we immediately bisect along the feasible-to-infeasible ray:
   $$z_{\text{bt}}(\alpha) = \Pi_{\mathcal{C}}\!\big(z_t^{\text{best}} + \alpha (z_{\text{fail}} - z_t^{\text{best}})\big), \quad \alpha \in \{0.5, 0.25\},$$
   recovering valid gradient information near $\partial \Omega_{\text{DAE}}$ instead of suffering sparse-reward collapse.

4. **Orthogonal Subspace Escape**:
   When post-warmup stagnation exceeds $\tau_{\max}$, the LLM shifts focus to the complementary subspace $S_t^{\perp}$ or swaps to the confounded partner parameter identified by $F_t$, breaking local minima and equifinality traps.

---

## 4. Formal Algorithm

```text
Algorithm 1: Physics-Constrained Hybrid Reasoning–Trust-Region Calibration
Input:  Prior θ_0, observed curve Y_obs, bounds C, total evaluation budget B (default 100), tolerance ε
Output: Best feasible parameters θ_best = θ(z_best)

// Phase 1: Structured Log-Space Initialization (≤ 2d + 1 evals)
1:  Evaluate z = 0 (baseline); initialize ledger D ← {(0, r_0, L_0, c_0)}, z_best ← 0
2:  for i = 1 to d do
3:      for s ∈ {+1, -1} do
4:          z_cand ← Π_C(s · δ_i · e_i); evaluate via PyBaMM; append to D; update z_best if L < L_best
5:          if solver crashed then evaluate z_half ← Π_C(0.5 · s · δ_i · e_i); append to D; update z_best
6:      end for
7:  end for

// Phase 2 & 3: Adaptive Closed-Loop Hybrid Calibration
8:  while |D| < B and L(z_best) > ε do
9:      Compute (J_hat_t, F_t, a_t, confounded_pairs, regime) ← Diagnose(D, z_best)
10:     LLM Reasoner analyzes r_best, J_hat_t, and confounded_pairs to select active subspace S_t (|S_t| ≤ 3)
11:     if regime == CRASH_PRONE then
12:         Propose backtrack & conservative LM candidates within reduced radius Δ_t
13:     else if regime == STAGNATED then
14:         Propose orthogonal escape candidates on S_t^⊥ and confounded-partner hypotheses
15:     else
16:         Propose LM candidates (μ ∈ {0.05, 0.5}) and local log-MAPE quadratic surrogate candidate on S_t
17:     end if
18:     Evaluate top candidate z_t via PyBaMM with automatic crash bisection backtracking
19:     Append to D; if c_t = 1 and L(z_t) < L(z_best) then z_best ← z_t, write final_params.json
20: end while
21: return θ(z_best)
```

---

## 5. Theoretical Guarantees

### Proposition 1 (Physical Feasibility Invariance)
*For every evaluation $t = 1, \dots, B$ generated by Algorithm 1, the evaluated parameter vector $\theta_t = \theta(z_t)$ strictly satisfies $\theta_t \in \mathcal{C}$.*

**Proof sketch.** Every proposal—whether produced by structured warm-up, LLM log-delta reasoning, trust-region LM, surrogate optimization, or crash backtracking—passes through the deterministic gate $\Pi_{\mathcal{C}}$ inside Operator 1 prior to invoking the DFN simulator. Because $\mathcal{C}$ is a closed hyper-rectangle in log-ratio space with strictly positive lower bounds in physical space, $\Pi_{\mathcal{C}}(z) \in \mathcal{C}$ holds unconditionally, eliminating non-physical proposals (e.g., negative porosity or zero thickness) regardless of LLM stochasticity. $\square$

### Theorem 1 (Strict No-Harm / Monotone Incumbent Guarantee)
*Assume the prior $z_0 = 0 \in \mathcal{C} \cap \Omega_{\text{DAE}}$. Then the returned solution $z_B^{\text{best}}$ of Algorithm 1 satisfies*
$$\mathcal{L}(z_B^{\text{best}}) \le \mathcal{L}(z_{B-1}^{\text{best}}) \le \cdots \le \mathcal{L}(z_0)$$
*with probability 1, independent of LLM hallucination, model capacity, or DAE crash rate.*

**Proof sketch.** Line 1 evaluates $z_0 = 0$ and initializes $z^{\text{best}} = z_0$. At every subsequent step $t$, `final_params.json` and $z_t^{\text{best}}$ are updated by Operator 1 if and only if $c_t = 1$ (valid DAE solution) and $\mathcal{L}(z_t) < \mathcal{L}(z_{t-1}^{\text{best}})$ (with RMSE tie-breaking). Therefore $\{\mathcal{L}(z_t^{\text{best}})\}_{t=0}^B$ is deterministically non-increasing and bounded above by $\mathcal{L}(z_0)$, completely eliminating negative-improvement failure modes observed in pure LLM-agent trajectories. *(Remark: if the nominal prior itself crashes the DAE solver, $z_0 \notin \Omega_{\text{DAE}}$, the same monotone non-worsening guarantee holds from the first feasible warm-up evaluation $z_{t_0} \in \mathcal{C} \cap \Omega_{\text{DAE}}$.)* $\square$

### Theorem 2 (Asymptotic First-Order Stationarity of the Safeguarded Trust-Region Backbone)
*Let $\tilde{\mathcal{L}}(z) = \frac{1}{2}\|r(z)\|_2^2$ (or any smooth surrogate objective with $L$-Lipschitz gradient on an open neighborhood of the compact level set $\{z \in \mathcal{C} \cap \Omega_{\text{DAE}} : \tilde{\mathcal{L}}(z) \le \tilde{\mathcal{L}}(z_0)\}$). Suppose that whenever LLM proposals fail to yield sufficient decrease, the inner trust-region refiner constructs a fully linear local model on the active subspace $S$ (via poised local geometry maintenance) with standard trust-region radius update ($\Delta_{t+1} = \gamma_{\text{dec}} \Delta_t$ on unsuccessful steps with $\Delta_{\min} \to 0$, and $\Delta_{t+1} = \min(\gamma_{\text{inc}}\Delta_t, \Delta_{\max})$ on successful steps). Then as $B \to \infty$,*
$$\liminf_{t \to \infty} \big\| \nabla_{\mathcal{C}, S} \tilde{\mathcal{L}}(z_t^{\text{best}}) \big\|_2 = 0,$$
*where $\nabla_{\mathcal{C}, S}$ denotes the projected gradient onto $\mathcal{C}$ restricted to $S$.*

**Proof sketch.** Because incumbent tracking ensures monotone non-increase of $\tilde{\mathcal{L}}(z_t^{\text{best}})$ and $\tilde{\mathcal{L}}(z) \ge 0$, the incumbent objective converges. On any subsequence where LLM proposals do not produce sufficient decrease, the interleaved trust-region step satisfies the standard Cauchy decrease condition for the fully linear local model; by derivative-free trust-region convergence theory (Conn, Scheinberg & Vicente, 2009), $\Delta_t \to 0$ implies $\liminf_{t \to \infty} \|\nabla_{\mathcal{C}, S}\tilde{\mathcal{L}}(z_t^{\text{best}})\|_2 = 0$. *(Practical finite-budget note: in our $B = 100$ implementation, we reuse historical ledger points via Gaussian-weighted ridge regression with a practical radius floor $\Delta_{\min} = 0.04$ rather than spending evaluations on poised-set geometry maintenance, trading exact asymptotic $\Delta_t \to 0$ for higher finite-budget sample efficiency; Theorem 2 characterizes the convergence of the underlying trust-region backbone when exact poised-set maintenance is enabled.)* $\square$

---

## 6. Extension for Top Energy Journals: Fisher-Driven Active Diagnostic Protocol Design (Phase 2)

Single-protocol calibration is inherently subject to equifinality when $\operatorname{rank}_{\text{eff}}(\hat{J}_t) < d$ or $\kappa(\hat{J}_t) \gg 1$. To achieve **physically identifiable parameter recovery** and **cross-protocol extrapolation** on both PyBaMM and real-world multi-protocol datasets (e.g., Sandia NMC/NCA/LFP, CALCE LCO, Oxford Artemis drive cycles), we extend the framework with **Operator 4 (Active Protocol Selector)**.

Given a candidate experimental protocol pool $\mathcal{P}_{\text{pool}}$ (e.g., 0.2C/1C/2C CC-CV, HPPC pulses, rest relaxation, or dynamic drive cycles) and current empirical Fisher matrix $F_t = \sum_{p \in \mathcal{P}_{\text{obs}}} \hat{J}_t^{(p)\top} \hat{J}_t^{(p)}$, the expected information gain of revealing a new protocol $p \in \mathcal{P}_{\text{pool}} \setminus \mathcal{P}_{\text{obs}}$ is evaluated at $z_t^{\text{best}}$ via **D-optimal experimental design**:
$$p^\star = \arg\max_{p \in \mathcal{P}_{\text{pool}} \setminus \mathcal{P}_{\text{obs}}} \log\det\!\Big(F_t + \hat{J}^{(p)}(z_t^{\text{best}})^\top \hat{J}^{(p)}(z_t^{\text{best}}) + \epsilon I_d\Big), \qquad \epsilon = 10^{-4},$$
where $\hat{J}^{(p)}(z_t^{\text{best}})$ is computed purely in forward simulation around the current incumbent without requiring any new physical experiment prior to selection. Maximizing $\log\det F$ directly shrinks the volume of the parameter confidence ellipsoid $\Sigma_\theta \propto F^{-1}$, systematically breaking confounded pairs identified in Section 3.2 and guaranteeing out-of-distribution generalization to unseen C-rates, dynamic load profiles, and long-horizon SEI degradation.
