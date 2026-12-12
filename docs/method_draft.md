# Methodology Draft: Physics-Constrained, Sensitivity-Guided Hybrid Reasoning–Trust-Region Calibration for Battery Digital Twins

> [!NOTE]
> 本文档与已冻结的隔离插件实现 [sim_core.py](file:///d:/research/BatteryAgent/plugins/battery-inverse/skills/battery-inverse/scripts/sim_core.py)、[physics_ops.py](file:///d:/research/BatteryAgent/plugins/battery-inverse/skills/battery-inverse/scripts/physics_ops.py)、[sensitivity_diag.py](file:///d:/research/BatteryAgent/plugins/battery-inverse/skills/battery-inverse/scripts/sensitivity_diag.py)、[trust_region_step.py](file:///d:/research/BatteryAgent/plugins/battery-inverse/skills/battery-inverse/scripts/trust_region_step.py)、[active_protocol.py](file:///d:/research/BatteryAgent/plugins/battery-inverse/skills/battery-inverse/scripts/active_protocol.py)、[simulate_case.py](file:///d:/research/BatteryAgent/plugins/battery-inverse/skills/battery-inverse/scripts/simulate_case.py) 及 [SKILL.md](file:///d:/research/BatteryAgent/plugins/battery-inverse/skills/battery-inverse/SKILL.md) 保持 **1:1 符号、维度与公式对齐**，可直接作为能源/交叉顶刊（*Nature Communications* / *Joule* / *EES* / *Applied Energy*）的 **Methods** 章节主体草稿。

---

## 1. Notation Summary

| Symbol | Domain / Dimension | Physical & Mathematical Meaning |
|---|---|---|
| $\theta \in \mathbb{R}_+^d$ | $d \in \{6, 9, 10\}$ | Microscopic DFN parameter vector ($d=9$ first-cycle; $d=6$ SEI degradation; $d=10$ real-world with `Electrode width [m]`) |
| $\theta_0 \in \mathbb{R}_+^d$ | $\mathbb{R}_+^d$ | Literature prior / nominal chemistry parameter vector |
| $z \in \mathbb{R}^d$ | $z_i = \log(\theta_i / \theta_{i,0})$ | Scale-invariant log-ratio parameter vector |
| $\mathcal{C} \subset \mathbb{R}^d$ | $\prod_{i=1}^d [z_{i,\min}, z_{i,\max}]$ | Explicit coordinate-wise physical feasibility box in log-space |
| $\Omega_{\text{DAE}} \subseteq \mathcal{C}$ | Unknown implicit set | DAE solver convergence & physical singularity-free domain |
| $\Pi_{\mathcal{C}}(\cdot)$ | $\mathbb{R}^d \to \mathcal{C}$ | Exact Euclidean box feasibility projection operator |
| $Y^{\text{obs}}, Y^{\text{sim}}(z)$ | $(t, I, V, Q)$ | Observed and simulated macroscopic cycling trajectories |
| $\Phi(Y) \in \mathbb{R}^m$ | $m \in \{9, 22\}$ | Disaggregated electrochemical feature vector ($m=9$ single-cycle; $m=4|\mathcal{K}|+2=22$ for 5-cycle SEI degradation) |
| $r(z) \in \mathbb{R}^m$ | $(\Phi(Y^{\text{sim}}) - \Phi(Y^{\text{obs}})) \oslash s_\Phi$ | Scale-normalized electrochemical feature residual vector |
| $\mathcal{L}(z) \in \mathbb{R}_+$ | $\text{MAPE}_Q + \text{MAPE}_I + \text{MAPE}_V$ | Composite trajectory calibration loss (with monotone log-transform $y(z) = \log(1 + \mathcal{L}(z))$) |
| $\mathcal{D}_t$ | $\{(z_k, r_k, \mathcal{L}_k, c_k)\}_{k=1}^t$ | Persistent evaluation ledger ($c_k \in \{0,1\}$ solver success) |
| $z_t^{\text{best}}$ | $\arg\min_{k \le t, c_k=1} \mathcal{L}_k$ | Strict feasible incumbent at evaluation $t$ |
| $\hat{J}_t \in \mathbb{R}^{m \times d}$ | Local Jacobian | Gaussian-weighted ridge-regularized empirical Jacobian at $z_t^{\text{best}}$ |
| $F_t \in \mathbb{R}^{d \times d}$ | $\hat{J}_t^\top \hat{J}_t$ | Local Gauss–Newton Gramian / empirical Fisher Information Matrix (FIM) |
| $S_t \subseteq \{1,\dots,d\}$ | $\|S_t\| \le 3$ | Active physical parameter subspace selected at iteration $t$ |
| $\Delta_t > 0$ | Scalar | Adaptive trust-region radius in log-ratio space |

---

## 2. Problem Formulation: Crash-Aware Inverse Calibration in Log-Ratio Space

Calibrating a physics-based Doyle–Fuller–Newman (DFN) digital twin requires recovering $d$ hidden microscopic parameters $\theta \in \mathbb{R}_+^d$ (particle radii, electrode thicknesses, porosities, Bruggeman tortuosity exponents, separator thickness, and—for degradation or commercial cell tasks—SEI kinetic/transport parameters or electrode width) from macroscopic terminal observations $Y^{\text{obs}} = \{t, I(t), V(t), Q(t)\}$ under a specified charge–discharge protocol $p \in \mathcal{P}$.

Prevailing black-box optimization (BBO) and pure LLM-agent formulations treat the simulator as a globally defined oracle over a raw Euclidean box $[\ell, u]$. This overlooks three structural pathologies of DFN inverse problems:

1. **Multi-scale ill-conditioning**: Physical parameters span orders of magnitude (from SEI solvent diffusivity $\sim 10^{-18}\text{ m}^2\text{s}^{-1}$ and particle radius $\sim 10^{-6}\text{ m}$ to Bruggeman exponents $\sim 1.5$), and realistic manufacturing or aging deviations act multiplicatively ($\theta_i \in [0.5\theta_{i,0}, 2.0\theta_{i,0}]$ or orders of magnitude for SEI kinetics).
2. **Implicit DAE crash boundaries**: Certain parameter combinations induce solid-phase concentration depletion, stoichiometry singularities, or Butler–Volmer stiffness, causing the differential-algebraic equation (DAE) solver to diverge and return no trajectory feedback (sparse reward).
3. **Strong parameter coupling and equifinality**: Multiple microscopic combinations produce nearly indistinguishable single-protocol curves, causing unguided single-trajectory LLM updates to drift or even degrade below the prior $\theta_0$.

To address these pathologies directly, we reparameterize the search space into **scale-invariant log-ratio coordinates**:
$$z_i = \log\!\left(\frac{\theta_i}{\theta_{i,0}}\right), \qquad \theta(z) = \theta_0 \odot \exp(z), \quad i = 1,\dots,d.$$
Multiplicative perturbations $[0.5\times, 2.0\times]$ map to symmetric intervals $[-\ln 2, +\ln 2]$, equalizing step geometry across heterogeneous physical units. We formulate calibration as a **doubly constrained inverse problem**:
$$z^\star = \arg\min_{z \in \mathcal{C} \cap \Omega_{\text{DAE}}} \mathcal{L}(z), \qquad \mathcal{C} = \prod_{i=1}^{d} \big[z_{i,\min},\; z_{i,\max}\big],$$
where $\mathcal{C}$ encodes explicit physical admissibility bounds (strictly positive thicknesses and particle radii, $\varepsilon_e \in [0.05, 0.85]$, Bruggeman exponent $\in [1.0, 4.0]$, electrode width $\in [0.15\theta_0, 8.0\theta_0]$, temperature $\in [273.15, 343.15]\text{ K}$, and bounded SEI kinetic/diffusivity ratios) enforced via exact Euclidean box projection $\Pi_{\mathcal{C}}(z) = \operatorname{clip}(z, z_{\min}, z_{\max})$, and $\Omega_{\text{DAE}} \subseteq \mathcal{C}$ denotes the unknown implicit domain in which the DFN DAE solver converges.

### Trajectory Loss $\mathcal{L}(z)$ and Real-World Noise Handling

Following standard multi-channel trajectory evaluation on PCHIP-resampled 1-second grids (zero-padded to match unequal durations), the composite trajectory calibration loss is
$$\mathcal{L}(z) = \text{MAPE}_Q(z) + \text{MAPE}_I(z) + \text{MAPE}_V(z),$$
averaged over target cycle indices $\mathcal{K}$ ($\mathcal{K} = \{1\}$ for first-cycle and real-world tasks; $\mathcal{K} = \{1, 49, 99, 149, 199\}$ for 200-cycle SEI degradation). For synthetic and SEI benchmarks, $\text{MAPE}_I$ uses the exact upstream non-zero mask ($I^{\text{obs}}(t) \neq 0$). For noisy real-world experimental datasets (CALCE, NASA, Oxford), microamp-level rest/CV-tail current noise and PCHIP step-edge interpolation create spurious denominators $|I^{\text{obs}}(t)| \sim 10^{-4}\text{ A}$ that inflate pointwise current relative error by $>10^4\%$; therefore, on `real_world` tasks only, $\text{MAPE}_I$ is evaluated strictly on the active-current regime
$$|I^{\text{obs}}(t)| \ge 0.05 \max_\tau |I^{\text{obs}}(\tau)|,$$
corresponding to the standard $\text{C}/20$ cutoff threshold, while $\text{RMSE}_I$, $\text{MAPE}_V$, $\text{RMSE}_V$, and $\text{MAPE}_Q$ remain evaluated over the entire trajectory. Both the agent's internal evaluator (`sim_core.py`) and final scorer (`bench_common.py`) share this identical definition.

---

## 3. Methodology: Hybrid Reasoning–Trust-Region Architecture

Rather than relying on ungrounded multi-agent dialogue or hand-coded chemistry heuristics, our framework pairs a **single LLM physical reasoner** with **three deterministic mathematical operators** (plus a fourth operator for active multi-protocol design).

```mermaid
flowchart LR
    A["LLM Physical Reasoner<br/>Causal Attribution & Subspace S_t"] -->|Select S_t & Mode| B["Operator 3: Trust-Region Refiner<br/>Subspace/Full-Dim LM, Log-MAPE Surrogate, Branch Restart, Backtrack"]
    B -->|Projected Candidate z| C["Operator 1: Feasibility Gate & Ledger<br/>Hard Projection Π_C + PyBaMM + No-Harm Incumbent"]
    C -->|Ledger D_t & Residuals r_t| D["Operator 2: Empirical Jacobian & FIM<br/>Weighted Ridge J_hat_t, F_t, Collinearity"]
    D -->|Structured Diagnostic Report| A
    D -.->|Optional Phase 2| E["Operator 4: Active Protocol Selector<br/>D-Optimal log det(F_t + ΔF(p) + εI)"]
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
For multi-cycle long-horizon SEI degradation tasks (evaluated over sampled cycle indices $\mathcal{K} = \{1, 49, 99, 149, 199\}$), $\Phi(Y)$ generalizes seamlessly to $\Phi_{\text{deg}}(Y) \in \mathbb{R}^{22}$, concatenating per-cycle $(Q_{\text{dis}}^{(c)}, t_{\text{CC}}^{(c)}, t_{\text{dis}}^{(c)}, V_{\text{dis}}^{\text{mid},(c)})$ for $c \in \mathcal{K}$ together with global capacity fade $\Delta Q_{\text{fade}} = Q_{\text{dis}}^{(c_1)} - Q_{\text{dis}}^{(c_{|\mathcal{K}|})}$ and retention ratio $Q_{\text{dis}}^{(c_{|\mathcal{K}|})} / Q_{\text{dis}}^{(c_1)}$.

### 3.2 Online Empirical Jacobian $\hat{J}_t$ and Fisher Identifiability Diagnostics

To eliminate brittle, chemistry-specific prompt rules, we estimate the local sensitivity landscape directly from the persistent ledger $\mathcal{D}_t$ of all valid evaluations around the current incumbent $z_t^{\text{best}}$.

For every valid historical point $k \in \mathcal{D}_t^{\text{valid}}$ with $\Delta z_k = z_k - z_t^{\text{best}} \neq 0$ and $\Delta r_k = r_k - r_t^{\text{best}}$, we assign a Gaussian locality weight:
$$w_k = \exp\!\left(-\frac{\|\Delta z_k\|_2^2}{2\sigma_t^2}\right), \qquad \sigma_t = \max\!\Big(0.25,\; \operatorname{median}_k \|\Delta z_k\|_2\Big).$$
The local empirical Jacobian $\hat{J}_t \in \mathbb{R}^{m \times d}$ is obtained in closed form via weighted ridge regression:
$$\hat{J}_t = \arg\min_{J \in \mathbb{R}^{m \times d}} \sum_{k} w_k \big\|\Delta r_k - J \Delta z_k\big\|_2^2 + \lambda \|J\|_F^2 = \Big(\Delta R^\top W \Delta Z\Big)\Big(\Delta Z^\top W \Delta Z + \lambda I_d\Big)^{-1},$$
with $\lambda = 10^{-3}$. Under the unit-variance normalized residual observation model $r^{\text{obs}} = r(z) + \varepsilon$ with $\varepsilon \sim \mathcal{N}(0, I_m)$, the local Gauss–Newton sensitivity Gramian $F_t = \hat{J}_t^\top \hat{J}_t$ coincides with the **local empirical Fisher Information Matrix (FIM)**, and $(F_t + \epsilon I_d)^{-1}$ characterizes the Cramér–Rao parameter covariance up to the residual noise scale. From $\hat{J}_t$ and $F_t$, Operator 2 computes four diagnostic quantities that guide both the LLM reasoner and numerical refiner:

1. **Empirical FIM & Identifiability**:
   $$F_t = \hat{J}_t^\top \hat{J}_t, \qquad \kappa(\hat{J}_t) = \frac{\sigma_{\max}(\hat{J}_t)}{\sigma_{\min}(\hat{J}_t)}, \qquad \text{rank}_{\text{eff}}(\hat{J}_t) = \big|\{i : \sigma_i(\hat{J}_t) > \max(10^{-3},\; 0.05\,\sigma_{\max}(\hat{J}_t))\}\big|, \qquad \log\det(F_t + 10^{-6} I_d).$$
2. **Directional Residual Alignment & Direct Warm-up Leverage**:
   $$a_{t,j} = -\hat{J}_{t,:,j}^\top r_t^{\text{best}}, \qquad j = 1,\dots,d.$$
   The sign of $a_{t,j}$ indicates whether increasing or decreasing parameter $j$ reduces the current multi-feature residual, automatically adapting to anode-limited vs. cathode-limited chemistries. Alongside $a_{t,j}$, Operator 2 reports each parameter's best single-coordinate warm-up loss (`warmup_best_mape`) to guard against local equifinality traps when large single-parameter perturbations exist.
3. **Collinearity / Equifinality Detection**:
   Pairs $(i, j)$ satisfying $\left|\frac{\hat{J}_{t,:,i}^\top \hat{J}_{t,:,j}}{\|\hat{J}_{t,:,i}\|_2 \|\hat{J}_{t,:,j}\|_2}\right| \ge 0.88$ are flagged as **confounded pairs**, warning the reasoner that single-protocol trade-offs exist between $\theta_i$ and $\theta_j$.
4. **Regime Classification**:
   Based on recent crash count, post-warmup stagnation count $\tau_t$ (counting strictly post-baseline/post-warmup evaluations after $z_t^{\text{best}}$), and incumbent error $\mathcal{L}(z_t^{\text{best}})$, the diagnostic assigns the optimization state to `CRASH_PRONE`, `STAGNATED`, `HIGH_RESIDUAL`, or `LOCAL_REFINEMENT`.

### 3.3 Subspace Trust-Region Optimization, Crash Backtracking, and Equifinality Escape

Given an active physical subspace $S_t \subseteq \{1,\dots,d\}$ ($|S_t| \le 3$) selected by the LLM reasoner from $\hat{J}_t$ and $r_t^{\text{best}}$, Operator 3 generates deduplicated, feasibility-projected proposals within trust-region radius $\Delta_t$:

1. **Subspace Levenberg–Marquardt (Physics-Preconditioned Trial Direction)**:
   $$\Delta z_{S_t}^{\text{LM}}(\mu) = -\Big(\hat{J}_{t, S_t}^\top \hat{J}_{t, S_t} + \mu I_{|S_t|}\Big)^{-1} \hat{J}_{t, S_t}^\top r_t^{\text{best}},$$
   followed by Euclidean trust-region clipping and hard box projection:
   $$\tilde{\Delta} z_{S_t} = \min\!\left(1,\, \frac{\Delta_t}{\|\Delta z_{S_t}^{\text{LM}}\|_2}\right) \Delta z_{S_t}^{\text{LM}}, \qquad z^{\text{cand}} = \Pi_{\mathcal{C}}\!\big(z_t^{\text{best}} + E_{S_t}\tilde{\Delta} z_{S_t}\big),$$
   where $E_{S_t} \in \mathbb{R}^{d \times |S_t|}$ embeds the subspace into $\mathbb{R}^d$. Evaluating both an aggressive damping ($\mu = 0.05$) and a conservative damping ($\mu = 0.5$) yields fast physics-preconditioned trial directions.

2. **Direct Log-MAPE Local Quadratic Surrogate**:
   Because $\mathcal{L}(z)$ (composite Q/I/V MAPE) is the actual calibration objective while $\hat{J}_t$ models summary features $\Phi$, Operator 3 also fits a local Gaussian-weighted diagonal quadratic surrogate directly to the strictly monotone log-transformed objective $y(z) = \log(1 + \mathcal{L}(z))$ over $S_t$:
   $$y(z_t^{\text{best}} + E_{S_t}\Delta z_{S_t}) - y(z_t^{\text{best}}) \approx g_{S_t}^\top \Delta z_{S_t} + \frac{1}{2}\Delta z_{S_t}^\top \operatorname{diag}(h_{S_t}) \Delta z_{S_t},$$
   yielding a safeguarded Newton step $\Delta z_{S_t}^{\text{surr}} = -\operatorname{diag}(\max(h_{S_t}, h_{\min}))^{-1} g_{S_t}$ ($h_{\min} = 0.25$) clipped to $\Delta_t$ and projected onto $\mathcal{C}$.

3. **DAE Crash Bisection Backtracking**:
   Whenever a proposal $z_{\text{fail}} \notin \Omega_{\text{DAE}}$ triggers a PyBaMM solver crash, we immediately bisect along the feasible-to-infeasible ray:
   $$z_{\text{bt}}(\alpha) = \Pi_{\mathcal{C}}\!\big(z_t^{\text{best}} + \alpha (z_{\text{fail}} - z_t^{\text{best}})\big), \quad \alpha \in \{0.5, 0.25\},$$
   recovering valid gradient information near $\partial \Omega_{\text{DAE}}$ instead of suffering sparse-reward collapse.

4. **Two-Mechanism Equifinality Escape**:
   When `LOCAL_REFINEMENT` stagnates ($\tau_t \ge 2$) or `regime == STAGNATED` ($\tau_t \ge 5$), Operator 3 escapes compensating local minima via two complementary mechanisms alongside $S_t^{\perp}$ exploration:
   - **Full-Dimensional Damped LM**: updates all $d$ coupled parameters jointly via
     $$\Delta z^{\text{full}} = -\Big(\hat{J}_t^\top \hat{J}_t + \mu_{\text{full}} I_d\Big)^{-1} \hat{J}_t^\top r_t^{\text{best}}, \qquad \mu_{\text{full}} = 1.0, \quad \|\tilde{\Delta} z^{\text{full}}\|_2 \le \min(\Delta_t, 0.22),$$
     unlocking secondary parameters left at defaults by subspace-only steps.
   - **Baseline Orthogonal Branch Restart**: launches an independent hypothesis branch from $z = 0$ along unmoved or confounded-partner parameters using their warm-up descent directions (`warmup_best_direction`), while strict No-Harm incumbent tracking protects $z_t^{\text{best}}$ from intermediate branch regression.

---

## 4. Formal Algorithm

```text
Algorithm 1: Physics-Constrained Hybrid Reasoning–Trust-Region Calibration
Input:  Prior θ_0, observed curve Y_obs, bounds C, total evaluation budget B (default 100), tolerance ε
Output: Best feasible parameters θ_best = θ(z_best)

// Phase 1: Structured Log-Space Initialization (≤ 2d + 1 evals, parallel across workers)
1:  Evaluate z = 0 (baseline); initialize ledger D ← {(0, r_0, L_0, c_0)}, z_best ← 0
2:  for i = 1 to d do  (in parallel)
3:      for s ∈ {+1, -1} do
4:          z_cand ← Π_C(s · δ_i · e_i); evaluate via PyBaMM; append to D; update z_best if c=1 and L < L_best
5:          if solver crashed then evaluate z_half ← Π_C(0.5 · s · δ_i · e_i); append to D; update z_best
6:      end for
7:  end for

// Phase 2 & 3: Adaptive Closed-Loop Hybrid Calibration
8:  while |D| < B and L(z_best) > ε do
9:      Compute (J_hat_t, F_t, a_t, warmup_best, confounded_pairs, regime) ← Diagnose(D, z_best)
10:     LLM Reasoner analyzes r_best, J_hat_t, warmup_best, and confounded_pairs to select active subspace S_t (|S_t| ≤ 3)
11:     if regime == CRASH_PRONE then
12:         Propose backtrack & conservative LM candidates within reduced radius Δ_t
13:     else if regime == STAGNATED then
14:         Propose Full-Dim Damped LM (μ=1.0), Baseline Orthogonal Branch Restart from z=0, and S_t^⊥ escape candidates
15:     else
16:         Propose Subspace LM (μ ∈ {0.05, 0.5}) and local log-MAPE surrogate on S_t (plus Full-Dim LM if τ_t ≥ 2)
17:     end if
18:     Evaluate selected candidate z_t via PyBaMM with automatic crash bisection backtracking
19:     Append to D; if c_t = 1 and L(z_t) < L(z_best) then z_best ← z_t, write final_params.json
20: end while
21: Synchronize final_params.json ← θ(z_best) prior to evaluation
22: return θ(z_best)
```

---

## 5. Theoretical Guarantees

### Proposition 1 (Physical Feasibility Invariance)
*For every evaluation $t = 1, \dots, B$ generated by Algorithm 1, the evaluated parameter vector $\theta_t = \theta(z_t)$ strictly satisfies $\theta_t \in \mathcal{C}$.*

**Proof sketch.** Every proposal—whether produced by structured warm-up, LLM log-delta reasoning, subspace/full-dim LM, surrogate optimization, baseline branch restart, or crash backtracking—passes through the deterministic gate $\Pi_{\mathcal{C}}$ inside Operator 1 prior to invoking the DFN simulator. Because $\mathcal{C}$ is a closed hyper-rectangle in log-ratio space with strictly positive lower bounds in physical space, $\Pi_{\mathcal{C}}(z) \in \mathcal{C}$ holds unconditionally, eliminating non-physical proposals (e.g., negative porosity or zero thickness) regardless of LLM stochasticity. $\square$

### Theorem 1 (Strict No-Harm / Monotone Incumbent Guarantee)
*Assume the prior $z_0 = 0 \in \mathcal{C} \cap \Omega_{\text{DAE}}$. Then the sequence of incumbents $\{z_t^{\text{best}}\}_{t=0}^B$ and final output $z_B^{\text{best}}$ of Algorithm 1 satisfy*
$$\mathcal{L}(z_B^{\text{best}}) \le \mathcal{L}(z_{B-1}^{\text{best}}) \le \cdots \le \mathcal{L}(z_0), \qquad y(z_B^{\text{best}}) \le y(z_{B-1}^{\text{best}}) \le \cdots \le y(z_0)$$
*with probability 1, independent of LLM hallucination, model capacity, or DAE crash rate.*

**Proof sketch.** Line 1 evaluates $z_0 = 0$ and initializes $z^{\text{best}} = z_0$. At every subsequent step $t$, Operator 1 updates $z_t^{\text{best}}$ if and only if $c_t = 1$ (valid DAE solution) and $\mathcal{L}(z_t) < \mathcal{L}(z_{t-1}^{\text{best}})$ (with RMSE tie-breaking), and Line 21 deterministically synchronizes `final_params.json` from $z_B^{\text{best}}$ prior to final evaluation (`sync_best_state_to_final`), preventing manual overrides. Since $y(\cdot) = \log(1 + \cdot)$ is strictly increasing on $[0, \infty)$, both $\{\mathcal{L}(z_t^{\text{best}})\}_{t=0}^B$ and $\{y(z_t^{\text{best}})\}_{t=0}^B$ are deterministically non-increasing and bounded above by their prior values, eliminating negative-improvement failures observed in pure LLM-agent trajectories. *(Remark: if the nominal prior itself crashes the DAE solver, $z_0 \notin \Omega_{\text{DAE}}$, the same monotone non-worsening guarantee holds from the first feasible warm-up evaluation $z_{t_0} \in \mathcal{C} \cap \Omega_{\text{DAE}}$.)* $\square$

### Theorem 2 (Asymptotic First-Order Stationarity of the Safeguarded Scalar Trust-Region Backbone)
*Let $y(z) = \log(1 + \mathcal{L}(z))$ be continuously differentiable with $L$-Lipschitz gradient on an open neighborhood of the compact level set $\{z \in \mathcal{C} \cap \Omega_{\text{DAE}} : y(z) \le y(z_0)\}$. Treat LLM reasoning steps and feature-space LM steps as optional trial directions accepted if and only if $y(z_{\text{cand}}) < y(z_t^{\text{best}})$. Suppose that whenever optional trial directions fail to yield sufficient decrease in $y$, the inner scalar trust-region refiner (Operator 3b) constructs a fully linear local model of $y$ on the active subspace $S$ (via poised local geometry maintenance) with standard trust-region radius update ($\Delta_{t+1} = \gamma_{\text{dec}} \Delta_t$ on unsuccessful steps with $\Delta_{\min} \to 0$, and $\Delta_{t+1} = \min(\gamma_{\text{inc}}\Delta_t, \Delta_{\max})$ on successful steps). Then as $B \to \infty$,*
$$\liminf_{t \to \infty} \big\| \nabla_{\mathcal{C}, S} \, y(z_t^{\text{best}}) \big\|_2 = 0,$$
*where $\nabla_{\mathcal{C}, S}$ denotes the projected gradient onto $\mathcal{C}$ restricted to $S$.*

**Proof sketch.** By Theorem 1, incumbent tracking enforces monotone non-increase of the scalar Lyapunov objective $y(z_t^{\text{best}}) \ge 0$ across both accepted optional trial directions (LLM or feature-space LM steps) and Operator 3b scalar trust-region steps, so $\{y(z_t^{\text{best}})\}$ converges to a finite limit. On any subsequence where optional trial steps do not achieve sufficient decrease, the interleaved Operator 3b step satisfies the standard Cauchy decrease condition on the fully linear local model of the same objective $y$; by derivative-free trust-region convergence theory (Conn, Scheinberg & Vicente, 2009), $\Delta_t \to 0$ implies $\liminf_{t \to \infty} \|\nabla_{\mathcal{C}, S} \, y(z_t^{\text{best}})\|_2 = 0$. *(Practical finite-budget note: in our $B = 100$ implementation, we reuse historical ledger points via Gaussian-weighted ridge regression with a practical radius floor $\Delta_{\min} = 0.04$ rather than spending evaluations on poised-set geometry maintenance, trading exact asymptotic $\Delta_t \to 0$ for higher finite-budget sample efficiency; Theorem 2 characterizes the convergence of the underlying trust-region backbone when exact poised-set maintenance is enabled.)* $\square$

### Theorem 3 (Identifiability Monotonicity, Ellipsoid Shrinkage, and $(1 - 1/e)$ Submodular Guarantee of Active Protocol Selection)
*Fix an incumbent $z^{\text{best}} \in \mathcal{C} \cap \Omega_{\text{DAE}}$, prior empirical FIM $F_0 = F_t \succeq 0$, regularization $\epsilon > 0$, and candidate protocol pool $\mathcal{P}_{\text{cand}} = \mathcal{P}_{\text{pool}} \setminus \mathcal{P}_{\text{obs}}$ with forward sensitivity Jacobians $\hat{J}^{(p)} \in \mathbb{R}^{m \times d}$. Define the D-optimal information gain set function over protocol subsets $\mathcal{S} \subseteq \mathcal{P}_{\text{cand}}$:*
$$g(\mathcal{S}) = \log\det\!\left(F_0 + \epsilon I_d + \sum_{p \in \mathcal{S}} \hat{J}^{(p)\top} \hat{J}^{(p)}\right) - \log\det(F_0 + \epsilon I_d).$$
*Then:*
1. *(Strict Identifiability & Confidence Ellipsoid Shrinkage)* $g(\mathcal{S})$ is monotonically non-decreasing; adding any protocol $p$ with $\hat{J}^{(p)} \neq 0$ strictly increases $g(\mathcal{S})$ and strictly shrinks the volume of the regularized Cramér–Rao confidence ellipsoid $\operatorname{Vol}(\mathcal{E}_{\mathcal{S}}) \propto \det\!\big(F_0 + \epsilon I_d + \sum_{q \in \mathcal{S}} \hat{J}^{(q)\top}\hat{J}^{(q)}\big)^{-1/2}$ by factor $\exp\!\big(-\tfrac{1}{2}\Delta g(p \mid \mathcal{S})\big) < 1$.
2. *(Monotone Submodularity & Greedy Approximation)* $g$ is normalized ($g(\emptyset) = 0$), monotone, and submodular: for all $\mathcal{A} \subseteq \mathcal{B} \subseteq \mathcal{P}_{\text{cand}}$ and $p \notin \mathcal{B}$,
   $$g(\mathcal{A} \cup \{p\}) - g(\mathcal{A}) \ge g(\mathcal{B} \cup \{p\}) - g(\mathcal{B}).$$
   Hence $k$-step greedy selection via Operator 4 achieves $g(\mathcal{S}_k^{\text{greedy}}) \ge (1 - 1/e) \max_{|\mathcal{S}| \le k} g(\mathcal{S})$.

**Proof.** Let $M(\mathcal{S}) = F_0 + \epsilon I_d + \sum_{q \in \mathcal{S}} \hat{J}^{(q)\top} \hat{J}^{(q)} \succ 0$. By the matrix determinant lemma, the marginal gain of adding $p$ is
$$g(\mathcal{S} \cup \{p\}) - g(\mathcal{S}) = \log\det\!\Big(I_m + \hat{J}^{(p)} M(\mathcal{S})^{-1} \hat{J}^{(p)\top}\Big) \ge 0,$$
with strict inequality whenever $\hat{J}^{(p)} \neq 0$, establishing (1). If $\mathcal{A} \subseteq \mathcal{B}$, then $0 \prec M(\mathcal{A}) \preceq M(\mathcal{B})$, so by Loewner monotonicity of matrix inversion $M(\mathcal{A})^{-1} \succeq M(\mathcal{B})^{-1}$, which yields
$$I_m + \hat{J}^{(p)} M(\mathcal{A})^{-1} \hat{J}^{(p)\top} \succeq I_m + \hat{J}^{(p)} M(\mathcal{B})^{-1} \hat{J}^{(p)\top} \succ 0.$$
Since $\log\det(\cdot)$ is strictly increasing on the positive definite cone, $g(\mathcal{A} \cup \{p\}) - g(\mathcal{A}) \ge g(\mathcal{B} \cup \{p\}) - g(\mathcal{B})$, proving submodularity. By the Nemhauser–Wolsey–Fisher theorem (1978), greedy maximization of a normalized monotone submodular set function guarantees at least $(1 - 1/e)$ of the global optimum. $\square$

---

## 6. Extension for Top Energy Journals: Fisher-Driven Active Diagnostic Protocol Design (Operator 4)

Single-protocol calibration is inherently subject to equifinality when $\operatorname{rank}_{\text{eff}}(\hat{J}_t) < d$ or $\kappa(\hat{J}_t) \gg 1$. To achieve **physically identifiable parameter recovery** and **cross-protocol extrapolation** on both PyBaMM and open-source real-world datasets (CALCE LCO, NASA 18650, Oxford Kokam), we extend the framework with **Operator 4 (Active Protocol Selector)**.

Given a candidate experimental protocol pool $\mathcal{P}_{\text{pool}}$ (e.g., 0.2C/0.5C/1C/2C asymmetric CC-CV cycles) and current empirical Fisher matrix $F_t = \sum_{p \in \mathcal{P}_{\text{obs}}} \hat{J}_t^{(p)\top} \hat{J}_t^{(p)}$, the expected information gain of revealing a new protocol $p \in \mathcal{P}_{\text{pool}} \setminus \mathcal{P}_{\text{obs}}$ is evaluated at $z_t^{\text{best}}$ via **D-optimal experimental design**:
$$p^\star = \arg\max_{p \in \mathcal{P}_{\text{pool}} \setminus \mathcal{P}_{\text{obs}}} \log\det\!\Big(F_t + \hat{J}^{(p)}(z_t^{\text{best}})^\top \hat{J}^{(p)}(z_t^{\text{best}}) + \epsilon I_d\Big), \qquad \epsilon = 10^{-4},$$
where each candidate Jacobian $\hat{J}^{(p)}(z_t^{\text{best}})$ is estimated purely *in silico* via forward one-sided finite differences in log-space ($\delta_j \le 0.15$, requiring only $d + 1$ forward DFN evaluations per candidate protocol and **zero additional physical cell experiments** prior to selection). By Theorem 3, maximizing $\log\det F$ greedily shrinks the parameter confidence ellipsoid $\operatorname{Vol}(\mathcal{E}) \propto \det(F + \epsilon I_d)^{-1/2}$ with $(1-1/e)$ optimality, systematically breaking confounded pairs identified in Section 3.2 and improving out-of-distribution generalization to unseen C-rates and load profiles.
