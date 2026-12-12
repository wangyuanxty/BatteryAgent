---
name: battery-inverse-no-tr
description: Physics-constrained, sensitivity-guided battery parameter calibration in PyBaMM DFN. Use whenever fitting parameters in task_spec.json to match target.csv/target.npz and writing final_params.json.
compatibility: Requires Python 3.12+, PyBaMM, numpy, and the Battery-Sim-Agent battery_agent package. Set BATTERY_AGENT_ROOT or BATTERY_SIM_AGENT_ROOT if the skill directory is moved.
---

# Sensitivity-Guided Battery Inverse Calibration

Solve the constrained inverse battery calibration problem in normalized log-ratio space $z_i = \log(\theta_i / \theta_{i,0})$:
$$\min_{z \in \mathcal{C} \cap \Omega_{\text{DAE}}} \mathcal{L}(z)$$
by combining **LLM physical causal reasoning** with **deterministic feasibility projection**, **online empirical Jacobian & Fisher identifiability diagnostics**, and **strict no-harm incumbent tracking**.

## Workspace and Fairness Contract

| File | Role |
|---|---|
| `task_spec.json` | Simulator config (`model`, `parameter_set`), protocol, C-rates, and `parameter_space` ($\theta_0$). |
| `target.npz` / `target.csv` | Observed target trajectory (cycle 1). Never guess or alter target data. |
| `ledger.jsonl` | Automatically maintained log of every simulator evaluation in log-space and feature space. |
| `best_state.json` | Automatically maintained strict best feasible incumbent ($z^{\text{best}}$). |
| `final_params.json` | Deliverable. Automatically updated by `simulate_case.py` whenever a strictly better feasible solution is found (strict No-Harm guarantee: $\mathcal{L}(\theta^{\text{best}}) \le \mathcal{L}(\theta_0)$). |

Rules:
- Never inspect hidden ground truth, parent directories, benchmark YAMLs, or sibling run workspaces.
- Never write a custom PyBaMM simulator or custom loss function. Always execute simulations exclusively through `scripts/simulate_case.py`.
- Default total evaluation budget is `100` simulator calls (`--max-evals 100`).

## Operator CLI (All Routed Through `scripts/simulate_case.py`)

Let `<sim>` denote `<python> <skill-dir>/scripts/simulate_case.py --case-dir <workdir>`.

1. **Phase 1 — Structured Log-Space Warm-up (19 evals: baseline + symmetric $\pm \delta$ per parameter)**:
   ```text
   <sim> --warmup --max-evals 100
   ```
   Automatically runs baseline + orthogonal log-space perturbations with step-halving on DAE crashes, records all runs to `ledger.jsonl`, and initializes `final_params.json` to the best feasible point.

2. **Empirical Jacobian, Fisher Identifiability & Regime Diagnostic (0 simulator evals)**:
   ```text
   <sim> --diagnose
   ```
   Returns:
   - `regime`: `HIGH_RESIDUAL`, `LOCAL_REFINEMENT`, `STAGNATED`, or `CRASH_PRONE`
   - `identifiability`: `effective_rank`, `condition_number`, `log_det_fim`
   - `top_feature_residuals`: ranked physical discrepancies (`q_dis_ah`, `t_cc_s`, `t_cv_s`, `t_dis_s`, `cc_ratio`, `v_cc_mid_v`, `v_dis_mid_v`, `v_dis_end_drop_v`, `i_cv_mid_a`)
   - `recommended_active_subspace` and `recommended_escape_subspace`
   - `confounded_pairs`: collinear parameter pairs ($|\cos| \ge 0.88$) that exhibit equifinality
   - `parameter_diagnostics`: per-parameter `sensitivity_norm`, `residual_alignment` ($-\hat{J}_{:,j}^\top r$), `recommended_direction`, `warmup_best_mape`, `warmup_best_direction`, `bound_headroom_z`, and `dominant_feature`.

3. **Feasibility-Gated Evaluation & Crash Backtracking (1 simulator eval; 2 if `--backtrack` triggers)**:
   - Apply a targeted physical hypothesis as a log-ratio delta from $z^{\text{best}}$:
     ```text
     <sim> --log-delta '{"Positive electrode thickness [m]": 0.15}' --backtrack --max-evals 100
     ```
   - Or pass explicit parameter values:
     ```text
     <sim> --params '{"Positive electrode thickness [m]": 8.5e-5}' --backtrack --max-evals 100
     ```
     On PowerShell, write the parameters to a JSON file and use `--params-path <file>`; inline `--params` with brackets or spaces can be mangled by native argument quoting.

## Closed-Loop Calibration Workflow

### Phase 1: Structured Initialization (Evals 1–19)
1. Read `task_spec.json` once to confirm chemistry (`parameter_set`), C-rates, and `parameter_space`.
2. Run `<sim> --warmup --max-evals 100`.
3. Run `<sim> --diagnose`.

### Phase 2: Causal Physical Attribution & Direct LLM Parameter Updates
In every iteration while `remaining_budget > 0` and `best_total_mape >= 0.25`:
1. Inspect `top_feature_residuals` and `parameter_diagnostics` from `--diagnose`:
   - `q_dis_ah` / `t_dis_s` mismatch $\rightarrow$ electrode thicknesses, porosities.
   - `cc_ratio` / `v_cc_mid_v` / `v_dis_mid_v` polarization shift $\rightarrow$ porosities, Bruggeman coefficients, separator thickness, or particle radii.
   - `v_dis_end_drop_v` / `i_cv_mid_a` mismatch $\rightarrow$ solid-phase diffusion (particle radii) or transport bottleneck.
2. Choose 1–3 active parameters using `recommended_active_subspace`, `warmup_best_mape`, and `residual_alignment`.
3. Propose updated parameter values directly via `--log-delta` or `--params-path` (with `--backtrack`) based on your physical reasoning and the sensitivity signs/magnitudes. Re-run `--diagnose` whenever `best_total_mape` improves or every 2–3 evaluations.

### Phase 3: Refinement, Equifinality Escape & Termination
- Shrink step sizes in log-space (`0.2` $\rightarrow$ `0.08` $\rightarrow$ `0.02`) as error drops.
- When stagnated, check `confounded_pairs` and explore complementary parameters or larger targeted `--log-delta` moves from `best_state.json` or baseline.
- Stop early ONLY if `best_total_mape < 0.25` or `remaining_budget == 0`. Do not stop early while `remaining_budget > 15` and `best_total_mape >= 1.0`.
- Verify `final_params.json` exists and summarize the final metrics and physical mechanism identified.
