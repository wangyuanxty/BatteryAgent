# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project layout

This is a research workspace around the KDD 2026 paper *Battery-Sim-Agent: Leveraging LLM-Agent for Inverse Battery Parameter Estimation*. Two layers matter:

- `Battery-Sim-Agent/` — the cloned upstream reference implementation (PyBaMM benchmark, the original fixed-loop LLM agent, and the BO/CMA-ES baselines). Treat it as read-only upstream; only bug fixes belong here.
- `scripts/` — our harness and launcher, the code we maintain:
  - `bench_common.py` — shared harness library (target generation, input writing, official scoring wrapper, final-param loading, summary).
  - `build_bench_inputs.py` — builds canonical agent inputs and hidden truth.
  - `score_case.py` — scores `final_params.json` with the upstream official simulator, from a case workspace.
  - `run_battery_skill.py` — thin Agent SDK launcher with the `battery-inverse` skill; it does not generate target or score.
  - `run_bare_agent.py` — separate bare launcher with no skill and no project settings; the no-mechanism baseline.
  - `run_paper_agent.py` — resumable paper-agent runner with warm-up, 103.221 streaming, and numeric parameter-group extraction.
  - `agent_log.py` — shared run logger: one human-readable `run.log`.

Supporting directories: `bench_inputs/` (canonical agent inputs), `bench_truth/` (hidden ground truth), `experiment/` (formal run results), `test/` (one-off probes, smoke tests, and connectivity tests), `smoke_test/` (code-level probes), `paper/` (PDF + extracted text). The project skill lives at `.claude/skills/battery-inverse/SKILL.md`.

`scripts/run_pybamm_agent.py` was removed. Do not recreate a monolithic runner; extend `bench_common.py` instead.

## Commands

Use the py312 interpreter for everything:

```text
D:\anaconda\envs\py312\python.exe
```

It has Python 3.12.13, PyBaMM 26.8.0.0, `openai` 2.32.0, and `claude-agent-sdk` 0.2.139. The Anthropic Python SDK (`anthropic`) is not installed.

Build canonical inputs and hidden truth:

```powershell
# one dataset, all cases
D:\anaconda\envs\py312\python.exe D:\research\BatteryAgent\scripts\build_bench_inputs.py `
  --yaml-path .\Battery-Sim-Agent\generate_simulated_data\output\simulated_data_setting_single_new_filtered.yaml --all

# a few cases
... --test-ids 1,2,6
```

Run the skill flow:

```powershell
$env:DEEPSEEK_API_KEY = '<your key>'

# 1. copy a canonical input to an isolated run workspace
Copy-Item D:\research\BatteryAgent\bench_inputs\single_new_filtered\case_1 `
  D:\research\BatteryAgent\experiment\<run-id>\single_new_filtered__case_1 -Recurse

# 2. launch the agent with the project skill (thin SDK launcher)
D:\anaconda\envs\py312\python.exe D:\research\BatteryAgent\scripts\run_battery_skill.py `
  --workdir D:\research\BatteryAgent\experiment\<run-id>\single_new_filtered__case_1 `
  --max-turns 200 --max-budget-usd 10 --timeout-s 1800

# 3. official scoring from the case workspace
D:\anaconda\envs\py312\python.exe D:\research\BatteryAgent\scripts\score_case.py `
  --case-dir D:\research\BatteryAgent\experiment\<run-id>\single_new_filtered__case_1
```

Bare (no-skill, no project settings) baseline:

```powershell
D:\anaconda\envs\py312\python.exe D:\research\BatteryAgent\scripts\run_bare_agent.py `
  --workdir D:\research\BatteryAgent\experiment\<run-id>\single_new_filtered__case_1 `
  --max-turns 200 --max-budget-usd 10 --timeout-s 1800
```

`run_bare_agent.py` is a separate launcher, not a flag on the skill launcher. It uses `cwd=workdir`, `skills=[]`, `setting_sources=[]`, and the same system prompt; it writes `<workdir>/run.log`.

Paper original agent (103.221 OpenAI-compatible, streaming adapter, warm-up + resumable search):

```powershell
$env:OPENAI_API_KEY = '<your 103.221 key>'

# initial 20 search rounds
D:\anaconda\envs\py312\python.exe D:\research\BatteryAgent\scripts\run_paper_agent.py `
  --case-id 1 --warmup-steps 20 --rounds 20 --run-dir D:\research\BatteryAgent\experiment\<run-id>

# resume to 80 search rounds
D:\anaconda\envs\py312\python.exe D:\research\BatteryAgent\scripts\run_paper_agent.py `
  --case-id 1 --warmup-steps 20 --rounds 80 --resume --run-dir D:\research\BatteryAgent\experiment\<run-id>
```

Initial and resume must share the same `--run-dir`. State lives in `params.jsonl`, `all_messages.jsonl`, `memory.jsonl`, and `warmup.jsonl`.

The runner uses upstream `simulate_capacity`, `generate_first_cycle_message`, and `call_llm_for_params_to_update` in a resumable loop; upstream `first_cycle_pipeline` has no warm-up/resume and is not called. It writes `final_params.json` from the last valid assistant proposal and copies canonical inputs for scoring. `run_paper_batch.py` accepts the same `--resume` and `--run-dir`.

Syntax check:

```powershell
D:\anaconda\envs\py312\python.exe -m py_compile `
  D:\research\BatteryAgent\scripts\bench_common.py `
  D:\research\BatteryAgent\scripts\build_bench_inputs.py `
  D:\research\BatteryAgent\scripts\score_case.py `
  D:\research\BatteryAgent\.claude\skills\battery-inverse\scripts\simulate_case.py `
  D:\research\BatteryAgent\.claude\skills\battery-inverse\scripts\sim_core.py `
  D:\research\BatteryAgent\scripts\agent_log.py `
  D:\research\BatteryAgent\scripts\run_battery_skill.py `
  D:\research\BatteryAgent\scripts\run_bare_agent.py `
  D:\research\BatteryAgent\scripts\run_paper_agent.py
```

Legacy upstream commands (reference only; our harness does not use them):

```powershell
cd D:\research\BatteryAgent\Battery-Sim-Agent
python battery_agent\pipeline.py --pipeline_name first_cycle_pipeline --test_id 1 `
  --yaml_path .\generate_simulated_data\output\simulated_data_setting_single_new_filtered.yaml
python run_exp.py --config .\generate_simulated_data\output\simulated_data_setting_single_new_filtered.yaml `
  --worker .\battery_agent\pipeline.py --max-proc 4
```

## Input contract

`bench_inputs/<dataset>/case_<id>/` contains only agent-visible data:

| File | Purpose |
|---|---|
| `target.csv` | Target curve: `time_s`, `current_a`, `voltage_v`, `discharge_capacity_ah`. |
| `target.npz` | Exact target arrays for scoring; `target.csv` is for the agent and can lose precision. |
| `task_spec.json` | Simulator (`model`, `parameter_set`, `options`), `protocol`, `cycles`, `target_cycle`, C-rates, `parameter_space`, output format. |

`task_spec.parameter_space` is the single source of starting values; there is no separate initial-params file.

`bench_truth/<dataset>/case_<id>/ground_truth.json` contains `parameter_change` and case metadata. It is never copied into the agent workspace.

The benchmark YAML (`Battery-Sim-Agent/generate_simulated_data/output/*.yaml`) contains the hidden `parameter_change`; the harness uses it to generate the target. Never hand the YAML to the agent.

Datasets:

| File | Cases | Meaning |
|---|---:|---|
| `simulated_data_setting_single_new_filtered.yaml` | 100 | Extreme single-parameter cases |
| `simulated_data_setting_multi_new_filtered.yaml` | 100 | Regular multi-parameter cases |
| `simulated_data_setting_SEI.yaml` | 5 | SEI degradation cases; separate pipeline, not built by `build_bench_inputs.py` |

`real_world_data/CALCE_CS2_33.pkl` is absent from the clone, so the real-world branch cannot run out of the box.

## Harness architecture

`bench_common.py`:

- `generate_target` calls the upstream `utils.data.load_simulated_battery_data`; the target is generated from `parameter_change`.
- `write_target_files` writes `target.csv`, `target.npz`, and `task_spec.json`. `task_spec.json` contains no ground truth.
- `run_official` wraps the upstream `pybamm_runner.simulate_capacity`, which calls `utils.exp.calculate_loss` for Q/I/V RMSE and MAPE. It computes `total_mape = Q + I + V` and `total_rmse = Q + I + V` (the notebook aggregation).
- `load_final_params` accepts a subset of the nine search keys; unlisted parameters keep their `parameter_space` values.
- `append_summary` writes `summary.jsonl` and `summary.csv`.

`build_bench_inputs.py`:

- Reads a benchmark YAML, calls `generate_target`, writes the canonical input case, and writes `bench_truth/<dataset>/case_<id>/ground_truth.json`.
- Writes `bench_inputs/<dataset>/manifest.json`.
- Skips existing cases unless `--overwrite`.

`score_case.py`:

- Reads `task_spec.json`, `target.npz` (or `target.csv` as a fallback), and `final_params.json`. It does not read `run.log`; agent turns/cost are not part of the official score.
- Calls `bench_common.run_official`; the metric computation is the upstream `simulate_capacity` / `calculate_loss`, not a local reimplementation.
- Writes `evaluation.json` and appends `summary.*`.
- Optionally reads `bench_truth` for `parameter_error`; this is a diagnostic, not the official score.

`run_battery_skill.py`:

- Thin Agent SDK launcher: `query()` with `cwd=project root`, `add_dirs=[workdir]`, `skills=['battery-inverse']`, `setting_sources=['project']`, `include_partial_messages=True`.
- LLM env: `ANTHROPIC_BASE_URL` / `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` from `--base-url` / `--api-key`; defaults from `DEEPSEEK_BASE_URL` / `DEEPSEEK_API_KEY`; model default `deepseek-flash[1M]` (`DEEPSEEK_MODEL` or `--model`).
- Allowed tools: `Bash`, `Read`, `Write`, `Edit`, `Glob`, `Grep`; `dontAsk` permissions; a `PreToolUse` guard blocks repo/answer/script references and paths outside the workspace.
- Writes one human-readable `<workdir>/run.log` (assistant text, thinking, tool calls/results, result). It does not write a structured JSONL; raw stream events are not duplicated.
- Does not generate target, does not score, and does not import PyBaMM.

`run_bare_agent.py`:

- Separate bare SDK launcher: `cwd=workdir`, `skills=[]`, `setting_sources=[]`; same system prompt, no project instructions.
- LLM env: same `ANTHROPIC_*` mapping from `--base-url` / `--api-key`; model default `deepseek-flash[1M]`.
- Same allowed tools, guard, partial-message logging, and one human-readable `<workdir>/run.log`.
- Use it for the no-skill/no-mechanism baseline; do not add a `--no-skill` flag to the skill launcher.

`.claude/skills/battery-inverse/SKILL.md`:

- Agent workflow: read target/task spec, write `final_params.json` early, use the fixed simulator tool for trials, update every 3-5 trials.
- The tool lives at `.claude/skills/battery-inverse/scripts/simulate_case.py`; `scripts/sim_core.py` is the bundled minimal simulator adapter. It is agent-visible and reads only `task_spec`/`target`, not hidden truth.
- The skill has no official scoring. Its self-check (simulated curve vs `target.csv`, Q/I/V metrics) is only a search heuristic; the harness scores `final_params.json` afterward.
- The skill never sees `parameter_change`.

Invariants:

- The harness generates the target, not the agent. If the agent generated it, it would need the hidden parameters (open book) or define a different target (different task).
- The agent never sees `parameter_change`; it sees only `target.csv` and `task_spec.json` (with `parameter_space`).
- The agent's own scores are not trusted. Only the harness's `simulate_capacity` result counts.
- Every run goes in an isolated, data-named directory: `<run-root>/<dataset>__case_<id>`. Never overwrite canonical `bench_inputs`.
- On Windows the SDK sandbox is unavailable. The `PreToolUse` guard is best-effort; use an OS sandbox for adversarial evaluation.

## Models and versions

- Battery model: PyBaMM DFN (Doyle-Fuller-Newman). The paper's benchmark uses five parameter sets (Chen2020, ORegan2022, Prada2013, Ecker2015, Marquis2019), 0.2C/1C/2C, two cycles, target cycle 1.
- Paper LLM: GPT-o3 for the full agent (Battery-Sim-Agent-O3) and GPT-OSS-120B for the ablation (Battery-Sim-Agent-OSS). Reported runs used a self-hosted vLLM serving `openai/gpt-oss-120b`.
- Our launchers default to `deepseek-flash[1M]` on the configured OpenAI/Anthropic-compatible proxy: `DEEPSEEK_BASE_URL` (default `http://103.221.143.59:52135`), `DEEPSEEK_MODEL` (default `deepseek-flash[1M]`), and `DEEPSEEK_API_KEY` (required, never written to disk). `--base-url` / `--api-key` / `--model` override. This is not the paper's GPT-o3/OSS. The proxy's raw chat endpoint only lists `deepseek-flash`; the Claude Code CLI maps the `[1M]` alias, so the Agent SDK path works.
- The paper's original agent uses `http://103.221.143.59:52135/v1` with `deepseek-flash`; the key is read from `OPENAI_API_KEY`; keep `configs/llm.yaml` `API_KEY: ""`. The 103.221 chat endpoint is SSE-only and `deepseek-flash` may emit `reasoning_content` plus prose/fenced JSON, so `run_paper_agent.py` streams deltas, falls back to reasoning, parses fenced JSON, and asks for one group per round. Our Claude Agent SDK launchers (`run_battery_skill.py`, `run_bare_agent.py`) also use the Anthropic-compatible `http://103.221.143.59:52135`.
- The upstream `requirements.txt` pins `pybamm==25.6.0` and `numpy==1.26.4`; the py312 environment has PyBaMM 26.8.0 and NumPy 2.5.2. The harness is verified on 26.8.0.

## Upstream repo notes

- `battery_agent/pipeline/first_cycle_pipeline.py` carries a 2-line local bug fix: `loss` is a list of dicts, so use `loss[0]`. Keep it; `git status` should show only this modification.
- `battery_agent/utils/llm.py` uses the OpenAI-style SDK (`openai.OpenAI(...).chat.completions.create`) with a configurable `BASE_URL`. Any OpenAI-compatible endpoint works.
- `battery_agent/configs/llm.yaml` is local/untracked and must contain no API key.
- The upstream README has the repository layout, benchmark generation commands, and baseline commands.

## Rules

- **No comments in code.** No `#` comments and no explanatory docstrings. Code must be self-describing. New and modified code must follow this; existing code predates the rule and is cleaned when touched.
- Do not modify `Battery-Sim-Agent/` except for bug fixes. Put new scripts, harnesses, and tests in our own top-level directories.
- Do not write API keys, tokens, or credentials to files. Use process environment variables.
- Never overwrite canonical `bench_inputs`; copy a case to `experiment` before running an agent. Never overwrite a prior run directory.
- Prefer existing scripts. Add a new Python script only when the task cannot be done with `bench_common.py`, the builder, the scorer, or the launcher.
- Put all new test, smoke, and probe runs under `test/<name>` at the project root; keep formal benchmark runs directly under `experiment/<run-id>`.