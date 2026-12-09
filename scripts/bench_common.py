import contextlib
import csv
import io
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault('MPLBACKEND', 'Agg')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pybamm
import yaml

REPO = Path('D:\\research\\BatteryAgent\\Battery-Sim-Agent')
AGENT_DIR = REPO / 'battery_agent'
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from pybamm_runner import simulate_capacity
from utils.data import load_simulated_battery_data

SEARCH_KEYS = ['Negative particle radius [m]', 'Positive particle radius [m]', 'Negative electrode thickness [m]', 'Positive electrode thickness [m]', 'Negative electrode porosity', 'Positive electrode porosity', 'Negative electrode Bruggeman coefficient (electrolyte)', 'Positive electrode Bruggeman coefficient (electrolyte)', 'Separator thickness [m]']
SEI_SEARCH_KEYS = ['SEI reaction exchange current density [A.m-2]', 'SEI resistivity [Ohm.m]', 'SEI solvent diffusivity [m2.s-1]', 'SEI open-circuit potential [V]', 'Ambient temperature [K]', 'Initial temperature [K]']
MODEL_OPTIONS = {'SEI': 'reaction limited', 'SEI film resistance': 'distributed'}

def load_cases(yaml_path: Path) -> dict[Any, dict[str, Any]]:
    with open(yaml_path, 'r', encoding='utf-8') as f:
        cases = yaml.safe_load(f)
    if not isinstance(cases, dict):
        raise ValueError(f'{yaml_path} must contain a mapping of test ids')
    return cases

def dataset_name(yaml_path):
    stem = Path(yaml_path).stem
    return re.sub(r'^simulated_data_settings?_', '', stem)

def case_dir_name(yaml_path, case_id):
    return f'{dataset_name(yaml_path)}__case_{case_id}'

def case_sort_key(key: Any) -> tuple[int, Any]:
    text = str(key)
    return (0, int(text)) if text.isdigit() else (1, text)

def select_case_ids(cases: dict[Any, dict[str, Any]], args: Any) -> list[Any]:
    if args.all:
        ids = sorted(cases.keys(), key=case_sort_key)
    elif args.test_ids:
        ids = [int(x.strip()) for x in args.test_ids.split(',') if x.strip()]
    else:
        ids = [args.test_id]
    if args.max_cases is not None:
        ids = ids[:args.max_cases]
    return ids

def get_case(cases: dict[Any, dict[str, Any]], case_id: Any) -> dict[str, Any]:
    if case_id in cases:
        return cases[case_id]
    if str(case_id) in cases:
        return cases[str(case_id)]
    raise KeyError(f'case id {case_id} not found')

def make_param_values(param_name: str) -> pybamm.ParameterValues:
    param = pybamm.ParameterValues(param_name)
    if param_name in ('Prada2013', 'ORegan2022'):
        chen = pybamm.ParameterValues('Chen2020')
        param.update({k: v for k, v in chen.items() if k not in param}, check_already_exists=False)
    return param

def build_protocol(case: dict[str, Any]) -> list[str]:
    param = make_param_values(case['param_name'])
    v_max = float(param['Upper voltage cut-off [V]'])
    v_min = float(param['Lower voltage cut-off [V]'])
    return ['Rest for 1 second', f"Charge at {case['charge_c_rate']}C until {v_max} V", 'Rest for 1 second', f'Hold at {v_max} V until C/20', 'Rest for 90 second', f"Discharge at {case['discharge_c_rate']}C until {v_min} V", 'Rest for 90 second']

def get_initial_params(case: dict[str, Any], search_keys: list[str] | None = None) -> dict[str, float]:
    param = make_param_values(case['param_name'])
    out: dict[str, float] = {}
    for key in (search_keys or SEARCH_KEYS):
        if key in param:
            value = param[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[key] = float(value)
    return out

def generate_target(case: dict[str, Any], cycle_len: int = 2) -> list[dict[str, Any]]:
    return load_simulated_battery_data(case, cycle_len=cycle_len)

def write_target_files(workdir: Path, target: list[dict[str, Any]], case: dict[str, Any], case_id: Any, initial: dict[str, float], cycle_idxs: list[int] | None = None, cycles: int | None = None) -> int:
    selected_cycles = [int(c) for c in cycle_idxs] if cycle_idxs else [1 if len(target) > 1 else 0]
    target_idx = selected_cycles[-1]
    cycle = target[target_idx]
    arrays = [np.asarray(cycle['time_in_s'], dtype=float).ravel(), np.asarray(cycle['current_in_A'], dtype=float).ravel(), np.asarray(cycle['voltage_in_V'], dtype=float).ravel(), np.asarray(cycle['discharge_capacity_in_Ah'], dtype=float).ravel()]
    n = min(len(a) for a in arrays)
    data = np.column_stack([a[:n] for a in arrays])
    np.savetxt(workdir / 'target.csv', data, delimiter=',', fmt='%.10g', comments='', header='time_s,current_a,voltage_v,discharge_capacity_ah')
    indices_to_save = range(len(target)) if len(selected_cycles) == 1 and len(target) <= 4 else sorted(set([0] + selected_cycles))
    target_arrays = {}
    for idx in indices_to_save:
        if idx >= len(target):
            continue
        cyc = target[idx]
        if not isinstance(cyc, dict):
            continue
        target_arrays[f'cycle_{idx}_time'] = np.asarray(cyc['time_in_s'], dtype=float)
        target_arrays[f'cycle_{idx}_current'] = np.asarray(cyc['current_in_A'], dtype=float)
        target_arrays[f'cycle_{idx}_voltage'] = np.asarray(cyc['voltage_in_V'], dtype=float)
        target_arrays[f'cycle_{idx}_capacity'] = np.asarray(cyc['discharge_capacity_in_Ah'], dtype=float)
    np.savez(workdir / 'target.npz', **target_arrays)
    total_cycles = int(cycles) if cycles is not None else len(target)
    task_spec = {'case_id': case_id, 'target_cycle': target_idx, 'cycles': total_cycles, 'charge_c_rate': case['charge_c_rate'], 'discharge_c_rate': case['discharge_c_rate'], 'protocol': build_protocol(case), 'simulator': {'model': case['model_name'], 'parameter_set': case['param_name'], 'options': MODEL_OPTIONS}, 'parameter_space': initial, 'output': {'file': 'final_params.json', 'format': 'JSON object mapping parameter names to numeric values', 'note': 'Only include parameters you want to change; unspecified parameters keep their parameter_space values.'}, 'time_note': f'target.csv is cycle index {target_idx} only; time_s is absolute, subtract its first value when comparing curves.', 'note': 'No ground-truth parameter values are included in this workspace.'}
    if len(selected_cycles) > 1:
        task_spec['task_type'] = 'degradation'
        task_spec['target_cycles'] = selected_cycles
    (workdir / 'task_spec.json').write_text(json.dumps(task_spec, indent=2, ensure_ascii=False), encoding='utf-8')
    return target_idx

def run_official(params: dict[str, float], target: list[dict[str, Any]], case: dict[str, Any], save_dir: Path, cycle_idxs: list[int] | None = None, search_keys: list[str] | None = None) -> dict[str, Any]:
    save_dir.mkdir(parents=True, exist_ok=True)
    captured = io.StringIO()
    c_idxs = [int(c) for c in cycle_idxs] if cycle_idxs else [1]
    kwargs: dict[str, Any] = {'param_name': case['param_name'], 'model_name': case['model_name'], 'target_capacity': None, 'is_plot': False, 'is_save': False, 'save_dir': str(save_dir), 'id': 'eval', 'add_request': False, 'return_detail': False, 'return_loss': True, 'ori_settings': case, 'cycle_idxs': c_idxs}
    if search_keys:
        kwargs['search_keys'] = list(search_keys)
    try:
        with contextlib.redirect_stdout(captured):
            result = simulate_capacity(params, target, **kwargs)
    finally:
        plt.close('all')
    if not result[0]:
        return {'success': False, 'error': str(result[1]), 'stdout': captured.getvalue()[-2000:]}
    _success, context, capacity, loss_list = result
    if isinstance(loss_list, list) and loss_list:
        loss_keys = list(loss_list[0].keys())
        clean = {k: float(sum(float(item[k]) for item in loss_list) / len(loss_list)) for k in loss_keys}
    elif isinstance(loss_list, dict):
        clean = {k: float(v) for k, v in loss_list.items()}
    else:
        return {'success': False, 'error': f'unexpected loss type {type(loss_list).__name__}', 'stdout': captured.getvalue()[-2000:]}
    total_mape = sum(clean[k] for k in ('Q_mape', 'I_mape', 'V_mape'))
    total_rmse = sum(clean[k] for k in ('Q_rmse', 'I_rmse', 'V_rmse'))
    return {'success': True, 'loss': clean, 'total_mape': total_mape, 'total_rmse': total_rmse, 'simulated_capacity': float(capacity), 'context': context, 'stdout': captured.getvalue()[-2000:]}

def load_final_params(path: Path, allowed_keys: set[str] | list[str] | None = None) -> tuple[dict[str, float] | None, str | None]:
    if not path.exists():
        return (None, 'final_params.json not found')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception as exc:
        return (None, f'final_params.json is not valid JSON: {exc}')
    if isinstance(data, dict) and isinstance(data.get('params'), dict):
        data = data['params']
    if not isinstance(data, dict):
        return (None, 'final_params.json must be a JSON object')
    if not data:
        return ({}, None)
    allowed = set(allowed_keys) if allowed_keys else set(SEARCH_KEYS)
    clean: dict[str, float] = {}
    for key, value in data.items():
        if key not in allowed:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        value = float(value)
        if math.isfinite(value):
            clean[key] = value
    if not clean:
        return (None, 'no valid numeric values for the search keys')
    return (clean, None)

def append_summary(run_root: Path, record: dict[str, Any]) -> None:
    with open(run_root / 'summary.jsonl', 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
    csv_path = run_root / 'summary.csv'
    fields = ['case_id', 'status', 'param_name', 'model_name', 'baseline_total_mape', 'final_total_mape', 'improvement_mape_pct', 'baseline_total_rmse', 'final_total_rmse', 'improvement_rmse_pct', 'agent_turns', 'agent_cost_usd', 'agent_duration_s', 'error']
    exists = csv_path.exists()
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        if not exists:
            writer.writeheader()
        writer.writerow({k: record.get(k) for k in fields})

def pct_improvement(baseline: float | None, final: float | None) -> float | None:
    if baseline is None or final is None or baseline == 0:
        return None
    return 100.0 * (baseline - final) / baseline