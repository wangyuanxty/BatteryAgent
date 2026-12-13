import argparse
import contextlib
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def _resolve_project_root():
    env_root = os.environ.get('BATTERY_AGENT_ROOT')
    if env_root:
        return Path(env_root)
    here = Path(__file__).resolve()
    for anc in here.parents:
        if (anc / 'Battery-Sim-Agent').is_dir():
            return anc
    return here.parents[2]


PROJECT_ROOT = _resolve_project_root()
SIM_ROOT = Path(os.environ.get('BATTERY_SIM_AGENT_ROOT', PROJECT_ROOT / 'Battery-Sim-Agent'))
AGENT_DIR = SIM_ROOT / 'battery_agent'
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import pybamm_runner as _pybamm_runner
from pybamm_runner import simulate_capacity
from utils.exp import interpolate_curve as _interp_curve, rmse_mape as _rmse_mape


def _real_world_calculate_loss(sim, target_cycle_data, cycle_idx=1):
    capacity = sim.solution.cycles[cycle_idx]['Discharge capacity [A.h]'].entries[-1]
    current = -sim.solution.cycles[cycle_idx]['Current [A]'].entries
    voltage = sim.solution.cycles[cycle_idx]['Terminal voltage [V]'].entries
    time_s = sim.solution.cycles[cycle_idx]['Time [s]'].entries
    voltage = _interp_curve(time_s, voltage, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    current = _interp_curve(time_s, current, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    target_capacity = target_cycle_data[cycle_idx]['discharge_capacity_in_Ah'][-1]
    target_current = np.array(target_cycle_data[cycle_idx]['current_in_A'])
    target_voltage = np.array(target_cycle_data[cycle_idx]['voltage_in_V'])
    target_time = np.array(target_cycle_data[cycle_idx]['time_in_s'])
    target_voltage = _interp_curve(target_time, target_voltage, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    target_current = _interp_curve(target_time, target_current, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    q_rmse, q_mape = _rmse_mape([target_capacity], [capacity])
    i_rmse, _ = _rmse_mape(target_current, current)
    y_true = np.asarray(target_current, dtype=float)
    y_pred = np.asarray(current, dtype=float)
    max_len = max(len(y_true), len(y_pred))
    y_true = np.nan_to_num(np.pad(y_true, (0, max_len - len(y_true)), constant_values=np.nan), nan=0.0)
    y_pred = np.nan_to_num(np.pad(y_pred, (0, max_len - len(y_pred)), constant_values=np.nan), nan=0.0)
    i_scale = max(float(np.max(np.abs(y_true))), 1e-6)
    active_mask = np.abs(y_true) >= 0.05 * i_scale
    if np.any(active_mask):
        i_mape = float(np.mean(np.abs((y_true[active_mask] - y_pred[active_mask]) / y_true[active_mask])) * 100.0)
    else:
        i_mape = 0.0
    v_rmse, v_mape = _rmse_mape(target_voltage, voltage)
    return {
        'Q_rmse': float(q_rmse),
        'Q_mape': float(q_mape),
        'I_rmse': float(i_rmse),
        'I_mape': float(i_mape),
        'V_rmse': float(v_rmse),
        'V_mape': float(v_mape),
    }


def _acquire_lock(lock_path: Path, stale_s=30.0):
    deadline = time.time() + stale_s + 5.0
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale_s:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.time() > deadline:
                lock_path.unlink(missing_ok=True)
            else:
                time.sleep(0.02)


def _release_lock(lock_path: Path):
    try:
        lock_path.unlink(missing_ok=True)
    except OSError:
        pass


def reserve_eval_id(case_dir: Path, cap: int):
    lock_path = case_dir / '.eval.lock'
    count_path = case_dir / '.eval_count'
    ledger_path = case_dir / 'ledger.jsonl'
    _acquire_lock(lock_path)
    try:
        cur = None
        if count_path.exists():
            try:
                cur = int(count_path.read_text(encoding='utf-8').strip())
            except (ValueError, OSError):
                cur = None
        if cur is None:
            if ledger_path.exists():
                cur = sum(1 for line in ledger_path.read_text(encoding='utf-8').splitlines() if line.strip())
            else:
                cur = 0
        nxt = cur + 1
        if nxt > cap:
            return None, cur
        count_path.write_text(str(nxt), encoding='utf-8')
        return nxt, nxt
    finally:
        _release_lock(lock_path)


def append_ledger(case_dir: Path, record: dict):
    lock_path = case_dir / '.eval.lock'
    ledger_path = case_dir / 'ledger.jsonl'
    _acquire_lock(lock_path)
    try:
        with open(ledger_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')
    finally:
        _release_lock(lock_path)


def load_case(case_dir: Path):
    spec = json.loads((case_dir / 'task_spec.json').read_text(encoding='utf-8'))
    protocol_text = ' '.join(spec.get('protocol', []))
    charge_match = re.search(r'Charge at ([\d.]+)C', protocol_text)
    discharge_match = re.search(r'Discharge at ([\d.]+)C', protocol_text)
    charge = spec.get('charge_c_rate')
    discharge = spec.get('discharge_c_rate')
    if charge is None and charge_match:
        charge = float(charge_match.group(1))
    if discharge is None and discharge_match:
        discharge = float(discharge_match.group(1))
    if charge is None or discharge is None:
        raise ValueError('could not determine charge/discharge C-rate')
    cycle_idxs = [int(c) for c in (spec.get('target_cycles') or [int(spec.get('target_cycle', 1))])]
    case = {
        'charge_c_rate': charge,
        'discharge_c_rate': discharge,
        'param_name': spec['simulator']['parameter_set'],
        'model_name': spec['simulator']['model'],
        'cycle_idxs': cycle_idxs,
        'task_type': spec.get('task_type'),
    }
    npz_path = case_dir / 'target.npz'
    if npz_path.exists():
        target = []
        loaded = np.load(npz_path)
        try:
            max_idx = max(max(cycle_idxs) + 1, 2)
            for idx in range(max_idx):
                keys = [f'cycle_{idx}_time', f'cycle_{idx}_current', f'cycle_{idx}_voltage', f'cycle_{idx}_capacity']
                if all(k in loaded for k in keys):
                    target.append({'time_in_s': loaded[keys[0]], 'current_in_A': loaded[keys[1]], 'voltage_in_V': loaded[keys[2]], 'discharge_capacity_in_Ah': loaded[keys[3]]})
                else:
                    target.append(None)
        finally:
            loaded.close()
    else:
        data = np.loadtxt(case_dir / 'target.csv', delimiter=',', skiprows=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        target = [None, {'time_in_s': data[:, 0], 'current_in_A': data[:, 1], 'voltage_in_V': data[:, 2], 'discharge_capacity_in_Ah': data[:, 3]}]
    return case, target, spec


def resolve_raw_params(args, allowed_keys):
    if args.baseline:
        return {}
    raw = None
    if args.params is not None:
        raw = json.loads(args.params)
    elif args.params_path is not None:
        raw = json.loads(Path(args.params_path).read_text(encoding='utf-8'))
    else:
        return {}
    if not isinstance(raw, dict):
        raise ValueError('params must be a JSON object')
    allowed = set(allowed_keys)
    clean = {}
    for k, v in raw.items():
        if k not in allowed:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        val = float(v)
        if not math.isfinite(val):
            raise ValueError(f'non-finite value for {k}')
        clean[k] = val
    return clean


def run_bare_sim(raw_params, target, case, save_dir: Path, cycle_idxs, search_keys):
    save_dir.mkdir(parents=True, exist_ok=True)
    captured = io.StringIO()
    kwargs = {
        'param_name': case['param_name'],
        'model_name': case['model_name'],
        'target_capacity': None,
        'is_plot': False,
        'is_save': False,
        'save_dir': str(save_dir),
        'id': 'bare_eval',
        'add_request': False,
        'return_detail': False,
        'return_loss': True,
        'ori_settings': case,
        'cycle_idxs': list(cycle_idxs),
    }
    if search_keys:
        kwargs['search_keys'] = list(search_keys)
    orig_calc_loss = _pybamm_runner.calculate_loss
    if case.get('task_type') == 'real_world':
        _pybamm_runner.calculate_loss = _real_world_calculate_loss
    try:
        with contextlib.redirect_stdout(captured):
            result = simulate_capacity(raw_params, target, **kwargs)
    except Exception as exc:
        return {'success': False, 'error': f'{type(exc).__name__}: {exc}'}
    finally:
        _pybamm_runner.calculate_loss = orig_calc_loss
        plt.close('all')
    if not result[0]:
        return {'success': False, 'error': str(result[1])}
    _success, _context, capacity, loss_list = result
    if isinstance(loss_list, list) and loss_list:
        loss_keys = list(loss_list[0].keys())
        clean = {k: float(sum(float(item[k]) for item in loss_list) / len(loss_list)) for k in loss_keys}
    elif isinstance(loss_list, dict):
        clean = {k: float(v) for k, v in loss_list.items()}
    else:
        return {'success': False, 'error': f'unexpected loss type {type(loss_list).__name__}'}
    total_mape = float(sum(clean[k] for k in ('Q_mape', 'I_mape', 'V_mape')))
    total_rmse = float(sum(clean[k] for k in ('Q_rmse', 'I_rmse', 'V_rmse')))
    return {
        'success': True,
        'total_mape': total_mape,
        'total_rmse': total_rmse,
        'loss': clean,
        'simulated_capacity': float(capacity),
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Bare black-box battery simulator oracle')
    parser.add_argument('--case-dir', required=True)
    parser.add_argument('--params', default=None)
    parser.add_argument('--params-path', default=None)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--max-evals', type=int, default=int(os.environ.get('BATTERY_MAX_EVALS', '100')))
    return parser.parse_args()


def main():
    args = parse_args()
    env_cap = os.environ.get('BATTERY_MAX_EVALS')
    cap = args.max_evals
    if env_cap is not None and env_cap.strip().isdigit():
        cap = min(cap, int(env_cap.strip()))
    case_dir = Path(args.case_dir).resolve()
    if not case_dir.is_dir():
        print(json.dumps({'success': False, 'error': f'case directory not found: {case_dir}'}, indent=2))
        raise SystemExit(1)
    case, target, spec = load_case(case_dir)
    search_keys = list(spec.get('parameter_space', {}).keys())
    try:
        raw_params = resolve_raw_params(args, search_keys)
    except Exception as exc:
        print(json.dumps({'success': False, 'error': f'{type(exc).__name__}: {exc}'}, indent=2))
        raise SystemExit(1)
    eval_id, eval_count = reserve_eval_id(case_dir, cap)
    if eval_id is None:
        print(json.dumps({
            'success': False,
            'budget_exhausted': True,
            'eval_count': cap,
            'max_evals': cap,
            'remaining_budget': 0,
        }, indent=2))
        return
    sim_res = run_bare_sim(raw_params, target, case, case_dir / '_bare_eval' / f'eval_{eval_id}', case['cycle_idxs'], search_keys)
    record = {
        'eval_id': eval_id,
        'success': bool(sim_res.get('success')),
        'total_mape': sim_res.get('total_mape'),
        'total_rmse': sim_res.get('total_rmse'),
        'loss': sim_res.get('loss'),
        'params': raw_params,
        'error': sim_res.get('error'),
    }
    append_ledger(case_dir, record)
    out = {
        'eval_id': eval_id,
        'eval_count': eval_count,
        'max_evals': cap,
        'remaining_budget': max(0, cap - eval_count),
        'success': bool(sim_res.get('success')),
        'total_mape': sim_res.get('total_mape'),
        'total_rmse': sim_res.get('total_rmse'),
        'loss': sim_res.get('loss'),
        'simulated_capacity': sim_res.get('simulated_capacity'),
        'error': sim_res.get('error'),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False, default=str))


if __name__ == '__main__':
    main()
