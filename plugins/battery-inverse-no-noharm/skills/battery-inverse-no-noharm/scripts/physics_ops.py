import json
import math
import os
from pathlib import Path

import numpy as np

LEDGER_FILE = 'ledger.jsonl'
BEST_STATE_FILE = 'best_state.json'
CANDIDATES_FILE = 'candidates.json'


def load_spec(case_dir: Path):
    return json.loads((case_dir / 'task_spec.json').read_text(encoding='utf-8'))


def ordered_keys(spec):
    return list(spec.get('parameter_space', {}).keys())


def base_params(spec):
    return {k: float(v) for k, v in spec.get('parameter_space', {}).items()}


def parameter_bounds(base):
    bounds = {}
    for key, val in base.items():
        low_key = key.lower()
        if 'porosity' in low_key:
            lo = max(0.05, val - 0.20)
            hi = min(0.85, val + 0.20)
        elif 'bruggeman' in low_key:
            lo = 1.0
            hi = 4.0
        elif 'particle radius' in low_key:
            lo = max(1e-8, val * 0.25)
            hi = val * 3.5
        elif 'separator thickness' in low_key:
            lo = max(1e-6, val * 0.30)
            hi = val * 3.0
        elif 'electrode thickness' in low_key:
            lo = max(1e-6, val * 0.40)
            hi = val * 2.5
        elif 'electrode width' in low_key:
            lo = max(1e-3, val * 0.15)
            hi = val * 8.0
        elif 'temperature' in low_key:
            lo = 273.15
            hi = 343.15
        elif 'open-circuit potential' in low_key:
            lo = max(0.05, val - 0.30)
            hi = min(1.50, val + 0.50)
        elif 'sei resistivity' in low_key:
            lo = max(1.0, val * 0.05)
            hi = val * 20.0
        elif 'sei' in low_key and ('diffusivity' in low_key or 'exchange current' in low_key or 'rate constant' in low_key or 'conductivity' in low_key):
            lo = max(1e-30, val * 1e-4)
            hi = val * 1e4
        else:
            lo = max(1e-12, val * 0.20)
            hi = val * 5.0
        bounds[key] = (float(lo), float(hi))
    return bounds


def log_bounds(base, keys):
    p_bounds = parameter_bounds(base)
    lo = np.array([math.log(p_bounds[k][0] / base[k]) for k in keys], dtype=float)
    hi = np.array([math.log(p_bounds[k][1] / base[k]) for k in keys], dtype=float)
    return lo, hi


def params_to_z(params, base, keys):
    z = np.zeros(len(keys), dtype=float)
    for i, k in enumerate(keys):
        val = float(params.get(k, base[k]))
        z[i] = math.log(max(val, 1e-15) / base[k])
    return z


def z_to_params(z, base, keys):
    out = {}
    for i, k in enumerate(keys):
        out[k] = float(base[k] * math.exp(float(z[i])))
    return out


def ablation_mode():
    return os.environ.get('BATTERY_ABLATION', 'full').strip().lower() or 'full'


def project_params(raw_params, base):
    bounds = parameter_bounds(base)
    merged = dict(base)
    projected = {}
    skip_clip = ablation_mode() == 'no_noharm'
    for k, v in raw_params.items():
        if k not in base:
            continue
        val = float(v)
        lo, hi = bounds[k]
        clipped = val if skip_clip else min(max(val, lo), hi)
        if not math.isclose(clipped, val, rel_tol=1e-12, abs_tol=1e-15):
            projected[k] = {'requested': val, 'projected': clipped, 'bounds': [lo, hi]}
        merged[k] = clipped
    return merged, projected


def changed_params_only(full_params, base):
    diff = {}
    for k, v in full_params.items():
        if k in base and not math.isclose(float(v), float(base[k]), rel_tol=1e-9, abs_tol=1e-14):
            diff[k] = float(v)
    return diff


def load_ledger(case_dir: Path):
    path = case_dir / LEDGER_FILE
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def append_ledger(case_dir: Path, record):
    path = case_dir / LEDGER_FILE
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def load_best_state(case_dir: Path):
    path = case_dir / BEST_STATE_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError:
        return None


def update_best_if_improved(case_dir: Path, record, base):
    if ablation_mode() == 'no_noharm':
        if record.get('params'):
            submission = changed_params_only(record['params'], base)
            (case_dir / 'final_params.json').write_text(json.dumps(submission, indent=2, ensure_ascii=False), encoding='utf-8')
        if not record.get('success'):
            return False, load_best_state(case_dir)
        state = {
            'eval_id': record['eval_id'],
            'total_mape': float(record['total_mape']),
            'total_rmse': float(record['total_rmse']),
            'loss': record.get('loss', {}),
            'params': record['params'],
            'z': record['z'],
            'features_sim': record.get('features_sim', {}),
            'features_obs': record.get('features_obs', {}),
            'feature_residuals': record.get('feature_residuals', {}),
            'normalized_residuals': record.get('normalized_residuals', {}),
        }
        (case_dir / BEST_STATE_FILE).write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
        return True, state
    if not record.get('success'):
        return False, load_best_state(case_dir)
    current = load_best_state(case_dir)
    cand_mape = float(record['total_mape'])
    cand_rmse = float(record['total_rmse'])
    improved = False
    if current is None:
        improved = True
    else:
        best_mape = float(current['total_mape'])
        best_rmse = float(current['total_rmse'])
        if cand_mape < best_mape - 1e-12 or (math.isclose(cand_mape, best_mape, rel_tol=1e-9, abs_tol=1e-12) and cand_rmse < best_rmse - 1e-12):
            improved = True
    if improved:
        state = {
            'eval_id': record['eval_id'],
            'total_mape': cand_mape,
            'total_rmse': cand_rmse,
            'loss': record.get('loss', {}),
            'params': record['params'],
            'z': record['z'],
            'features_sim': record.get('features_sim', {}),
            'features_obs': record.get('features_obs', {}),
            'feature_residuals': record.get('feature_residuals', {}),
            'normalized_residuals': record.get('normalized_residuals', {}),
        }
        (case_dir / BEST_STATE_FILE).write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding='utf-8')
        submission = changed_params_only(record['params'], base)
        (case_dir / 'final_params.json').write_text(json.dumps(submission, indent=2, ensure_ascii=False), encoding='utf-8')
        return True, state
    if not (case_dir / 'final_params.json').exists() and current is not None:
        submission = changed_params_only(current['params'], base)
        (case_dir / 'final_params.json').write_text(json.dumps(submission, indent=2, ensure_ascii=False), encoding='utf-8')
    return False, current


def warmup_step_for_key(key, val):
    low_key = key.lower()
    if 'porosity' in low_key:
        delta = min(0.035 / max(val, 0.1), 0.14)
        return float(delta)
    if 'bruggeman' in low_key:
        return 0.18
    if 'particle radius' in low_key:
        return 0.25
    if 'thickness' in low_key:
        return 0.15
    if 'electrode width' in low_key:
        return 0.25
    if 'temperature' in low_key:
        return 0.03
    if 'open-circuit potential' in low_key:
        return 0.12
    if 'sei resistivity' in low_key:
        return 0.40
    if 'sei' in low_key and ('diffusivity' in low_key or 'exchange current' in low_key or 'rate constant' in low_key or 'conductivity' in low_key):
        return 0.80
    return 0.15


def is_near_duplicate(z_cand, records, tol=1e-3):
    for rec in records:
        z_prev = rec.get('z')
        if z_prev is None or len(z_prev) != len(z_cand):
            continue
        if float(np.linalg.norm(np.asarray(z_prev, dtype=float) - z_cand)) < tol:
            return True
    return False
