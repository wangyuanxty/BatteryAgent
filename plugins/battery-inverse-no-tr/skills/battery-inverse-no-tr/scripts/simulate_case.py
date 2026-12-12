import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
from pathlib import Path

os.environ['MPLBACKEND'] = 'Agg'

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import physics_ops as P
import sim_core as B


def parse_args():
    parser = argparse.ArgumentParser(description='Feasibility-gated battery simulator and calibration operator')
    parser.add_argument('--case-dir', required=True)
    parser.add_argument('--params', default=None)
    parser.add_argument('--params-path', default=None)
    parser.add_argument('--log-delta', default=None)
    parser.add_argument('--candidate-index', type=int, default=None)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--warmup', action='store_true')
    parser.add_argument('--diagnose', action='store_true')
    parser.add_argument('--propose', action='store_true')
    parser.add_argument('--subspace', default=None)
    parser.add_argument('--mode', default='auto', choices=['auto', 'lm', 'surrogate', 'escape', 'backtrack'])
    parser.add_argument('--radius', type=float, default=None)
    parser.add_argument('--backtrack', action='store_true')
    parser.add_argument('--max-evals', type=int, default=int(os.environ.get('BATTERY_MAX_EVALS', '100')))
    parser.add_argument('--warmup-workers', type=int, default=int(os.environ.get('BATTERY_WARMUP_WORKERS', '4')))
    return parser.parse_args()


def load_case(case_dir: Path):
    spec = P.load_spec(case_dir)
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
    cycle_idxs = spec.get('target_cycles') or [int(spec.get('target_cycle', 1))]
    cycle_idxs = [int(c) for c in cycle_idxs]
    case = {
        'charge_c_rate': charge,
        'discharge_c_rate': discharge,
        'param_name': spec['simulator']['parameter_set'],
        'model_name': spec['simulator']['model'],
        'cycle_idxs': cycle_idxs,
        'task_type': spec.get('task_type'),
    }
    target = []
    npz_path = case_dir / 'target.npz'
    if npz_path.exists():
        loaded = np.load(npz_path)
        try:
            max_idx = max(max(cycle_idxs) + 1, 2)
            for idx in range(max_idx):
                keys = [f'cycle_{idx}_time', f'cycle_{idx}_current', f'cycle_{idx}_voltage', f'cycle_{idx}_capacity']
                if all(key in loaded for key in keys):
                    target.append({
                        'time_in_s': loaded[keys[0]],
                        'current_in_A': loaded[keys[1]],
                        'voltage_in_V': loaded[keys[2]],
                        'discharge_capacity_in_Ah': loaded[keys[3]],
                    })
                else:
                    target.append(None)
        finally:
            loaded.close()
    else:
        data = np.loadtxt(case_dir / 'target.csv', delimiter=',', skiprows=1)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        target = [None, {
            'time_in_s': data[:, 0],
            'current_in_A': data[:, 1],
            'voltage_in_V': data[:, 2],
            'discharge_capacity_in_Ah': data[:, 3],
        }]
    return case, target, spec


def fail(message, **extra):
    payload = {'success': False, 'error': message}
    payload.update(extra)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    raise SystemExit(1)


def parse_json_arg(raw_text, label):
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        fail(f'{label} is not valid JSON: {exc}')
    if isinstance(data, dict) and isinstance(data.get('params'), dict):
        data = data['params']
    if not isinstance(data, dict):
        fail(f'{label} must be a JSON object')
    return data


def validate_numeric_dict(data, allowed):
    invalid_keys = sorted(key for key in data if key not in allowed)
    if invalid_keys:
        fail('parameters are outside task_spec.parameter_space', invalid_keys=invalid_keys, allowed_keys=sorted(allowed))
    clean = {}
    for key, value in data.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            fail(f'parameter value is not numeric: {key}', value=value, allowed_keys=sorted(allowed))
        value = float(value)
        if not math.isfinite(value):
            fail(f'parameter value is not finite: {key}', value=value)
        clean[key] = value
    return clean


def evaluate_one(case_dir: Path, case, target, base, keys, raw_params, tag='trial', max_evals=100):
    records = P.load_ledger(case_dir)
    if len(records) >= max_evals:
        return {
            'success': False,
            'budget_exhausted': True,
            'eval_count': len(records),
            'max_evals': max_evals,
            'best_state': P.load_best_state(case_dir),
            'error': f'evaluation budget exhausted ({len(records)}/{max_evals})',
        }
    full_params, projected = P.project_params(raw_params, base)
    z = P.params_to_z(full_params, base, keys)
    sim_params = P.changed_params_only(full_params, base)
    eval_id = len(records) + 1
    save_dir = case_dir / '_tool' / 'simulate'
    result = B.run_official(sim_params, target, case, save_dir, cycle_idxs=case.get('cycle_idxs'), search_keys=keys)
    record = {
        'eval_id': eval_id,
        'tag': tag,
        'success': bool(result.get('success')),
        'params': full_params,
        'z': [float(x) for x in z],
        'projected_keys': projected,
        'total_mape': result.get('total_mape'),
        'total_rmse': result.get('total_rmse'),
        'loss': result.get('loss', {}),
        'simulated_capacity': result.get('simulated_capacity'),
        'target_capacity': result.get('target_capacity'),
        'features_sim': result.get('features_sim', {}),
        'features_obs': result.get('features_obs', {}),
        'feature_residuals': result.get('feature_residuals', {}),
        'normalized_residuals': result.get('normalized_residuals', {}),
        'error': result.get('error'),
    }
    P.append_ledger(case_dir, record)
    improved, best_state = P.update_best_if_improved(case_dir, record, base)
    payload = {
        'eval_id': eval_id,
        'eval_count': eval_id,
        'remaining_budget': max(0, max_evals - eval_id),
        'tag': tag,
        'success': record['success'],
        'improved_best': improved,
        'projected_keys': projected,
        'total_mape': record['total_mape'],
        'total_rmse': record['total_rmse'],
        'loss': record['loss'],
        'simulated_capacity': record['simulated_capacity'],
        'target_capacity': record['target_capacity'],
        'feature_residuals': record['feature_residuals'],
        'normalized_residuals': record['normalized_residuals'],
        'best_total_mape': best_state['total_mape'] if best_state else None,
        'best_total_rmse': best_state['total_rmse'] if best_state else None,
        'best_eval_id': best_state['eval_id'] if best_state else None,
    }
    if result.get('error'):
        payload['error'] = result['error']
    return payload


def _warmup_worker(task):
    sim_params, target, case, save_dir_str, cycle_idxs, search_keys = task
    return B.run_official(sim_params, target, case, Path(save_dir_str), cycle_idxs=cycle_idxs, search_keys=search_keys)


def _record_result(case_dir: Path, base, keys, raw_params, result, tag, max_evals):
    records = P.load_ledger(case_dir)
    if len(records) >= max_evals:
        return {
            'success': False,
            'budget_exhausted': True,
            'eval_count': len(records),
            'max_evals': max_evals,
            'best_state': P.load_best_state(case_dir),
            'error': f'evaluation budget exhausted ({len(records)}/{max_evals})',
        }
    full_params, projected = P.project_params(raw_params, base)
    z = P.params_to_z(full_params, base, keys)
    eval_id = len(records) + 1
    record = {
        'eval_id': eval_id,
        'tag': tag,
        'success': bool(result.get('success')),
        'params': full_params,
        'z': [float(x) for x in z],
        'projected_keys': projected,
        'total_mape': result.get('total_mape'),
        'total_rmse': result.get('total_rmse'),
        'loss': result.get('loss', {}),
        'simulated_capacity': result.get('simulated_capacity'),
        'target_capacity': result.get('target_capacity'),
        'features_sim': result.get('features_sim', {}),
        'features_obs': result.get('features_obs', {}),
        'feature_residuals': result.get('feature_residuals', {}),
        'normalized_residuals': result.get('normalized_residuals', {}),
        'error': result.get('error'),
    }
    P.append_ledger(case_dir, record)
    improved, best_state = P.update_best_if_improved(case_dir, record, base)
    payload = {
        'eval_id': eval_id,
        'eval_count': eval_id,
        'remaining_budget': max(0, max_evals - eval_id),
        'tag': tag,
        'success': record['success'],
        'improved_best': improved,
        'projected_keys': projected,
        'total_mape': record['total_mape'],
        'total_rmse': record['total_rmse'],
        'loss': record['loss'],
        'simulated_capacity': record['simulated_capacity'],
        'target_capacity': record['target_capacity'],
        'feature_residuals': record['feature_residuals'],
        'normalized_residuals': record['normalized_residuals'],
        'best_total_mape': best_state['total_mape'] if best_state else None,
        'best_total_rmse': best_state['total_rmse'] if best_state else None,
        'best_eval_id': best_state['eval_id'] if best_state else None,
    }
    if result.get('error'):
        payload['error'] = result['error']
    return payload


def _run_parallel_batch(case_dir: Path, case, target, base, keys, specs, workers, max_evals, prefix):
    if not specs:
        return []
    remaining = max(0, max_evals - len(P.load_ledger(case_dir)))
    specs = specs[:remaining]
    if not specs:
        return []
    tasks = []
    for i, item in enumerate(specs):
        full_params, _ = P.project_params(item['params'], base)
        sim_params = P.changed_params_only(full_params, base)
        save_dir = case_dir / '_tool' / 'warmup' / f'{prefix}_{i}'
        tasks.append((sim_params, target, case, str(save_dir), case.get('cycle_idxs'), keys))
    max_w = max(1, min(int(workers), len(tasks)))
    if max_w == 1:
        raw_results = [_warmup_worker(t) for t in tasks]
    else:
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as pool:
                raw_results = list(pool.map(_warmup_worker, tasks))
        except Exception:
            raw_results = [_warmup_worker(t) for t in tasks]
    outputs = []
    for item, res in zip(specs, raw_results):
        payload = _record_result(case_dir, base, keys, item['params'], res, item['tag'], max_evals)
        outputs.append((item, payload))
    return outputs


def run_warmup(case_dir: Path, case, target, base, keys, max_evals, warmup_workers=4):
    records = P.load_ledger(case_dir)
    results = []
    if not records:
        res0 = evaluate_one(case_dir, case, target, base, keys, {}, tag='baseline', max_evals=max_evals)
        results.append(res0)
    current_records = P.load_ledger(case_dir)
    primary_specs = []
    for idx, key in enumerate(keys):
        delta = P.warmup_step_for_key(key, base[key])
        for sign, label in ((1.0, 'plus'), (-1.0, 'minus')):
            z_cand = np.zeros(len(keys), dtype=float)
            z_cand[idx] = sign * delta
            if P.is_near_duplicate(z_cand, current_records, tol=1e-3):
                continue
            cand_params = P.z_to_params(z_cand, base, keys)
            primary_specs.append({
                'idx': idx,
                'sign': sign,
                'delta': delta,
                'label': label,
                'tag': f'warmup_{label}',
                'params': cand_params,
            })
    primary_out = _run_parallel_batch(case_dir, case, target, base, keys, primary_specs, warmup_workers, max_evals, 'p')
    fallback_specs = []
    current_records = P.load_ledger(case_dir)
    for item, payload in primary_out:
        results.append(payload)
        if not payload.get('success') and not payload.get('budget_exhausted'):
            z_half = np.zeros(len(keys), dtype=float)
            z_half[item['idx']] = 0.5 * item['sign'] * item['delta']
            if not P.is_near_duplicate(z_half, current_records, tol=1e-3):
                fallback_specs.append({
                    'tag': f"warmup_{item['label']}_half",
                    'params': P.z_to_params(z_half, base, keys),
                })
    fallback_out = _run_parallel_batch(case_dir, case, target, base, keys, fallback_specs, warmup_workers, max_evals, 'h')
    for _, payload in fallback_out:
        results.append(payload)
    best_state = P.load_best_state(case_dir)
    all_records = P.load_ledger(case_dir)
    success_count = sum(1 for r in all_records if r.get('success'))
    return {
        'mode': 'warmup',
        'eval_count': len(all_records),
        'remaining_budget': max(0, max_evals - len(all_records)),
        'successful_evals': success_count,
        'failed_evals': len(all_records) - success_count,
        'best_total_mape': best_state['total_mape'] if best_state else None,
        'best_total_rmse': best_state['total_rmse'] if best_state else None,
        'best_eval_id': best_state['eval_id'] if best_state else None,
        'best_feature_residuals': best_state.get('feature_residuals', {}) if best_state else {},
        'runs_executed': len(results),
        'warmup_workers': warmup_workers,
    }


def resolve_candidate_params(args, case_dir: Path, base, keys):
    allowed = set(keys)
    if args.candidate_index is not None:
        cand_path = case_dir / P.CANDIDATES_FILE
        if not cand_path.exists():
            fail(f'candidates file not found: {cand_path}')
        payload = json.loads(cand_path.read_text(encoding='utf-8'))
        candidates = payload.get('candidates', [])
        if args.candidate_index < 0 or args.candidate_index >= len(candidates):
            fail(f'candidate-index out of range: {args.candidate_index}', num_candidates=len(candidates))
        return validate_numeric_dict(candidates[args.candidate_index]['params'], allowed)
    if args.log_delta is not None:
        deltas = validate_numeric_dict(parse_json_arg(args.log_delta, '--log-delta'), allowed)
        best = P.load_best_state(case_dir)
        anchor = best['params'] if best else base
        z = P.params_to_z(anchor, base, keys)
        for i, k in enumerate(keys):
            if k in deltas:
                z[i] += deltas[k]
        return P.z_to_params(z, base, keys)
    if args.params is not None:
        return validate_numeric_dict(parse_json_arg(args.params, '--params'), allowed)
    if args.params_path is not None:
        path = Path(args.params_path)
        if not path.exists():
            fail(f'params file not found: {path}')
        return validate_numeric_dict(parse_json_arg(path.read_text(encoding='utf-8'), '--params-path'), allowed)
    if args.baseline:
        return {}
    path = case_dir / 'final_params.json'
    if path.exists():
        return validate_numeric_dict(parse_json_arg(path.read_text(encoding='utf-8'), 'final_params.json'), allowed)
    return {}


def main():
    args = parse_args()
    env_cap = os.environ.get('BATTERY_MAX_EVALS')
    if env_cap is not None and env_cap.strip().isdigit():
        args.max_evals = min(args.max_evals, int(env_cap.strip()))
    case_dir = Path(args.case_dir).resolve()
    if not case_dir.is_dir():
        fail(f'case directory not found: {case_dir}')
    if args.diagnose:
        import sensitivity_diag
        report = sensitivity_diag.build_diagnostic(case_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if args.propose:
        import trust_region_step
        subspace = [s.strip() for s in args.subspace.split(',') if s.strip()] if args.subspace else None
        proposal = trust_region_step.propose_steps(case_dir, subspace=subspace, mode=args.mode, radius=args.radius)
        print(json.dumps(proposal, indent=2, ensure_ascii=False))
        return
    case, target, spec = load_case(case_dir)
    keys = P.ordered_keys(spec)
    base = P.base_params(spec)
    if args.warmup:
        summary = run_warmup(case_dir, case, target, base, keys, args.max_evals, warmup_workers=args.warmup_workers)
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return
    raw_params = resolve_candidate_params(args, case_dir, base, keys)
    tag = 'baseline' if args.baseline and args.params is None and args.log_delta is None and args.candidate_index is None else 'trial'
    payload = evaluate_one(case_dir, case, target, base, keys, raw_params, tag=tag, max_evals=args.max_evals)
    if not payload.get('success') and not payload.get('budget_exhausted') and args.backtrack:
        best = P.load_best_state(case_dir)
        if best is not None:
            z_best = np.asarray(best['z'], dtype=float)
            full_fail, _ = P.project_params(raw_params, base)
            z_fail = P.params_to_z(full_fail, base, keys)
            z_mid = 0.5 * (z_best + z_fail)
            mid_params = P.z_to_params(z_mid, base, keys)
            bt_payload = evaluate_one(case_dir, case, target, base, keys, mid_params, tag='backtrack', max_evals=args.max_evals)
            payload['backtrack_result'] = bt_payload
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
