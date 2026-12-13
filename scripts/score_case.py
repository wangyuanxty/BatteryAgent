import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_common as B

def parse_args():
    parser = argparse.ArgumentParser(description='Score final_params.json with the official simulator')
    parser.add_argument('--case-dir', required=True)
    parser.add_argument('--truth-path', default=None)
    parser.add_argument('--no-baseline', action='store_true')
    return parser.parse_args()

def load_case(case_dir):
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
    case = {'charge_c_rate': charge, 'discharge_c_rate': discharge, 'param_name': spec['simulator']['parameter_set'], 'model_name': spec['simulator']['model'], 'cycle_idxs': cycle_idxs, 'task_type': spec.get('task_type')}
    target = []
    npz_path = case_dir / 'target.npz'
    if npz_path.exists():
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

def default_truth_path(case_dir, case_id):
    dataset = case_dir.name.split('__case_')[0]
    return Path(__file__).resolve().parents[1] / 'bench_truth' / dataset / f'case_{case_id}' / 'ground_truth.json'

def main():
    args = parse_args()
    case_dir = Path(args.case_dir).resolve()
    case, target, spec = load_case(case_dir)
    initial = spec.get('parameter_space', {})
    if not initial and (case_dir / 'initial_params.json').exists():
        initial = json.loads((case_dir / 'initial_params.json').read_text(encoding='utf-8'))
    allowed_keys = list(initial.keys()) if initial else B.SEARCH_KEYS
    final_params, params_error = B.load_final_params(case_dir / 'final_params.json', allowed_keys=allowed_keys)
    cycle_idxs = case.get('cycle_idxs') or [1]
    baseline = None if args.no_baseline else B.run_official({}, target, case, case_dir / '_harness' / 'baseline_sim', cycle_idxs=cycle_idxs, search_keys=allowed_keys)
    if final_params is None:
        final = {'success': False, 'error': params_error}
    else:
        final = B.run_official(final_params, target, case, case_dir / '_harness' / 'final_sim', cycle_idxs=cycle_idxs, search_keys=allowed_keys)
    baseline_mape = baseline.get('total_mape') if baseline and baseline.get('success') else None
    baseline_rmse = baseline.get('total_rmse') if baseline and baseline.get('success') else None
    final_mape = final.get('total_mape') if final.get('success') else None
    final_rmse = final.get('total_rmse') if final.get('success') else None
    status = 'ok' if final.get('success') else 'failed'
    truth_path = Path(args.truth_path) if args.truth_path else default_truth_path(case_dir, spec.get('case_id'))
    truth = None
    parameter_error = None
    if truth_path.exists():
        truth = json.loads(truth_path.read_text(encoding='utf-8'))
        if final_params and truth.get('parameter_change'):
            parameter_error = {}
            for key, true_value in truth['parameter_change'].items():
                got = final_params.get(key)
                parameter_error[key] = {'true': true_value, 'final': got, 'abs_error': None if got is None else abs(got - true_value)}
    record = {'case_id': spec.get('case_id'), 'status': status, 'param_name': case['param_name'], 'model_name': case['model_name'], 'target_cycle': spec.get('target_cycle'), 'baseline_total_mape': baseline_mape, 'final_total_mape': final_mape, 'improvement_mape_pct': B.pct_improvement(baseline_mape, final_mape), 'baseline_total_rmse': baseline_rmse, 'final_total_rmse': final_rmse, 'improvement_rmse_pct': B.pct_improvement(baseline_rmse, final_rmse), 'agent_turns': None, 'agent_cost_usd': None, 'agent_duration_s': None, 'error': final.get('error')}
    evaluation = {'summary': record, 'case_id': spec.get('case_id'), 'task_spec': spec, 'initial_params': initial, 'final_params': final_params, 'final_params_error': params_error, 'baseline': baseline, 'final': final, 'ground_truth': truth, 'parameter_error': parameter_error, 'agent': {'mode': 'score_only'}, 'files': sorted((p.name for p in case_dir.iterdir()))}
    (case_dir / 'evaluation.json').write_text(json.dumps(evaluation, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    B.append_summary(case_dir.parent, record)
    print(json.dumps(record, indent=2, ensure_ascii=False, default=str))
    if parameter_error:
        print(json.dumps({'parameter_error': parameter_error}, indent=2, ensure_ascii=False, default=str))

if __name__ == '__main__':
    main()