import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import physics_ops as P
import sensitivity_diag as D
import sim_core as B

DEFAULT_PROTOCOL_POOL = [
    {'id': 'cccv_0.2C_0.2C', 'charge_c_rate': 0.2, 'discharge_c_rate': 0.2},
    {'id': 'cccv_0.5C_0.5C', 'charge_c_rate': 0.5, 'discharge_c_rate': 0.5},
    {'id': 'cccv_1C_1C', 'charge_c_rate': 1.0, 'discharge_c_rate': 1.0},
    {'id': 'cccv_2C_1C', 'charge_c_rate': 2.0, 'discharge_c_rate': 1.0},
    {'id': 'cccv_2C_2C', 'charge_c_rate': 2.0, 'discharge_c_rate': 2.0},
    {'id': 'cccv_0.5C_2C', 'charge_c_rate': 0.5, 'discharge_c_rate': 2.0},
]


def _simulate_features_only(task):
    sim_params, case, save_dir_str, cycle_idxs, search_keys = task
    return B.run_forward_features(sim_params, case, Path(save_dir_str), cycle_idxs=cycle_idxs, search_keys=search_keys)


def _normalize_feature_diff(feat_a, feat_b):
    scales = {
        'q_dis_ah': max(abs(feat_b.get('q_dis_ah', 0.0)), 0.1),
        't_cc_s': max(abs(feat_b.get('t_cc_s', 0.0)), 60.0),
        't_cv_s': max(abs(feat_b.get('t_cv_s', 0.0)), 60.0),
        't_dis_s': max(abs(feat_b.get('t_dis_s', 0.0)), 60.0),
        'cc_ratio': 0.2,
        'v_cc_mid_v': 0.2,
        'v_dis_mid_v': 0.2,
        'v_dis_end_drop_v': max(abs(feat_b.get('v_dis_end_drop_v', 0.0)), 0.05),
        'i_cv_mid_a': max(abs(feat_b.get('i_cv_mid_a', 0.0)), 0.2),
    }
    return np.array([(float(feat_a.get(k, 0.0)) - float(feat_b.get(k, 0.0))) / scales[k] for k in B.FEATURE_KEYS], dtype=float)


def _protocol_jacobian(case_dir: Path, base, keys, z_anchor, proto, param_indices, workers=4):
    case = {
        'charge_c_rate': float(proto['charge_c_rate']),
        'discharge_c_rate': float(proto['discharge_c_rate']),
        'param_name': P.load_spec(case_dir)['simulator']['parameter_set'],
        'model_name': P.load_spec(case_dir)['simulator']['model'],
    }
    anchor_params = P.changed_params_only(P.z_to_params(z_anchor, base, keys), base)
    anchor_dir = case_dir / '_tool' / 'active_protocol' / proto['id'] / 'anchor'
    res0 = B.run_forward_features(anchor_params, case, anchor_dir, cycle_idxs=[1], search_keys=keys)
    if not res0.get('success'):
        return None, res0.get('error', 'anchor_failed')
    f0 = res0['features_sim']
    z_lo, z_hi = P.log_bounds(base, keys)
    tasks = []
    meta = []
    for pos, idx in enumerate(param_indices):
        key = keys[idx]
        step = min(0.15, P.warmup_step_for_key(key, base[key]))
        z_p = z_anchor.copy()
        if z_p[idx] + step <= z_hi[idx]:
            dz = step
        else:
            dz = -step
        z_p[idx] = float(np.clip(z_p[idx] + dz, z_lo[idx], z_hi[idx]))
        actual_dz = float(z_p[idx] - z_anchor[idx])
        if abs(actual_dz) < 1e-6:
            continue
        p_params = P.changed_params_only(P.z_to_params(z_p, base, keys), base)
        save_dir = case_dir / '_tool' / 'active_protocol' / proto['id'] / f'p_{pos}'
        tasks.append((p_params, case, str(save_dir), [1], keys))
        meta.append((idx, actual_dz))
    max_w = max(1, min(int(workers), len(tasks)))
    if max_w == 1:
        results = [_simulate_features_only(t) for t in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as pool:
            results = list(pool.map(_simulate_features_only, tasks))
    J_p = np.zeros((len(B.FEATURE_KEYS), len(keys)), dtype=float)
    valid_cols = 0
    for (idx, actual_dz), res in zip(meta, results):
        if not res.get('success'):
            continue
        df = _normalize_feature_diff(res['features_sim'], f0)
        J_p[:, idx] = df / actual_dz
        valid_cols += 1
    if valid_cols == 0:
        return None, 'all_perturbations_failed'
    return J_p, None


def _fim_metrics(F, eps=1e-4):
    d = F.shape[0]
    F_reg = F + eps * np.eye(d)
    sign, log_det = np.linalg.slogdet(F_reg)
    eigvals = np.linalg.eigvalsh(F)
    eigvals = np.maximum(eigvals, 0.0)
    s_max = float(np.sqrt(eigvals[-1])) if eigvals.size else 0.0
    s_min = float(np.sqrt(eigvals[0])) if eigvals.size else 0.0
    eff_rank = int(np.sum(np.sqrt(eigvals) > max(1e-3, 0.05 * s_max))) if s_max > 0 else 0
    cond = float(s_max / max(s_min, 1e-9)) if s_max > 1e-9 else float('inf')
    return {
        'log_det_fim': float(log_det) if sign > 0 else -1e9,
        'effective_rank': eff_rank,
        'condition_number': round(cond, 2) if np.isfinite(cond) else None,
    }


def _count_confounded(F):
    d = F.shape[0]
    diag = np.sqrt(np.maximum(np.diag(F), 0.0))
    count = 0
    for i in range(d):
        if diag[i] < 1e-4:
            continue
        for j in range(i + 1, d):
            if diag[j] < 1e-4:
                continue
            cos_sim = float(F[i, j] / (diag[i] * diag[j]))
            if abs(cos_sim) >= 0.88:
                count += 1
    return count


def select_next_protocol(case_dir: Path, pool=None, workers=4, eps=1e-4):
    spec = P.load_spec(case_dir)
    keys = P.ordered_keys(spec)
    base = P.base_params(spec)
    records = P.load_ledger(case_dir)
    best_state = P.load_best_state(case_dir)
    if best_state is not None:
        z_anchor = np.asarray(best_state['z'], dtype=float)
        J_cur, _, _ = D.fit_local_jacobian(records, best_state, keys)
    else:
        z_anchor = np.zeros(len(keys), dtype=float)
        J_cur = np.zeros((len(B.FEATURE_KEYS), len(keys)), dtype=float)
    F_cur = J_cur.T @ J_cur
    base_metrics = _fim_metrics(F_cur, eps=eps)
    base_confounded = _count_confounded(F_cur)
    pool_path = case_dir / 'protocol_pool.json'
    if pool is None:
        if pool_path.exists():
            pool = json.loads(pool_path.read_text(encoding='utf-8'))
        else:
            pool = list(DEFAULT_PROTOCOL_POOL)
    obs_c = (float(spec.get('charge_c_rate', -1)), float(spec.get('discharge_c_rate', -1)))
    param_indices = list(range(len(keys)))
    evaluated = []
    for proto in pool:
        p_c = (float(proto['charge_c_rate']), float(proto['discharge_c_rate']))
        if abs(p_c[0] - obs_c[0]) < 1e-6 and abs(p_c[1] - obs_c[1]) < 1e-6:
            continue
        J_p, err = _protocol_jacobian(case_dir, base, keys, z_anchor, proto, param_indices, workers=workers)
        if J_p is None:
            evaluated.append({
                'protocol_id': proto['id'],
                'charge_c_rate': p_c[0],
                'discharge_c_rate': p_c[1],
                'feasible': False,
                'error': err,
                'd_opt_gain': -1e9,
            })
            continue
        F_new = F_cur + J_p.T @ J_p
        m_new = _fim_metrics(F_new, eps=eps)
        new_confounded = _count_confounded(F_new)
        gain = float(m_new['log_det_fim'] - base_metrics['log_det_fim'])
        evaluated.append({
            'protocol_id': proto['id'],
            'charge_c_rate': p_c[0],
            'discharge_c_rate': p_c[1],
            'feasible': True,
            'd_opt_gain': round(gain, 4),
            'new_log_det_fim': round(m_new['log_det_fim'], 4),
            'new_effective_rank': m_new['effective_rank'],
            'rank_gain': m_new['effective_rank'] - base_metrics['effective_rank'],
            'new_condition_number': m_new['condition_number'],
            'confounded_pairs_before': base_confounded,
            'confounded_pairs_after': new_confounded,
            'confounded_pairs_resolved': base_confounded - new_confounded,
        })
    evaluated.sort(key=lambda x: (x['feasible'], x['d_opt_gain']), reverse=True)
    recommended = evaluated[0] if evaluated and evaluated[0]['feasible'] else None
    report = {
        'status': 'ok',
        'observed_protocol': {'charge_c_rate': obs_c[0], 'discharge_c_rate': obs_c[1]},
        'baseline_identifiability': {
            'log_det_fim': round(base_metrics['log_det_fim'], 4),
            'effective_rank': base_metrics['effective_rank'],
            'condition_number': base_metrics['condition_number'],
            'confounded_pairs': base_confounded,
        },
        'recommended_next_protocol': recommended,
        'ranked_candidates': evaluated,
    }
    (case_dir / 'active_protocol_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description='Fisher D-optimal active diagnostic protocol selector')
    parser.add_argument('--case-dir', required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    report = select_next_protocol(Path(args.case_dir).resolve(), workers=args.workers)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
