import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import physics_ops as P
import sim_core as B


def active_feature_keys(best_state):
    if best_state and best_state.get('normalized_residuals'):
        keys = list(best_state['normalized_residuals'].keys())
        if set(keys) == set(B.FEATURE_KEYS):
            return list(B.FEATURE_KEYS)
        return sorted(keys)
    return list(B.FEATURE_KEYS)


def fit_local_jacobian(records, best_state, keys, ridge=1e-3):
    feat_keys = active_feature_keys(best_state)
    valid = [r for r in records if r.get('success') and r.get('z') is not None and r.get('normalized_residuals')]
    d = len(keys)
    m = len(feat_keys)
    if best_state is None or len(valid) < 2:
        return np.zeros((m, d), dtype=float), np.zeros(m, dtype=float), 0
    z_best = np.asarray(best_state['z'], dtype=float)
    r_best = np.array([float(best_state.get('normalized_residuals', {}).get(fk, 0.0)) for fk in feat_keys], dtype=float)
    dz_rows = []
    dr_rows = []
    dists = []
    for rec in valid:
        z_k = np.asarray(rec['z'], dtype=float)
        dz = z_k - z_best
        dist = float(np.linalg.norm(dz))
        if dist < 1e-9:
            continue
        r_k = np.array([float(rec.get('normalized_residuals', {}).get(fk, 0.0)) for fk in feat_keys], dtype=float)
        dz_rows.append(dz)
        dr_rows.append(r_k - r_best)
        dists.append(dist)
    if not dz_rows:
        return np.zeros((m, d), dtype=float), r_best, 0
    dZ = np.vstack(dz_rows)
    dR = np.vstack(dr_rows)
    dists_arr = np.asarray(dists, dtype=float)
    sigma = max(0.25, float(np.median(dists_arr)))
    weights = np.exp(-0.5 * (dists_arr / sigma) ** 2)
    W_sqrt = np.sqrt(weights)[:, None]
    Zw = dZ * W_sqrt
    Rw = dR * W_sqrt
    A = Zw.T @ Zw + ridge * np.eye(d)
    RHS = Zw.T @ Rw
    J_T = np.linalg.solve(A, RHS)
    return J_T.T, r_best, len(dz_rows)


def compute_stagnation(records, best_state):
    if not records or best_state is None:
        return 0
    best_id = int(best_state.get('eval_id', 0))
    return sum(
        1
        for r in records
        if int(r.get('eval_id', 0)) > best_id and not str(r.get('tag', '')).startswith('warmup') and r.get('tag') != 'baseline'
    )


def build_diagnostic(case_dir: Path):
    spec = P.load_spec(case_dir)
    keys = P.ordered_keys(spec)
    base = P.base_params(spec)
    records = P.load_ledger(case_dir)
    best_state = P.load_best_state(case_dir)
    if not records or best_state is None:
        return {
            'status': 'empty',
            'eval_count': len(records),
            'message': 'run simulate_case.py --warmup first',
        }
    feat_keys = active_feature_keys(best_state)
    J, r_best, n_neighbors = fit_local_jacobian(records, best_state, keys)
    d = len(keys)
    fim = J.T @ J
    svals = np.linalg.svd(J, compute_uv=False)
    s_max = float(svals[0]) if svals.size > 0 else 0.0
    s_min = float(svals[-1]) if svals.size > 0 else 0.0
    cond = float(s_max / max(s_min, 1e-9)) if s_max > 1e-9 else float('inf')
    eff_rank = int(np.sum(svals > max(1e-3, 0.05 * s_max))) if s_max > 0 else 0
    sign_det, log_det = np.linalg.slogdet(fim + 1e-6 * np.eye(d))
    log_det_fim = float(log_det) if sign_det > 0 else -1e9
    col_norms = np.linalg.norm(J, axis=0)
    neg_grad = -(J.T @ r_best)
    z_best = np.asarray(best_state['z'], dtype=float)
    z_lo, z_hi = P.log_bounds(base, keys)
    warmup_best = {}
    for rec in records:
        if not rec.get('success') or not str(rec.get('tag', '')).startswith('warmup') or rec.get('z') is None or rec.get('total_mape') is None:
            continue
        z_r = np.asarray(rec['z'], dtype=float)
        nz = np.where(np.abs(z_r) > 1e-9)[0]
        if nz.size != 1:
            continue
        idx = int(nz[0])
        mape_r = float(rec['total_mape'])
        prev = warmup_best.get(idx)
        if prev is None or mape_r < prev[0]:
            warmup_best[idx] = (mape_r, '+1' if z_r[idx] > 0 else '-1')
    param_stats = []
    for i, key in enumerate(keys):
        norm_i = float(col_norms[i])
        align_i = float(neg_grad[i])
        direction = '+1' if align_i >= 0 else '-1'
        headroom = float(z_hi[i] - z_best[i]) if align_i >= 0 else float(z_best[i] - z_lo[i])
        top_feat_idx = int(np.argmax(np.abs(J[:, i]))) if norm_i > 1e-9 else 0
        wb = warmup_best.get(i)
        param_stats.append({
            'key': key,
            'current_value': float(best_state['params'][key]),
            'z_best': float(z_best[i]),
            'sensitivity_norm': round(norm_i, 4),
            'residual_alignment': round(align_i, 4),
            'recommended_direction': direction,
            'bound_headroom_z': round(headroom, 4),
            'dominant_feature': feat_keys[top_feat_idx],
            'dominant_jacobian_entry': round(float(J[top_feat_idx, i]), 4),
            'warmup_best_mape': round(wb[0], 4) if wb is not None else None,
            'warmup_best_direction': wb[1] if wb is not None else None,
        })
    param_stats_sorted = sorted(param_stats, key=lambda item: abs(item['residual_alignment']) + 0.1 * item['sensitivity_norm'], reverse=True)
    confounded_pairs = []
    for i in range(d):
        if col_norms[i] < 1e-4:
            continue
        for j in range(i + 1, d):
            if col_norms[j] < 1e-4:
                continue
            cos_sim = float(np.dot(J[:, i], J[:, j]) / (col_norms[i] * col_norms[j]))
            if abs(cos_sim) >= 0.88:
                confounded_pairs.append({
                    'param_a': keys[i],
                    'param_b': keys[j],
                    'cosine_similarity': round(cos_sim, 4),
                })
    active_subspace = []
    for item in param_stats_sorted:
        if len(active_subspace) >= 3:
            break
        if item['bound_headroom_z'] < 1e-3 and abs(item['residual_alignment']) > 0:
            continue
        active_subspace.append(item['key'])
    if not active_subspace:
        active_subspace = [item['key'] for item in param_stats_sorted[:3]]
    escape_subspace = [item['key'] for item in param_stats_sorted if item['key'] not in active_subspace][:3]
    total_evals = len(records)
    recent = records[-6:]
    recent_crashes = sum(1 for r in recent if not r.get('success'))
    crash_rate = float(sum(1 for r in records if not r.get('success')) / max(total_evals, 1))
    stagnation = compute_stagnation(records, best_state)
    best_mape = float(best_state['total_mape'])
    if recent_crashes >= 3:
        regime = 'CRASH_PRONE'
    elif stagnation >= 5:
        regime = 'STAGNATED'
    elif best_mape > 25.0:
        regime = 'HIGH_RESIDUAL'
    else:
        regime = 'LOCAL_REFINEMENT'
    feat_res_ranked = sorted(
        [{'feature': fk, 'raw_diff': round(float(best_state.get('feature_residuals', {}).get(fk, 0.0)), 4), 'norm_residual': round(float(best_state.get('normalized_residuals', {}).get(fk, 0.0)), 4)} for fk in feat_keys],
        key=lambda x: abs(x['norm_residual']),
        reverse=True,
    )
    if P.ablation_mode() == 'no_jacobian':
        return {
            'status': 'ok',
            'ablation': 'no_jacobian',
            'eval_count': total_evals,
            'regime': regime,
            'stagnation_steps': stagnation,
            'crash_rate': round(crash_rate, 4),
            'best_eval_id': best_state['eval_id'],
            'best_total_mape': round(best_mape, 4),
            'best_total_rmse': round(float(best_state['total_rmse']), 4),
            'best_loss': {k: round(float(v), 4) for k, v in best_state.get('loss', {}).items()},
            'top_feature_residuals': feat_res_ranked[:5],
        }
    return {
        'status': 'ok',
        'eval_count': total_evals,
        'neighbors_used': n_neighbors,
        'regime': regime,
        'stagnation_steps': stagnation,
        'crash_rate': round(crash_rate, 4),
        'recent_crashes_last_6': recent_crashes,
        'best_eval_id': best_state['eval_id'],
        'best_total_mape': round(best_mape, 4),
        'best_total_rmse': round(float(best_state['total_rmse']), 4),
        'best_loss': {k: round(float(v), 4) for k, v in best_state.get('loss', {}).items()},
        'identifiability': {
            'effective_rank': eff_rank,
            'condition_number': round(cond, 2) if np.isfinite(cond) else None,
            'log_det_fim': round(log_det_fim, 4),
            'top_singular_values': [round(float(x), 4) for x in svals[:5]],
        },
        'top_feature_residuals': feat_res_ranked[:5],
        'recommended_active_subspace': active_subspace,
        'recommended_escape_subspace': escape_subspace,
        'confounded_pairs': confounded_pairs[:6],
        'parameter_diagnostics': param_stats_sorted,
    }


def main():
    parser = argparse.ArgumentParser(description='Empirical Jacobian and Fisher identifiability diagnostic')
    parser.add_argument('--case-dir', required=True)
    args = parser.parse_args()
    report = build_diagnostic(Path(args.case_dir).resolve())
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
