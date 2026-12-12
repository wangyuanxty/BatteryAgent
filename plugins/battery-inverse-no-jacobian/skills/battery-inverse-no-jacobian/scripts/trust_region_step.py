import argparse
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import physics_ops as P


def clip_to_trust_region(dz, radius):
    norm = float(np.linalg.norm(dz))
    if norm > radius and norm > 1e-12:
        return dz * (radius / norm)
    return dz


def solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius):
    valid = [r for r in records if r.get('success') and r.get('z') is not None and r.get('total_mape') is not None]
    if len(valid) < len(sub_idx) + 2:
        return []
    z_best = np.asarray(best_state['z'], dtype=float)
    y_best = math.log1p(max(float(best_state['total_mape']), 0.0))
    Z_rows = []
    Y_vals = []
    dists = []
    for rec in valid:
        zk = np.asarray(rec['z'], dtype=float)
        dz = zk - z_best
        dist = float(np.linalg.norm(dz))
        if dist < 1e-9:
            continue
        Z_rows.append(dz[sub_idx])
        Y_vals.append(math.log1p(max(float(rec['total_mape']), 0.0)) - y_best)
        dists.append(dist)
    if len(Z_rows) < 2:
        return []
    dS = np.vstack(Z_rows)
    dy = np.asarray(Y_vals, dtype=float)
    dists_arr = np.asarray(dists, dtype=float)
    sigma = max(0.20, float(np.median(dists_arr)))
    w = np.exp(-0.5 * (dists_arr / sigma) ** 2)
    k = len(sub_idx)
    Phi = np.hstack([dS, 0.5 * (dS ** 2)])
    W_sqrt = np.sqrt(w)[:, None]
    Phi_w = Phi * W_sqrt
    dy_w = dy * np.sqrt(w)
    ridge = np.diag([1e-3] * k + [5e-2] * k)
    coef = np.linalg.solve(Phi_w.T @ Phi_w + ridge, Phi_w.T @ dy_w)
    grad = coef[:k]
    hess_diag = np.maximum(coef[k:], 0.25)
    step_sub = -grad / hess_diag
    step_sub = clip_to_trust_region(step_sub, radius)
    z_cand = z_best.copy()
    z_cand[sub_idx] = np.clip(z_cand[sub_idx] + step_sub, z_lo[sub_idx], z_hi[sub_idx])
    dz_actual = z_cand[sub_idx] - z_best[sub_idx]
    pred_gain = float(-(np.dot(grad, dz_actual) + 0.5 * np.dot(hess_diag, dz_actual ** 2)))
    return [{
        'strategy': 'local_quadratic_mape_surrogate',
        'z': z_cand,
        'step_norm_z': round(float(np.linalg.norm(dz_actual)), 4),
        'predicted_log_mape_gain': round(pred_gain, 4),
    }]


def solve_backtrack_candidates(records, best_state, z_lo, z_hi):
    failed = [r for r in records if not r.get('success') and r.get('z') is not None]
    if not failed or best_state is None:
        return []
    z_best = np.asarray(best_state['z'], dtype=float)
    z_fail = np.asarray(failed[-1]['z'], dtype=float)
    cands = []
    for alpha in (0.5, 0.25):
        z_mid = np.clip(z_best + alpha * (z_fail - z_best), z_lo, z_hi)
        cands.append({
            'strategy': f'crash_backtrack_alpha_{alpha}',
            'z': z_mid,
            'step_norm_z': round(float(np.linalg.norm(z_mid - z_best)), 4),
        })
    return cands


def solve_random_escape(z_best, z_lo, z_hi, sub_idx, radius, seed):
    rng = np.random.default_rng(seed)
    delta = np.zeros(len(z_best), dtype=float)
    raw = rng.normal(0.0, 1.0, size=len(sub_idx))
    raw = raw / max(float(np.linalg.norm(raw)), 1e-9) * min(radius, 0.35)
    for pos, idx in enumerate(sub_idx):
        delta[idx] = raw[pos]
    z_jump = np.clip(z_best + delta, z_lo, z_hi)
    return [{
        'strategy': 'orthogonal_restart_jump',
        'z': z_jump,
        'step_norm_z': round(float(np.linalg.norm(z_jump - z_best)), 4),
    }]


def propose_steps(case_dir: Path, subspace=None, mode='auto', radius=None):
    spec = P.load_spec(case_dir)
    keys = P.ordered_keys(spec)
    base = P.base_params(spec)
    records = P.load_ledger(case_dir)
    best_state = P.load_best_state(case_dir)
    if not records or best_state is None:
        return {'status': 'empty', 'message': 'run simulate_case.py --warmup first', 'candidates': []}
    z_best = np.asarray(best_state['z'], dtype=float)
    z_lo, z_hi = P.log_bounds(base, keys)
    if radius is None:
        radius = 0.25 if float(best_state.get('total_mape', 100.0)) < 25.0 else 0.40
    chosen_keys = [k for k in (subspace or keys[:3]) if k in keys]
    if not chosen_keys:
        chosen_keys = keys[:3]
    sub_idx = [keys.index(k) for k in chosen_keys]
    raw_cands = []
    if mode == 'backtrack':
        raw_cands.extend(solve_backtrack_candidates(records, best_state, z_lo, z_hi))
        raw_cands.extend(solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius * 0.5))
    elif mode == 'escape':
        raw_cands.extend(solve_random_escape(z_best, z_lo, z_hi, sub_idx, radius, len(keys) * 97 + len(records)))
        raw_cands.extend(solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius))
    else:
        raw_cands.extend(solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius))
        raw_cands.extend(solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius * 0.5))
        raw_cands.extend(solve_random_escape(z_best, z_lo, z_hi, sub_idx, radius * 0.7, len(keys) * 53 + len(records)))
    unique_cands = []
    seen_z = []
    for item in raw_cands:
        z_c = item['z']
        if P.is_near_duplicate(z_c, records, tol=2e-3):
            continue
        if any(float(np.linalg.norm(z_c - prev)) < 2e-3 for prev in seen_z):
            continue
        seen_z.append(z_c)
        full_params = P.z_to_params(z_c, base, keys)
        changed = P.changed_params_only(full_params, base)
        entry = {
            'index': len(unique_cands),
            'strategy': item['strategy'],
            'step_norm_z': item['step_norm_z'],
            'params': changed,
        }
        if 'predicted_log_mape_gain' in item:
            entry['predicted_log_mape_gain'] = item['predicted_log_mape_gain']
        unique_cands.append(entry)
        if len(unique_cands) >= 3:
            break
    output = {
        'status': 'ok',
        'mode_used': mode,
        'trust_region_radius_z': round(float(radius), 4),
        'active_subspace': chosen_keys,
        'best_total_mape': best_state.get('total_mape'),
        'candidates': unique_cands,
    }
    (case_dir / P.CANDIDATES_FILE).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description='Local scalar surrogate proposal generator')
    parser.add_argument('--case-dir', required=True)
    parser.add_argument('--subspace', default=None)
    parser.add_argument('--mode', default='auto', choices=['auto', 'surrogate', 'escape', 'backtrack'])
    parser.add_argument('--radius', type=float, default=None)
    args = parser.parse_args()
    subspace = [s.strip() for s in args.subspace.split(',') if s.strip()] if args.subspace else None
    proposal = propose_steps(Path(args.case_dir).resolve(), subspace=subspace, mode=args.mode, radius=args.radius)
    print(json.dumps(proposal, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
