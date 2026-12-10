import argparse
import json
import math
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np

import physics_ops as P
import sensitivity_diag as D


def clip_to_trust_region(dz, radius):
    norm = float(np.linalg.norm(dz))
    if norm > radius and norm > 1e-12:
        return dz * (radius / norm)
    return dz


def solve_lm_candidates(J, r_best, z_best, z_lo, z_hi, sub_idx, radius, dampings):
    Js = J[:, sub_idx]
    A = Js.T @ Js
    g = Js.T @ r_best
    candidates = []
    for mu in dampings:
        step_sub = -np.linalg.solve(A + mu * np.eye(len(sub_idx)), g)
        step_sub = clip_to_trust_region(step_sub, radius)
        z_cand = z_best.copy()
        z_cand[sub_idx] = np.clip(z_cand[sub_idx] + step_sub, z_lo[sub_idx], z_hi[sub_idx])
        dz_actual = z_cand[sub_idx] - z_best[sub_idx]
        pred_r = r_best + Js @ dz_actual
        pred_reduction = float(np.linalg.norm(r_best) - np.linalg.norm(pred_r))
        candidates.append({
            'strategy': f'lm_mu_{mu}',
            'z': z_cand,
            'step_norm_z': round(float(np.linalg.norm(dz_actual)), 4),
            'predicted_residual_reduction': round(pred_reduction, 4),
        })
    return candidates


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


def solve_full_dim_lm_candidate(J, r_best, z_best, z_lo, z_hi, radius, mu=1.0):
    d = len(z_best)
    A = J.T @ J
    g = J.T @ r_best
    step = -np.linalg.solve(A + mu * np.eye(d), g)
    step = clip_to_trust_region(step, min(radius, 0.22))
    z_cand = np.clip(z_best + step, z_lo, z_hi)
    dz_actual = z_cand - z_best
    pred_r = r_best + J @ dz_actual
    pred_reduction = float(np.linalg.norm(r_best) - np.linalg.norm(pred_r))
    return [{
        'strategy': f'full_dim_damped_lm_mu_{mu}',
        'z': z_cand,
        'step_norm_z': round(float(np.linalg.norm(dz_actual)), 4),
        'predicted_residual_reduction': round(pred_reduction, 4),
    }]


def solve_baseline_branch_restart(records, keys, z_best, z_lo, z_hi, diag, radius):
    baseline_rec = next((r for r in records if r.get('success') and r.get('tag') == 'baseline' and r.get('normalized_residuals')), None)
    if baseline_rec is None:
        return []
    J0, r0, n0 = D.fit_local_jacobian(records, baseline_rec, keys)
    if n0 < 2:
        return []
    d = len(keys)
    heavy = {i for i in range(d) if abs(float(z_best[i])) > 0.08}
    partner_idx = []
    for pair in diag.get('confounded_pairs', []):
        ia = keys.index(pair['param_a']) if pair['param_a'] in keys else -1
        ib = keys.index(pair['param_b']) if pair['param_b'] in keys else -1
        if ia in heavy and ib >= 0 and ib not in heavy:
            partner_idx.append(ib)
        elif ib in heavy and ia >= 0 and ia not in heavy:
            partner_idx.append(ia)
    alt_idx = sorted(set(partner_idx))
    if not alt_idx:
        alt_idx = [i for i in range(d) if i not in heavy]
    if not alt_idx:
        alt_idx = list(range(d))
    alt_idx = alt_idx[:4]
    Js = J0[:, alt_idx]
    A = Js.T @ Js
    g = Js.T @ r0
    step_sub = -np.linalg.solve(A + 0.25 * np.eye(len(alt_idx)), g)
    step_sub = clip_to_trust_region(step_sub, min(max(radius, 0.35), 0.55))
    z_cand = np.zeros(d, dtype=float)
    z_cand[alt_idx] = np.clip(step_sub, z_lo[alt_idx], z_hi[alt_idx])
    return [{
        'strategy': 'baseline_orthogonal_branch_restart',
        'z': z_cand,
        'step_norm_z': round(float(np.linalg.norm(z_cand)), 4),
    }]


def solve_escape_candidates(J, r_best, z_best, z_lo, z_hi, diag, keys, radius, records):
    cands = []
    cands.extend(solve_full_dim_lm_candidate(J, r_best, z_best, z_lo, z_hi, radius, mu=1.0))
    cands.extend(solve_baseline_branch_restart(records, keys, z_best, z_lo, z_hi, diag, radius))
    escape_keys = diag.get('recommended_escape_subspace') or keys[:3]
    esc_idx = [keys.index(k) for k in escape_keys if k in keys]
    if esc_idx:
        cands.extend(solve_lm_candidates(J, r_best, z_best, z_lo, z_hi, esc_idx, min(radius * 1.25, 0.55), [0.15]))
    rng = np.random.default_rng(len(keys) * 97 + int(diag.get('eval_count', 0)))
    all_idx = [keys.index(item['key']) for item in diag.get('parameter_diagnostics', [])[:4]]
    if all_idx:
        delta = np.zeros(len(keys), dtype=float)
        raw = rng.normal(0.0, 1.0, size=len(all_idx))
        raw = raw / max(float(np.linalg.norm(raw)), 1e-9) * min(radius, 0.35)
        for pos, idx in enumerate(all_idx):
            delta[idx] = raw[pos]
        z_jump = np.clip(z_best + delta, z_lo, z_hi)
        cands.append({
            'strategy': 'orthogonal_restart_jump',
            'z': z_jump,
            'step_norm_z': round(float(np.linalg.norm(z_jump - z_best)), 4),
        })
    return cands


def propose_steps(case_dir: Path, subspace=None, mode='auto', radius=None):
    if P.ablation_mode() == 'no_tr':
        out = {
            'status': 'disabled_by_ablation',
            'ablation': 'no_tr',
            'message': 'trust-region refiner disabled in no_tr ablation; propose updates via --log-delta or --params',
            'candidates': [],
        }
        (case_dir / P.CANDIDATES_FILE).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
        return out
    spec = P.load_spec(case_dir)
    keys = P.ordered_keys(spec)
    base = P.base_params(spec)
    records = P.load_ledger(case_dir)
    best_state = P.load_best_state(case_dir)
    if not records or best_state is None:
        return {'status': 'empty', 'message': 'run simulate_case.py --warmup first', 'candidates': []}
    diag = D.build_diagnostic(case_dir)
    J, r_best, _ = D.fit_local_jacobian(records, best_state, keys)
    z_best = np.asarray(best_state['z'], dtype=float)
    z_lo, z_hi = P.log_bounds(base, keys)
    regime = diag['regime']
    stagnation = int(diag['stagnation_steps'])
    if radius is None:
        if regime == 'HIGH_RESIDUAL':
            radius = 0.45
        elif regime == 'CRASH_PRONE':
            radius = 0.15
        elif regime == 'STAGNATED':
            radius = 0.35
        else:
            radius = max(0.04, 0.25 * (0.8 ** min(stagnation, 6)))
    chosen_keys = [k for k in (subspace or diag['recommended_active_subspace']) if k in keys]
    if not chosen_keys:
        chosen_keys = keys[:3]
    sub_idx = [keys.index(k) for k in chosen_keys]
    raw_cands = []
    if mode == 'backtrack' or (mode == 'auto' and regime == 'CRASH_PRONE'):
        raw_cands.extend(solve_backtrack_candidates(records, best_state, z_lo, z_hi))
        raw_cands.extend(solve_lm_candidates(J, r_best, z_best, z_lo, z_hi, sub_idx, radius, [0.5]))
    elif mode == 'escape' or (mode == 'auto' and regime == 'STAGNATED'):
        raw_cands.extend(solve_escape_candidates(J, r_best, z_best, z_lo, z_hi, diag, keys, radius, records))
        raw_cands.extend(solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius))
    elif mode == 'lm':
        raw_cands.extend(solve_lm_candidates(J, r_best, z_best, z_lo, z_hi, sub_idx, radius, [0.05, 0.5]))
        raw_cands.extend(solve_full_dim_lm_candidate(J, r_best, z_best, z_lo, z_hi, radius, mu=1.0))
    elif mode == 'surrogate':
        raw_cands.extend(solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius))
        raw_cands.extend(solve_lm_candidates(J, r_best, z_best, z_lo, z_hi, sub_idx, radius * 0.6, [0.2]))
    else:
        raw_cands.extend(solve_lm_candidates(J, r_best, z_best, z_lo, z_hi, sub_idx, radius, [0.05, 0.5]))
        if regime == 'LOCAL_REFINEMENT' and stagnation >= 2:
            raw_cands.extend(solve_full_dim_lm_candidate(J, r_best, z_best, z_lo, z_hi, radius, mu=1.0))
        raw_cands.extend(solve_surrogate_candidate(records, best_state, z_lo, z_hi, sub_idx, radius))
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
        if 'predicted_residual_reduction' in item:
            entry['predicted_residual_reduction'] = item['predicted_residual_reduction']
        if 'predicted_log_mape_gain' in item:
            entry['predicted_log_mape_gain'] = item['predicted_log_mape_gain']
        unique_cands.append(entry)
        if len(unique_cands) >= 3:
            break
    output = {
        'status': 'ok',
        'mode_used': mode,
        'regime': regime,
        'trust_region_radius_z': round(float(radius), 4),
        'active_subspace': chosen_keys,
        'best_total_mape': diag['best_total_mape'],
        'candidates': unique_cands,
    }
    (case_dir / P.CANDIDATES_FILE).write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description='Subspace trust-region and crash-aware proposal generator')
    parser.add_argument('--case-dir', required=True)
    parser.add_argument('--subspace', default=None)
    parser.add_argument('--mode', default='auto', choices=['auto', 'lm', 'surrogate', 'escape', 'backtrack'])
    parser.add_argument('--radius', type=float, default=None)
    args = parser.parse_args()
    subspace = [s.strip() for s in args.subspace.split(',') if s.strip()] if args.subspace else None
    proposal = propose_steps(Path(args.case_dir).resolve(), subspace=subspace, mode=args.mode, radius=args.radius)
    print(json.dumps(proposal, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
