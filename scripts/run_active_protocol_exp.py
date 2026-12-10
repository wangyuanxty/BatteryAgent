import argparse
import concurrent.futures
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_SCRIPTS = PROJECT_ROOT / 'plugins' / 'battery-inverse' / 'skills' / 'battery-inverse' / 'scripts'
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SKILL_SCRIPTS))

import active_protocol as OP4
import bench_common as BC
import physics_ops as P
import sim_core as B


def parse_args():
    parser = argparse.ArgumentParser(description='3-arm Fisher D-optimal active protocol selection experiment')
    parser.add_argument('--dataset', default='multi_new_filtered')
    parser.add_argument('--cases', default=None)
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--init-protocol', default='cccv_0.2C_0.2C')
    parser.add_argument('--stage1-iters', type=int, default=3)
    parser.add_argument('--stage2-iters', type=int, default=5)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--run-dir', default=None)
    return parser.parse_args()


def select_case_ids(args):
    root = PROJECT_ROOT / 'bench_inputs' / args.dataset
    if args.cases:
        return [int(x.strip()) for x in args.cases.split(',') if x.strip()]
    ids = []
    for d in sorted(root.glob('case_*')):
        suffix = d.name.replace('case_', '')
        if suffix.isdigit():
            ids.append(int(suffix))
    ids.sort()
    return ids[:args.limit] if args.limit > 0 else ids


def make_run_dir(args):
    if args.run_dir:
        return Path(args.run_dir).resolve()
    stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    return PROJECT_ROOT / 'experiment' / f'active_protocol_exp_{args.dataset}_{stamp}'


def _eval_proto_worker(task):
    sim_params, target, case, save_dir_str, keys = task
    return B.run_official(sim_params, target, case, Path(save_dir_str), cycle_idxs=[1], search_keys=keys)


def eval_multi_protocol(z, base, keys, protos, targets, param_name, model_name, save_root):
    full_params, _ = P.project_params(P.z_to_params(z, base, keys), base)
    sim_params = P.changed_params_only(full_params, base)
    residuals = []
    mapes = []
    rmses = []
    for proto in protos:
        pid = proto['id']
        case = {
            'charge_c_rate': float(proto['charge_c_rate']),
            'discharge_c_rate': float(proto['discharge_c_rate']),
            'param_name': param_name,
            'model_name': model_name,
        }
        res = B.run_official(sim_params, targets[pid], case, save_root / pid, cycle_idxs=[1], search_keys=keys)
        if not res.get('success'):
            return None
        r_vec = np.array([float(res['normalized_residuals'].get(k, 0.0)) for k in B.FEATURE_KEYS], dtype=float)
        residuals.append(r_vec)
        mapes.append(float(res['total_mape']))
        rmses.append(float(res['total_rmse']))
    return {
        'r': np.concatenate(residuals),
        'mean_mape': float(np.mean(mapes)),
        'mean_rmse': float(np.mean(rmses)),
        'per_proto_mape': {p['id']: m for p, m in zip(protos, mapes)},
    }


def compute_stacked_jacobian(z_anchor, base, keys, protos, targets, param_name, model_name, save_root, workers=4):
    z_lo, z_hi = P.log_bounds(base, keys)
    res0 = eval_multi_protocol(z_anchor, base, keys, protos, targets, param_name, model_name, save_root / 'anchor')
    if res0 is None:
        return None, None
    r0 = res0['r']
    tasks = []
    meta = []
    for idx, key in enumerate(keys):
        step = min(0.12, P.warmup_step_for_key(key, base[key]))
        dz = step if z_anchor[idx] + step <= z_hi[idx] else -step
        z_p = z_anchor.copy()
        z_p[idx] = float(np.clip(z_p[idx] + dz, z_lo[idx], z_hi[idx]))
        actual_dz = float(z_p[idx] - z_anchor[idx])
        if abs(actual_dz) < 1e-6:
            continue
        full_p, _ = P.project_params(P.z_to_params(z_p, base, keys), base)
        sim_p = P.changed_params_only(full_p, base)
        for p_idx, proto in enumerate(protos):
            pid = proto['id']
            case = {
                'charge_c_rate': float(proto['charge_c_rate']),
                'discharge_c_rate': float(proto['discharge_c_rate']),
                'param_name': param_name,
                'model_name': model_name,
            }
            tasks.append((sim_p, targets[pid], case, str(save_root / f'j_{idx}_{p_idx}'), keys))
            meta.append((idx, p_idx, actual_dz))
    max_w = max(1, min(int(workers), len(tasks)))
    if max_w == 1:
        outs = [_eval_proto_worker(t) for t in tasks]
    else:
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as pool:
                outs = list(pool.map(_eval_proto_worker, tasks))
        except Exception:
            outs = [_eval_proto_worker(t) for t in tasks]
    m_one = len(B.FEATURE_KEYS)
    J = np.zeros((m_one * len(protos), len(keys)), dtype=float)
    for (idx, p_idx, actual_dz), res in zip(meta, outs):
        if not res.get('success'):
            continue
        r_p = np.array([float(res['normalized_residuals'].get(k, 0.0)) for k in B.FEATURE_KEYS], dtype=float)
        r0_slice = r0[p_idx * m_one:(p_idx + 1) * m_one]
        J[p_idx * m_one:(p_idx + 1) * m_one, idx] = (r_p - r0_slice) / actual_dz
    return J, res0


def run_lm_calibration(z_init, base, keys, protos, targets, param_name, model_name, save_root, n_iters=4, workers=4):
    z_lo, z_hi = P.log_bounds(base, keys)
    z_best = z_init.copy()
    best_eval = eval_multi_protocol(z_best, base, keys, protos, targets, param_name, model_name, save_root / 'init')
    if best_eval is None:
        return z_best, None, np.zeros((len(B.FEATURE_KEYS) * len(protos), len(keys)), dtype=float)
    last_J = np.zeros((len(B.FEATURE_KEYS) * len(protos), len(keys)), dtype=float)
    radius = 0.35
    for it in range(n_iters):
        J, cur_eval = compute_stacked_jacobian(z_best, base, keys, protos, targets, param_name, model_name, save_root / f'it_{it}', workers=workers)
        if J is None:
            break
        last_J = J
        r_cur = cur_eval['r']
        A = J.T @ J
        g = J.T @ r_cur
        improved = False
        for mu in (0.05, 0.5, 2.0):
            dz = -np.linalg.solve(A + mu * np.eye(len(keys)), g)
            norm = float(np.linalg.norm(dz))
            if norm > radius and norm > 1e-12:
                dz = dz * (radius / norm)
            z_cand = np.clip(z_best + dz, z_lo, z_hi)
            ev = eval_multi_protocol(z_cand, base, keys, protos, targets, param_name, model_name, save_root / f'it_{it}_mu_{mu}')
            if ev is not None and ev['mean_mape'] < best_eval['mean_mape'] - 1e-6:
                z_best = z_cand
                best_eval = ev
                improved = True
                radius = min(0.5, radius * 1.2)
                break
        if not improved:
            radius = max(0.05, radius * 0.5)
        if best_eval['mean_mape'] < 0.2:
            break
    return z_best, best_eval, last_J


def compute_param_recovery(z_hat, base, keys, truth_change):
    z_true = np.zeros(len(keys), dtype=float)
    for i, k in enumerate(keys):
        if k in truth_change:
            z_true[i] = math.log(float(truth_change[k]) / base[k])
    theta_hat = P.z_to_params(z_hat, base, keys)
    theta_true = P.z_to_params(z_true, base, keys)
    log_l2 = float(np.linalg.norm(z_hat - z_true))
    rel_errs = [abs(theta_hat[k] - theta_true[k]) / max(abs(theta_true[k]), 1e-15) for k in keys]
    changed_keys = [k for k in keys if k in truth_change]
    changed_rel = [abs(theta_hat[k] - theta_true[k]) / max(abs(theta_true[k]), 1e-15) for k in changed_keys]
    return {
        'log_l2_error': round(log_l2, 4),
        'mean_rel_error_all_pct': round(100.0 * float(np.mean(rel_errs)), 2),
        'mean_rel_error_perturbed_pct': round(100.0 * float(np.mean(changed_rel)), 2) if changed_rel else 0.0,
    }


def eval_heldout(z_hat, base, keys, pool, seen_ids, targets, param_name, model_name, save_root):
    full_p, _ = P.project_params(P.z_to_params(z_hat, base, keys), base)
    sim_p = P.changed_params_only(full_p, base)
    all_mapes = {}
    unseen_mapes = []
    for proto in pool:
        pid = proto['id']
        if pid not in targets:
            continue
        case = {
            'charge_c_rate': float(proto['charge_c_rate']),
            'discharge_c_rate': float(proto['discharge_c_rate']),
            'param_name': param_name,
            'model_name': model_name,
        }
        res = B.run_official(sim_p, targets[pid], case, save_root / pid, cycle_idxs=[1], search_keys=keys)
        mape = float(res['total_mape']) if res.get('success') else None
        all_mapes[pid] = round(mape, 4) if mape is not None else None
        if pid not in seen_ids and mape is not None:
            unseen_mapes.append(mape)
    valid_all = [v for v in all_mapes.values() if v is not None]
    return {
        'all_pool_mean_mape': round(float(np.mean(valid_all)), 4) if valid_all else None,
        'unseen_heldout_mean_mape': round(float(np.mean(unseen_mapes)), 4) if unseen_mapes else None,
        'per_protocol_mape': all_mapes,
    }


def run_one_case(case_id, args, run_dir: Path, rng):
    spec_path = PROJECT_ROOT / 'bench_inputs' / args.dataset / f'case_{case_id}' / 'task_spec.json'
    truth_path = PROJECT_ROOT / 'bench_truth' / args.dataset / f'case_{case_id}' / 'ground_truth.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    truth = json.loads(truth_path.read_text(encoding='utf-8'))
    param_name = spec['simulator']['parameter_set']
    model_name = spec['simulator']['model']
    base = P.base_params(spec)
    keys = P.ordered_keys(spec)
    truth_change = truth.get('parameter_change', {})
    case_work = run_dir / f'{args.dataset}__case_{case_id}'
    case_work.mkdir(parents=True, exist_ok=True)
    pool = list(OP4.DEFAULT_PROTOCOL_POOL)
    targets = {}
    feasible_pool = []
    for proto in pool:
        p_case = {
            'param_name': param_name,
            'model_name': model_name,
            'charge_c_rate': float(proto['charge_c_rate']),
            'discharge_c_rate': float(proto['discharge_c_rate']),
            'parameter_change': truth_change,
        }
        try:
            tgt = BC.generate_target(p_case, cycle_len=2)
            if tgt and len(tgt) > 1 and tgt[1] is not None:
                targets[proto['id']] = tgt
                feasible_pool.append(proto)
        except Exception:
            continue
    init_proto = next((p for p in feasible_pool if p['id'] == args.init_protocol), feasible_pool[0])
    other_protos = [p for p in feasible_pool if p['id'] != init_proto['id']]
    if not other_protos:
        return {'case_id': case_id, 'status': 'skipped', 'error': 'fewer than 2 feasible protocols'}
    z0 = np.zeros(len(keys), dtype=float)
    z_s1, _, J_s1 = run_lm_calibration(z0, base, keys, [init_proto], targets, param_name, model_name, case_work / 'stage1', n_iters=args.stage1_iters, workers=args.workers)
    F_s1 = J_s1.T @ J_s1
    base_fim = OP4._fim_metrics(F_s1)
    z_single, _, J_single = run_lm_calibration(z_s1, base, keys, [init_proto], targets, param_name, model_name, case_work / 'arm_single', n_iters=args.stage2_iters, workers=args.workers)
    rand_proto = rng.choice(other_protos)
    z_rand, _, J_rand = run_lm_calibration(z_s1, base, keys, [init_proto, rand_proto], targets, param_name, model_name, case_work / 'arm_random', n_iters=args.stage2_iters, workers=args.workers)
    best_dopt_proto = None
    best_gain = -1e18
    op4_scores = []
    spec_copy = dict(spec)
    spec_copy['charge_c_rate'] = init_proto['charge_c_rate']
    spec_copy['discharge_c_rate'] = init_proto['discharge_c_rate']
    (case_work / 'task_spec.json').write_text(json.dumps(spec_copy, indent=2), encoding='utf-8')
    for proto in other_protos:
        J_p, err = OP4._protocol_jacobian(case_work, base, keys, z_s1, proto, list(range(len(keys))), workers=args.workers)
        if J_p is None:
            continue
        m_new = OP4._fim_metrics(F_s1 + J_p.T @ J_p)
        gain = float(m_new['log_det_fim'] - base_fim['log_det_fim'])
        op4_scores.append({'protocol_id': proto['id'], 'd_opt_gain': round(gain, 4), 'new_effective_rank': m_new['effective_rank']})
        if gain > best_gain:
            best_gain = gain
            best_dopt_proto = proto
    if best_dopt_proto is None:
        best_dopt_proto = other_protos[0]
    z_dopt, _, J_dopt = run_lm_calibration(z_s1, base, keys, [init_proto, best_dopt_proto], targets, param_name, model_name, case_work / 'arm_dopt', n_iters=args.stage2_iters, workers=args.workers)
    result = {
        'case_id': case_id,
        'status': 'ok',
        'param_name': param_name,
        'init_protocol': init_proto['id'],
        'random_2nd_protocol': rand_proto['id'],
        'dopt_2nd_protocol': best_dopt_proto['id'],
        'op4_d_opt_gain': round(best_gain, 4),
        'op4_ranking': sorted(op4_scores, key=lambda x: x['d_opt_gain'], reverse=True),
        'arms': {
            'single_protocol': {
                'recovery': compute_param_recovery(z_single, base, keys, truth_change),
                'extrapolation': eval_heldout(z_single, base, keys, feasible_pool, {init_proto['id']}, targets, param_name, model_name, case_work / 'eval_single'),
                'fim': OP4._fim_metrics(J_single.T @ J_single),
            },
            'random_2nd': {
                'recovery': compute_param_recovery(z_rand, base, keys, truth_change),
                'extrapolation': eval_heldout(z_rand, base, keys, feasible_pool, {init_proto['id'], rand_proto['id']}, targets, param_name, model_name, case_work / 'eval_random'),
                'fim': OP4._fim_metrics(J_rand.T @ J_rand),
            },
            'fisher_d_optimal': {
                'recovery': compute_param_recovery(z_dopt, base, keys, truth_change),
                'extrapolation': eval_heldout(z_dopt, base, keys, feasible_pool, {init_proto['id'], best_dopt_proto['id']}, targets, param_name, model_name, case_work / 'eval_dopt'),
                'fim': OP4._fim_metrics(J_dopt.T @ J_dopt),
            },
        },
    }
    (case_work / 'active_exp_result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
    return result


def aggregate_arms(case_results):
    ok = [r for r in case_results if r.get('status') == 'ok']
    summary = {}
    for arm in ('single_protocol', 'random_2nd', 'fisher_d_optimal'):
        l2s = [r['arms'][arm]['recovery']['log_l2_error'] for r in ok]
        rels = [r['arms'][arm]['recovery']['mean_rel_error_perturbed_pct'] for r in ok]
        unseen = [r['arms'][arm]['extrapolation']['unseen_heldout_mean_mape'] for r in ok if r['arms'][arm]['extrapolation']['unseen_heldout_mean_mape'] is not None]
        all_m = [r['arms'][arm]['extrapolation']['all_pool_mean_mape'] for r in ok if r['arms'][arm]['extrapolation']['all_pool_mean_mape'] is not None]
        ranks = [r['arms'][arm]['fim']['effective_rank'] for r in ok]
        summary[arm] = {
            'cases': len(ok),
            'mean_param_log_l2': round(statistics.mean(l2s), 4) if l2s else None,
            'mean_perturbed_rel_err_pct': round(statistics.mean(rels), 2) if rels else None,
            'mean_unseen_heldout_mape': round(statistics.mean(unseen), 4) if unseen else None,
            'mean_all_pool_mape': round(statistics.mean(all_m), 4) if all_m else None,
            'mean_effective_rank': round(statistics.mean(ranks), 2) if ranks else None,
        }
    return summary


def main():
    args = parse_args()
    case_ids = select_case_ids(args)
    run_dir = make_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    results = []
    for cid in case_ids:
        t0 = time.time()
        res = run_one_case(cid, args, run_dir, rng)
        results.append(res)
        print(f"[case_{cid}] status={res.get('status')} init={res.get('init_protocol')} rand={res.get('random_2nd_protocol')} dopt={res.get('dopt_2nd_protocol')} elapsed={round(time.time()-t0, 1)}s", flush=True)
    summary = {
        'config': vars(args),
        'aggregate': aggregate_arms(results),
        'cases': results,
    }
    out_path = run_dir / 'active_protocol_summary.json'
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary['aggregate'], indent=2, ensure_ascii=False))
    print(f'Summary written to: {out_path}')


if __name__ == '__main__':
    main()
