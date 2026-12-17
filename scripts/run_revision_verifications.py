import concurrent.futures
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

import numpy as np
import pybamm
from scipy.stats import fisher_exact, trim_mean, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
EXP_ROOT = ROOT / 'experiment'
DOCS_ROOT = ROOT / 'docs'
PLUGIN_SCRIPTS = ROOT / 'plugins' / 'battery-inverse' / 'skills' / 'battery-inverse' / 'scripts'
for _p in (str(SCRIPT_DIR), str(PLUGIN_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import active_protocol as OP4
import bench_common as B
import physics_ops as P
import run_active_protocol_exp as RAE
import score_case as SC

_RW_MODEL = None
_RW_PARAMS = {}


def holm_adjust(p_values):
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    out = [0.0] * m
    prev = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        val = min(1.0, max(prev, (m - rank) * float(p)))
        prev = val
        out[orig_i] = val
    return out


def bootstrap_ci(arr, fn_kind, n_boot=10000, seed=2026):
    a = np.asarray(arr, dtype=float)
    n = len(a)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    samp = a[idx]
    if fn_kind == 'mean':
        est = float(np.mean(a))
        vals = np.mean(samp, axis=1)
    elif fn_kind == 'trim10':
        k = int(0.10 * n)
        est = float(trim_mean(a, 0.10))
        ss = np.sort(samp, axis=1)
        vals = np.mean(ss[:, k:n - k], axis=1)
    elif fn_kind == 'median':
        est = float(np.median(a))
        vals = np.median(samp, axis=1)
    else:
        raise ValueError(fn_kind)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {'point': est, 'ci_low': float(lo), 'ci_high': float(hi)}


def paired_diff_bootstrap(base_arr, ref_arr, n_boot=10000, seed=2026):
    diff = np.asarray(base_arr, dtype=float) - np.asarray(ref_arr, dtype=float)
    return {
        'mean_diff': bootstrap_ci(diff, 'mean', n_boot=n_boot, seed=seed),
        'median_diff': bootstrap_ci(diff, 'median', n_boot=n_boot, seed=seed + 1),
    }


def load_200_vectors():
    ref_dir = EXP_ROOT / 'skill_v21_medium_full200_100e'
    keys = sorted(p.parent.name for p in ref_dir.glob('*/evaluation.json'))
    dirs = {
        'ours_flash_med': 'skill_v21_medium_full200_100e',
        'ours_flash_max': 'skill_v21_full200_100e',
        'paper_flash_med': 'paper_agent_full200_merged',
        'ours_oss_med': 'oss_full200_100e',
        'bbo_cmaes': 'bbo_cmaes_full200_100e',
        'bbo_de': 'bbo_de_full200_100e',
        'bbo_gpbo': 'bbo_gpbo_full200_100e',
        'bbo_trf': 'bbo_trf_full200_100e',
    }
    vecs = {}
    for m, d in dirs.items():
        vals = []
        for k in keys:
            ev = json.loads((EXP_ROOT / d / k / 'evaluation.json').read_text(encoding='utf-8'))
            vals.append(float(ev['final']['total_mape']))
        vecs[m] = vals
    return keys, vecs


def load_subset_vectors(run_dir_name, keys):
    out = []
    for k in keys:
        ev = json.loads((EXP_ROOT / run_dir_name / k / 'evaluation.json').read_text(encoding='utf-8'))
        out.append(float(ev['final']['total_mape']))
    return np.asarray(out, dtype=float)


def compute_bootstrap_and_holm():
    keys, vecs = load_200_vectors()
    boot = {}
    for m, arr in vecs.items():
        boot[m] = {
            'mean': bootstrap_ci(arr, 'mean'),
            'trim10': bootstrap_ci(arr, 'trim10'),
            'median': bootstrap_ci(arr, 'median'),
        }
    paired_diffs = {}
    for b in ('paper_flash_med', 'bbo_gpbo', 'bbo_cmaes', 'bbo_de', 'bbo_trf'):
        paired_diffs[f'{b}_minus_ours_med'] = paired_diff_bootstrap(vecs[b], vecs['ours_flash_med'])

    abl_keys = sorted(p.parent.name for p in (EXP_ROOT / 'ablation20_bare_medium_100e').glob('*/evaluation.json'))
    s10_keys = [k for k in abl_keys if k.startswith('single_')]
    m10_keys = [k for k in abl_keys if k.startswith('multi_')]

    oreg_keys = sorted(k for k in keys if k.startswith('multi_'))
    oreg_20 = []
    for k in oreg_keys:
        ev = json.loads((EXP_ROOT / 'skill_v21_medium_full200_100e' / k / 'evaluation.json').read_text(encoding='utf-8'))
        if ev['summary']['param_name'] == 'ORegan2022':
            oreg_20.append(k)

    def _run_abl_holm(subset_keys, variant_dirs):
        full_v = load_subset_vectors('skill_v21_medium_full200_100e', subset_keys)
        names, p_twos, p_fish = [], [], []
        for name, d in variant_dirs:
            if isinstance(d, tuple):
                arr = []
                for k in subset_keys:
                    found = None
                    for sub in d:
                        p = EXP_ROOT / sub / k / 'evaluation.json'
                        if p.exists():
                            found = float(json.loads(p.read_text(encoding='utf-8'))['final']['total_mape'])
                            break
                    arr.append(found)
                v = np.asarray(arr, dtype=float)
            else:
                v = load_subset_vectors(d, subset_keys)
            _, p_two = wilcoxon(full_v, v, alternative='two-sided')
            f_gt30 = int(np.sum(full_v > 30.0))
            v_gt30 = int(np.sum(v > 30.0))
            n = len(subset_keys)
            _, p_f = fisher_exact([[f_gt30, n - f_gt30], [v_gt30, n - v_gt30]], alternative='two-sided')
            names.append(name)
            p_twos.append(float(p_two))
            p_fish.append(float(p_f))
        adj_w = holm_adjust(p_twos)
        adj_f = holm_adjust(p_fish)
        return {
            nm: {'p_wilcoxon': pw, 'p_wilcoxon_holm': aw, 'p_fisher_gt30': pf, 'p_fisher_gt30_holm': af}
            for nm, pw, aw, pf, af in zip(names, p_twos, adj_w, p_fish, adj_f)
        }

    oreg_variants = [
        ('wo_safety', ('oregan_rest18_no_noharm_medium_100e', 'ablation20_no_noharm_medium_100e')),
        ('wo_tr', ('oregan_rest18_no_tr_medium_100e', 'ablation20_no_tr_medium_100e')),
        ('bare', ('orogan10_bare_medium_100e', 'oregan_rest10_bare_medium_100e')),
        ('wo_jac', ('oregan_rest18_no_jacobian_medium_100e', 'ablation20_no_jacobian_medium_100e')),
    ]
    abl_variants = [
        ('paper', 'paper_agent_full200_merged'),
        ('pure_num', 'ablation20_pure_numerical_100e'),
        ('wo_tr', 'ablation20_no_tr_medium_100e'),
        ('wo_jac', 'ablation20_no_jacobian_medium_100e'),
        ('wo_safety', 'ablation20_no_noharm_medium_100e'),
        ('bare', 'ablation20_bare_medium_100e'),
    ]

    op4_single, op4_rand, op4_dopt = [], [], []
    for folder in ('active_protocol_5chem_10cases', 'active_protocol_5chem_extra10'):
        for p in sorted((EXP_ROOT / folder).glob('*/active_exp_result.json')):
            r = json.loads(p.read_text(encoding='utf-8'))
            op4_single.append(float(r['arms']['single_protocol']['extrapolation']['unseen_heldout_mean_mape']))
            op4_rand.append(float(r['arms']['random_2nd']['extrapolation']['unseen_heldout_mean_mape']))
            op4_dopt.append(float(r['arms']['fisher_d_optimal']['extrapolation']['unseen_heldout_mean_mape']))
    _, p_op4_s = wilcoxon(op4_dopt, op4_single, alternative='two-sided')
    _, p_op4_r = wilcoxon(op4_dopt, op4_rand, alternative='two-sided')
    adj_op4 = holm_adjust([float(p_op4_s), float(p_op4_r)])

    return {
        'n_200_bootstrap': boot,
        'n_200_paired_diffs': paired_diffs,
        'holm_oregan20': _run_abl_holm(oreg_20, oreg_variants),
        'holm_single10': _run_abl_holm(s10_keys, abl_variants),
        'holm_multi10': _run_abl_holm(m10_keys, abl_variants),
        'holm_op4_n20': {
            'dopt_vs_single': {'p_raw': float(p_op4_s), 'p_holm': adj_op4[0]},
            'dopt_vs_random': {'p_raw': float(p_op4_r), 'p_holm': adj_op4[1]},
        },
    }


def _rw_worker_init():
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'


def _eval_rw_cell_method(task):
    global _RW_MODEL
    method, dir_name, cell_dir_name = task
    cdir = EXP_ROOT / dir_name / cell_dir_name
    ev = json.loads((cdir / 'evaluation.json').read_text(encoding='utf-8'))
    case_info, target, spec = SC.load_case(cdir)
    if _RW_MODEL is None:
        _RW_MODEL = pybamm.lithium_ion.DFN(options=dict(B.MODEL_OPTIONS))
    pname = case_info['param_name']
    if pname not in _RW_PARAMS:
        _RW_PARAMS[pname] = B.make_param_values(pname)
    param = _RW_PARAMS[pname].copy()
    fparams = ev.get('final_params') or {}
    if fparams:
        param.update(fparams)
    v_min = param['Lower voltage cut-off [V]']
    v_max = param['Upper voltage cut-off [V]']
    exp = B._pybamm_runner.make_cccv(
        charge_c_rate=case_info['charge_c_rate'],
        charge_v_cut=v_max,
        discharge_c_rate=case_info['discharge_c_rate'],
        discharge_v_cut=v_min,
        cycle_len=2,
    )
    sim = pybamm.Simulation(_RW_MODEL.new_copy(), parameter_values=param, experiment=exp)
    sim.solve(solver=pybamm.CasadiSolver(mode='safe', dt_max=60))
    cyc = sim.solution.cycles[1]
    cap = float(cyc['Discharge capacity [A.h]'].entries[-1])
    cur = B._interp_curve(cyc['Time [s]'].entries, -cyc['Current [A]'].entries, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    vol = B._interp_curve(cyc['Time [s]'].entries, cyc['Terminal voltage [V]'].entries, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    tcap = float(target[1]['discharge_capacity_in_Ah'][-1])
    tcur = B._interp_curve(np.array(target[1]['time_in_s']), np.array(target[1]['current_in_A']), interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    tvol = B._interp_curve(np.array(target[1]['time_in_s']), np.array(target[1]['voltage_in_V']), interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    _, q_mape = B._rmse_mape([tcap], [cap])
    v_rmse, v_mape = B._rmse_mape(tvol, vol)
    yt = np.asarray(tcur, dtype=float)
    yp = np.asarray(cur, dtype=float)
    mlen = max(len(yt), len(yp))
    yt = np.nan_to_num(np.pad(yt, (0, mlen - len(yt)), constant_values=np.nan), nan=0.0)
    yp = np.nan_to_num(np.pad(yp, (0, mlen - len(yp)), constant_values=np.nan), nan=0.0)
    iscale = max(float(np.max(np.abs(yt))), 1e-6)
    totals = {}
    for label, thr in (('C10', 0.10), ('C20', 0.05), ('C50', 0.02), ('C100', 0.01)):
        mask = np.abs(yt) >= thr * iscale
        i_mape = float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100.0) if np.any(mask) else 0.0
        totals[label] = float(q_mape + i_mape + v_mape)
    ev_c20 = float(ev['final']['total_mape'])
    diff_c20 = abs(totals['C20'] - ev_c20)
    return {
        'method': method,
        'cell': cell_dir_name.replace('real_world__case_', ''),
        'v_mape': float(v_mape),
        'v_rmse': float(v_rmse),
        'q_mape': float(q_mape),
        'totals': totals,
        'ev_c20': ev_c20,
        'diff_c20': diff_c20,
    }


def compute_real_world_sensitivity():
    methods = [
        ('Ours (med)', 'real_world_v21_medium_m2_all9_100e'),
        ('Ours (max)', 'real_world_v21_aligned_m2_all9_100e'),
        ('Bare (med)', 'real_world_bare_medium_all9_100e'),
        ('GP-BO', 'bbo_gpbo_real9_100e'),
        ('CMA-ES', 'bbo_cmaes_real9_100e'),
        ('DE', 'bbo_de_real9_100e'),
        ('SciPy TRF', 'bbo_trf_real9_100e'),
    ]
    cells = sorted(p.parent.name for p in (EXP_ROOT / 'real_world_v21_medium_m2_all9_100e').glob('*/evaluation.json'))
    tasks = [(m, d, c) for m, d in methods for c in cells]
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=_rw_worker_init) as pool:
        rows = list(pool.map(_eval_rw_cell_method, tasks))
    max_diff = max(r['diff_c20'] for r in rows)
    by_m = {}
    for m, _ in methods:
        m_rows = [r for r in rows if r['method'] == m]
        calce = [r for r in m_rows if r['cell'].startswith('calce_')]
        nasa = [r for r in m_rows if r['cell'].startswith('nasa_')]
        oxf = [r for r in m_rows if r['cell'].startswith('oxford_')]
        entry = {
            'v_mape_mean': float(np.mean([r['v_mape'] for r in m_rows])),
            'v_mape_median': float(np.median([r['v_mape'] for r in m_rows])),
            'v_rmse_mean': float(np.mean([r['v_rmse'] for r in m_rows])),
            'v_rmse_median': float(np.median([r['v_rmse'] for r in m_rows])),
            'v_mape_calce': float(np.mean([r['v_mape'] for r in calce])),
            'v_mape_nasa': float(np.mean([r['v_mape'] for r in nasa])),
            'v_mape_oxford': float(np.mean([r['v_mape'] for r in oxf])),
            'v_rmse_calce': float(np.mean([r['v_rmse'] for r in calce])),
            'v_rmse_nasa': float(np.mean([r['v_rmse'] for r in nasa])),
            'v_rmse_oxford': float(np.mean([r['v_rmse'] for r in oxf])),
        }
        for lbl in ('C10', 'C20', 'C50', 'C100'):
            vals = [r['totals'][lbl] for r in m_rows]
            entry[f'{lbl}_mean'] = float(np.mean(vals))
            entry[f'{lbl}_median'] = float(np.median(vals))
        by_m[m] = entry

    m_names = [m for m, _ in methods]
    for metric_key in ('v_mape_mean', 'v_mape_median', 'v_rmse_mean', 'v_rmse_median', 'C10_mean', 'C10_median', 'C20_mean', 'C20_median', 'C50_mean', 'C50_median', 'C100_mean', 'C100_median'):
        order = sorted(m_names, key=lambda mm: by_m[mm][metric_key])
        for rk, mm in enumerate(order, 1):
            by_m[mm][f'{metric_key}_rank'] = rk

    return {'max_c20_diff_vs_eval_json': max_diff, 'by_method': by_m}


def _op4_case_worker(task):
    folder, cid = task
    spec_path = ROOT / 'bench_inputs' / 'multi_new_filtered' / f'case_{cid}' / 'task_spec.json'
    truth_path = ROOT / 'bench_truth' / 'multi_new_filtered' / f'case_{cid}' / 'ground_truth.json'
    spec = json.loads(spec_path.read_text(encoding='utf-8'))
    truth = json.loads(truth_path.read_text(encoding='utf-8'))
    param_name = spec['simulator']['parameter_set']
    model_name = spec['simulator']['model']
    base = P.base_params(spec)
    keys = P.ordered_keys(spec)
    truth_change = truth.get('parameter_change', {})
    tmp_root = DOCS_ROOT / '_rev_op4_tmp' / f'case_{cid}'
    tmp_root.mkdir(parents=True, exist_ok=True)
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
            tgt = B.generate_target(p_case, cycle_len=2)
            if tgt and len(tgt) > 1 and tgt[1] is not None:
                targets[proto['id']] = tgt
                feasible_pool.append(proto)
        except Exception:
            continue
    init_proto = next((p for p in feasible_pool if p['id'] == 'cccv_0.2C_0.2C'), feasible_pool[0])
    other_protos = [p for p in feasible_pool if p['id'] != init_proto['id']]
    z0 = np.zeros(len(keys), dtype=float)
    z_s1, _, J_s1 = RAE.run_lm_calibration(z0, base, keys, [init_proto], targets, param_name, model_name, tmp_root / 'stage1', n_iters=3, workers=1)
    F_0 = J_s1.T @ J_s1
    d = len(keys)
    eps = 1e-4
    base_ld = float(np.linalg.slogdet(F_0 + eps * np.eye(d))[1])
    spec_copy = dict(spec)
    spec_copy['charge_c_rate'] = init_proto['charge_c_rate']
    spec_copy['discharge_c_rate'] = init_proto['discharge_c_rate']
    (tmp_root / 'task_spec.json').write_text(json.dumps(spec_copy, indent=2), encoding='utf-8')
    jacs = {}
    for proto in other_protos:
        J_p, _ = OP4._protocol_jacobian(tmp_root, base, keys, z_s1, proto, list(range(d)), workers=1)
        if J_p is not None:
            jacs[proto['id']] = J_p.T @ J_p

    saved = json.loads((EXP_ROOT / folder / f'multi_new_filtered__case_{cid}' / 'active_exp_result.json').read_text(encoding='utf-8'))
    cand_ids = list(jacs.keys())
    k1_top = max(cand_ids, key=lambda pid: float(np.linalg.slogdet(F_0 + jacs[pid] + eps * np.eye(d))[1]) - base_ld)
    matches_saved = (k1_top == saved['dopt_2nd_protocol'])

    per_k = {}
    for k in (1, 2, 3):
        if len(cand_ids) < k:
            continue
        chosen = []
        F_cur = F_0.copy()
        rem = list(cand_ids)
        for _ in range(k):
            best_p, best_ld = None, -1e18
            for pid in rem:
                ld = float(np.linalg.slogdet(F_cur + jacs[pid] + eps * np.eye(d))[1])
                if ld > best_ld:
                    best_ld = ld
                    best_p = pid
            chosen.append(best_p)
            F_cur = F_cur + jacs[best_p]
            rem.remove(best_p)
        f_greedy = float(np.linalg.slogdet(F_cur + eps * np.eye(d))[1]) - base_ld

        opt_val, opt_set = -1e18, None
        for comb in itertools.combinations(cand_ids, k):
            F_c = F_0.copy()
            for pid in comb:
                F_c = F_c + jacs[pid]
            val = float(np.linalg.slogdet(F_c + eps * np.eye(d))[1]) - base_ld
            if val > opt_val:
                opt_val = val
                opt_set = list(comb)
        ratio = f_greedy / opt_val if opt_val > 0 else 1.0
        per_k[str(k)] = {
            'greedy_set': chosen,
            'opt_set': opt_set,
            'f_greedy': f_greedy,
            'f_opt': opt_val,
            'ratio': ratio,
            'exact_match': (set(chosen) == set(opt_set)),
        }
    shutil.rmtree(tmp_root, ignore_errors=True)
    return {'case_id': cid, 'k1_matches_saved': matches_saved, 'per_k': per_k}


def compute_op4_multistep():
    tasks = []
    for folder in ('active_protocol_5chem_10cases', 'active_protocol_5chem_extra10'):
        for p in sorted((EXP_ROOT / folder).glob('multi_new_filtered__case_*')):
            cid = int(p.name.split('_')[-1])
            tasks.append((folder, cid))
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=_rw_worker_init) as pool:
        rows = list(pool.map(_op4_case_worker, tasks))
    tmp_parent = DOCS_ROOT / '_rev_op4_tmp'
    if tmp_parent.exists():
        shutil.rmtree(tmp_parent, ignore_errors=True)
    summary = {}
    for k in ('1', '2', '3'):
        ks = [r['per_k'][k] for r in rows if k in r['per_k']]
        ratios = [x['ratio'] for x in ks]
        fg = [x['f_greedy'] for x in ks]
        fo = [x['f_opt'] for x in ks]
        summary[f'k={k}'] = {
            'n': len(ks),
            'mean_f_greedy': float(np.mean(fg)),
            'median_f_greedy': float(np.median(fg)),
            'mean_f_opt': float(np.mean(fo)),
            'mean_ratio_pct': float(100.0 * np.mean(ratios)),
            'min_ratio_pct': float(100.0 * np.min(ratios)),
            'exact_match_count': int(sum(1 for x in ks if x['exact_match'])),
        }
    return {
        'k1_matches_saved_count': int(sum(1 for r in rows if r['k1_matches_saved'])),
        'total_cases': len(rows),
        'summary': summary,
    }


def main():
    t0 = time.time()
    print('[1/3] Computing bootstrap 95% CIs and Holm-Bonferroni corrections...', flush=True)
    s1 = compute_bootstrap_and_holm()
    print(f'[1/3] Done in {time.time() - t0:.1f}s', flush=True)

    t1 = time.time()
    print('[2/3] Computing Real-World 9 multi-mask & pure-voltage sensitivity...', flush=True)
    s2 = compute_real_world_sensitivity()
    print(f'[2/3] Done in {time.time() - t1:.1f}s (max C/20 diff={s2["max_c20_diff_vs_eval_json"]:.6f})', flush=True)

    t2 = time.time()
    print('[3/3] Computing Operator 4 multi-step (k=1,2,3) greedy vs exhaustive D-optimality...', flush=True)
    s3 = compute_op4_multistep()
    print(f'[3/3] Done in {time.time() - t2:.1f}s (k1 match={s3["k1_matches_saved_count"]}/{s3["total_cases"]})', flush=True)

    out = {
        'bootstrap_and_holm': s1,
        'real_world_sensitivity': s2,
        'op4_multistep_submodular': s3,
    }
    out_path = DOCS_ROOT / 'revision_verifications.json'
    out_path.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'SAVED: {out_path}', flush=True)


if __name__ == '__main__':
    main()
