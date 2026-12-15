import json
import math
import os
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, iqr, trim_mean, wilcoxon

ROOT = Path(r'D:\research\BatteryAgent')
EXP_ROOT = ROOT / 'experiment'
DOCS_ROOT = ROOT / 'docs'

DIR_MAP = {
    'paper_200': 'paper_agent_full200_merged',
    'ours_med_200': 'skill_v21_medium_full200_100e',
    'ours_max_200': 'skill_v21_full200_100e',
    'oss_200': 'oss_full200_100e',
    'sei_med': 'sei_v21_medium_all5_60e',
    'sei_max': 'sei_v21_all5_60e',
    'sei_bare': 'sei_bare_medium_all5_60e',
    'rw_med': 'real_world_v21_medium_m2_all9_100e',
    'rw_max': 'real_world_v21_aligned_m2_all9_100e',
    'rw_bare': 'real_world_bare_medium_all9_100e',
    'abl_pure': 'ablation20_pure_numerical_100e',
    'abl_bare': 'ablation20_bare_medium_100e',
    'abl_no_tr': 'ablation20_no_tr_medium_100e',
    'abl_no_jac': 'ablation20_no_jacobian_medium_100e',
    'abl_no_nh': 'ablation20_no_noharm_medium_100e',
    'oregan_bare': 'orogan10_bare_medium_100e',
    'oregan_rest10_bare': 'oregan_rest10_bare_medium_100e',
    'chen18_bare': 'chen18_bare_medium_100e',
    'oregan_rest18_no_tr': 'oregan_rest18_no_tr_medium_100e',
    'oregan_rest18_no_jac': 'oregan_rest18_no_jacobian_medium_100e',
    'oregan_rest18_no_nh': 'oregan_rest18_no_noharm_medium_100e',
    'bbo_cmaes_200': 'bbo_cmaes_full200_100e',
    'bbo_de_200': 'bbo_de_full200_100e',
    'bbo_gpbo_200': 'bbo_gpbo_full200_100e',
    'bbo_trf_200': 'bbo_trf_full200_100e',
    'bbo_cmaes_rw': 'bbo_cmaes_real9_100e',
    'bbo_de_rw': 'bbo_de_real9_100e',
    'bbo_gpbo_rw': 'bbo_gpbo_real9_100e',
    'bbo_trf_rw': 'bbo_trf_real9_100e',
    'bbo_cmaes_sei': 'bbo_cmaes_sei5_60e',
    'bbo_de_sei': 'bbo_de_sei5_60e',
    'bbo_gpbo_sei': 'bbo_gpbo_sei5_60e',
    'bbo_trf_sei': 'bbo_trf_sei5_60e',
}

PUBLISHED_TABLE2 = {
    'o3': {'regular_mape': 10.96, 'extreme_mape': 35.63, 'overall_mape': 23.29, 'overall_rmse': 1.069},
    'bo': {
        'regular': {'Chen2020': 211.97, 'ORegan2022': 81.73, 'Ecker2015': 27.37, 'Prada2013': 56.31, 'Marquis2019': 13.54},
        'extreme': {'Chen2020': 159.41, 'ORegan2022': 84.55, 'Ecker2015': 137.31, 'Prada2013': 17.05, 'Marquis2019': 8.42},
        'regular_mape': 78.18,
        'extreme_mape': 81.35,
        'overall_mape': 79.77,
    },
    'oss': {
        'regular': {'Chen2020': 38.05, 'ORegan2022': 46.34, 'Ecker2015': 7.63, 'Prada2013': 23.74, 'Marquis2019': 9.55},
        'extreme': {'Chen2020': 23.66, 'ORegan2022': 50.88, 'Ecker2015': 45.47, 'Prada2013': 23.96, 'Marquis2019': 19.50},
    },
    'sei': {'oss_mape': 1.37, 'o3_mape': 1.77},
}


def load_run_cases(dirname: str, is_paper: bool = False):
    run_dir = EXP_ROOT / dirname
    cases = {}
    if not run_dir.is_dir():
        return cases
    for cdir in sorted(run_dir.iterdir()):
        if not cdir.is_dir() or '__case_' not in cdir.name:
            continue
        ev_path = cdir / 'evaluation.json'
        if not ev_path.exists():
            continue
        ev = json.loads(ev_path.read_text(encoding='utf-8'))
        summary = ev.get('summary', {})
        ds, cid = cdir.name.split('__case_', 1)
        bm = summary.get('baseline_total_mape')
        fm = summary.get('final_total_mape')
        frm = summary.get('final_total_rmse')
        brm = summary.get('baseline_total_rmse')
        imp = summary.get('improvement_mape_pct')
        loss = (ev.get('final') or {}).get('loss') or {}
        base_loss = (ev.get('baseline') or {}).get('loss') or {}
        if is_paper:
            params_path = cdir / 'params.jsonl'
            if params_path.exists():
                n_search = sum(1 for l in params_path.read_text(encoding='utf-8').splitlines() if l.strip())
                eval_count = 20 + n_search
            else:
                eval_count = 100
        else:
            led_path = cdir / 'ledger.jsonl'
            eval_count = sum(1 for l in led_path.read_text(encoding='utf-8').splitlines() if l.strip()) if led_path.exists() else None
        usage_path = cdir / 'usage_summary.json'
        usage = json.loads(usage_path.read_text(encoding='utf-8')) if usage_path.exists() else {}
        thinking_tok = ((usage.get('last_raw_usage') or {}).get('output_tokens_details') or {}).get('thinking_tokens')
        no_harm_violation = bool(bm is not None and fm is not None and float(fm) > float(bm) + 1e-6)
        cases[cdir.name] = {
            'key': cdir.name,
            'dataset': ds,
            'case_id': cid,
            'param_name': summary.get('param_name'),
            'status': summary.get('status'),
            'baseline_mape': float(bm) if bm is not None else None,
            'final_mape': float(fm) if fm is not None else None,
            'baseline_rmse': float(brm) if brm is not None else None,
            'final_rmse': float(frm) if frm is not None else None,
            'improvement_pct': float(imp) if imp is not None else None,
            'loss': {k: float(v) for k, v in loss.items() if isinstance(v, (int, float))},
            'base_loss': {k: float(v) for k, v in base_loss.items() if isinstance(v, (int, float))},
            'eval_count': eval_count,
            'sessions': usage.get('sessions'),
            'num_turns': usage.get('num_turns'),
            'input_tokens': usage.get('input_tokens'),
            'output_tokens': usage.get('output_tokens'),
            'cache_read_input_tokens': usage.get('cache_read_input_tokens'),
            'elapsed_s': usage.get('elapsed_s'),
            'last_thinking_tokens': thinking_tok,
            'no_harm_violation': no_harm_violation,
            'error': summary.get('error'),
        }
    return cases


def load_op4_dirs(dirnames):
    out = {}
    for dirname in dirnames:
        run_dir = EXP_ROOT / dirname
        if not run_dir.is_dir():
            continue
        for p in sorted(run_dir.glob('*__case_*/active_exp_result.json')):
            cdir = p.parent
            out[cdir.name] = json.loads(p.read_text(encoding='utf-8'))
    return out


def merge_runs(*dicts):
    merged = {}
    for d in dicts:
        for k, v in d.items():
            if v.get('status') == 'ok' and v.get('final_mape') is not None:
                merged[k] = v
            elif k not in merged:
                merged[k] = v
    return merged


def fisher_gt(run_a, run_b, keys, threshold=30.0):
    a_gt = sum(1 for k in keys if run_a.get(k, {}).get('final_mape') is not None and run_a[k]['final_mape'] > threshold)
    b_gt = sum(1 for k in keys if run_b.get(k, {}).get('final_mape') is not None and run_b[k]['final_mape'] > threshold)
    n = len(keys)
    _, p_two = fisher_exact([[a_gt, n - a_gt], [b_gt, n - b_gt]])
    return {'threshold': threshold, 'n': n, 'gt_a': a_gt, 'gt_b': b_gt, 'p_two_sided': float(p_two)}


def paired_wilcoxon(vals_a, vals_b):
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    wins_a = int(np.sum(a < b - 1e-12))
    losses_a = int(np.sum(a > b + 1e-12))
    ties = int(len(a) - wins_a - losses_a)
    diff = a - b
    nonzero = diff[np.abs(diff) > 1e-12]
    if len(nonzero) < 1:
        return {'n': int(len(a)), 'wins_a': wins_a, 'losses_a': losses_a, 'ties': ties, 'p_two_sided': 1.0, 'p_less': 1.0}
    try:
        res_two = wilcoxon(a, b, alternative='two-sided', zero_method='wilcox')
        res_less = wilcoxon(a, b, alternative='less', zero_method='wilcox')
        p2 = float(res_two.pvalue)
        p1 = float(res_less.pvalue)
    except ValueError:
        p2, p1 = 1.0, 1.0
    return {'n': int(len(a)), 'wins_a': wins_a, 'losses_a': losses_a, 'ties': ties, 'p_two_sided': p2, 'p_less': p1}


def paired_test_runs(run_a, run_b, keys):
    va, vb = [], []
    for k in keys:
        ra, rb = run_a.get(k), run_b.get(k)
        if ra and rb and ra['final_mape'] is not None and rb['final_mape'] is not None:
            va.append(ra['final_mape'])
            vb.append(rb['final_mape'])
    return paired_wilcoxon(va, vb)


def summarize_group(run_dict, keys):
    items = [run_dict[k] for k in keys if k in run_dict]
    ok = [x for x in items if x['status'] == 'ok' and x['final_mape'] is not None]
    mapes = [x['final_mape'] for x in ok]
    rmses = [x['final_rmse'] for x in ok if x['final_rmse'] is not None]
    evals = [x['eval_count'] for x in ok if x['eval_count'] is not None]
    turns = [x['num_turns'] for x in ok if x['num_turns'] is not None]
    in_t = [x['input_tokens'] for x in ok if x['input_tokens'] is not None]
    out_t = [x['output_tokens'] for x in ok if x['output_tokens'] is not None]
    ca_t = [x['cache_read_input_tokens'] for x in ok if x['cache_read_input_tokens'] is not None]
    durs = [x['elapsed_s'] for x in ok if x['elapsed_s'] is not None]
    sessions = [x['sessions'] for x in ok if x['sessions'] is not None]
    if not mapes:
        return {'n': len(items), 'ok': 0}
    arr = np.asarray(mapes, dtype=float)
    return {
        'n': len(items),
        'ok': len(ok),
        'mean_mape': float(statistics.mean(mapes)),
        'trim5_mape': float(trim_mean(arr, 0.05)),
        'trim10_mape': float(trim_mean(arr, 0.10)),
        'median_mape': float(statistics.median(mapes)),
        'iqr_mape': float(iqr(arr)),
        'p90_mape': float(np.percentile(arr, 90)),
        'p95_mape': float(np.percentile(arr, 95)),
        'std_mape': float(statistics.stdev(mapes)) if len(mapes) > 1 else 0.0,
        'min_mape': float(min(mapes)),
        'max_mape': float(max(mapes)),
        'mean_rmse': float(statistics.mean(rmses)) if rmses else None,
        'median_rmse': float(statistics.median(rmses)) if rmses else None,
        'no_harm_violations': sum(1 for x in ok if x['no_harm_violation']),
        'gt_30_pct': sum(1 for m in mapes if m > 30.0),
        'gt_50_pct': sum(1 for m in mapes if m > 50.0),
        'gt_100_pct': sum(1 for m in mapes if m > 100.0),
        'lt_1_pct': sum(1 for m in mapes if m < 1.0),
        'mean_evals': float(statistics.mean(evals)) if evals else None,
        'mean_turns': float(statistics.mean(turns)) if turns else None,
        'mean_input_tokens': float(statistics.mean(in_t)) if in_t else None,
        'mean_output_tokens': float(statistics.mean(out_t)) if out_t else None,
        'mean_cache_read_tokens': float(statistics.mean(ca_t)) if ca_t else None,
        'mean_elapsed_s': float(statistics.mean(durs)) if durs else None,
        'retry_count': sum(1 for s in sessions if s > 1),
        'retry_rate_pct': 100.0 * sum(1 for s in sessions if s > 1) / len(sessions) if sessions else None,
    }


def fmt_p(p):
    if p is None:
        return '-'
    if p < 1e-4:
        return f'{p:.2e}'
    return f'{p:.4f}'


def main():
    runs = {k: load_run_cases(v, is_paper=(k == 'paper_200')) for k, v in DIR_MAP.items()}
    runs['bare_oregan20'] = merge_runs(runs['oregan_bare'], runs['oregan_rest10_bare'])
    runs['bare_chen20'] = merge_runs(
        runs['chen18_bare'],
        {k: v for k, v in runs['abl_bare'].items() if k.startswith('multi_') and v.get('param_name') == 'Chen2020'},
    )
    runs['bare_nmc40'] = merge_runs(runs['bare_oregan20'], runs['bare_chen20'])
    runs['no_tr_multi28'] = merge_runs(runs['oregan_rest18_no_tr'], {k: v for k, v in runs['abl_no_tr'].items() if k.startswith('multi_')})
    runs['no_jac_multi28'] = merge_runs(runs['oregan_rest18_no_jac'], {k: v for k, v in runs['abl_no_jac'].items() if k.startswith('multi_')})
    runs['no_nh_multi28'] = merge_runs(runs['oregan_rest18_no_nh'], {k: v for k, v in runs['abl_no_nh'].items() if k.startswith('multi_')})

    op4 = load_op4_dirs(['active_protocol_5chem_10cases', 'active_protocol_5chem_extra10'])
    all200_keys = sorted(runs['ours_med_200'].keys())
    reg100_keys = [k for k in all200_keys if k.startswith('multi_new_filtered')]
    ext100_keys = [k for k in all200_keys if k.startswith('single_new_filtered')]
    abl20_keys = sorted(runs['abl_bare'].keys())
    abl_single_keys = [k for k in abl20_keys if k.startswith('single_new_filtered')]
    abl_multi_keys = [k for k in abl20_keys if k.startswith('multi_new_filtered')]
    oregan20_keys = sorted(runs['bare_oregan20'].keys(), key=lambda s: int(s.split('__case_')[1]))
    chen20_keys = sorted(runs['bare_chen20'].keys(), key=lambda s: int(s.split('__case_')[1]))
    nmc40_keys = sorted(runs['bare_nmc40'].keys(), key=lambda s: int(s.split('__case_')[1]))
    multi28_keys = sorted(runs['no_tr_multi28'].keys(), key=lambda s: int(s.split('__case_')[1]))
    sei5_keys = sorted(runs['sei_med'].keys())
    rw9_keys = sorted(runs['rw_med'].keys())
    non_cat_keys = [k for k in all200_keys if runs['paper_200'][k]['final_mape'] < 50.0]

    chems = ['Chen2020', 'ORegan2022', 'Ecker2015', 'Prada2013', 'Marquis2019']
    t1_cells = {}
    for mode_label, ds_keys in [('Regular', reg100_keys), ('Extreme', ext100_keys)]:
        t1_cells[mode_label] = {}
        for chem in chems:
            ckeys = [k for k in ds_keys if runs['ours_med_200'][k]['param_name'] == chem]
            t1_cells[mode_label][chem] = {
                'paper_flash_med': summarize_group(runs['paper_200'], ckeys),
                'ours_flash_med': summarize_group(runs['ours_med_200'], ckeys),
                'ours_flash_max': summarize_group(runs['ours_max_200'], ckeys),
                'ours_oss_med': summarize_group(runs['oss_200'], ckeys),
                'bbo_cmaes': summarize_group(runs['bbo_cmaes_200'], ckeys),
                'bbo_de': summarize_group(runs['bbo_de_200'], ckeys),
                'bbo_gpbo': summarize_group(runs['bbo_gpbo_200'], ckeys),
                'bbo_trf': summarize_group(runs['bbo_trf_200'], ckeys),
                'paper_published_oss_mape': PUBLISHED_TABLE2['oss'][mode_label.lower()][chem],
                'paper_published_bo_mape': PUBLISHED_TABLE2['bo'][mode_label.lower()][chem],
            }

    table1 = {
        'overall_200': {
            'paper_flash_med': summarize_group(runs['paper_200'], all200_keys),
            'ours_flash_med': summarize_group(runs['ours_med_200'], all200_keys),
            'ours_flash_max': summarize_group(runs['ours_max_200'], all200_keys),
            'ours_oss_med': summarize_group(runs['oss_200'], all200_keys),
            'bbo_cmaes': summarize_group(runs['bbo_cmaes_200'], all200_keys),
            'bbo_de': summarize_group(runs['bbo_de_200'], all200_keys),
            'bbo_gpbo': summarize_group(runs['bbo_gpbo_200'], all200_keys),
            'bbo_trf': summarize_group(runs['bbo_trf_200'], all200_keys),
        },
        'regular_100': {
            'paper_flash_med': summarize_group(runs['paper_200'], reg100_keys),
            'ours_flash_med': summarize_group(runs['ours_med_200'], reg100_keys),
            'ours_flash_max': summarize_group(runs['ours_max_200'], reg100_keys),
            'ours_oss_med': summarize_group(runs['oss_200'], reg100_keys),
            'bbo_cmaes': summarize_group(runs['bbo_cmaes_200'], reg100_keys),
            'bbo_de': summarize_group(runs['bbo_de_200'], reg100_keys),
            'bbo_gpbo': summarize_group(runs['bbo_gpbo_200'], reg100_keys),
            'bbo_trf': summarize_group(runs['bbo_trf_200'], reg100_keys),
        },
        'extreme_100': {
            'paper_flash_med': summarize_group(runs['paper_200'], ext100_keys),
            'ours_flash_med': summarize_group(runs['ours_med_200'], ext100_keys),
            'ours_flash_max': summarize_group(runs['ours_max_200'], ext100_keys),
            'ours_oss_med': summarize_group(runs['oss_200'], ext100_keys),
            'bbo_cmaes': summarize_group(runs['bbo_cmaes_200'], ext100_keys),
            'bbo_de': summarize_group(runs['bbo_de_200'], ext100_keys),
            'bbo_gpbo': summarize_group(runs['bbo_gpbo_200'], ext100_keys),
            'bbo_trf': summarize_group(runs['bbo_trf_200'], ext100_keys),
        },
        'published_ref': PUBLISHED_TABLE2,
        'cells': t1_cells,
        'wilcoxon': {
            'ours_med_vs_paper_overall200': paired_test_runs(runs['ours_med_200'], runs['paper_200'], all200_keys),
            'ours_med_vs_paper_regular100': paired_test_runs(runs['ours_med_200'], runs['paper_200'], reg100_keys),
            'ours_med_vs_paper_extreme100': paired_test_runs(runs['ours_med_200'], runs['paper_200'], ext100_keys),
            'ours_med_vs_ours_max_overall200': paired_test_runs(runs['ours_med_200'], runs['ours_max_200'], all200_keys),
            'ours_oss_vs_paper_flash_overall200': paired_test_runs(runs['oss_200'], runs['paper_200'], all200_keys),
            'ours_med_vs_paper_non_catastrophic': paired_test_runs(runs['ours_med_200'], runs['paper_200'], non_cat_keys),
            'ours_med_vs_bbo_cmaes_overall200': paired_test_runs(runs['ours_med_200'], runs['bbo_cmaes_200'], all200_keys),
            'ours_med_vs_bbo_de_overall200': paired_test_runs(runs['ours_med_200'], runs['bbo_de_200'], all200_keys),
            'ours_med_vs_bbo_gpbo_overall200': paired_test_runs(runs['ours_med_200'], runs['bbo_gpbo_200'], all200_keys),
            'ours_med_vs_bbo_trf_overall200': paired_test_runs(runs['ours_med_200'], runs['bbo_trf_200'], all200_keys),
            'bbo_cmaes_vs_paper_overall200': paired_test_runs(runs['bbo_cmaes_200'], runs['paper_200'], all200_keys),
            'bbo_de_vs_paper_overall200': paired_test_runs(runs['bbo_de_200'], runs['paper_200'], all200_keys),
            'bbo_gpbo_vs_paper_overall200': paired_test_runs(runs['bbo_gpbo_200'], runs['paper_200'], all200_keys),
            'bbo_trf_vs_paper_overall200': paired_test_runs(runs['bbo_trf_200'], runs['paper_200'], all200_keys),
        },
        'non_catastrophic_lt50': {
            'n': len(non_cat_keys),
            'paper_flash_med': summarize_group(runs['paper_200'], non_cat_keys),
            'ours_flash_med': summarize_group(runs['ours_med_200'], non_cat_keys),
        },
    }

    t2_cases = {}
    for k in sei5_keys:
        t2_cases[k] = {
            'baseline_mape': runs['sei_med'][k]['baseline_mape'],
            'bare_med': runs['sei_bare'][k],
            'bbo_cmaes': runs['bbo_cmaes_sei'].get(k),
            'bbo_de': runs['bbo_de_sei'].get(k),
            'bbo_gpbo': runs['bbo_gpbo_sei'].get(k),
            'bbo_trf': runs['bbo_trf_sei'].get(k),
            'ours_med': runs['sei_med'][k],
            'ours_max': runs['sei_max'][k],
        }
    table2 = {
        'cases': t2_cases,
        'summary': {
            'bare_med': summarize_group(runs['sei_bare'], sei5_keys),
            'bbo_cmaes': summarize_group(runs['bbo_cmaes_sei'], sei5_keys),
            'bbo_de': summarize_group(runs['bbo_de_sei'], sei5_keys),
            'bbo_gpbo': summarize_group(runs['bbo_gpbo_sei'], sei5_keys),
            'bbo_trf': summarize_group(runs['bbo_trf_sei'], sei5_keys),
            'ours_med': summarize_group(runs['sei_med'], sei5_keys),
            'ours_max': summarize_group(runs['sei_max'], sei5_keys),
            'published_oss_mape': PUBLISHED_TABLE2['sei']['oss_mape'],
            'published_o3_mape': PUBLISHED_TABLE2['sei']['o3_mape'],
        },
        'wilcoxon': {
            'ours_med_vs_bare': paired_test_runs(runs['sei_med'], runs['sei_bare'], sei5_keys),
            'ours_med_vs_bbo_cmaes': paired_test_runs(runs['sei_med'], runs['bbo_cmaes_sei'], sei5_keys),
            'ours_med_vs_bbo_de': paired_test_runs(runs['sei_med'], runs['bbo_de_sei'], sei5_keys),
            'ours_med_vs_bbo_gpbo': paired_test_runs(runs['sei_med'], runs['bbo_gpbo_sei'], sei5_keys),
            'ours_med_vs_bbo_trf': paired_test_runs(runs['sei_med'], runs['bbo_trf_sei'], sei5_keys),
        },
    }

    t3_cases = {}
    for k in rw9_keys:
        t3_cases[k] = {
            'baseline_mape': runs['rw_med'][k]['baseline_mape'],
            'param_name': runs['rw_med'][k]['param_name'],
            'bare_med': runs['rw_bare'][k],
            'bbo_cmaes': runs['bbo_cmaes_rw'].get(k),
            'bbo_de': runs['bbo_de_rw'].get(k),
            'bbo_gpbo': runs['bbo_gpbo_rw'].get(k),
            'bbo_trf': runs['bbo_trf_rw'].get(k),
            'ours_med': runs['rw_med'][k],
            'ours_max': runs['rw_max'][k],
        }
    rw_groups = {
        'CALCE_3': [k for k in rw9_keys if 'calce_' in k],
        'NASA_4': [k for k in rw9_keys if 'nasa_' in k],
        'Oxford_2': [k for k in rw9_keys if 'oxford_' in k],
        'ALL_9': rw9_keys,
    }
    t3_summary = {}
    for gname, gkeys in rw_groups.items():
        t3_summary[gname] = {
            'bare_med': summarize_group(runs['rw_bare'], gkeys),
            'bbo_cmaes': summarize_group(runs['bbo_cmaes_rw'], gkeys),
            'bbo_de': summarize_group(runs['bbo_de_rw'], gkeys),
            'bbo_gpbo': summarize_group(runs['bbo_gpbo_rw'], gkeys),
            'bbo_trf': summarize_group(runs['bbo_trf_rw'], gkeys),
            'ours_med': summarize_group(runs['rw_med'], gkeys),
            'ours_max': summarize_group(runs['rw_max'], gkeys),
        }
    table3 = {
        'cases': t3_cases,
        'groups': t3_summary,
        'wilcoxon': {
            'ours_med_vs_bare_all9': paired_test_runs(runs['rw_med'], runs['rw_bare'], rw9_keys),
            'ours_max_vs_bare_all9': paired_test_runs(runs['rw_max'], runs['rw_bare'], rw9_keys),
            'ours_med_vs_bbo_cmaes_all9': paired_test_runs(runs['rw_med'], runs['bbo_cmaes_rw'], rw9_keys),
            'ours_med_vs_bbo_de_all9': paired_test_runs(runs['rw_med'], runs['bbo_de_rw'], rw9_keys),
            'ours_med_vs_bbo_gpbo_all9': paired_test_runs(runs['rw_med'], runs['bbo_gpbo_rw'], rw9_keys),
            'ours_med_vs_bbo_trf_all9': paired_test_runs(runs['rw_med'], runs['bbo_trf_rw'], rw9_keys),
        },
    }

    abl_arms = [
        ('Paper (med)', 'paper_200'),
        ('Pure Numerical', 'abl_pure'),
        ('w/o Trust-Region', 'abl_no_tr'),
        ('w/o Jacobian/FIM', 'abl_no_jac'),
        ('w/o Safety Gate', 'abl_no_nh'),
        ('Bare Agent (med)', 'abl_bare'),
        ('Full (med)', 'ours_med_200'),
        ('Full (max)', 'ours_max_200'),
    ]
    table4 = {}
    for split_name, skeys in [('ALL_20', abl20_keys), ('SINGLE_10', abl_single_keys), ('MULTI_10', abl_multi_keys)]:
        table4[split_name] = {}
        for label, rkey in abl_arms:
            st = summarize_group(runs[rkey], skeys)
            st['wilcoxon_vs_full_med'] = paired_test_runs(runs[rkey], runs['ours_med_200'], skeys)
            table4[split_name][label] = st

    oregan20_arms = [
        ('Full (med)', 'ours_med_200'),
        ('w/o Safety Gate', 'no_nh_multi28'),
        ('w/o Trust-Region', 'no_tr_multi28'),
        ('Bare Agent (med)', 'bare_oregan20'),
        ('w/o Jacobian/FIM', 'no_jac_multi28'),
        ('Full (max)', 'ours_max_200'),
    ]
    table4_oregan20 = {}
    for label, rkey in oregan20_arms:
        st = summarize_group(runs[rkey], oregan20_keys)
        st['wilcoxon_vs_full_med'] = paired_test_runs(runs[rkey], runs['ours_med_200'], oregan20_keys)
        st['fisher_gt30_vs_full_med'] = fisher_gt(runs['ours_med_200'], runs[rkey], oregan20_keys, 30.0)
        table4_oregan20[label] = st

    multi28_arms = [
        ('Full (med)', 'ours_med_200'),
        ('w/o Safety Gate', 'no_nh_multi28'),
        ('w/o Trust-Region', 'no_tr_multi28'),
        ('w/o Jacobian/FIM', 'no_jac_multi28'),
        ('Full (max)', 'ours_max_200'),
    ]
    table4_multi28 = {}
    for label, rkey in multi28_arms:
        st = summarize_group(runs[rkey], multi28_keys)
        st['wilcoxon_vs_full_med'] = paired_test_runs(runs[rkey], runs['ours_med_200'], multi28_keys)
        st['fisher_gt30_vs_full_med'] = fisher_gt(runs['ours_med_200'], runs[rkey], multi28_keys, 30.0)
        table4_multi28[label] = st

    t4b_oregan20_cases = {}
    for k in oregan20_keys:
        t4b_oregan20_cases[k] = {
            'bare_med': runs['bare_oregan20'][k],
            'full_med': runs['ours_med_200'][k],
            'full_max': runs['ours_max_200'][k],
            'no_nh': runs['no_nh_multi28'][k],
            'no_tr': runs['no_tr_multi28'][k],
            'no_jac': runs['no_jac_multi28'][k],
        }
    table4b = {
        'regimes': {
            '1D_Single_10': {
                'bare_med': summarize_group(runs['abl_bare'], abl_single_keys),
                'full_med': summarize_group(runs['ours_med_200'], abl_single_keys),
                'full_max': summarize_group(runs['ours_max_200'], abl_single_keys),
                'wilcoxon_full_med_vs_bare': paired_test_runs(runs['ours_med_200'], runs['abl_bare'], abl_single_keys),
            },
            '3D_SEI_Case3': {
                'bare_med': runs['sei_bare'].get('sei_degradation__case_3'),
                'full_med': runs['sei_med'].get('sei_degradation__case_3'),
                'full_max': runs['sei_max'].get('sei_degradation__case_3'),
            },
            '9D_Moderate_Multi_10': {
                'bare_med': summarize_group(runs['abl_bare'], abl_multi_keys),
                'full_med': summarize_group(runs['ours_med_200'], abl_multi_keys),
                'full_max': summarize_group(runs['ours_max_200'], abl_multi_keys),
                'wilcoxon_full_med_vs_bare': paired_test_runs(runs['ours_med_200'], runs['abl_bare'], abl_multi_keys),
            },
            '9D_Chen2020_20': {
                'bare_med': summarize_group(runs['bare_chen20'], chen20_keys),
                'full_med': summarize_group(runs['ours_med_200'], chen20_keys),
                'full_max': summarize_group(runs['ours_max_200'], chen20_keys),
                'wilcoxon_full_med_vs_bare': paired_test_runs(runs['ours_med_200'], runs['bare_chen20'], chen20_keys),
            },
            '9D_ORegan2022_20': {
                'bare_med': summarize_group(runs['bare_oregan20'], oregan20_keys),
                'full_med': summarize_group(runs['ours_med_200'], oregan20_keys),
                'full_max': summarize_group(runs['ours_max_200'], oregan20_keys),
                'wilcoxon_full_med_vs_bare': paired_test_runs(runs['ours_med_200'], runs['bare_oregan20'], oregan20_keys),
                'wilcoxon_full_max_vs_bare': paired_test_runs(runs['ours_max_200'], runs['bare_oregan20'], oregan20_keys),
            },
            '9D_NMC811_40': {
                'bare_med': summarize_group(runs['bare_nmc40'], nmc40_keys),
                'full_med': summarize_group(runs['ours_med_200'], nmc40_keys),
                'full_max': summarize_group(runs['ours_max_200'], nmc40_keys),
                'wilcoxon_full_med_vs_bare': paired_test_runs(runs['ours_med_200'], runs['bare_nmc40'], nmc40_keys),
                'wilcoxon_full_max_vs_bare': paired_test_runs(runs['ours_max_200'], runs['bare_nmc40'], nmc40_keys),
            },
            '10D_Real_World_9': {
                'bare_med': summarize_group(runs['rw_bare'], rw9_keys),
                'full_med': summarize_group(runs['rw_med'], rw9_keys),
                'full_max': summarize_group(runs['rw_max'], rw9_keys),
                'wilcoxon_full_med_vs_bare': paired_test_runs(runs['rw_med'], runs['rw_bare'], rw9_keys),
            },
        },
        'oregan20_cases': t4b_oregan20_cases,
    }

    op4_keys = sorted(op4.keys(), key=lambda s: int(s.split('__case_')[1]))
    s_u, r_u, d_u = [], [], []
    s_a, r_a, d_a = [], [], []
    s_l2, r_l2, d_l2 = [], [], []
    s_re, r_re, d_re = [], [], []
    gains = []
    op4_cases = {}
    for k in op4_keys:
        row = op4[k]
        arms = row['arms']
        for arm_name, u_lst, a_lst, l2_lst, re_lst in [
            ('single_protocol', s_u, s_a, s_l2, s_re),
            ('random_2nd', r_u, r_a, r_l2, r_re),
            ('fisher_d_optimal', d_u, d_a, d_l2, d_re),
        ]:
            u_lst.append(float(arms[arm_name]['extrapolation']['unseen_heldout_mean_mape']))
            a_lst.append(float(arms[arm_name]['extrapolation']['all_pool_mean_mape']))
            l2_lst.append(float(arms[arm_name]['recovery']['log_l2_error']))
            re_lst.append(float(arms[arm_name]['recovery']['mean_rel_error_all_pct']))
        gains.append(float(row.get('op4_d_opt_gain') or 0.0))
        op4_cases[k] = {
            'case_id': row['case_id'],
            'param_name': row['param_name'],
            'random_2nd_protocol': row['random_2nd_protocol'],
            'dopt_2nd_protocol': row['dopt_2nd_protocol'],
            'op4_d_opt_gain': row.get('op4_d_opt_gain'),
            'new_effective_rank': (row.get('op4_ranking') or [{}])[0].get('new_effective_rank'),
            'unseen_mape': {
                'single': float(arms['single_protocol']['extrapolation']['unseen_heldout_mean_mape']),
                'random': float(arms['random_2nd']['extrapolation']['unseen_heldout_mean_mape']),
                'dopt': float(arms['fisher_d_optimal']['extrapolation']['unseen_heldout_mean_mape']),
            },
            'log_l2': {
                'single': float(arms['single_protocol']['recovery']['log_l2_error']),
                'random': float(arms['random_2nd']['recovery']['log_l2_error']),
                'dopt': float(arms['fisher_d_optimal']['recovery']['log_l2_error']),
            },
        }
    op4_by_chem = {}
    for chem in chems:
        ckeys = [k for k in op4_keys if op4_cases[k]['param_name'] == chem]
        op4_by_chem[chem] = {
            'n': len(ckeys),
            'single_mean': float(statistics.mean([op4_cases[k]['unseen_mape']['single'] for k in ckeys])),
            'random_mean': float(statistics.mean([op4_cases[k]['unseen_mape']['random'] for k in ckeys])),
            'dopt_mean': float(statistics.mean([op4_cases[k]['unseen_mape']['dopt'] for k in ckeys])),
            'single_med': float(statistics.median([op4_cases[k]['unseen_mape']['single'] for k in ckeys])),
            'random_med': float(statistics.median([op4_cases[k]['unseen_mape']['random'] for k in ckeys])),
            'dopt_med': float(statistics.median([op4_cases[k]['unseen_mape']['dopt'] for k in ckeys])),
            'mean_gain': float(statistics.mean([op4_cases[k]['op4_d_opt_gain'] for k in ckeys])),
        }

    table5 = {
        'n': len(op4_keys),
        'cases': op4_cases,
        'by_chemistry': op4_by_chem,
        'summary': {
            'single_protocol': {
                'mean_unseen_mape': float(statistics.mean(s_u)),
                'median_unseen_mape': float(statistics.median(s_u)),
                'mean_all_pool_mape': float(statistics.mean(s_a)),
                'mean_log_l2': float(statistics.mean(s_l2)),
                'median_log_l2': float(statistics.median(s_l2)),
                'mean_rel_err_pct': float(statistics.mean(s_re)),
            },
            'random_2nd': {
                'mean_unseen_mape': float(statistics.mean(r_u)),
                'median_unseen_mape': float(statistics.median(r_u)),
                'mean_all_pool_mape': float(statistics.mean(r_a)),
                'mean_log_l2': float(statistics.mean(r_l2)),
                'median_log_l2': float(statistics.median(r_l2)),
                'mean_rel_err_pct': float(statistics.mean(r_re)),
            },
            'fisher_d_optimal': {
                'mean_unseen_mape': float(statistics.mean(d_u)),
                'median_unseen_mape': float(statistics.median(d_u)),
                'mean_all_pool_mape': float(statistics.mean(d_a)),
                'mean_log_l2': float(statistics.mean(d_l2)),
                'median_log_l2': float(statistics.median(d_l2)),
                'mean_rel_err_pct': float(statistics.mean(d_re)),
                'mean_d_opt_gain': float(statistics.mean(gains)),
            },
        },
        'wilcoxon': {
            'dopt_vs_single_unseen': paired_wilcoxon(d_u, s_u),
            'dopt_vs_random_unseen': paired_wilcoxon(d_u, r_u),
            'dopt_vs_single_logl2': paired_wilcoxon(d_l2, s_l2),
            'dopt_vs_random_logl2': paired_wilcoxon(d_l2, r_l2),
        },
    }

    cost_groups = [
        ('Main 200: Paper (flash, med)', 'paper_200', all200_keys),
        ('Main 200: Ours (flash, med)', 'ours_med_200', all200_keys),
        ('Main 200: Ours (flash, max)', 'ours_max_200', all200_keys),
        ('Main 200: Ours (gpt-oss-120b, med)', 'oss_200', all200_keys),
        ('SEI 5: Bare (med)', 'sei_bare', sei5_keys),
        ('SEI 5: Ours (med)', 'sei_med', sei5_keys),
        ('SEI 5: Ours (max)', 'sei_max', sei5_keys),
        ('Real-World 9: Bare (med)', 'rw_bare', rw9_keys),
        ('Real-World 9: Ours (med)', 'rw_med', rw9_keys),
        ('Real-World 9: Ours (max)', 'rw_max', rw9_keys),
        ('Ablation 20: Pure Numerical', 'abl_pure', abl20_keys),
        ('Ablation 20: Bare (med)', 'abl_bare', abl20_keys),
        ('Ablation 20: w/o Trust-Region', 'abl_no_tr', abl20_keys),
        ('Ablation 20: w/o Jacobian/FIM', 'abl_no_jac', abl20_keys),
        ('Ablation 20: w/o Safety Gate', 'abl_no_nh', abl20_keys),
        ('Ablation 20: Full (med)', 'ours_med_200', abl20_keys),
        ('Ablation 20: Full (max)', 'ours_max_200', abl20_keys),
        ('ORegan 20: Full (med)', 'ours_med_200', oregan20_keys),
        ('ORegan 20: w/o Safety Gate', 'no_nh_multi28', oregan20_keys),
        ('ORegan 20: w/o Trust-Region', 'no_tr_multi28', oregan20_keys),
        ('ORegan 20: Bare (med)', 'bare_oregan20', oregan20_keys),
        ('ORegan 20: w/o Jacobian/FIM', 'no_jac_multi28', oregan20_keys),
        ('Chen 20: Bare (med)', 'bare_chen20', chen20_keys),
        ('Chen 20: Full (med)', 'ours_med_200', chen20_keys),
        ('NMC811 40: Bare (med)', 'bare_nmc40', nmc40_keys),
        ('NMC811 40: Full (med)', 'ours_med_200', nmc40_keys),
    ]
    table6 = {label: summarize_group(runs[rkey], ckeys) for label, rkey, ckeys in cost_groups}

    compiled = {
        'table1_main_200': table1,
        'table2_sei_5': table2,
        'table3_real_world_9': table3,
        'table4_ablation_20': table4,
        'table4_oregan20': table4_oregan20,
        'table4_multi28': table4_multi28,
        'table4b_scaling_law': table4b,
        'table5_operator4_20': table5,
        'table6_compute_and_tokens': table6,
    }
    DOCS_ROOT.mkdir(parents=True, exist_ok=True)
    (DOCS_ROOT / 'paper_results_compiled.json').write_text(json.dumps(compiled, indent=2, ensure_ascii=False), encoding='utf-8')

    md = []
    md.append('# Compiled Paper Results & Statistical Tests')
    md.append('')
    md.append('## Table 1: 200-Case First-Cycle Calibration Benchmark')
    md.append('')
    md.append('| Group | Model & Effort | Mean MAPE (%) | 10%-Trim | Median MAPE (%) | P95 | Mean RMSE | >50% / >100% | No-Harm | Mean Evals | Ours Win Rate (p) |')
    md.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    t1_methods = [
        ('Paper (flash, med)', 'paper_flash_med'),
        ('SciPy TRF (0-Tok)', 'bbo_trf'),
        ('DE (0-Tok)', 'bbo_de'),
        ('CMA-ES (0-Tok)', 'bbo_cmaes'),
        ('GP-BO (0-Tok)', 'bbo_gpbo'),
        ('Ours (gpt-oss-120b, med)', 'ours_oss_med'),
        ('Ours (flash, med)', 'ours_flash_med'),
        ('Ours (flash, max)', 'ours_flash_max'),
    ]
    for split_lbl, skey in [('Overall (200)', 'overall_200'), ('Regular (100)', 'regular_100'), ('Extreme (100)', 'extreme_100')]:
        for mlabel, mkey in t1_methods:
            st = table1[skey][mkey]
            wr = '-'
            if skey == 'overall_200' and mkey in ('bbo_trf', 'bbo_de', 'bbo_cmaes', 'bbo_gpbo'):
                w = table1['wilcoxon'][f'ours_med_vs_{mkey}_overall200']
                wr = f"{w['wins_a']}/{w['n']} (p1={fmt_p(w['p_less'])})"
            elif skey == 'overall_200' and mkey == 'ours_flash_med':
                w = table1['wilcoxon']['ours_med_vs_paper_overall200']
                wr = f"{w['wins_a']}/{w['n']} vs Paper (p1={fmt_p(w['p_less'])})"
            elif skey == 'regular_100' and mkey == 'ours_flash_med':
                w = table1['wilcoxon']['ours_med_vs_paper_regular100']
                wr = f"{w['wins_a']}/{w['n']} vs Paper (p1={fmt_p(w['p_less'])})"
            elif skey == 'extreme_100' and mkey == 'ours_flash_med':
                w = table1['wilcoxon']['ours_med_vs_paper_extreme100']
                wr = f"{w['wins_a']}/{w['n']} vs Paper (p1={fmt_p(w['p_less'])})"
            elif skey == 'overall_200' and mkey == 'ours_oss_med':
                w = table1['wilcoxon']['ours_oss_vs_paper_flash_overall200']
                wr = f"{w['wins_a']}/{w['n']} vs Paper (p2={fmt_p(w['p_two_sided'])})"
            md.append(f"| {split_lbl} | {mlabel} | {st['mean_mape']:.3f} | {st['trim10_mape']:.3f} | {st['median_mape']:.3f} | {st['p95_mape']:.2f} | {st['mean_rmse']:.3f} | {st['gt_50_pct']} / {st['gt_100_pct']} | {st['no_harm_violations']} | {st['mean_evals']:.1f} | {wr} |")

    md.append('')
    md.append('### Table 1b: 10 Chemistry × Mode Cells (Mean MAPE % / Median % / RMSE)')
    md.append('')
    md.append('| Mode | Chemistry | Paper BO (Pub.) | GP-BO (0-Tok) | CMA-ES (0-Tok) | Paper OSS (Pub.) | Ours OSS (med) | Paper (flash, med) | Ours (flash, med) | Ours (flash, max) |')
    md.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for mode_lbl in ('Regular', 'Extreme'):
        for chem in chems:
            c = t1_cells[mode_lbl][chem]
            md.append(
                f"| {mode_lbl} | {chem} | {c['paper_published_bo_mape']:.2f} | "
                f"{c['bbo_gpbo']['mean_mape']:.2f} ({c['bbo_gpbo']['median_mape']:.2f}) | "
                f"{c['bbo_cmaes']['mean_mape']:.2f} ({c['bbo_cmaes']['median_mape']:.2f}) | "
                f"{c['paper_published_oss_mape']:.2f} | "
                f"{c['ours_oss_med']['mean_mape']:.2f} ({c['ours_oss_med']['median_mape']:.2f}) | "
                f"{c['paper_flash_med']['mean_mape']:.2f} | "
                f"{c['ours_flash_med']['mean_mape']:.3f} ({c['ours_flash_med']['median_mape']:.3f}, {c['ours_flash_med']['mean_rmse']:.3f}) | "
                f"{c['ours_flash_max']['mean_mape']:.3f} |"
            )

    md.append('')
    md.append('## Table 2: 200-Cycle SEI Degradation Benchmark (5 Cases)')
    md.append('')
    md.append('| Case | Baseline | CMA-ES | DE | GP-BO | TRF | Bare (med) | Ours (med) | Ours (max) |')
    md.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in sei5_keys:
        c = t2_cases[k]
        md.append(f"| {k.split('__')[1]} | {c['baseline_mape']:.2f} | {c['bbo_cmaes']['final_mape']:.4f} | {c['bbo_de']['final_mape']:.4f} | {c['bbo_gpbo']['final_mape']:.4f} | {c['bbo_trf']['final_mape']:.4f} | {c['bare_med']['final_mape']:.4f} | {c['ours_med']['final_mape']:.4f} | {c['ours_max']['final_mape']:.4f} |")
    md.append(f"| **Mean** | - | {table2['summary']['bbo_cmaes']['mean_mape']:.4f} | {table2['summary']['bbo_de']['mean_mape']:.4f} | {table2['summary']['bbo_gpbo']['mean_mape']:.4f} | {table2['summary']['bbo_trf']['mean_mape']:.4f} | **{table2['summary']['bare_med']['mean_mape']:.4f}** | **{table2['summary']['ours_med']['mean_mape']:.4f}** | **{table2['summary']['ours_max']['mean_mape']:.4f}** |")
    md.append(f"| Published Ref (Paper OSS / O3) | - | - | - | - | - | - | 1.37 / 1.77 | 1.37 / 1.77 |")

    md.append('')
    md.append('## Table 3: Real-World Commercial Batteries (9 Cells: CALCE / NASA / Oxford)')
    md.append('')
    md.append('| Cell / Group | Baseline | CMA-ES | DE | GP-BO | TRF | Bare (med) | Ours (med) MAPE (Q/I/V, evals) | Ours (max) |')
    md.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k in rw9_keys:
        c = t3_cases[k]
        fl = c['ours_med']['loss']
        qiv = f"{fl.get('Q_mape', 0):.1f}/{fl.get('I_mape', 0):.1f}/{fl.get('V_mape', 0):.1f}"
        md.append(f"| {k.replace('real_world__case_', '')} | {c['baseline_mape']:.1f} | {c['bbo_cmaes']['final_mape']:.2f} | {c['bbo_de']['final_mape']:.2f} | {c['bbo_gpbo']['final_mape']:.2f} | {c['bbo_trf']['final_mape']:.2f} | {c['bare_med']['final_mape']:.2f} | {c['ours_med']['final_mape']:.2f} ({qiv}, {c['ours_med']['eval_count']}) | {c['ours_max']['final_mape']:.2f} |")
    for gname in ('CALCE_3', 'NASA_4', 'Oxford_2', 'ALL_9'):
        g = t3_summary[gname]
        md.append(f"| **{gname} Mean (Med)** | - | {g['bbo_cmaes']['mean_mape']:.2f} ({g['bbo_cmaes']['median_mape']:.2f}) | {g['bbo_de']['mean_mape']:.2f} ({g['bbo_de']['median_mape']:.2f}) | {g['bbo_gpbo']['mean_mape']:.2f} ({g['bbo_gpbo']['median_mape']:.2f}) | {g['bbo_trf']['mean_mape']:.2f} ({g['bbo_trf']['median_mape']:.2f}) | {g['bare_med']['mean_mape']:.2f} ({g['bare_med']['median_mape']:.2f}) | **{g['ours_med']['mean_mape']:.2f} ({g['ours_med']['median_mape']:.2f})** | **{g['ours_max']['mean_mape']:.2f} ({g['ours_max']['median_mape']:.2f})** |")
    w_rw = table3['wilcoxon']['ours_med_vs_bare_all9']
    md.append(f"\nPaired Wilcoxon (`Ours med` vs `Bare med`, n=9): wins={w_rw['wins_a']}/9, one-sided p={fmt_p(w_rw['p_less'])}, two-sided p={fmt_p(w_rw['p_two_sided'])}.")

    md.append('')
    md.append('## Table 4: Physically Isolated Component Ablations (`ablation20`, Effort=medium, B=100)')
    md.append('')
    for split_name in ('ALL_20', 'SINGLE_10', 'MULTI_10'):
        md.append(f'### {split_name}')
        md.append('| Variant | Mean MAPE | Median MAPE | Max MAPE | Mean RMSE | No-Harm Viol. | Mean Evals | Mean Turns | p vs Full (med) |')
        md.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for label, _ in abl_arms:
            st = table4[split_name][label]
            p_val = fmt_p(st['wilcoxon_vs_full_med']['p_two_sided']) if label != 'Full (med)' else '-'
            ev_s = f"{st['mean_evals']:.1f}" if st['mean_evals'] is not None else '-'
            tu_s = f"{st['mean_turns']:.1f}" if st['mean_turns'] is not None else '-'
            md.append(f"| {label} | {st['mean_mape']:.3f} | {st['median_mape']:.3f} | {st['max_mape']:.3f} | {st['mean_rmse']:.3f} | {st['no_harm_violations']} | {ev_s} | {tu_s} | {p_val} |")
        md.append('')

    md.append('### ORegan20 Full Population Ablation (n=20, Effort=medium, B=100)')
    md.append('| Variant | Mean MAPE | Median MAPE | Max MAPE | >30% / >50% | Fisher p (>30%) | Wilcoxon p_two vs Full |')
    md.append('|---|---:|---:|---:|---:|---:|---:|')
    for label, _ in oregan20_arms:
        st = table4_oregan20[label]
        pw = fmt_p(st['wilcoxon_vs_full_med']['p_two_sided']) if label != 'Full (med)' else '-'
        pf = fmt_p(st['fisher_gt30_vs_full_med']['p_two_sided']) if label != 'Full (med)' else '-'
        md.append(f"| {label} | {st['mean_mape']:.3f} | {st['median_mape']:.3f} | {st['max_mape']:.2f} | {st['gt_30_pct']} / {st['gt_50_pct']} | {pf} | {pw} |")
    md.append('')

    md.append('### Multi28 Combined Ablation (n=28, Effort=medium, B=100)')
    md.append('| Variant | Mean MAPE | Median MAPE | Max MAPE | >30% / >50% | Wilcoxon p_two vs Full |')
    md.append('|---|---:|---:|---:|---:|---:|')
    for label, _ in multi28_arms:
        st = table4_multi28[label]
        pw = fmt_p(st['wilcoxon_vs_full_med']['p_two_sided']) if label != 'Full (med)' else '-'
        md.append(f"| {label} | {st['mean_mape']:.3f} | {st['median_mape']:.3f} | {st['max_mape']:.2f} | {st['gt_30_pct']} / {st['gt_50_pct']} | {pw} |")
    md.append('')

    md.append('## Table 4b: Regime-Dependent Performance Boundary (`Bare med` vs `Full med` & `Full max`)')
    md.append('')
    md.append('| Regime | n | Bare (med) Mean / Med | Full (med) Mean / Med | Full (max) Mean / Med | Bare Evals | Full (med) Evals | Wilcoxon p (Full med < Bare) |')
    md.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for rlabel, rkey in [
        ('1D Smooth (Single)', '1D_Single_10'),
        ('3D Coupled 200-Cycle SEI (Case 3)', '3D_SEI_Case3'),
        ('9D Moderate Coupled (Multi)', '9D_Moderate_Multi_10'),
        ('9D Chen2020 Full Pop.', '9D_Chen2020_20'),
        ('9D Stiff ORegan2022 Full Pop.', '9D_ORegan2022_20'),
        ('9D Combined NMC811 Full Pop.', '9D_NMC811_40'),
        ('10D Noisy Real Commercial Cells', '10D_Real_World_9'),
    ]:
        rg = table4b['regimes'][rkey]
        if rkey == '3D_SEI_Case3':
            md.append(f"| {rlabel} | 1 | {rg['bare_med']['final_mape']:.3f} / - | {rg['full_med']['final_mape']:.3f} / - | {rg['full_max']['final_mape']:.3f} / - | {rg['bare_med']['eval_count']} | {rg['full_med']['eval_count']} | - |")
        else:
            w = rg['wilcoxon_full_med_vs_bare']
            md.append(
                f"| {rlabel} | {rg['bare_med']['n']} | {rg['bare_med']['mean_mape']:.3f} / {rg['bare_med']['median_mape']:.3f} | "
                f"{rg['full_med']['mean_mape']:.3f} / {rg['full_med']['median_mape']:.3f} | "
                f"{rg['full_max']['mean_mape']:.3f} / {rg['full_max']['median_mape']:.3f} | "
                f"{rg['bare_med']['mean_evals']:.1f} | {rg['full_med']['mean_evals']:.1f} | {fmt_p(w['p_less'])} (wins {w['wins_a']}/{w['n']}) |"
            )

    md.append('')
    md.append(f'## Table 5: Operator 4 Fisher D-Optimal Active Protocol Selection ({len(op4_keys)} Cases, 5 Chemistries)')
    md.append('')
    md.append('| Case (Chemistry) | Random 2nd | D-Optimal 2nd (Δlog det F) | Single Unseen MAPE | Random Unseen MAPE | D-Opt Unseen MAPE | log L2 (Single / Rand / D-Opt) |')
    md.append('|---|---|---|---:|---:|---:|---:|')
    for k in op4_keys:
        c = op4_cases[k]
        md.append(
            f"| case_{c['case_id']} ({c['param_name']}) | {c['random_2nd_protocol']} | {c['dopt_2nd_protocol']} (+{c['op4_d_opt_gain']:.1f}) | "
            f"{c['unseen_mape']['single']:.2f}% | {c['unseen_mape']['random']:.2f}% | **{c['unseen_mape']['dopt']:.2f}%** | "
            f"{c['log_l2']['single']:.3f} / {c['log_l2']['random']:.3f} / {c['log_l2']['dopt']:.3f} |"
        )
    s5 = table5['summary']
    w5_s = table5['wilcoxon']['dopt_vs_single_unseen']
    w5_r = table5['wilcoxon']['dopt_vs_random_unseen']
    n_op4 = len(op4_keys)
    md.append(f"| **Mean (n={n_op4})** | - | +{s5['fisher_d_optimal']['mean_d_opt_gain']:.1f} | {s5['single_protocol']['mean_unseen_mape']:.2f}% | {s5['random_2nd']['mean_unseen_mape']:.2f}% | **{s5['fisher_d_optimal']['mean_unseen_mape']:.2f}%** | {s5['single_protocol']['mean_log_l2']:.4f} / {s5['random_2nd']['mean_log_l2']:.4f} / {s5['fisher_d_optimal']['mean_log_l2']:.4f} |")
    md.append(f"| **Median (n={n_op4})** | - | - | {s5['single_protocol']['median_unseen_mape']:.2f}% | {s5['random_2nd']['median_unseen_mape']:.2f}% | **{s5['fisher_d_optimal']['median_unseen_mape']:.2f}%** | {s5['single_protocol']['median_log_l2']:.4f} / {s5['random_2nd']['median_log_l2']:.4f} / {s5['fisher_d_optimal']['median_log_l2']:.4f} |")
    md.append(f"\nWilcoxon (unseen MAPE): D-opt < Single `p_one={fmt_p(w5_s['p_less'])}, p_two={fmt_p(w5_s['p_two_sided'])}` (wins {w5_s['wins_a']}/{n_op4}); D-opt < Random `p_one={fmt_p(w5_r['p_less'])}, p_two={fmt_p(w5_r['p_two_sided'])}` (wins {w5_r['wins_a']}/{n_op4}).")

    md.append('')
    md.append('## Table 6: Simulation Budget, Turns, Wall-Clock & Token Cost Summary')
    md.append('')
    md.append('| Experiment Group | n (ok) | Mean Evals | Mean Turns | Input Tok | Cache Read Tok | Output Tok | Mean Time (s) | Retries (%) |')
    md.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for label, st in table6.items():
        ev_s = f"{st['mean_evals']:.1f}" if st.get('mean_evals') is not None else '-'
        tu_s = f"{st['mean_turns']:.1f}" if st.get('mean_turns') is not None else '-'
        in_s = f"{st['mean_input_tokens']:,.0f}" if st.get('mean_input_tokens') is not None else '-'
        ca_s = f"{st['mean_cache_read_tokens']:,.0f}" if st.get('mean_cache_read_tokens') is not None else '-'
        ou_s = f"{st['mean_output_tokens']:,.0f}" if st.get('mean_output_tokens') is not None else '-'
        du_s = f"{st['mean_elapsed_s']:.0f}" if st.get('mean_elapsed_s') is not None else '-'
        re_s = f"{st['retry_rate_pct']:.1f}%" if st.get('retry_rate_pct') is not None else '-'
        md.append(f"| {label} | {st['ok']} | {ev_s} | {tu_s} | {in_s} | {ca_s} | {ou_s} | {du_s} | {re_s} |")

    md_text = '\n'.join(md) + '\n'
    (DOCS_ROOT / 'paper_results_summary.md').write_text(md_text, encoding='utf-8')
    print('WROTE:', DOCS_ROOT / 'paper_results_compiled.json')
    print('WROTE:', DOCS_ROOT / 'paper_results_summary.md')
    print('\n=== KEY WILCOXON P-VALUES ===')
    for sec_name, wdict in [
        ('Table 1', table1['wilcoxon']),
        ('Table 2', table2['wilcoxon']),
        ('Table 3', table3['wilcoxon']),
        ('Table 5', table5['wilcoxon']),
    ]:
        for k, v in wdict.items():
            print(f'  {sec_name} | {k}: n={v["n"]} wins_a={v["wins_a"]} losses_a={v["losses_a"]} ties={v["ties"]} p_less={fmt_p(v["p_less"])} p_two={fmt_p(v["p_two_sided"])}')
    for rk, rg in table4b['regimes'].items():
        if 'wilcoxon_full_med_vs_bare' in rg:
            v = rg['wilcoxon_full_med_vs_bare']
            print(f'  Table 4b | {rk} (Full med vs Bare): n={v["n"]} wins_a={v["wins_a"]} p_less={fmt_p(v["p_less"])} p_two={fmt_p(v["p_two_sided"])}')


if __name__ == '__main__':
    main()
