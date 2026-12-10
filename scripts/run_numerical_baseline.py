import argparse
import concurrent.futures
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
SIM_SCRIPT = PROJECT_ROOT / 'plugins' / 'battery-inverse' / 'skills' / 'battery-inverse' / 'scripts' / 'simulate_case.py'
sys.path.insert(0, str(SCRIPT_DIR))

import run_skill_batch as RB


def parse_args():
    parser = argparse.ArgumentParser(description='Pure numerical (w/o LLM) ablation using identical skill operators')
    parser.add_argument('--preset', default=None, choices=['negative6', 'worst12', 'ablation20'])
    parser.add_argument('--cases', default=None)
    parser.add_argument('--dataset', default='single_new_filtered,multi_new_filtered')
    parser.add_argument('--param-name', default='')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--max-evals', type=int, default=100)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--warmup-workers', type=int, default=3)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run-dir', default=None)
    return parser.parse_args()


def base_env(args):
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    env['PYTHONUNBUFFERED'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['NUMEXPR_NUM_THREADS'] = '1'
    env['BATTERY_MAX_EVALS'] = str(args.max_evals)
    env['BATTERY_WARMUP_WORKERS'] = str(args.warmup_workers)
    env.pop('BATTERY_ABLATION', None)
    return env


def run_json_cmd(cmd, env, timeout=600.0):
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=timeout,
        env=env,
    )
    if proc.returncode != 0:
        return None
    text = proc.stdout.strip()
    start = text.find('{')
    if start < 0:
        return None
    try:
        return json.loads(text[start:])
    except json.JSONDecodeError:
        return None


def run_one_numerical(case, args, run_dir: Path):
    dataset = case['dataset']
    case_id = case['case_id']
    src_dir = PROJECT_ROOT / 'bench_inputs' / dataset / f'case_{case_id}'
    case_dir = run_dir / f'{dataset}__case_{case_id}'
    if args.resume and RB.is_scored_ok(case_dir):
        return {'dataset': dataset, 'case_id': case_id, 'skipped': True, 'elapsed_s': 0.0}
    if case_dir.exists():
        shutil.rmtree(case_dir)
    shutil.copytree(src_dir, case_dir)
    env = base_env(args)
    started = time.time()
    py = sys.executable
    sim = str(SIM_SCRIPT)
    run_json_cmd([py, sim, '--case-dir', str(case_dir), '--warmup', '--max-evals', str(args.max_evals)], env, timeout=900.0)
    while True:
        evals = RB.count_ledger_evals(case_dir) or 0
        best_mape = RB.read_best_mape(case_dir)
        if evals >= args.max_evals or (best_mape is not None and best_mape < 0.25):
            break
        diag = run_json_cmd([py, sim, '--case-dir', str(case_dir), '--diagnose'], env, timeout=120.0)
        if not diag or diag.get('status') != 'ok':
            break
        prop = run_json_cmd([py, sim, '--case-dir', str(case_dir), '--propose', '--mode', 'auto'], env, timeout=120.0)
        cands = (prop or {}).get('candidates') or []
        if not cands:
            prop = run_json_cmd([py, sim, '--case-dir', str(case_dir), '--propose', '--mode', 'escape'], env, timeout=120.0)
            cands = (prop or {}).get('candidates') or []
        if not cands:
            break
        improved = False
        for idx in range(min(2, len(cands))):
            if (RB.count_ledger_evals(case_dir) or 0) >= args.max_evals:
                break
            res = run_json_cmd([py, sim, '--case-dir', str(case_dir), '--candidate-index', str(idx), '--backtrack', '--max-evals', str(args.max_evals)], env, timeout=300.0)
            if res and res.get('improved_best'):
                improved = True
                break
        if not improved and (RB.count_ledger_evals(case_dir) or 0) >= args.max_evals:
            break
    scored = subprocess.run(
        [py, str(SCRIPT_DIR / 'score_case.py'), '--case-dir', str(case_dir)],
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
        timeout=180.0,
        env=env,
    )
    return {
        'dataset': dataset,
        'case_id': case_id,
        'skipped': False,
        'score_rc': scored.returncode,
        'eval_count': RB.count_ledger_evals(case_dir),
        'elapsed_s': round(time.time() - started, 2),
    }


def main():
    args = parse_args()
    cases = RB.select_cases(args)
    stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    tag = args.preset if args.preset else ('custom' if args.cases else args.dataset.replace(',', '_'))
    run_dir = Path(args.run_dir).resolve() if args.run_dir else (PROJECT_ROOT / 'experiment' / f'numerical_only_{tag}_{args.max_evals}e_{stamp}')
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'Running {len(cases)} cases (pure_numerical w/o LLM, max_evals={args.max_evals}, concurrency={args.concurrency}) -> {run_dir}', flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = {pool.submit(run_one_numerical, case, args, run_dir): case for case in cases}
        done = 0
        for fut in concurrent.futures.as_completed(futures):
            res = fut.result()
            results.append(res)
            done += 1
            tag_s = 'SKIP' if res.get('skipped') else ('OK' if res.get('score_rc') == 0 else 'ERR')
            print(f"[{done}/{len(cases)}] {res['dataset']}__case_{res['case_id']} {tag_s} evals={res.get('eval_count')} elapsed={res.get('elapsed_s')}s", flush=True)
    rows = []
    run_map = {(r['dataset'], r['case_id']): r for r in results}
    for case in cases:
        ds, cid = case['dataset'], case['case_id']
        case_dir = run_dir / f'{ds}__case_{cid}'
        eval_path = case_dir / 'evaluation.json'
        row = {'dataset': ds, 'case_id': cid, 'status': 'missing', 'eval_count': RB.count_ledger_evals(case_dir), 'elapsed_s': run_map.get((ds, cid), {}).get('elapsed_s')}
        if eval_path.exists():
            s = json.loads(eval_path.read_text(encoding='utf-8')).get('summary', {})
            row.update({
                'status': s.get('status'),
                'param_name': s.get('param_name'),
                'baseline_total_mape': s.get('baseline_total_mape'),
                'final_total_mape': s.get('final_total_mape'),
                'improvement_mape_pct': s.get('improvement_mape_pct'),
                'baseline_total_rmse': s.get('baseline_total_rmse'),
                'final_total_rmse': s.get('final_total_rmse'),
                'improvement_rmse_pct': s.get('improvement_rmse_pct'),
            })
        rows.append(row)
    by_ds = defaultdict(list)
    by_grp = defaultdict(list)
    for row in rows:
        by_ds[row['dataset']].append(row)
        if row.get('param_name'):
            by_grp[f"{row['dataset']}__{row['param_name']}"].append(row)
    payload = {
        'config': {'agent_mode': 'pure_numerical', 'max_evals': args.max_evals, 'concurrency': args.concurrency, 'run_dir': str(run_dir)},
        'overall': RB.metric_stats(rows),
        'by_dataset': {k: RB.metric_stats(v) for k, v in sorted(by_ds.items())},
        'by_group': {k: RB.metric_stats(v) for k, v in sorted(by_grp.items())},
        'cases': rows,
    }
    out_path = run_dir / 'batch_summary.json'
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(payload['overall'], indent=2, ensure_ascii=False))
    print(f'Summary written to: {out_path}')


if __name__ == '__main__':
    main()
