import argparse
import concurrent.futures
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description='Run the paper agent over a case batch')
    parser.add_argument('--dataset', default='single_new_filtered')
    parser.add_argument('--param-name', default='Chen2020')
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--warmup-steps', type=int, default=20)
    parser.add_argument('--warmup-seed', type=int, default=1234)
    parser.add_argument('--reasoning-effort', default='medium')
    parser.add_argument('--concurrency', type=int, default=10)
    parser.add_argument('--case-timeout', type=float, default=300.0)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--exclude-run-dir', default=None)
    parser.add_argument('--run-dir', default=None)
    return parser.parse_args()


def select_cases(datasets, param_name, limit, exclude_run_dir=None):
    wanted = {name.strip() for name in param_name.split(',') if name.strip()}
    excluded = set()
    if exclude_run_dir:
        exclude_root = Path(exclude_run_dir).resolve()
        for case_dir in exclude_root.glob('*__case_*'):
            evaluation_path = case_dir / 'evaluation.json'
            if not evaluation_path.exists():
                continue
            evaluation = json.loads(evaluation_path.read_text(encoding='utf-8'))
            record = evaluation.get('summary', {})
            if record.get('status') == 'ok':
                dataset = case_dir.name.split('__case_')[0]
                excluded.add((dataset, record.get('case_id')))
    cases = []
    for dataset in datasets:
        root = PROJECT_ROOT / 'bench_inputs' / dataset
        for case_dir in root.glob('case_*'):
            spec = json.loads((case_dir / 'task_spec.json').read_text(encoding='utf-8'))
            if wanted and spec['simulator']['parameter_set'] not in wanted:
                continue
            case = {'dataset': dataset, 'case_id': spec['case_id']}
            if (dataset, case['case_id']) in excluded:
                continue
            cases.append(case)
    cases.sort(key=lambda item: (item['dataset'], item['case_id']))
    return cases if limit <= 0 else cases[:limit]


def make_run_dir(args):
    if args.run_dir:
        return Path(args.run_dir).resolve()
    stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    dataset_label = args.dataset.replace(',', '_')
    param_label = args.param_name.replace(',', '_') if args.param_name else 'all'
    return PROJECT_ROOT / 'agent_bench_runs' / f'paper_batch_{dataset_label}_{param_label}_{args.rounds}r_{stamp}'


def subprocess_env():
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    env['PYTHONUNBUFFERED'] = '1'
    return env


def run_one(case, args, run_dir):
    dataset = case['dataset']
    case_id = case['case_id']
    command = [
        sys.executable,
        str(SCRIPT_DIR / 'run_paper_agent.py'),
        '--case-id', str(case_id),
        '--dataset', dataset,
        '--rounds', str(args.rounds),
        '--warmup-steps', str(args.warmup_steps),
        '--warmup-seed', str(args.warmup_seed),
        '--reasoning-effort', args.reasoning_effort,
        '--run-dir', str(run_dir),
    ]
    case_dir = run_dir / f'{dataset}__case_{case_id}'
    has_state = any((case_dir / name).exists() for name in ('params.jsonl', 'warmup.jsonl', 'memory.jsonl'))
    if args.resume and has_state:
        command.append('--resume')
    started = time.time()
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=args.case_timeout,
            env=subprocess_env(),
        )
        return {
            'dataset': dataset,
            'case_id': case_id,
            'returncode': completed.returncode,
            'elapsed_s': time.time() - started,
            'stdout': completed.stdout[-4000:],
            'stderr': completed.stderr[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            'dataset': dataset,
            'case_id': case_id,
            'returncode': None,
            'elapsed_s': time.time() - started,
            'error': 'timeout',
            'stdout': (exc.stdout or '')[-4000:] if isinstance(exc.stdout, str) else '',
            'stderr': (exc.stderr or '')[-4000:] if isinstance(exc.stderr, str) else '',
        }


def score_one(case, args, run_dir):
    dataset = case['dataset']
    case_id = case['case_id']
    case_dir = run_dir / f'{dataset}__case_{case_id}'
    if not case_dir.exists():
        return {'dataset': dataset, 'case_id': case_id, 'status': 'missing'}
    try:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT_DIR / 'score_case.py'), '--case-dir', str(case_dir)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=args.case_timeout,
            env=subprocess_env(),
        )
        return {
            'dataset': dataset,
            'case_id': case_id,
            'returncode': completed.returncode,
            'stdout': completed.stdout[-4000:],
            'stderr': completed.stderr[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            'dataset': dataset,
            'case_id': case_id,
            'returncode': None,
            'error': 'timeout',
            'stdout': (exc.stdout or '')[-4000:] if isinstance(exc.stdout, str) else '',
            'stderr': (exc.stderr or '')[-4000:] if isinstance(exc.stderr, str) else '',
        }


def summarize(cases, args, run_dir):
    records = []
    for case in cases:
        evaluation_path = run_dir / f"{case['dataset']}__case_{case['case_id']}" / 'evaluation.json'
        if not evaluation_path.exists():
            continue
        evaluation = json.loads(evaluation_path.read_text(encoding='utf-8'))
        record = evaluation.get('summary', {})
        if record.get('status') == 'ok':
            record = dict(record)
            record['dataset'] = case['dataset']
            records.append(record)

    def mean(rows, key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return statistics.mean(values) if values else None

    def stdev(rows, key):
        values = [row[key] for row in rows if row.get(key) is not None]
        return statistics.stdev(values) if len(values) > 1 else 0.0

    def stats(rows):
        return {
            'baseline_total_mape_mean': mean(rows, 'baseline_total_mape'),
            'baseline_total_mape_std': stdev(rows, 'baseline_total_mape'),
            'final_total_mape_mean': mean(rows, 'final_total_mape'),
            'final_total_mape_std': stdev(rows, 'final_total_mape'),
            'improvement_mape_pct_mean': mean(rows, 'improvement_mape_pct'),
            'improvement_mape_pct_std': stdev(rows, 'improvement_mape_pct'),
            'baseline_total_rmse_mean': mean(rows, 'baseline_total_rmse'),
            'baseline_total_rmse_std': stdev(rows, 'baseline_total_rmse'),
            'final_total_rmse_mean': mean(rows, 'final_total_rmse'),
            'final_total_rmse_std': stdev(rows, 'final_total_rmse'),
            'improvement_rmse_pct_mean': mean(rows, 'improvement_rmse_pct'),
            'improvement_rmse_pct_std': stdev(rows, 'improvement_rmse_pct'),
        }

    groups = {}
    for record in records:
        key = f"{record['dataset']}/{record['param_name']}"
        groups.setdefault(key, []).append(record)
    group_summary = {key: {'n': len(rows), **stats(rows)} for key, rows in sorted(groups.items())}

    summary = {
        'run_dir': str(run_dir),
        'dataset': args.dataset,
        'param_name': args.param_name,
        'rounds': args.rounds,
        'warmup_steps': args.warmup_steps,
        'warmup_seed': args.warmup_seed,
        'reasoning_effort': args.reasoning_effort,
        'concurrency': args.concurrency,
        'resume': args.resume,
        'exclude_run_dir': args.exclude_run_dir,
        'case_ids': [f"{case['dataset']}__case_{case['case_id']}" for case in cases],
        'scored_cases': len(records),
        'failed_cases': len(cases) - len(records),
        **stats(records),
        'groups': group_summary,
    }
    (run_dir / 'batch_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    return summary


def main():
    args = parse_args()
    datasets = [name.strip() for name in args.dataset.split(',') if name.strip()]
    cases = select_cases(datasets, args.param_name, args.limit, args.exclude_run_dir)
    if not cases:
        print('no cases selected', file=sys.stderr)
        return 2
    run_dir = make_run_dir(args)
    if run_dir.exists() and not args.resume:
        print(f'run directory already exists: {run_dir}; use --resume', file=sys.stderr)
        return 2
    if args.resume:
        run_dir.mkdir(parents=True, exist_ok=True)
    else:
        run_dir.mkdir(parents=True)
    print(json.dumps({'run_dir': str(run_dir), 'cases': len(cases), 'rounds': args.rounds, 'warmup_steps': args.warmup_steps, 'concurrency': args.concurrency, 'resume': args.resume}, indent=2))

    run_results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        futures = {executor.submit(run_one, case, args, run_dir): (case['dataset'], case['case_id']) for case in cases}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            run_results.append(result)
            print(f"case {result.get('dataset')}__{result['case_id']} returncode={result.get('returncode')} elapsed_s={result.get('elapsed_s', 0):.1f}")

    for case in cases:
        result = score_one(case, args, run_dir)
        print(f"score {result.get('dataset')}__{result['case_id']} returncode={result.get('returncode')} status={result.get('status')}")

    summary = summarize(cases, args, run_dir)
    (run_dir / 'batch_runs.json').write_text(json.dumps(run_results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary['failed_cases'] == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())