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

PRESETS = {
    'negative6': [
        ('single_new_filtered', 113),
        ('multi_new_filtered', 49),
        ('single_new_filtered', 36),
        ('single_new_filtered', 59),
        ('single_new_filtered', 170),
        ('single_new_filtered', 93),
    ],
    'worst12': [
        ('single_new_filtered', 59),
        ('single_new_filtered', 36),
        ('single_new_filtered', 170),
        ('single_new_filtered', 174),
        ('single_new_filtered', 185),
        ('multi_new_filtered', 49),
        ('multi_new_filtered', 28),
        ('single_new_filtered', 93),
        ('single_new_filtered', 113),
        ('single_new_filtered', 112),
        ('single_new_filtered', 101),
        ('single_new_filtered', 181),
    ],
    'ablation20': [
        ('single_new_filtered', 1),
        ('single_new_filtered', 30),
        ('single_new_filtered', 158),
        ('single_new_filtered', 170),
        ('single_new_filtered', 189),
        ('single_new_filtered', 212),
        ('single_new_filtered', 70),
        ('single_new_filtered', 97),
        ('single_new_filtered', 121),
        ('single_new_filtered', 138),
        ('multi_new_filtered', 4),
        ('multi_new_filtered', 43),
        ('multi_new_filtered', 224),
        ('multi_new_filtered', 255),
        ('multi_new_filtered', 289),
        ('multi_new_filtered', 331),
        ('multi_new_filtered', 86),
        ('multi_new_filtered', 117),
        ('multi_new_filtered', 146),
        ('multi_new_filtered', 179),
    ],
}

DATASET_ALIASES = {
    'single': 'single_new_filtered',
    'multi': 'multi_new_filtered',
    'sei': 'sei_degradation',
    'real_world': 'real_world',
    'real': 'real_world',
    'single_new_filtered': 'single_new_filtered',
    'multi_new_filtered': 'multi_new_filtered',
    'sei_degradation': 'sei_degradation',
}

ABLATION_SKILLS = {
    'full': 'battery-inverse',
    'no_tr': 'battery-inverse-no-tr',
    'no_jacobian': 'battery-inverse-no-jacobian',
    'no_noharm': 'battery-inverse-no-noharm',
}
ZERO_EVAL_RETRY_PROMPT = 'Zero simulations have been run yet (ledger.jsonl is empty). Calling the Skill tool only loads text instructions and does NOT execute any code automatically. Run simulate_case.py --warmup via Bash/PowerShell right now and complete the calibration until final_params.json is produced.'


def parse_args():
    parser = argparse.ArgumentParser(description='Matched-budget batch runner for battery-inverse skill and bare agent')
    parser.add_argument('--agent-mode', default='skill', choices=['skill', 'bare'])
    parser.add_argument('--skill', default='battery-inverse')
    parser.add_argument('--ablation', default='full', choices=['full', 'no_noharm', 'no_jacobian', 'no_tr'])
    parser.add_argument('--preset', default=None, choices=['negative6', 'worst12', 'ablation20'])
    parser.add_argument('--cases', default=None)
    parser.add_argument('--dataset', default='single_new_filtered,multi_new_filtered')
    parser.add_argument('--param-name', default='')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--max-evals', type=int, default=100)
    parser.add_argument('--max-turns', type=int, default=300)
    parser.add_argument('--max-budget-usd', type=float, default=None)
    parser.add_argument('--case-timeout', type=float, default=3600.0)
    parser.add_argument('--concurrency', type=int, default=4)
    parser.add_argument('--warmup-workers', type=int, default=4)
    parser.add_argument('--early-exit-retries', type=int, default=2)
    parser.add_argument('--min-evals-if-unconverged', type=int, default=25)
    parser.add_argument('--base-url', default=os.getenv('DEEPSEEK_BASE_URL', 'http://103.221.143.59:52135'))
    parser.add_argument('--api-key', default=os.getenv('DEEPSEEK_API_KEY'))
    parser.add_argument('--model', default=os.getenv('DEEPSEEK_MODEL', 'deepseek-flash[1m]'))
    parser.add_argument('--effort', default='medium', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run-dir', default=None)
    return parser.parse_args()


def parse_explicit_cases(raw):
    out = []
    for token in raw.split(','):
        token = token.strip()
        if not token:
            continue
        if ':' not in token:
            raise ValueError(f'expected dataset:id, got {token}')
        ds_raw, cid_raw = token.split(':', 1)
        ds = DATASET_ALIASES.get(ds_raw.strip())
        if not ds:
            raise ValueError(f'unknown dataset alias: {ds_raw}')
        cid_s = cid_raw.strip()
        cid = int(cid_s) if cid_s.isdigit() else cid_s
        out.append({'dataset': ds, 'case_id': cid})
    return out


def select_cases(args):
    if args.preset:
        return [{'dataset': ds, 'case_id': cid} for ds, cid in PRESETS[args.preset]]
    if args.cases:
        return parse_explicit_cases(args.cases)
    datasets = [DATASET_ALIASES.get(d.strip(), d.strip()) for d in args.dataset.split(',') if d.strip()]
    wanted = {name.strip() for name in args.param_name.split(',') if name.strip()}
    cases = []
    for dataset in datasets:
        root = PROJECT_ROOT / 'bench_inputs' / dataset
        if not root.is_dir():
            continue
        for case_dir in root.glob('case_*'):
            spec_path = case_dir / 'task_spec.json'
            if not spec_path.exists():
                continue
            spec = json.loads(spec_path.read_text(encoding='utf-8'))
            if wanted and spec['simulator']['parameter_set'] not in wanted:
                continue
            raw_cid = spec['case_id']
            cid = int(raw_cid) if str(raw_cid).isdigit() else str(raw_cid)
            cases.append({'dataset': dataset, 'case_id': cid})
    cases.sort(key=lambda item: (item['dataset'], str(item['case_id']).isdigit(), int(item['case_id']) if str(item['case_id']).isdigit() else str(item['case_id'])))
    return cases if args.limit <= 0 else cases[:args.limit]


def make_run_dir(args):
    if args.run_dir:
        return Path(args.run_dir).resolve()
    stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    tag = args.preset if args.preset else ('custom' if args.cases else args.dataset.replace(',', '_'))
    return PROJECT_ROOT / 'experiment' / f'{args.agent_mode}_batch_{tag}_{args.max_evals}e_{stamp}'


def subprocess_env(args):
    env = os.environ.copy()
    env['MPLBACKEND'] = 'Agg'
    env['PYTHONUNBUFFERED'] = '1'
    env['OMP_NUM_THREADS'] = '1'
    env['OPENBLAS_NUM_THREADS'] = '1'
    env['MKL_NUM_THREADS'] = '1'
    env['NUMEXPR_NUM_THREADS'] = '1'
    env['BATTERY_MAX_EVALS'] = str(args.max_evals)
    env['BATTERY_WARMUP_WORKERS'] = str(args.warmup_workers)
    if args.ablation and args.ablation != 'full':
        env['BATTERY_ABLATION'] = args.ablation
    else:
        env.pop('BATTERY_ABLATION', None)
    if args.api_key:
        env['DEEPSEEK_API_KEY'] = args.api_key
    if args.base_url:
        env['DEEPSEEK_BASE_URL'] = args.base_url
    if args.model:
        env['DEEPSEEK_MODEL'] = args.model
    return env


def is_scored_ok(case_dir: Path):
    eval_path = case_dir / 'evaluation.json'
    if not eval_path.exists():
        return False
    try:
        data = json.loads(eval_path.read_text(encoding='utf-8'))
        return data.get('summary', {}).get('status') == 'ok'
    except json.JSONDecodeError:
        return False


def count_ledger_evals(case_dir: Path):
    ledger_path = case_dir / 'ledger.jsonl'
    if not ledger_path.exists():
        return None
    lines = [line for line in ledger_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return len(lines)


def read_best_mape(case_dir: Path):
    best_path = case_dir / 'best_state.json'
    if not best_path.exists():
        return None
    try:
        data = json.loads(best_path.read_text(encoding='utf-8'))
        val = data.get('total_mape')
        return float(val) if val is not None else None
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def sync_best_state_to_final(case_dir: Path):
    best_path = case_dir / 'best_state.json'
    if not best_path.exists():
        return False
    try:
        data = json.loads(best_path.read_text(encoding='utf-8'))
        params = data.get('params')
        if not isinstance(params, dict) or not params:
            return False
        (case_dir / 'final_params.json').write_text(json.dumps(params, indent=2), encoding='utf-8')
        return True
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return False


def read_session_id(case_dir: Path):
    path = case_dir / 'session_state.json'
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        sid = data.get('session_id')
        return sid.strip() if isinstance(sid, str) and sid.strip() else None
    except (json.JSONDecodeError, OSError):
        return None


def clear_session_state(case_dir: Path):
    path = case_dir / 'session_state.json'
    if path.exists():
        try:
            path.unlink()
        except OSError:
            pass


def run_and_score_one(case, args, run_dir: Path):
    dataset = case['dataset']
    case_id = case['case_id']
    src_dir = PROJECT_ROOT / 'bench_inputs' / dataset / f'case_{case_id}'
    case_dir = run_dir / f'{dataset}__case_{case_id}'
    if args.resume and is_scored_ok(case_dir):
        return {
            'dataset': dataset,
            'case_id': case_id,
            'skipped': True,
            'elapsed_s': 0.0,
        }
    if not src_dir.is_dir():
        return {
            'dataset': dataset,
            'case_id': case_id,
            'error': f'source case missing: {src_dir}',
            'elapsed_s': 0.0,
        }
    can_resume_case = bool(args.resume and case_dir.is_dir() and (case_dir / 'task_spec.json').exists() and read_session_id(case_dir) and (count_ledger_evals(case_dir) or 0) > 0)
    if not can_resume_case:
        if case_dir.exists():
            shutil.rmtree(case_dir)
        shutil.copytree(src_dir, case_dir)
    command = [
        sys.executable,
        str(SCRIPT_DIR / 'run_battery_skill.py'),
        '--workdir', str(case_dir),
        '--python-exe', sys.executable,
        '--max-evals', str(args.max_evals),
        '--max-turns', str(args.max_turns),
        '--base-url', args.base_url,
        '--model', args.model,
        '--effort', args.effort,
    ]
    if args.max_budget_usd is not None:
        command.extend(['--max-budget-usd', str(args.max_budget_usd)])
    if args.agent_mode == 'skill':
        effective_skill = ABLATION_SKILLS.get(args.ablation, args.skill) if args.skill == 'battery-inverse' else args.skill
        command.extend(['--skill', effective_skill])
    else:
        command.append('--bare')
    if args.api_key:
        command.extend(['--api-key', args.api_key])
    started = time.time()
    agent_error = None
    agent_rc = None
    retries_used = 0
    max_attempts = 1 + max(0, int(args.early_exit_retries))
    for attempt in range(max_attempts):
        agent_error = None
        agent_rc = None
        remaining_timeout = max(60.0, args.case_timeout - (time.time() - started))
        attempt_cmd = list(command) + ['--timeout-s', str(max(60, int(remaining_timeout)))]
        evals_before = count_ledger_evals(case_dir) or 0
        sid = read_session_id(case_dir) if (can_resume_case or attempt > 0) else None
        if sid:
            attempt_cmd.extend(['--resume-session', sid])
            if attempt > 0 and evals_before == 0:
                attempt_cmd.extend(['--resume-prompt', ZERO_EVAL_RETRY_PROMPT])
        try:
            completed = subprocess.run(
                attempt_cmd,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=remaining_timeout + 60.0,
                env=subprocess_env(args),
            )
            agent_rc = completed.returncode
            if agent_rc != 0:
                agent_error = (completed.stderr or completed.stdout)[-2000:]
        except subprocess.TimeoutExpired:
            agent_error = 'batch_timeout'
            break
        evals_after = count_ledger_evals(case_dir) or 0
        if sid and evals_after == evals_before and (agent_rc != 0 or evals_after == 0):
            clear_session_state(case_dir)
        if args.agent_mode != 'skill' or attempt + 1 >= max_attempts:
            break
        evals_now = evals_after
        best_now = read_best_mape(case_dir)
        if best_now is not None and best_now <= 1.0:
            break
        if evals_now is not None and evals_now >= args.max_evals - 2:
            break
        if (time.time() - started) >= args.case_timeout * 0.85:
            break
        is_api_crash = agent_rc != 0
        is_early_exit = evals_now is None or evals_now < args.min_evals_if_unconverged
        if not (is_api_crash or is_early_exit):
            break
        retries_used += 1
    if args.agent_mode == 'skill' and args.ablation != 'no_noharm':
        sync_best_state_to_final(case_dir)
    score_cmd = [sys.executable, str(SCRIPT_DIR / 'score_case.py'), '--case-dir', str(case_dir)]
    score_rc = None
    score_error = None
    try:
        scored = subprocess.run(
            score_cmd,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=args.case_timeout,
            env=subprocess_env(args),
        )
        score_rc = scored.returncode
        if score_rc != 0:
            score_error = (scored.stderr or scored.stdout)[-2000:]
    except subprocess.TimeoutExpired:
        score_error = 'score_timeout'
    return {
        'dataset': dataset,
        'case_id': case_id,
        'skipped': False,
        'agent_rc': agent_rc,
        'agent_error': agent_error,
        'score_rc': score_rc,
        'score_error': score_error,
        'eval_count': count_ledger_evals(case_dir),
        'retries_used': retries_used,
        'session_id': read_session_id(case_dir),
        'elapsed_s': round(time.time() - started, 2),
    }


def read_usage_summary(case_dir: Path):
    path = case_dir / 'usage_summary.json'
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError:
        return {}


def metric_stats(rows):
    ok = [r for r in rows if r.get('status') == 'ok' and r.get('final_total_mape') is not None]
    if not ok:
        return {'total': len(rows), 'ok': 0, 'failed': len(rows)}
    mapes = [float(r['final_total_mape']) for r in ok]
    rmses = [float(r['final_total_rmse']) for r in ok]
    base_mapes = [float(r['baseline_total_mape']) for r in ok if r.get('baseline_total_mape') is not None]
    imps = [float(r['improvement_mape_pct']) for r in ok if r.get('improvement_mape_pct') is not None]
    evals = [int(r['eval_count']) for r in ok if r.get('eval_count') is not None]
    turns = [int(r['num_turns']) for r in ok if r.get('num_turns') is not None]
    in_toks = [int(r['input_tokens']) for r in ok if r.get('input_tokens') is not None]
    out_toks = [int(r['output_tokens']) for r in ok if r.get('output_tokens') is not None]
    tot_toks = [int(r['total_tokens']) for r in ok if r.get('total_tokens') is not None]
    elapsed = [float(r['elapsed_s']) for r in ok if r.get('elapsed_s') is not None]
    return {
        'total': len(rows),
        'ok': len(ok),
        'failed': len(rows) - len(ok),
        'mean_baseline_mape': round(statistics.mean(base_mapes), 4) if base_mapes else None,
        'mean_final_mape': round(statistics.mean(mapes), 4),
        'std_final_mape': round(statistics.stdev(mapes), 4) if len(mapes) > 1 else 0.0,
        'median_final_mape': round(statistics.median(mapes), 4),
        'mean_final_rmse': round(statistics.mean(rmses), 4),
        'std_final_rmse': round(statistics.stdev(rmses), 4) if len(rmses) > 1 else 0.0,
        'median_final_rmse': round(statistics.median(rmses), 4),
        'mean_improvement_mape_pct': round(statistics.mean(imps), 2) if imps else None,
        'negative_improvement_count': sum(1 for v in imps if v < 0.0),
        'catastrophic_gt50_count': sum(1 for v in mapes if v > 50.0),
        'catastrophic_gt100_count': sum(1 for v in mapes if v > 100.0),
        'mean_eval_count': round(statistics.mean(evals), 2) if evals else None,
        'max_eval_count': max(evals) if evals else None,
        'mean_turns': round(statistics.mean(turns), 2) if turns else None,
        'mean_input_tokens': round(statistics.mean(in_toks), 1) if in_toks else None,
        'mean_output_tokens': round(statistics.mean(out_toks), 1) if out_toks else None,
        'mean_total_tokens': round(statistics.mean(tot_toks), 1) if tot_toks else None,
        'sum_total_tokens': sum(tot_toks) if tot_toks else None,
        'mean_elapsed_s': round(statistics.mean(elapsed), 2) if elapsed else None,
    }


def summarize(cases, run_results, args, run_dir: Path):
    run_map = {(r['dataset'], r['case_id']): r for r in run_results}
    rows = []
    for case in cases:
        dataset = case['dataset']
        case_id = case['case_id']
        case_dir = run_dir / f'{dataset}__case_{case_id}'
        eval_path = case_dir / 'evaluation.json'
        usage = read_usage_summary(case_dir)
        row = {
            'dataset': dataset,
            'case_id': case_id,
            'status': 'missing',
            'eval_count': count_ledger_evals(case_dir),
            'num_turns': usage.get('num_turns'),
            'input_tokens': usage.get('input_tokens'),
            'output_tokens': usage.get('output_tokens'),
            'cache_read_input_tokens': usage.get('cache_read_input_tokens'),
            'total_tokens': usage.get('total_tokens'),
            'elapsed_s': run_map.get((dataset, case_id), {}).get('elapsed_s') or usage.get('elapsed_s'),
        }
        if eval_path.exists():
            data = json.loads(eval_path.read_text(encoding='utf-8'))
            summary = data.get('summary', {})
            row.update({
                'status': summary.get('status'),
                'param_name': summary.get('param_name'),
                'baseline_total_mape': summary.get('baseline_total_mape'),
                'final_total_mape': summary.get('final_total_mape'),
                'improvement_mape_pct': summary.get('improvement_mape_pct'),
                'baseline_total_rmse': summary.get('baseline_total_rmse'),
                'final_total_rmse': summary.get('final_total_rmse'),
                'improvement_rmse_pct': summary.get('improvement_rmse_pct'),
                'error': summary.get('error'),
            })
        else:
            row['error'] = run_map.get((dataset, case_id), {}).get('agent_error') or run_map.get((dataset, case_id), {}).get('score_error')
        rows.append(row)
    by_dataset = defaultdict(list)
    by_group = defaultdict(list)
    for row in rows:
        by_dataset[row['dataset']].append(row)
        if row.get('param_name'):
            by_group[f"{row['dataset']}__{row['param_name']}"].append(row)
    payload = {
        'config': {
            'agent_mode': args.agent_mode,
            'ablation': args.ablation,
            'skill': args.skill if args.agent_mode == 'skill' else None,
            'model': args.model,
            'max_evals': args.max_evals,
            'max_turns': args.max_turns,
            'max_budget_usd': args.max_budget_usd,
            'case_timeout': args.case_timeout,
            'concurrency': args.concurrency,
            'warmup_workers': args.warmup_workers,
            'run_dir': str(run_dir),
        },
        'overall': metric_stats(rows),
        'by_dataset': {k: metric_stats(v) for k, v in sorted(by_dataset.items())},
        'by_group': {k: metric_stats(v) for k, v in sorted(by_group.items())},
        'cases': rows,
    }
    out_path = run_dir / 'batch_summary.json'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    return payload, out_path


def main():
    args = parse_args()
    if not args.api_key:
        print('DEEPSEEK_API_KEY is not set; use --api-key or set the env var', file=sys.stderr)
        raise SystemExit(2)
    cases = select_cases(args)
    if not cases:
        print('no cases selected', file=sys.stderr)
        raise SystemExit(2)
    run_dir = make_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f'Running {len(cases)} cases ({args.agent_mode}, max_evals={args.max_evals}, concurrency={args.concurrency}) -> {run_dir}', flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futures = {pool.submit(run_and_score_one, case, args, run_dir): case for case in cases}
        done = 0
        for future in concurrent.futures.as_completed(futures):
            res = future.result()
            results.append(res)
            done += 1
            status_tag = 'SKIP' if res.get('skipped') else ('OK' if res.get('score_rc') == 0 else 'ERR')
            print(f"[{done}/{len(cases)}] {res['dataset']}__case_{res['case_id']} {status_tag} evals={res.get('eval_count')} elapsed={res.get('elapsed_s')}s", flush=True)
    payload, out_path = summarize(cases, results, args, run_dir)
    print(json.dumps(payload['overall'], indent=2, ensure_ascii=False))
    print(f'Summary written to: {out_path}')


if __name__ == '__main__':
    main()
