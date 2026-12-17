import argparse
import concurrent.futures
from concurrent.futures.process import BrokenProcessPool
import contextlib
import io
import json
import math
import os
import shutil
import sys
import time
import warnings
import zlib
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import pybamm
from scipy.optimize import differential_evolution, least_squares, minimize
from scipy.stats import norm
from scipy.stats.qmc import Sobol, scale
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

import cma

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
PLUGIN_SCRIPTS = PROJECT_ROOT / 'plugins' / 'battery-inverse' / 'skills' / 'battery-inverse' / 'scripts'
for _p in (str(SCRIPT_DIR), str(PLUGIN_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bench_common as B
import physics_ops as P
import run_skill_batch as RB
import score_case as SC

ALL_METHODS = ('cmaes', 'de', 'gpbo', 'trf')
_MODEL_CACHE = {}
_PARAM_CACHE = {}


class BudgetReached(Exception):
    pass


def _worker_init():
    os.environ['MPLBACKEND'] = 'Agg'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'


def _get_cached_model(model_name):
    if model_name not in _MODEL_CACHE:
        opts = dict(B.MODEL_OPTIONS)
        if model_name == 'SPM':
            _MODEL_CACHE[model_name] = pybamm.lithium_ion.SPM(options=opts)
        elif model_name == 'SPMe':
            _MODEL_CACHE[model_name] = pybamm.lithium_ion.SPMe(options=opts)
        else:
            _MODEL_CACHE[model_name] = pybamm.lithium_ion.DFN(options=opts)
    return _MODEL_CACHE[model_name]


def _get_cached_param(param_name):
    if param_name not in _PARAM_CACHE:
        _PARAM_CACHE[param_name] = B.make_param_values(param_name)
    return _PARAM_CACHE[param_name]


def _build_experiment(case_info, base_param, cycle_idxs):
    v_min = base_param['Lower voltage cut-off [V]']
    v_max = base_param['Upper voltage cut-off [V]']
    return B._pybamm_runner.make_cccv(
        charge_c_rate=case_info['charge_c_rate'],
        charge_v_cut=v_max,
        discharge_c_rate=case_info['discharge_c_rate'],
        discharge_v_cut=v_min,
        cycle_len=cycle_idxs[-1] + 1,
    )


def fast_eval_official(params, target, case_info, cycle_idxs, experiment=None):
    model = _get_cached_model(case_info['model_name'])
    base_param = _get_cached_param(case_info['param_name'])
    param = base_param.copy()
    if params:
        param.update(params)
    exp = experiment if experiment is not None else _build_experiment(case_info, param, cycle_idxs)
    loss_fn = B._real_world_calculate_loss if case_info.get('task_type') == 'real_world' else B._pybamm_runner.calculate_loss
    captured = io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            sim = pybamm.Simulation(model.new_copy(), parameter_values=param, experiment=exp)
            sim.solve(solver=pybamm.CasadiSolver(mode='safe', dt_max=60))
            metrics = [loss_fn(sim, target, cycle_idx=c) for c in cycle_idxs]
            capacity = float(sim.solution.cycles[cycle_idxs[-1]]['Discharge capacity [A.h]'].entries[-1])
        clean = {k: float(sum(float(item[k]) for item in metrics) / len(metrics)) for k in metrics[0].keys()}
        total_mape = sum(clean[k] for k in ('Q_mape', 'I_mape', 'V_mape'))
        total_rmse = sum(clean[k] for k in ('Q_rmse', 'I_rmse', 'V_rmse'))
        return {
            'success': True,
            'loss': clean,
            'total_mape': float(total_mape),
            'total_rmse': float(total_rmse),
            'simulated_capacity': capacity,
        }
    except Exception as exc:
        return {'success': False, 'error': str(exc)}


def parse_args():
    parser = argparse.ArgumentParser(description='Zero-token classical black-box optimizer benchmark runner')
    parser.add_argument('--methods', default='cmaes,de,gpbo,trf')
    parser.add_argument('--preset', default=None, choices=['negative6', 'worst12', 'ablation20'])
    parser.add_argument('--cases', default=None)
    parser.add_argument('--dataset', default='single_new_filtered,multi_new_filtered')
    parser.add_argument('--param-name', default='')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--max-evals', type=int, default=100)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--seed-offset', type=int, default=0)
    parser.add_argument('--run-dir', default=None)
    return parser.parse_args()


def stable_seed(method, dataset, case_id):
    token = f'{method}:{dataset}:{case_id}'.encode('utf-8')
    return int(zlib.crc32(token) & 0x7FFFFFFF)


def dataset_tag(args):
    if args.preset:
        return args.preset
    if args.cases:
        return 'custom'
    ds = [RB.DATASET_ALIASES.get(d.strip(), d.strip()) for d in args.dataset.split(',') if d.strip()]
    if set(ds) == {'single_new_filtered', 'multi_new_filtered'}:
        return 'full200'
    if ds == ['real_world']:
        return 'real9'
    if ds == ['sei_degradation']:
        return 'sei5'
    return '_'.join(ds)


def sobol_samples(n, lo, hi, seed):
    d = len(lo)
    m = max(1, int(math.ceil(math.log2(max(n, 2)))))
    sampler = Sobol(d=d, scramble=True, seed=seed)
    pts = sampler.random_base2(m=m)[:n]
    return scale(pts, lo, hi)


class ObjectiveWrapper:
    def __init__(self, case_dir, case_info, target, keys, base, z_lo, z_hi, max_evals):
        self.case_dir = case_dir
        self.case_info = case_info
        self.target = target
        self.keys = keys
        self.base = base
        self.z_lo = np.asarray(z_lo, dtype=float)
        self.z_hi = np.asarray(z_hi, dtype=float)
        self.max_evals = int(max_evals)
        self.eval_count = 0
        self.ledger_path = case_dir / 'ledger.jsonl'
        self.sim_dir = case_dir / '_sim_tmp'
        self.cycle_idxs = case_info.get('cycle_idxs') or [1]
        self.baseline_res = None
        self.best_res = None
        self.best_mape = None
        self.best_params = {}
        self.zero_cached = False
        self.experiment = _build_experiment(case_info, _get_cached_param(case_info['param_name']), self.cycle_idxs)

    def eval_z(self, z):
        z_arr = np.clip(np.asarray(z, dtype=float).ravel(), self.z_lo, self.z_hi)
        if self.eval_count == 1 and not self.zero_cached and np.allclose(z_arr, 0.0, atol=1e-13):
            self.zero_cached = True
            return self.baseline_res
        if self.eval_count >= self.max_evals:
            raise BudgetReached()
        params = {} if np.allclose(z_arr, 0.0, atol=1e-13) else P.z_to_params(z_arr, self.base, self.keys)
        res = fast_eval_official(
            params,
            self.target,
            self.case_info,
            self.cycle_idxs,
            experiment=self.experiment,
        )
        self.eval_count += 1
        success = bool(res.get('success'))
        mape = float(res['total_mape']) if success and res.get('total_mape') is not None else None
        rmse = float(res['total_rmse']) if success and res.get('total_rmse') is not None else None
        loss = res.get('loss') if success else None
        if self.baseline_res is None:
            self.baseline_res = res
        if success and mape is not None and math.isfinite(mape):
            if self.best_mape is None or mape < self.best_mape:
                self.best_mape = mape
                self.best_res = res
                self.best_params = dict(params)
        entry = {
            'eval_index': self.eval_count,
            'success': success,
            'total_mape': mape,
            'total_rmse': rmse,
            'loss': loss,
            'z': [round(float(v), 8) for v in z_arr],
            'params': params,
            'error': None if success else res.get('error'),
        }
        with open(self.ledger_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False, default=str) + '\n')
        return res

    def scalar_loss(self, z):
        res = self.eval_z(z)
        if res.get('success') and res.get('total_mape') is not None and math.isfinite(float(res['total_mape'])):
            return math.log1p(max(0.0, float(res['total_mape'])))
        z_arr = np.asarray(z, dtype=float).ravel()
        return math.log1p(1e4) + 0.01 * float(np.dot(z_arr, z_arr))

    def residual_vec(self, z):
        res = self.eval_z(z)
        if res.get('success') and isinstance(res.get('loss'), dict):
            loss = res['loss']
            vals = [max(0.0, float(loss.get(k, 0.0))) for k in ('Q_mape', 'I_mape', 'V_mape')]
            if all(math.isfinite(v) for v in vals):
                return np.sqrt(np.asarray(vals, dtype=float))
        return np.array([100.0, 100.0, 100.0], dtype=float)


def run_cmaes(obj, z_lo, z_hi, seed):
    d = len(z_lo)
    popsize = max(6, min(10, 4 + int(3.0 * math.log(max(d, 2)))))
    opts = {
        'bounds': [z_lo.tolist(), z_hi.tolist()],
        'maxfevals': max(1, obj.max_evals - obj.eval_count),
        'seed': seed,
        'verbose': -9,
        'popsize': popsize,
    }
    es = cma.CMAEvolutionStrategy(np.zeros(d, dtype=float), 0.25, opts)
    try:
        while not es.stop() and obj.eval_count < obj.max_evals:
            xs = es.ask()
            vals = [obj.scalar_loss(x) for x in xs]
            es.tell(xs, vals)
    except BudgetReached:
        pass


def run_de(obj, z_lo, z_hi, seed):
    d = len(z_lo)
    remaining = max(1, obj.max_evals - obj.eval_count)
    pop_n = min(10, max(6, remaining // 8))
    init_pop = sobol_samples(pop_n, z_lo, z_hi, seed)
    bounds = list(zip(z_lo.tolist(), z_hi.tolist()))
    try:
        differential_evolution(
            obj.scalar_loss,
            bounds=bounds,
            strategy='best1bin',
            maxiter=50,
            tol=0.0,
            atol=0.0,
            init=init_pop,
            polish=False,
            updating='immediate',
            seed=seed,
        )
    except BudgetReached:
        pass


def expected_improvement(x_unit, gp, y_best, xi=0.01):
    x_2d = np.atleast_2d(x_unit)
    mu, sigma = gp.predict(x_2d, return_std=True)
    sigma = np.maximum(sigma, 1e-9)
    imp = y_best - mu - xi
    z = imp / sigma
    return imp * norm.cdf(z) + sigma * norm.pdf(z)


def run_gpbo(obj, z_lo, z_hi, seed):
    d = len(z_lo)
    span = np.maximum(z_hi - z_lo, 1e-9)
    xs_unit = [np.clip((np.zeros(d) - z_lo) / span, 0.0, 1.0)]
    b_res = obj.baseline_res or {}
    b_ok = bool(b_res.get('success') and b_res.get('total_mape') is not None)
    ys_raw = [math.log1p(float(b_res['total_mape'])) if b_ok else None]

    n_init = min(19, max(6, (obj.max_evals - 1) // 4))
    init_z = sobol_samples(n_init, z_lo, z_hi, seed)
    try:
        for z in init_z:
            if obj.eval_count >= obj.max_evals:
                break
            res = obj.eval_z(z)
            ok = bool(res.get('success') and res.get('total_mape') is not None and math.isfinite(float(res['total_mape'])))
            xs_unit.append(np.clip((np.asarray(z) - z_lo) / span, 0.0, 1.0))
            ys_raw.append(math.log1p(max(0.0, float(res['total_mape']))) if ok else None)

        rng = np.random.default_rng(seed)
        step = 0
        while obj.eval_count < obj.max_evals:
            step += 1
            valid_vals = [v for v in ys_raw if v is not None]
            crash_fill = (max(valid_vals) + 1.5) if valid_vals else math.log1p(1e4)
            y_train = np.array([v if v is not None else crash_fill for v in ys_raw], dtype=float)
            x_train = np.vstack(xs_unit)
            kernel = (
                ConstantKernel(1.0, (1e-2, 1e2))
                * Matern(length_scale=np.ones(d), length_scale_bounds=(1e-2, 1e2), nu=2.5)
                + WhiteKernel(noise_level=1e-4, noise_level_bounds=(1e-6, 1e0))
            )
            gp = GaussianProcessRegressor(
                kernel=kernel,
                normalize_y=True,
                n_restarts_optimizer=1,
                random_state=seed + step,
            )
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', ConvergenceWarning)
                gp.fit(x_train, y_train)
            y_best = float(np.min(y_train))
            cand_unit = sobol_samples(1024, np.zeros(d), np.ones(d), seed + 1000 + step)
            ei_vals = expected_improvement(cand_unit, gp, y_best, xi=0.01)
            top_idx = np.argsort(ei_vals)[-3:][::-1]
            best_u = cand_unit[top_idx[0]]
            best_ei = float(ei_vals[top_idx[0]])
            for idx in top_idx:
                opt = minimize(
                    lambda u: -float(expected_improvement(u, gp, y_best, xi=0.01)[0]),
                    cand_unit[idx],
                    method='L-BFGS-B',
                    bounds=[(0.0, 1.0)] * d,
                    options={'maxiter': 20},
                )
                val = -float(opt.fun)
                if math.isfinite(val) and val > best_ei:
                    best_ei = val
                    best_u = np.clip(opt.x, 0.0, 1.0)
            if np.min(np.linalg.norm(x_train - best_u, axis=1)) < 1e-4:
                best_u = np.clip(best_u + rng.normal(0.0, 0.03, size=d), 0.0, 1.0)
            z_next = z_lo + best_u * span
            res = obj.eval_z(z_next)
            ok = bool(res.get('success') and res.get('total_mape') is not None and math.isfinite(float(res['total_mape'])))
            xs_unit.append(best_u)
            ys_raw.append(math.log1p(max(0.0, float(res['total_mape']))) if ok else None)
    except BudgetReached:
        pass


def run_trf(obj, z_lo, z_hi, seed):
    d = len(z_lo)
    try:
        least_squares(
            obj.residual_vec,
            x0=np.zeros(d, dtype=float),
            bounds=(z_lo, z_hi),
            method='trf',
            diff_step=0.05,
            x_scale='jac',
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
            max_nfev=obj.max_evals,
        )
    except BudgetReached:
        pass


OPTIMIZERS = {
    'cmaes': run_cmaes,
    'de': run_de,
    'gpbo': run_gpbo,
    'trf': run_trf,
}


def run_one_case(task):
    method, dataset, case_id, run_dir_str, max_evals, resume, seed_offset = task
    run_dir = Path(run_dir_str)
    src_dir = PROJECT_ROOT / 'bench_inputs' / dataset / f'case_{case_id}'
    case_dir = run_dir / f'{dataset}__case_{case_id}'
    if resume and RB.is_scored_ok(case_dir):
        eval_data = json.loads((case_dir / 'evaluation.json').read_text(encoding='utf-8'))
        summary = eval_data.get('summary', {})
        return {
            'skipped': True,
            'dataset': dataset,
            'case_id': case_id,
            'eval_count': RB.count_ledger_evals(case_dir) or 0,
            'record': summary,
        }

    if case_dir.exists():
        shutil.rmtree(case_dir)
    shutil.copytree(src_dir, case_dir)

    started = time.time()
    case_info, target, spec = SC.load_case(case_dir)
    keys = P.ordered_keys(spec)
    base = P.base_params(spec)
    z_lo, z_hi = P.log_bounds(base, keys)

    obj = ObjectiveWrapper(case_dir, case_info, target, keys, base, z_lo, z_hi, max_evals)
    seed = (stable_seed(method, dataset, case_id) + int(seed_offset)) & 0x7FFFFFFF

    try:
        obj.eval_z(np.zeros(len(keys), dtype=float))
        OPTIMIZERS[method](obj, z_lo, z_hi, seed)
    except BudgetReached:
        pass

    final_params = dict(obj.best_params)
    (case_dir / 'final_params.json').write_text(
        json.dumps(final_params, indent=2, ensure_ascii=False),
        encoding='utf-8',
    )

    baseline = B.run_official(
        {},
        target,
        case_info,
        case_dir / '_sim_tmp',
        cycle_idxs=obj.cycle_idxs,
        search_keys=keys,
    )
    if final_params:
        final = B.run_official(
            final_params,
            target,
            case_info,
            case_dir / '_sim_tmp',
            cycle_idxs=obj.cycle_idxs,
            search_keys=keys,
        )
    else:
        final = baseline

    if obj.sim_dir.exists():
        shutil.rmtree(obj.sim_dir, ignore_errors=True)

    baseline_mape = baseline.get('total_mape') if baseline and baseline.get('success') else None
    baseline_rmse = baseline.get('total_rmse') if baseline and baseline.get('success') else None
    final_mape = final.get('total_mape') if final and final.get('success') else None
    final_rmse = final.get('total_rmse') if final and final.get('success') else None
    status = 'ok' if final and final.get('success') else 'failed'

    truth_path = SC.default_truth_path(case_dir, spec.get('case_id'))
    truth = None
    parameter_error = None
    if truth_path.exists():
        truth = json.loads(truth_path.read_text(encoding='utf-8'))
        if truth.get('parameter_change'):
            parameter_error = {}
            for key, true_value in truth['parameter_change'].items():
                got = final_params.get(key, base.get(key))
                parameter_error[key] = {
                    'true': true_value,
                    'final': got,
                    'abs_error': None if got is None else abs(got - true_value),
                }

    elapsed = round(time.time() - started, 2)
    record = {
        'case_id': spec.get('case_id'),
        'status': status,
        'param_name': case_info['param_name'],
        'model_name': case_info['model_name'],
        'target_cycle': spec.get('target_cycle'),
        'baseline_total_mape': baseline_mape,
        'final_total_mape': final_mape,
        'improvement_mape_pct': B.pct_improvement(baseline_mape, final_mape),
        'baseline_total_rmse': baseline_rmse,
        'final_total_rmse': final_rmse,
        'improvement_rmse_pct': B.pct_improvement(baseline_rmse, final_rmse),
        'agent_turns': None,
        'agent_cost_usd': 0.0,
        'agent_duration_s': elapsed,
        'error': None if status == 'ok' else final.get('error'),
    }
    evaluation = {
        'summary': record,
        'case_id': spec.get('case_id'),
        'task_spec': spec,
        'initial_params': spec.get('parameter_space', {}),
        'final_params': final_params,
        'final_params_error': None,
        'baseline': baseline,
        'final': final,
        'ground_truth': truth,
        'parameter_error': parameter_error,
        'agent': {'mode': f'classical_bbo_{method}', 'eval_count': obj.eval_count},
        'files': sorted((p.name for p in case_dir.iterdir())),
    }
    (case_dir / 'evaluation.json').write_text(
        json.dumps(evaluation, indent=2, ensure_ascii=False, default=str),
        encoding='utf-8',
    )
    return {
        'skipped': False,
        'dataset': dataset,
        'case_id': case_id,
        'eval_count': obj.eval_count,
        'record': record,
    }


def run_method_suite(method, cases, args, tag, single_method):
    if args.run_dir:
        base_dir = Path(args.run_dir).resolve()
        run_dir = base_dir if single_method else (base_dir / method)
    else:
        run_dir = PROJECT_ROOT / 'experiment' / f'bbo_{method}_{tag}_{args.max_evals}e'
    run_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        for fname in ('summary.jsonl', 'summary.csv'):
            fp = run_dir / fname
            if fp.exists():
                fp.unlink()

    print(
        f'=== START bbo_{method} n={len(cases)} max_evals={args.max_evals} concurrency={args.concurrency} -> {run_dir} ===',
        flush=True,
    )
    started = time.time()
    max_attempts = 4
    for attempt in range(1, max_attempts + 1):
        pending = [
            c for c in cases
            if attempt > 1 or not (args.resume and RB.is_scored_ok(run_dir / f"{c['dataset']}__case_{c['case_id']}"))
        ]
        if not pending:
            break
        tasks = [
            (method, c['dataset'], c['case_id'], str(run_dir), args.max_evals, True if (attempt > 1 or args.resume) else False, args.seed_offset)
            for c in pending
        ]
        done_here = 0
        pool_failed = False
        try:
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=max(1, min(args.concurrency, len(tasks))),
                initializer=_worker_init,
                max_tasks_per_child=20,
            ) as pool:
                future_map = {pool.submit(run_one_case, t): t for t in tasks}
                for fut in concurrent.futures.as_completed(future_map):
                    t = future_map[fut]
                    try:
                        res = fut.result()
                    except BrokenProcessPool as exc:
                        pool_failed = True
                        print(f'[WARN] bbo_{method} pool crashed on attempt {attempt} ({t[1]}__case_{t[2]}): {exc}', flush=True)
                        break
                    except Exception as exc:
                        print(f'[WARN] bbo_{method} future error on {t[1]}__case_{t[2]}: {exc}', flush=True)
                        continue
                    done_here += 1
                    rec = res['record']
                    if not res['skipped']:
                        B.append_summary(run_dir, rec)
                    st = 'SKIP' if res['skipped'] else ('OK' if rec.get('status') == 'ok' else 'FAIL')
                    bm = rec.get('baseline_total_mape')
                    fm = rec.get('final_total_mape')
                    bm_s = f'{bm:.3f}' if isinstance(bm, (int, float)) else 'nan'
                    fm_s = f'{fm:.3f}' if isinstance(fm, (int, float)) else 'nan'
                    print(
                        f"[{method} {done_here}/{len(tasks)}] {res['dataset']}__case_{res['case_id']} {st} "
                        f"evals={res['eval_count']} base={bm_s} final={fm_s} dt={rec.get('agent_duration_s')}s",
                        flush=True,
                    )
        except BrokenProcessPool as exc:
            pool_failed = True
            print(f'[WARN] bbo_{method} pool broke on attempt {attempt}: {exc}', flush=True)
        remaining = [
            c for c in cases
            if not RB.is_scored_ok(run_dir / f"{c['dataset']}__case_{c['case_id']}")
        ]
        if not remaining:
            break
        if attempt < max_attempts:
            print(f'[RETRY] bbo_{method} retrying {len(remaining)} unfinished cases (attempt {attempt + 1}/{max_attempts})', flush=True)
        elif pool_failed:
            print(f'[WARN] bbo_{method} exhausted {max_attempts} attempts with {len(remaining)} unfinished cases', flush=True)

    ok_mapes = []
    for c in cases:
        ev_path = run_dir / f"{c['dataset']}__case_{c['case_id']}" / 'evaluation.json'
        if not ev_path.exists():
            continue
        try:
            s = json.loads(ev_path.read_text(encoding='utf-8')).get('summary', {})
            if s.get('status') == 'ok' and s.get('final_total_mape') is not None:
                ok_mapes.append(float(s['final_total_mape']))
        except Exception:
            pass
    mean_mape = sum(ok_mapes) / len(ok_mapes) if ok_mapes else float('nan')
    med_mape = float(np.median(ok_mapes)) if ok_mapes else float('nan')
    print(
        f'=== DONE bbo_{method} ok={len(ok_mapes)}/{len(cases)} mean_mape={mean_mape:.4f} '
        f'median_mape={med_mape:.4f} wall={time.time() - started:.1f}s ===',
        flush=True,
    )


def main():
    args = parse_args()
    methods = [m.strip().lower() for m in args.methods.split(',') if m.strip()]
    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError(f'Unsupported method: {m}')
    cases = RB.select_cases(args)
    if not cases:
        raise RuntimeError('No cases matched selection criteria')
    tag = dataset_tag(args)
    single_method = len(methods) == 1
    for method in methods:
        run_method_suite(method, cases, args, tag, single_method)


if __name__ == '__main__':
    main()
