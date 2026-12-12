import contextlib
import io
import os
import sys
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def _resolve_project_root():
    env_root = os.environ.get('BATTERY_AGENT_ROOT')
    if env_root:
        return Path(env_root)
    here = Path(__file__).resolve()
    for anc in here.parents:
        if (anc / 'Battery-Sim-Agent').is_dir():
            return anc
    return here.parents[4]


PROJECT_ROOT = _resolve_project_root()
SIM_ROOT = Path(os.environ.get('BATTERY_SIM_AGENT_ROOT', PROJECT_ROOT / 'Battery-Sim-Agent'))
AGENT_DIR = SIM_ROOT / 'battery_agent'
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

import pybamm_runner as _pybamm_runner
from pybamm_runner import simulate_capacity
from utils.exp import interpolate_curve as _interp_curve, rmse_mape as _rmse_mape


def _real_world_calculate_loss(sim, target_cycle_data, cycle_idx=1):
    capacity = sim.solution.cycles[cycle_idx]['Discharge capacity [A.h]'].entries[-1]
    current = -sim.solution.cycles[cycle_idx]['Current [A]'].entries
    voltage = sim.solution.cycles[cycle_idx]['Terminal voltage [V]'].entries
    time_s = sim.solution.cycles[cycle_idx]['Time [s]'].entries
    voltage = _interp_curve(time_s, voltage, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    current = _interp_curve(time_s, current, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    target_capacity = target_cycle_data[cycle_idx]['discharge_capacity_in_Ah'][-1]
    target_current = np.array(target_cycle_data[cycle_idx]['current_in_A'])
    target_voltage = np.array(target_cycle_data[cycle_idx]['voltage_in_V'])
    target_time = np.array(target_cycle_data[cycle_idx]['time_in_s'])
    target_voltage = _interp_curve(target_time, target_voltage, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    target_current = _interp_curve(target_time, target_current, interpolate_num=None, is_plot=False, interpolate_method='PCHIP')
    q_rmse, q_mape = _rmse_mape([target_capacity], [capacity])
    i_rmse, _ = _rmse_mape(target_current, current)
    y_true = np.asarray(target_current, dtype=float)
    y_pred = np.asarray(current, dtype=float)
    max_len = max(len(y_true), len(y_pred))
    y_true = np.nan_to_num(np.pad(y_true, (0, max_len - len(y_true)), constant_values=np.nan), nan=0.0)
    y_pred = np.nan_to_num(np.pad(y_pred, (0, max_len - len(y_pred)), constant_values=np.nan), nan=0.0)
    i_scale = max(float(np.max(np.abs(y_true))), 1e-6)
    active_mask = np.abs(y_true) >= 0.05 * i_scale
    if np.any(active_mask):
        i_mape = float(np.mean(np.abs((y_true[active_mask] - y_pred[active_mask]) / y_true[active_mask])) * 100.0)
    else:
        i_mape = 0.0
    v_rmse, v_mape = _rmse_mape(target_voltage, voltage)
    return {
        'Q_rmse': float(q_rmse),
        'Q_mape': float(q_mape),
        'I_rmse': float(i_rmse),
        'I_mape': float(i_mape),
        'V_rmse': float(v_rmse),
        'V_mape': float(v_mape),
    }

FEATURE_KEYS = [
    'q_dis_ah',
    't_cc_s',
    't_cv_s',
    't_dis_s',
    'cc_ratio',
    'v_cc_mid_v',
    'v_dis_mid_v',
    'v_dis_end_drop_v',
    'i_cv_mid_a',
]


def _period_duration(period):
    if not period:
        return 0.0
    t = np.asarray(period.get('time', []), dtype=float)
    if t.size < 2:
        return 0.0
    return float(t[-1] - t[0])


def _period_mid(period, key):
    if not period:
        return 0.0
    arr = np.asarray(period.get(key, []), dtype=float)
    if arr.size == 0:
        return 0.0
    return float(arr[arr.size // 2])


def _period_end_drop(period):
    if not period:
        return 0.0
    v = np.asarray(period.get('voltage', []), dtype=float)
    if v.size < 4:
        return 0.0
    idx = max(0, int(0.85 * (v.size - 1)))
    return float(v[idx] - v[-1])


def extract_features(branch, capacity_ah):
    cc = branch.get('Charge Constant Current')
    cv = branch.get('Charge Constant Voltage')
    dis = branch.get('Discharge Constant Current')
    t_cc = _period_duration(cc)
    t_cv = _period_duration(cv)
    t_dis = _period_duration(dis)
    cc_ratio = t_cc / (t_cc + t_cv) if (t_cc + t_cv) > 1e-9 else 0.0
    return {
        'q_dis_ah': float(capacity_ah),
        't_cc_s': t_cc,
        't_cv_s': t_cv,
        't_dis_s': t_dis,
        'cc_ratio': float(cc_ratio),
        'v_cc_mid_v': _period_mid(cc, 'voltage'),
        'v_dis_mid_v': _period_mid(dis, 'voltage'),
        'v_dis_end_drop_v': _period_end_drop(dis),
        'i_cv_mid_a': abs(_period_mid(cv, 'current')),
    }


def compute_feature_residuals(features_sim, features_obs):
    raw_diff = {}
    norm_res = {}
    keys = FEATURE_KEYS if set(features_sim.keys()) == set(FEATURE_KEYS) else sorted(features_sim.keys())
    for key in keys:
        obs_v = float(features_obs.get(key, 0.0))
        sim_v = float(features_sim.get(key, 0.0))
        diff = sim_v - obs_v
        if 'q_dis_ah' in key or 'fade_ah' in key:
            scale = max(abs(obs_v), 0.1)
        elif 't_cc_s' in key or 't_cv_s' in key or 't_dis_s' in key:
            scale = max(abs(obs_v), 60.0)
        elif 'cc_ratio' in key or 'fade_ratio' in key:
            scale = 0.2
        elif 'v_cc_mid_v' in key or 'v_dis_mid_v' in key:
            scale = 0.2
        elif 'v_dis_end_drop_v' in key:
            scale = max(abs(obs_v), 0.05)
        elif 'i_cv_mid_a' in key:
            scale = max(abs(obs_v), 0.2)
        else:
            scale = max(abs(obs_v), 0.1)
        raw_diff[key] = float(diff)
        norm_res[key] = float(diff / scale)
    return raw_diff, norm_res


def extract_multi_cycle_features(detail_info, target, cycle_idxs):
    features_sim = {}
    features_obs = {}
    q_sim_list = []
    q_obs_list = []
    for pos, c_idx in enumerate(cycle_idxs):
        cycle_detail = detail_info[pos] if isinstance(detail_info, list) and pos < len(detail_info) else {}
        sim_branch = cycle_detail.get('simulated', {})
        obs_branch = cycle_detail.get('real', {})
        obs_cap = float(target[c_idx]['discharge_capacity_in_Ah'][-1]) if target and c_idx < len(target) and target[c_idx] is not None else 0.0
        dis_sim = sim_branch.get('Discharge Constant Current')
        sim_t = _period_duration(dis_sim)
        sim_i = abs(_period_mid(dis_sim, 'current'))
        sim_cap = float(sim_t * sim_i / 3600.0) if sim_t > 0 and sim_i > 0 else obs_cap
        q_sim_list.append(sim_cap)
        q_obs_list.append(obs_cap)
        f_s = extract_features(sim_branch, sim_cap)
        f_o = extract_features(obs_branch, obs_cap)
        for fk in ('q_dis_ah', 't_cc_s', 't_dis_s', 'v_dis_mid_v'):
            features_sim[f'c{c_idx}_{fk}'] = f_s[fk]
            features_obs[f'c{c_idx}_{fk}'] = f_o[fk]
    if len(q_sim_list) >= 2:
        features_sim['capacity_fade_ah'] = float(q_sim_list[0] - q_sim_list[-1])
        features_obs['capacity_fade_ah'] = float(q_obs_list[0] - q_obs_list[-1])
        features_sim['fade_ratio'] = float(q_sim_list[-1] / max(q_sim_list[0], 1e-9))
        features_obs['fade_ratio'] = float(q_obs_list[-1] / max(q_obs_list[0], 1e-9))
    return features_sim, features_obs


def run_official(params, target, case, save_dir, cycle_idxs=None, search_keys=None):
    save_dir.mkdir(parents=True, exist_ok=True)
    captured = io.StringIO()
    c_idxs = list(cycle_idxs) if cycle_idxs else [1]
    kwargs = {
        'param_name': case['param_name'],
        'model_name': case['model_name'],
        'target_capacity': None,
        'is_plot': False,
        'is_save': False,
        'save_dir': str(save_dir),
        'id': 'eval',
        'add_request': False,
        'return_detail': True,
        'return_loss': True,
        'ori_settings': case,
        'cycle_idxs': c_idxs,
    }
    if search_keys:
        kwargs['search_keys'] = list(search_keys)
    orig_calc_loss = _pybamm_runner.calculate_loss
    if case.get('task_type') == 'real_world':
        _pybamm_runner.calculate_loss = _real_world_calculate_loss
    try:
        with contextlib.redirect_stdout(captured):
            result = simulate_capacity(params, target, **kwargs)
    finally:
        _pybamm_runner.calculate_loss = orig_calc_loss
        plt.close('all')
    if not result[0]:
        return {'success': False, 'error': str(result[1]), 'stdout': captured.getvalue()[-2000:]}
    _success, context, capacity, detail_info, loss_list = result
    if isinstance(loss_list, list) and loss_list:
        loss_keys = list(loss_list[0].keys())
        clean = {k: float(sum(float(item[k]) for item in loss_list) / len(loss_list)) for k in loss_keys}
    elif isinstance(loss_list, dict):
        clean = {k: float(v) for k, v in loss_list.items()}
    else:
        return {'success': False, 'error': f'unexpected loss type {type(loss_list).__name__}', 'stdout': captured.getvalue()[-2000:]}
    total_mape = sum(clean[key] for key in ('Q_mape', 'I_mape', 'V_mape'))
    total_rmse = sum(clean[key] for key in ('Q_rmse', 'I_rmse', 'V_rmse'))
    last_idx = c_idxs[-1]
    target_cap = float(target[last_idx]['discharge_capacity_in_Ah'][-1]) if target and last_idx < len(target) and target[last_idx] is not None else float(capacity)
    if len(c_idxs) == 1:
        cycle_detail = detail_info[0] if isinstance(detail_info, list) and detail_info else {}
        features_sim = extract_features(cycle_detail.get('simulated', {}), float(capacity))
        features_obs = extract_features(cycle_detail.get('real', {}), target_cap)
    else:
        features_sim, features_obs = extract_multi_cycle_features(detail_info, target, c_idxs)
    feature_residuals, normalized_residuals = compute_feature_residuals(features_sim, features_obs)
    return {
        'success': True,
        'loss': clean,
        'total_mape': float(total_mape),
        'total_rmse': float(total_rmse),
        'simulated_capacity': float(capacity),
        'target_capacity': target_cap,
        'features_sim': features_sim,
        'features_obs': features_obs,
        'feature_residuals': feature_residuals,
        'normalized_residuals': normalized_residuals,
        'context': context,
        'stdout': captured.getvalue()[-2000:],
    }


def run_forward_features(params, case, save_dir, cycle_idxs=None, search_keys=None):
    save_dir.mkdir(parents=True, exist_ok=True)
    captured = io.StringIO()
    c_idxs = list(cycle_idxs) if cycle_idxs else [1]
    kwargs = {
        'param_name': case['param_name'],
        'model_name': case['model_name'],
        'target_capacity': 1.0,
        'is_plot': False,
        'is_save': False,
        'save_dir': str(save_dir),
        'id': 'fwd',
        'add_request': False,
        'return_detail': True,
        'return_loss': False,
        'ori_settings': case,
        'cycle_idxs': c_idxs,
    }
    if search_keys:
        kwargs['search_keys'] = list(search_keys)
    try:
        with contextlib.redirect_stdout(captured):
            result = simulate_capacity(params, None, **kwargs)
    finally:
        plt.close('all')
    if not result[0]:
        return {'success': False, 'error': str(result[1])}
    _success, _context, capacity, detail_info = result
    cycle_detail = detail_info[0] if isinstance(detail_info, list) and detail_info else {}
    return {
        'success': True,
        'simulated_capacity': float(capacity),
        'features_sim': extract_features(cycle_detail.get('simulated', {}), float(capacity)),
    }
