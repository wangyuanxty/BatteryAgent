import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = PROJECT_ROOT / 'real_world_raw'
OUT_ROOT = PROJECT_ROOT / 'bench_inputs' / 'real_world'

DATASET_SOURCES = {
    'calce': {
        'chemistry': 'LCO/Graphite (Marquis2019 prior)',
        'parameter_set': 'Marquis2019',
        'url': 'https://calce.umd.edu/battery-data (CS2_33, CS2_35, CX2_16)',
        'expected_dir': str(RAW_ROOT / 'calce'),
        'formats': ['.csv', '.xlsx', '.zip'],
    },
    'sandia': {
        'chemistry': 'NMC / NCA / LFP (Chen2020 / Prada2013 priors)',
        'parameter_set': 'Chen2020',
        'url': 'https://www.batteryarchive.org/snl_study.html (SNL_18650_NMC / NCA / LFP timeseries CSV)',
        'expected_dir': str(RAW_ROOT / 'sandia'),
        'formats': ['.csv'],
    },
    'oxford': {
        'chemistry': 'Kokam 740mAh Pouch (LCO/NMC, 1C + Artemis dynamic drive cycle)',
        'parameter_set': 'Ecker2015',
        'url': 'https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac',
        'expected_dir': str(RAW_ROOT / 'oxford'),
        'formats': ['.mat', '.csv'],
    },
    'nasa': {
        'chemistry': 'NASA Ames PCoE 18650 (LCO/NCA, Marquis2019 prior)',
        'parameter_set': 'Marquis2019',
        'url': 'https://data.nasa.gov/ (B0005, B0006, B0007, B0018)',
        'expected_dir': str(RAW_ROOT / 'nasa'),
        'formats': ['.mat', '.csv'],
    },
}

DEFAULT_SEARCH_KEYS = [
    'Electrode width [m]',
    'Negative particle radius [m]',
    'Positive particle radius [m]',
    'Negative electrode thickness [m]',
    'Positive electrode thickness [m]',
    'Negative electrode porosity',
    'Positive electrode porosity',
    'Negative electrode Bruggeman coefficient (electrolyte)',
    'Positive electrode Bruggeman coefficient (electrolyte)',
    'Separator thickness [m]',
]


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare open-source real-world battery datasets (CALCE / NASA / Oxford / Sandia)')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--build-all', action='store_true')
    parser.add_argument('--source', choices=['calce', 'sandia', 'oxford', 'nasa'], default=None)
    parser.add_argument('--input-file', default=None)
    parser.add_argument('--cell-id', default=None)
    parser.add_argument('--parameter-set', default=None)
    parser.add_argument('--charge-c-rate', type=float, default=0.5)
    parser.add_argument('--discharge-c-rate', type=float, default=1.0)
    parser.add_argument('--cycle-index', type=int, default=1)
    return parser.parse_args()


def compute_discharge_capacity(time_s, current_a):
    t = np.asarray(time_s, dtype=float)
    i = np.asarray(current_a, dtype=float)
    dt = np.diff(t, prepend=t[0])
    dt = np.maximum(dt, 0.0)
    dis_i = np.maximum(-i, 0.0)
    return np.cumsum(dis_i * dt) / 3600.0


def infer_measured_currents(i_arr):
    arr = np.asarray(i_arr, dtype=float)
    pos = arr[arr > 0.05]
    neg = np.abs(arr[arr < -0.05])
    i_ch = float(np.percentile(pos, 85)) if pos.size else 1.0
    i_dc = float(np.median(neg)) if neg.size else 1.0
    return i_ch, i_dc


def write_real_world_case(case_name, source, t, i_arr, v_arr, q_arr, param_set, charge_c=None, discharge_c=None, extra_meta=None):
    import pybamm
    param = pybamm.ParameterValues(param_set)
    nominal_cap = float(param['Nominal cell capacity [A.h]'])
    i_ch_a, i_dc_a = infer_measured_currents(i_arr)
    eff_charge_c = round(i_ch_a / nominal_cap, 4) if charge_c is None else float(charge_c)
    eff_discharge_c = round(i_dc_a / nominal_cap, 4) if discharge_c is None else float(discharge_c)
    initial = {k: float(param[k]) for k in DEFAULT_SEARCH_KEYS if k in param and isinstance(param[k], (int, float))}
    out_dir = OUT_ROOT / f'case_{case_name}'
    out_dir.mkdir(parents=True, exist_ok=True)
    t = np.asarray(t, dtype=float)
    t = t - t[0]
    i_arr = np.asarray(i_arr, dtype=float)
    v_arr = np.asarray(v_arr, dtype=float)
    q_arr = np.asarray(q_arr, dtype=float)
    mask = np.isfinite(t) & np.isfinite(i_arr) & np.isfinite(v_arr) & np.isfinite(q_arr)
    t, i_arr, v_arr, q_arr = t[mask], i_arr[mask], v_arr[mask], q_arr[mask]
    data = np.column_stack([t, i_arr, v_arr, q_arr])
    np.savetxt(out_dir / 'target.csv', data, delimiter=',', fmt='%.10g', comments='', header='time_s,current_a,voltage_v,discharge_capacity_ah')
    np.savez(
        out_dir / 'target.npz',
        cycle_1_time=t,
        cycle_1_current=i_arr,
        cycle_1_voltage=v_arr,
        cycle_1_capacity=q_arr,
    )
    v_max = float(np.nanmax(v_arr))
    v_min = float(np.nanmin(v_arr))
    task_spec = {
        'case_id': case_name,
        'task_type': 'real_world',
        'source_dataset': source,
        'target_cycle': 1,
        'cycles': 2,
        'charge_c_rate': eff_charge_c,
        'discharge_c_rate': eff_discharge_c,
        'protocol': [
            'Rest for 1 second',
            f'Charge at {eff_charge_c}C until {round(v_max, 2)} V',
            'Rest for 1 second',
            f'Hold at {round(v_max, 2)} V until C/20',
            'Rest for 90 second',
            f'Discharge at {eff_discharge_c}C until {round(v_min, 2)} V',
            'Rest for 90 second',
        ],
        'simulator': {
            'model': 'DFN',
            'parameter_set': param_set,
            'options': {'SEI': 'reaction limited', 'SEI film resistance': 'distributed'},
        },
        'parameter_space': initial,
        'output': {
            'file': 'final_params.json',
            'format': 'JSON object mapping parameter names to numeric values',
            'note': 'Only include parameters you want to change; unspecified parameters keep their parameter_space values.',
        },
        'time_note': 'target.csv is cycle 1 normalized to start at t=0 s.',
        'note': f'Real-world experimental battery trajectory; C-rates calibrated to match measured CC currents ({round(i_ch_a,3)} A ch / {round(i_dc_a,3)} A dc) under {param_set} nominal capacity ({round(nominal_cap,4)} Ah).',
    }
    if extra_meta:
        task_spec['metadata'] = extra_meta
    (out_dir / 'task_spec.json').write_text(json.dumps(task_spec, indent=2, ensure_ascii=False), encoding='utf-8')
    return {
        'case_id': case_name,
        'source': source,
        'param_set': param_set,
        'charge_c_rate': eff_charge_c,
        'discharge_c_rate': eff_discharge_c,
        'measured_ch_a': round(i_ch_a, 3),
        'measured_dc_a': round(i_dc_a, 3),
        'out_dir': str(out_dir),
        'points': int(len(t)),
        'v_min': round(v_min, 3),
        'v_max': round(v_max, 3),
        'max_q_ah': round(float(np.nanmax(q_arr)), 4),
    }


def wrap_charge_discharge_with_rests(t_ch, i_ch, v_ch, t_dc, i_dc, v_dc, q_dc):
    ch_mask = np.isfinite(t_ch) & np.isfinite(i_ch) & np.isfinite(v_ch) & (i_ch > 1e-3)
    dc_mask = np.isfinite(t_dc) & np.isfinite(i_dc) & np.isfinite(v_dc) & np.isfinite(q_dc) & (i_dc < -1e-3)
    t_ch, i_ch, v_ch = t_ch[ch_mask], i_ch[ch_mask], v_ch[ch_mask]
    t_dc, i_dc, v_dc, q_dc = t_dc[dc_mask], i_dc[dc_mask], v_dc[dc_mask], q_dc[dc_mask]
    t_ch = t_ch - t_ch[0] + 1.0
    t_r0 = np.array([0.0, 0.5], dtype=float)
    i_r0 = np.zeros(2, dtype=float)
    v_r0 = np.full(2, float(v_ch[0]), dtype=float)
    q_r0 = np.zeros(2, dtype=float)
    t_end_ch = float(t_ch[-1])
    t_r1 = np.array([t_end_ch + 1.0, t_end_ch + 90.0], dtype=float)
    i_r1 = np.zeros(2, dtype=float)
    v_r1 = np.full(2, float(v_ch[-1]), dtype=float)
    q_r1 = np.zeros(2, dtype=float)
    t_dc = (t_dc - t_dc[0]) + t_end_ch + 91.0
    t_end_dc = float(t_dc[-1])
    t_r2 = np.array([t_end_dc + 1.0, t_end_dc + 90.0], dtype=float)
    i_r2 = np.zeros(2, dtype=float)
    v_r2 = np.full(2, float(v_dc[-1]), dtype=float)
    q_r2 = np.full(2, float(q_dc[-1]), dtype=float)
    t = np.concatenate([t_r0, t_ch, t_r1, t_dc, t_r2])
    i_arr = np.concatenate([i_r0, i_ch, i_r1, i_dc, i_r2])
    v_arr = np.concatenate([v_r0, v_ch, v_r1, v_dc, v_r2])
    q_arr = np.concatenate([q_r0, np.zeros_like(t_ch), q_r1, q_dc, q_r2])
    return t, i_arr, v_arr, q_arr


def convert_nasa_mat(mat_path: Path):
    import scipy.io
    cell_name = mat_path.stem
    mat = scipy.io.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    cycles = mat[cell_name].cycle
    ch_cyc = None
    dc_cyc = None
    for idx in range(len(cycles) - 1):
        if cycles[idx].type == 'charge' and cycles[idx + 1].type == 'discharge':
            t_ch = np.asarray(cycles[idx].data.Time, dtype=float)
            t_dc = np.asarray(cycles[idx + 1].data.Time, dtype=float)
            if t_ch.size >= 50 and t_dc.size >= 50:
                ch_cyc = cycles[idx].data
                dc_cyc = cycles[idx + 1].data
                break
    if ch_cyc is None or dc_cyc is None:
        raise ValueError(f'no valid charge+discharge pair in {mat_path.name}')
    t_ch = np.asarray(ch_cyc.Time, dtype=float)
    i_ch = np.asarray(ch_cyc.Current_measured, dtype=float)
    v_ch = np.asarray(ch_cyc.Voltage_measured, dtype=float)
    t_dc = np.asarray(dc_cyc.Time, dtype=float)
    i_dc = np.asarray(dc_cyc.Current_measured, dtype=float)
    v_dc = np.asarray(dc_cyc.Voltage_measured, dtype=float)
    q_dc = compute_discharge_capacity(t_dc, i_dc)
    t, i_arr, v_arr, q_arr = wrap_charge_discharge_with_rests(t_ch, i_ch, v_ch, t_dc, i_dc, v_dc, q_dc)
    return write_real_world_case(
        case_name=f'nasa_{cell_name}',
        source='nasa',
        t=t,
        i_arr=i_arr,
        v_arr=v_arr,
        q_arr=q_arr,
        param_set='Chen2020',
        extra_meta={'raw_file': mat_path.name, 'reported_capacity_ah': float(dc_cyc.Capacity)},
    )


def convert_calce_zip(zip_path: Path):
    import pandas as pd
    cell_name = zip_path.stem
    with zipfile.ZipFile(zip_path) as zf:
        xlsx_names = sorted(n for n in zf.namelist() if n.lower().endswith('.xlsx') and not n.startswith('__MACOSX'))
        if not xlsx_names:
            raise ValueError(f'no xlsx in {zip_path.name}')
        chosen_df = None
        chosen_file = None
        for xname in xlsx_names[:3]:
            xl = pd.ExcelFile(io.BytesIO(zf.read(xname)))
            ch_sheets = [s for s in xl.sheet_names if 'channel' in s.lower()]
            if not ch_sheets:
                continue
            df = xl.parse(ch_sheets[0])
            if 'Cycle_Index' not in df.columns or 'Current(A)' not in df.columns:
                continue
            for cid in sorted(df['Cycle_Index'].dropna().unique()):
                sub = df[df['Cycle_Index'] == cid]
                i_vals = sub['Current(A)'].to_numpy(dtype=float)
                q_vals = sub['Discharge_Capacity(Ah)'].to_numpy(dtype=float) if 'Discharge_Capacity(Ah)' in sub.columns else compute_discharge_capacity(sub['Test_Time(s)'].to_numpy(dtype=float), i_vals)
                if np.sum(i_vals > 0.05) >= 20 and np.sum(i_vals < -0.05) >= 20 and float(np.nanmax(q_vals)) > 0.3:
                    chosen_df = sub
                    chosen_file = xname
                    break
            if chosen_df is not None:
                break
    if chosen_df is None:
        raise ValueError(f'no valid full cycle found in {zip_path.name}')
    t = chosen_df['Test_Time(s)'].to_numpy(dtype=float)
    i_arr = chosen_df['Current(A)'].to_numpy(dtype=float)
    v_arr = chosen_df['Voltage(V)'].to_numpy(dtype=float)
    if 'Discharge_Capacity(Ah)' in chosen_df.columns:
        q_arr = chosen_df['Discharge_Capacity(Ah)'].to_numpy(dtype=float)
        q_arr = q_arr - q_arr[0]
        q_arr = np.maximum(q_arr, 0.0)
    else:
        q_arr = compute_discharge_capacity(t, i_arr)
    return write_real_world_case(
        case_name=f'calce_{cell_name}',
        source='calce',
        t=t,
        i_arr=i_arr,
        v_arr=v_arr,
        q_arr=q_arr,
        param_set='Marquis2019',
        extra_meta={'raw_file': zip_path.name, 'inner_xlsx': chosen_file},
    )


def convert_oxford_mat(mat_path: Path, cell_names=('Cell1', 'Cell2')):
    import scipy.io
    mat = scipy.io.loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    built = []
    for cname in cell_names:
        if cname not in mat:
            continue
        cell = mat[cname]
        cyc_names = sorted(f for f in dir(cell) if f.startswith('cyc'))
        if not cyc_names:
            continue
        first = getattr(cell, cyc_names[0])
        ch = first.C1ch
        dc = first.C1dc
        t_ch = (np.asarray(ch.t, dtype=float) - float(ch.t[0])) * 86400.0
        v_ch = np.asarray(ch.v, dtype=float)
        q_ch_ah = np.asarray(ch.q, dtype=float) / 1000.0
        dt_ch = np.maximum(np.diff(t_ch, prepend=t_ch[0]), 1e-3)
        i_ch = np.diff(q_ch_ah, prepend=q_ch_ah[0]) * 3600.0 / dt_ch
        i_ch[0] = i_ch[1] if i_ch.size > 1 else 0.74
        t_dc = (np.asarray(dc.t, dtype=float) - float(dc.t[0])) * 86400.0
        v_dc = np.asarray(dc.v, dtype=float)
        q_dc_ah = np.abs(np.asarray(dc.q, dtype=float)) / 1000.0
        dt_dc = np.maximum(np.diff(t_dc, prepend=t_dc[0]), 1e-3)
        i_dc = -np.abs(np.diff(q_dc_ah, prepend=q_dc_ah[0]) * 3600.0 / dt_dc)
        i_dc[0] = i_dc[1] if i_dc.size > 1 else -0.74
        t, i_arr, v_arr, q_arr = wrap_charge_discharge_with_rests(t_ch, i_ch, v_ch, t_dc, i_dc, v_dc, q_dc_ah)
        built.append(write_real_world_case(
            case_name=f'oxford_{cname}',
            source='oxford',
            t=t,
            i_arr=i_arr,
            v_arr=v_arr,
            q_arr=q_arr,
            param_set='Marquis2019',
            extra_meta={'raw_file': mat_path.name, 'cycle_key': cyc_names[0], 'total_aging_checkpoints': len(cyc_names)},
        ))
    return built


def build_all_local():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    built = []
    nasa_dir = RAW_ROOT / 'nasa'
    if nasa_dir.is_dir():
        for p in sorted(nasa_dir.glob('*.mat')):
            built.append(convert_nasa_mat(p))
    calce_dir = RAW_ROOT / 'calce'
    if calce_dir.is_dir():
        for p in sorted(calce_dir.glob('*.zip')):
            built.append(convert_calce_zip(p))
    ox_mat = RAW_ROOT / 'oxford' / 'Oxford_Battery_Degradation_Dataset_1.mat'
    if ox_mat.exists():
        built.extend(convert_oxford_mat(ox_mat, cell_names=('Cell1', 'Cell2')))
    manifest = {'dataset': 'real_world', 'cases': [b['case_id'] for b in built], 'details': built}
    (OUT_ROOT / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def check_local():
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, info in DATASET_SOURCES.items():
        d = Path(info['expected_dir'])
        d.mkdir(parents=True, exist_ok=True)
        files = [str(p.name) for p in d.iterdir() if p.is_file()]
        report[name] = {
            'chemistry': info['chemistry'],
            'expected_dir': str(d),
            'download_url': info['url'],
            'local_files_found': len(files),
            'files': files[:10],
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))


def main():
    args = parse_args()
    if args.build_all:
        build_all_local()
        return
    check_local()


if __name__ == '__main__':
    main()
