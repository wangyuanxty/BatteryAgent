import argparse
import json
import sys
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
        'formats': ['.csv', '.xlsx', '.pkl'],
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
        'chemistry': 'NASA Ames PCoE 18650 (LCO/NCA, Chen2020 / Marquis2019 prior)',
        'parameter_set': 'Marquis2019',
        'url': 'https://data.nasa.gov/ (B0005, B0006, B0007, B0018)',
        'expected_dir': str(RAW_ROOT / 'nasa'),
        'formats': ['.mat', '.csv'],
    },
}

DEFAULT_SEARCH_KEYS = [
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
    parser = argparse.ArgumentParser(description='Prepare open-source real-world battery datasets (CALCE / Sandia / Oxford)')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--source', choices=['calce', 'sandia', 'oxford', 'nasa'], default=None)
    parser.add_argument('--input-file', default=None)
    parser.add_argument('--cell-id', default=None)
    parser.add_argument('--parameter-set', default=None)
    parser.add_argument('--charge-c-rate', type=float, default=0.5)
    parser.add_argument('--discharge-c-rate', type=float, default=1.0)
    parser.add_argument('--cycle-index', type=int, default=1)
    parser.add_argument('--nominal-capacity-ah', type=float, default=None)
    return parser.parse_args()


def load_csv_timeseries(path: Path):
    import pandas as pd
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    def pick(candidates):
        for cand in candidates:
            for low, orig in cols.items():
                if cand in low:
                    return orig
        return None
    t_col = pick(['test_time', 'time_s', 'time (s)', 'time'])
    i_col = pick(['current (a)', 'current_a', 'current'])
    v_col = pick(['voltage (v)', 'voltage_v', 'voltage'])
    q_col = pick(['discharge_capacity', 'discharge capacity', 'capacity_ah', 'capacity'])
    c_col = pick(['cycle_index', 'cycle_number', 'cycle'])
    if not all([t_col, i_col, v_col]):
        raise ValueError(f'missing required columns in {path.name}; found {list(df.columns)}')
    return df, t_col, i_col, v_col, q_col, c_col


def compute_discharge_capacity(time_s, current_a):
    t = np.asarray(time_s, dtype=float)
    i = np.asarray(current_a, dtype=float)
    dt = np.diff(t, prepend=t[0])
    dt = np.maximum(dt, 0.0)
    dis_i = np.maximum(-i, 0.0) if np.median(i[i != 0]) < 0 else np.maximum(i, 0.0)
    return np.cumsum(dis_i * dt) / 3600.0


def build_workspace_from_csv(args):
    import pybamm
    input_path = Path(args.input_file).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f'input file not found: {input_path}')
    df, t_col, i_col, v_col, q_col, c_col = load_csv_timeseries(input_path)
    if c_col is not None:
        sub = df[df[c_col] == args.cycle_index].copy()
        if sub.empty:
            first_cyc = sorted(df[c_col].dropna().unique())[0]
            sub = df[df[c_col] == first_cyc].copy()
    else:
        sub = df.copy()
    t = sub[t_col].to_numpy(dtype=float)
    t = t - t[0]
    i_arr = sub[i_col].to_numpy(dtype=float)
    v_arr = sub[v_col].to_numpy(dtype=float)
    if q_col is not None:
        q_arr = sub[q_col].to_numpy(dtype=float)
    else:
        q_arr = compute_discharge_capacity(t, i_arr)
    cell_id = args.cell_id or input_path.stem
    param_set = args.parameter_set or DATASET_SOURCES[args.source]['parameter_set']
    param = pybamm.ParameterValues(param_set)
    initial = {k: float(param[k]) for k in DEFAULT_SEARCH_KEYS if k in param and isinstance(param[k], (int, float))}
    out_dir = OUT_ROOT / f'{args.source}__{cell_id}'
    out_dir.mkdir(parents=True, exist_ok=True)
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
        'case_id': cell_id,
        'task_type': 'real_world',
        'source_dataset': args.source,
        'target_cycle': 1,
        'cycles': 2,
        'charge_c_rate': args.charge_c_rate,
        'discharge_c_rate': args.discharge_c_rate,
        'protocol': [
            'Rest for 1 second',
            f'Charge at {args.charge_c_rate}C until {round(v_max, 2)} V',
            'Rest for 1 second',
            f'Hold at {round(v_max, 2)} V until C/20',
            'Rest for 90 second',
            f'Discharge at {args.discharge_c_rate}C until {round(v_min, 2)} V',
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
        'note': 'Real-world experimental battery trajectory; no ground-truth microscopic parameters exist.',
    }
    (out_dir / 'task_spec.json').write_text(json.dumps(task_spec, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'status': 'built', 'out_dir': str(out_dir), 'points': int(len(t)), 'v_min': round(v_min, 3), 'v_max': round(v_max, 3), 'max_q_ah': round(float(np.nanmax(q_arr)), 4)}, indent=2))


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
    if args.check or not args.input_file:
        check_local()
        return
    if not args.source:
        raise SystemExit('--source is required when --input-file is provided')
    build_workspace_from_csv(args)


if __name__ == '__main__':
    main()
