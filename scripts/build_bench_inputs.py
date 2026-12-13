import argparse
import json
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_common as B

def parse_args():
    parser = argparse.ArgumentParser(description='Build immutable agent inputs and hidden truth')
    parser.add_argument('--yaml-path', default=str(B.REPO / 'generate_simulated_data' / 'output' / 'simulated_data_setting_single_new_filtered.yaml'))
    parser.add_argument('--output-root', default=str(Path(__file__).resolve().parents[1] / 'bench_inputs'))
    parser.add_argument('--truth-root', default=str(Path(__file__).resolve().parents[1] / 'bench_truth'))
    parser.add_argument('--test-id', type=int, default=1)
    parser.add_argument('--test-ids', default=None)
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--max-cases', type=int, default=None)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--sei', action='store_true')
    parser.add_argument('--dataset-name', default=None)
    parser.add_argument('--cycles', type=int, default=None)
    parser.add_argument('--target-cycles', default=None)
    return parser.parse_args()

def main():
    args = parse_args()
    yaml_path = Path(args.yaml_path)
    if not yaml_path.is_absolute():
        yaml_path = B.REPO / yaml_path
    cases = B.load_cases(yaml_path)
    case_ids = B.select_case_ids(cases, args)
    is_sei = args.sei or ('sei' in yaml_path.stem.lower())
    dataset = args.dataset_name or ('sei_degradation' if is_sei else B.dataset_name(yaml_path))
    cycles = args.cycles if args.cycles is not None else (200 if is_sei else 2)
    if args.target_cycles:
        target_cycles = [int(x.strip()) for x in args.target_cycles.split(',') if x.strip()]
    elif is_sei:
        target_cycles = [1, 49, 99, 149, 199]
    else:
        target_cycles = [1]
    search_keys = B.SEI_SEARCH_KEYS if is_sei else B.SEARCH_KEYS
    output_root = Path(args.output_root).resolve() / dataset
    truth_root = Path(args.truth_root).resolve() / dataset
    output_root.mkdir(parents=True, exist_ok=True)
    truth_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / 'manifest.json'
    manifest = {'source_yaml': str(yaml_path), 'dataset': dataset, 'created': time.time(), 'cases': []}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    built = []
    for case_id in case_ids:
        case = B.get_case(cases, case_id)
        case_dir = output_root / f'case_{case_id}'
        truth_dir = truth_root / f'case_{case_id}'
        if case_dir.exists() and (not args.overwrite):
            print(f'skip case_{case_id}: exists')
            built.append(case_id)
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        target = B.generate_target(case, cycle_len=cycles)
        initial = B.get_initial_params(case, search_keys=search_keys)
        B.write_target_files(case_dir, target, case, case_id, initial, cycle_idxs=target_cycles, cycles=cycles)
        truth = {'case_id': case_id, 'param_name': case['param_name'], 'model_name': case['model_name'], 'charge_c_rate': case['charge_c_rate'], 'discharge_c_rate': case['discharge_c_rate'], 'parameter_change': case['parameter_change']}
        truth_dir.mkdir(parents=True, exist_ok=True)
        (truth_dir / 'ground_truth.json').write_text(json.dumps(truth, indent=2, ensure_ascii=False), encoding='utf-8')
        built.append(case_id)
        print(f'built case_{case_id}: cycles={cycles} target_cycles={target_cycles} last_points={len(target[target_cycles[-1]]["time_in_s"])}')
    merged = sorted(set(manifest.get('cases', [])) | set(built))
    manifest['cases'] = merged
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'dataset': dataset, 'input_root': str(output_root), 'truth_root': str(truth_root), 'cases': merged}))

if __name__ == '__main__':
    main()