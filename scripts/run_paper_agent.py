import argparse
import contextlib
import json
import logging
import os
import random
import shutil
import sys
import time
from pathlib import Path

import yaml

os.environ['MPLBACKEND'] = 'Agg'

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UPSTREAM_ROOT = PROJECT_ROOT / 'Battery-Sim-Agent'
AGENT_ROOT = UPSTREAM_ROOT / 'battery_agent'
sys.path.insert(0, str(AGENT_ROOT))
MAX_OUTPUT_TOKENS = 393216

import pipeline.first_cycle_pipeline as first_cycle


def parse_args():
    parser = argparse.ArgumentParser(description='Run the paper original fixed-loop agent')
    parser.add_argument('--case-id', type=int, default=1)
    parser.add_argument('--dataset', default='single_new_filtered')
    parser.add_argument('--yaml-path', default=None)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--warmup-steps', type=int, default=20)
    parser.add_argument('--warmup-seed', type=int, default=1234)
    parser.add_argument('--reasoning-effort', default='medium')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--run-dir', default=None)
    return parser.parse_args()


def load_case(case_id, yaml_path):
    with open(yaml_path, 'r', encoding='utf-8') as handle:
        settings = yaml.safe_load(handle)
    return settings[case_id]


def make_run_dir(case_id, run_dir):
    if run_dir:
        return Path(run_dir).resolve()
    stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    return PROJECT_ROOT / 'experiment' / f'paper_official_deepseek_flash_case{case_id}_{stamp}'


def copy_inputs(case_dir, dataset, case_id):
    source = PROJECT_ROOT / 'bench_inputs' / dataset / f'case_{case_id}'
    for name in ('task_spec.json', 'target.npz', 'target.csv'):
        shutil.copy2(source / name, case_dir / name)


def numeric_params(group, search_keys):
    if not isinstance(group, dict):
        return {}
    return {
        key: float(value)
        for key, value in group.items()
        if key in search_keys and isinstance(value, (int, float)) and not isinstance(value, bool)
    }


def select_groups(llm_response, groups, search_keys):
    data = first_cycle.extract_dict(llm_response) if isinstance(llm_response, str) else None
    if isinstance(data, dict):
        parameter_sets = data.get('parameter_sets')
        if isinstance(parameter_sets, list):
            candidates = []
            for item in parameter_sets:
                if isinstance(item, dict) and isinstance(item.get('parameters'), dict):
                    params = numeric_params(item['parameters'], search_keys)
                    if params:
                        candidates.append((item.get('group_id'), params))
            recommended = data.get('recommended_first_groups')
            if isinstance(recommended, list):
                for group_id in recommended:
                    for candidate_id, params in candidates:
                        if candidate_id == group_id:
                            return [params]
            if candidates:
                return [candidates[0][1]]
    filtered = []
    for group in groups or []:
        params = numeric_params(group, search_keys)
        if params:
            filtered.append(params)
    return filtered[:1]


ONE_GROUP_PROMPT = 'Return exactly one JSON object now. Use only the nine parameter names as keys and numeric values. Do not include analysis, markdown fences, or multiple groups.'


def patch_llm_streaming(reasoning_effort):
    import openai
    import utils.llm as llm

    def call_llm(messages, response_format='json_object'):
        client = openai.OpenAI(
            base_url=llm.llm_configs['BASE_URL'] or os.getenv('OPENAI_BASE_URL'),
            api_key=llm.llm_configs['API_KEY'] or os.getenv('OPENAI_API_KEY'),
        )
        try:
            stream = client.chat.completions.create(
                model=llm.llm_configs['LLM_MODEL_NAME'],
                messages=messages,
                temperature=llm.llm_configs['TEMPERATURE'],
                max_tokens=MAX_OUTPUT_TOKENS,
                response_format={'type': response_format},
                extra_body={'reasoning_effort': reasoning_effort},
                stream=True,
            )
            content_parts = []
            reasoning_parts = []
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    content_parts.append(delta.content)
                reasoning = getattr(delta, 'reasoning_content', None)
                if reasoning:
                    reasoning_parts.append(reasoning)
            content = ''.join(content_parts)
            if not content:
                content = ''.join(reasoning_parts)
            if not content:
                llm.logger.warning('[Warning] empty LLM response')
                return False, None
            llm.logger.info(f'[Info] LLM Response: {content}')
            return True, content
        except Exception as exc:
            llm.logger.error(f'Error calling LLM: {exc}')
            return False, None

    llm.call_llm = call_llm


def patch_extract_dict():
    import re
    import utils.exp as exp
    import utils.llm as llm

    def extract_dict(response, src_type='json'):
        if not isinstance(response, str):
            return response
        text = response.strip()
        data = None
        candidates = []
        match = re.search(r'```json(.*?)```', text, re.DOTALL)
        if match:
            candidates.append(match.group(1).strip())
        candidates.append(text)
        for candidate in candidates:
            if not candidate:
                continue
            try:
                data = json.loads(candidate)
                break
            except json.JSONDecodeError:
                continue
        if data is None:
            starts = [index for index in (text.find('{'), text.find('[')) if index >= 0]
            if starts:
                try:
                    data = json.loads(text[min(starts):])
                except json.JSONDecodeError:
                    data = None
        if data is None:
            return {}
        if isinstance(data, dict) and len(data.keys()) == 1:
            value = next(iter(data.values()))
            if isinstance(value, str):
                match = re.search(r'```json(.*?)```', value, re.DOTALL)
                if match:
                    try:
                        data = json.loads(match.group(1).strip())
                    except json.JSONDecodeError:
                        pass
        return data

    exp.extract_dict = extract_dict
    llm.extract_dict = extract_dict
    first_cycle.extract_dict = extract_dict


def patch_plotting():
    os.environ['MPLBACKEND'] = 'Agg'
    import matplotlib.pyplot as plt
    import pybamm_runner

    original_simulate = pybamm_runner.simulate_capacity

    def simulate_capacity(*args, **kwargs):
        kwargs['is_plot'] = False
        result = original_simulate(*args, **kwargs)
        plt.close('all')
        return result

    pybamm_runner.simulate_capacity = simulate_capacity


def patch_extraction(rounds):
    original_call = first_cycle.call_llm_for_params_to_update
    original_get_configs = first_cycle.get_configs

    def get_configs(config_type='exp', config_name='all'):
        config = original_get_configs(config_type=config_type, config_name=config_name)
        if config_type == 'exp' and config_name == 'all':
            config = dict(config)
            config['SEARCH_ROUNDS'] = rounds
        return config

    def call_llm_for_params_to_update(mode, messages, multi_vote_number=1, all_messages_jsonl_path=None, time_stamp=None, search_keys=None):
        keys = search_keys or first_cycle.SEARCH_KEYS
        response, groups = original_call(mode=mode, messages=list(messages) + [{'role': 'user', 'content': ONE_GROUP_PROMPT}], multi_vote_number=multi_vote_number, all_messages_jsonl_path=all_messages_jsonl_path, time_stamp=time_stamp, search_keys=keys)
        return response, select_groups(response, groups, keys)

    first_cycle.get_configs = get_configs
    first_cycle.call_llm_for_params_to_update = call_llm_for_params_to_update


def extract_last_simulated(case_dir):
    path = case_dir / 'params.jsonl'
    if not path.exists():
        return {}
    lines = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if not lines:
        return {}
    last_group = lines[-1]
    if isinstance(last_group, list):
        return last_group[0] if last_group else {}
    if isinstance(last_group, dict):
        return last_group
    return {}


def extract_final_params(case_dir, search_keys):
    path = case_dir / 'all_messages.jsonl'
    if path.exists():
        lines = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        for line in reversed(lines):
            if not isinstance(line, dict) or 'llm_response_first_cycle' not in line:
                continue
            response = line['llm_response_first_cycle']
            if not isinstance(response, str):
                continue
            data = first_cycle.extract_dict(response)
            groups = first_cycle.gather_level_dicts(data, search_keys)
            selected = select_groups(response, groups, search_keys)
            if selected:
                return selected[0]
    return extract_last_simulated(case_dir)


def parse_summary(response):
    import re
    if not isinstance(response, str):
        return ''
    text = response.strip()
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'```json(.*?)```', text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                data = None
    if isinstance(data, dict):
        for key in ('sensitivity', 'summary', 'rule', 'result'):
            if key in data:
                return str(data[key])
    return text[:800]


def run_warmup(case_dir, ori_settings, steps, seed, case_id):
    if steps <= 0:
        return []
    import pybamm_runner
    import utils.llm as llm
    spec = json.loads((case_dir / 'task_spec.json').read_text(encoding='utf-8'))
    base = dict(spec.get('parameter_space', {}))
    keys = [key for key in first_cycle.SEARCH_KEYS if key in base]
    if not keys:
        return []
    param_name = ori_settings['param_name']
    model_name = ori_settings['model_name']
    ori_data = first_cycle.load_simulated_battery_data(ori_settings, cycle_len=2)
    plot_dir = case_dir / 'plot'
    plot_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + case_id)
    messages = []
    records = []
    for step in range(1, steps + 1):
        params = dict(base)
        count = min(len(keys), rng.randint(1, 3))
        changed = {}
        for key in rng.sample(keys, count):
            factor = rng.uniform(0.85, 1.15)
            params[key] = base[key] * factor
            changed[key] = params[key]
        result = pybamm_runner.simulate_capacity(
            params,
            ori_data,
            param_name=param_name,
            model_name=model_name,
            target_capacity=None,
            is_plot=False,
            is_save=False,
            save_dir=str(plot_dir),
            id=f'warmup_{step}',
            add_request=False,
            return_detail=True,
            return_loss=True,
            ori_settings=ori_settings,
            cycle_idxs=[1],
        )
        success, context, capacity, detail, loss_list = result[:5]
        loss = loss_list[0] if isinstance(loss_list, list) and loss_list else loss_list
        feedback = f'Warm-up step {step}/{steps}. Changed: {json.dumps(changed, ensure_ascii=False)}. Success: {success}. Capacity: {capacity}. Feedback: {str(context)[:1200]}. Loss: {json.dumps(loss, ensure_ascii=False, default=str)}.'
        summary_messages = [
            {'role': 'system', 'content': 'You are a battery parameter expert. Summarize the observed sensitivity from one perturbation simulation in one concise rule. Return JSON: {"sensitivity": "..."}.'},
            {'role': 'user', 'content': feedback},
        ]
        ok, response = llm.call_llm(summary_messages, response_format='json_object')
        summary = parse_summary(response) if ok else 'Simulation or summary failed.'
        messages.append({'role': 'user', 'content': feedback})
        messages.append({'role': 'assistant', 'content': json.dumps({'sensitivity': summary}, ensure_ascii=False)})
        records.append({'step': step, 'changed': changed, 'success': success, 'capacity': capacity, 'loss': loss, 'summary': summary})
    (case_dir / 'warmup.jsonl').write_text('\n'.join(json.dumps(record, ensure_ascii=False, default=str) for record in records) + '\n', encoding='utf-8')
    (case_dir / 'warmup_memory.jsonl').write_text('\n'.join(json.dumps(message, ensure_ascii=False) for message in messages) + '\n', encoding='utf-8')
    return messages


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_memory(path, messages):
    path.write_text(json.dumps(messages, ensure_ascii=False) + '\n', encoding='utf-8')


def load_memory(path):
    lines = read_jsonl(path)
    if not lines:
        return []
    value = lines[-1]
    return value if isinstance(value, list) else []


def recover_state(path, search_keys):
    responses = [
        line['llm_response_first_cycle']
        for line in read_jsonl(path)
        if isinstance(line, dict) and isinstance(line.get('llm_response_first_cycle'), str) and line.get('llm_response_first_cycle')
    ]
    for index in range(len(responses) - 1, -1, -1):
        groups = params_from_response(responses[index], search_keys)
        if groups:
            return index + 1, groups, responses[index]
    return 0, [{}], None


def params_from_response(response, search_keys):
    if not isinstance(response, str) or not response:
        return []
    data = first_cycle.extract_dict(response)
    groups = first_cycle.gather_level_dicts(data, search_keys)
    return select_groups(response, groups, search_keys)


def run_search(case_dir, ori_settings, total_rounds, warmup_messages, timestamp):
    import pybamm_runner
    from utils.exp import init_experiment, save_to_jsonl
    from utils.llm import generate_first_cycle_message, get_prompt_template

    params_path = case_dir / 'params.jsonl'
    messages_path = case_dir / 'all_messages.jsonl'
    memory_path = case_dir / 'memory.jsonl'

    search_keys = first_cycle.SEARCH_KEYS
    if not messages_path.exists():
        init_experiment(str(case_dir), timestamp)
    completed, param_groups_list, last_valid = recover_state(messages_path, search_keys)
    if completed >= total_rounds:
        logging.getLogger(__name__).info('search already complete: %s/%s', completed, total_rounds)
        return completed

    memory = load_memory(memory_path)
    if completed == 0:
        if not memory:
            warmup_loaded = [item for item in read_jsonl(case_dir / 'warmup_memory.jsonl') if isinstance(item, dict)]
            memory = [{'role': 'system', 'content': get_prompt_template('SYSTEM_PROMPT')}] + (list(warmup_messages) or warmup_loaded)
        elif not any(message.get('role') == 'system' for message in memory):
            memory = [{'role': 'system', 'content': get_prompt_template('SYSTEM_PROMPT')}] + memory
    else:
        if not memory:
            raise RuntimeError('memory.jsonl is missing; cannot resume')
        last_assistant = max((index for index, message in enumerate(memory) if message.get('role') == 'assistant'), default=-1)
        if last_assistant >= 0:
            memory = memory[:last_assistant + 1]
        if last_valid and (not memory or memory[-1].get('role') != 'assistant' or memory[-1].get('content') != last_valid):
            memory.append({'role': 'assistant', 'content': last_valid})
        write_memory(memory_path, memory)

    exp_configs = first_cycle.get_configs(config_type='exp', config_name='all')
    cycle_idxs = exp_configs['INDEX_TO_SEARCH']
    multi_vote = first_cycle.get_configs(config_type='exp', config_name='MULTI_VOTE_NUMBER')
    param_name = ori_settings['param_name']
    model_name = ori_settings['model_name']
    ori_data = first_cycle.load_simulated_battery_data(ori_settings, cycle_len=cycle_idxs[-1] + 1)
    plot_dir = case_dir / 'plot'
    plot_dir.mkdir(parents=True, exist_ok=True)
    charge = ori_settings['charge_c_rate']
    discharge = ori_settings['discharge_c_rate']
    protocols = f"The protocols are: [('Rest for 1 second', 'Charge at {charge}C until Vmax V', 'Rest for 1 second', 'Hold at Vmax V until C/20', 'Rest for 90 second', 'Discharge at {discharge}C until Vmin V', 'Rest for 90 second')]"

    for round_index in range(completed + 1, total_rounds + 1):
        save_to_jsonl(list(param_groups_list), str(params_path), mode='a')
        cycle_description = ''
        new_params = {}
        for sub_idx, new_params in enumerate(param_groups_list):
            result = pybamm_runner.simulate_capacity(
                new_params,
                ori_data,
                param_name=param_name,
                model_name=model_name,
                target_capacity=None,
                is_plot=False,
                is_save=True,
                save_dir=str(plot_dir),
                id=f'round_{round_index}_sub_{sub_idx}',
                add_request=False,
                return_detail=True,
                return_loss=True,
                ori_settings=ori_settings,
                cycle_idxs=cycle_idxs,
            )
            success, context, capacity, detail, loss_list = result[:5]
            cycle_description += str(context)
            loss = loss_list[0] if isinstance(loss_list, list) and loss_list else loss_list
            if success:
                cycle_description += 'The performance metrics are as follows:\n'
                for key, value in loss.items():
                    cycle_description += f'{key}: {value}\n'
            else:
                logging.getLogger(__name__).error('round %s simulation failed: %s', round_index, context)

        if round_index == 1:
            new_messages = generate_first_cycle_message(
                new_params,
                cycle_description,
                image_path=None,
                protocols=protocols,
                parameter_set=param_name,
                model_name=model_name,
                multi_modal=False,
                search_keys=search_keys,
                round_index=round_index,
            )
        else:
            new_messages = generate_first_cycle_message(
                new_params,
                cycle_description,
                image_path=None,
                multi_modal=False,
                search_keys=search_keys,
                round_index=round_index,
            )

        memory.extend(new_messages)
        write_memory(memory_path, memory)
        llm_response, param_groups_list = first_cycle.call_llm_for_params_to_update(
            mode='first_cycle',
            messages=memory,
            multi_vote_number=multi_vote,
            all_messages_jsonl_path=str(messages_path),
            time_stamp=timestamp,
            search_keys=search_keys,
        )
        retries = 0
        while not param_groups_list:
            retries += 1
            if retries > 3:
                raise RuntimeError(f'round {round_index}: no valid parameter group')
            time.sleep(3)
            llm_response, param_groups_list = first_cycle.call_llm_for_params_to_update(
                mode='first_cycle',
                messages=memory,
                multi_vote_number=multi_vote,
                all_messages_jsonl_path=str(messages_path),
                time_stamp=timestamp,
                search_keys=search_keys,
            )
        memory.append({'role': 'assistant', 'content': llm_response})
        write_memory(memory_path, memory)
        logging.getLogger(__name__).info('search round %s/%s complete', round_index, total_rounds)
    return total_rounds


def main():
    args = parse_args()
    run_dir = make_run_dir(args.case_id, args.run_dir)
    case_dir = run_dir / f'{args.dataset}__case_{args.case_id}'
    if not args.resume and any((case_dir / name).exists() for name in ('params.jsonl', 'memory.jsonl', 'warmup.jsonl')):
        print(f'case state already exists: {case_dir}; use --resume', file=sys.stderr)
        return 2
    case_dir.mkdir(parents=True, exist_ok=True)
    copy_inputs(case_dir, args.dataset, args.case_id)
    yaml_path = args.yaml_path or str(UPSTREAM_ROOT / 'generate_simulated_data' / 'output' / f'simulated_data_setting_{args.dataset}.yaml')
    ori_settings = load_case(args.case_id, yaml_path)
    logging.basicConfig(
        level=logging.INFO,
        filename=str(case_dir / 'exp.log'),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )
    patch_llm_streaming(args.reasoning_effort)
    patch_extract_dict()
    patch_plotting()
    patch_extraction(args.rounds)
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    stdout_path = case_dir / 'paper_stdout.log'
    warmup_records = len(read_jsonl(case_dir / 'warmup.jsonl'))
    with open(stdout_path, 'w', encoding='utf-8') as handle, contextlib.redirect_stdout(handle):
        if args.resume:
            if args.warmup_steps > 0 and warmup_records < args.warmup_steps:
                raise RuntimeError('warm-up records are incomplete; cannot resume search')
            warmup_messages = []
        else:
            warmup_messages = run_warmup(case_dir, ori_settings, args.warmup_steps, args.warmup_seed, args.case_id) if args.warmup_steps > 0 else []
        run_search(case_dir, ori_settings, args.rounds, warmup_messages, timestamp)
    final_params = extract_final_params(case_dir, first_cycle.SEARCH_KEYS)
    (case_dir / 'final_params.json').write_text(json.dumps(final_params, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps({'case_dir': str(case_dir), 'rounds': args.rounds, 'warmup_steps': args.warmup_steps, 'warmup_seed': args.warmup_seed, 'resume': args.resume, 'final_params': final_params}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()