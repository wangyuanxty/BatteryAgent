import argparse
import asyncio
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path

from claude_agent_sdk import AssistantMessage, ClaudeAgentOptions, CLINotFoundError, HookMatcher, RateLimitEvent, ResultMessage, StreamEvent, SystemMessage, TextBlock, ThinkingBlock, ToolResultBlock, ToolUseBlock, UserMessage, query
from agent_log import RunLogger, record_usage

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

SYSTEM_PROMPT = 'You are a coding agent with terminal and file tools.\nWork inside the task workspace, except for the skill\'s simulate_case.py. Do not read or modify any other files outside it.'
BARE_SYSTEM_PROMPT = 'You are a coding agent with terminal and file tools.\nWork inside the task workspace, except for invoking the fixed black-box simulator script bare_eval.py. Do not import pybamm directly or read/modify any other files outside the workspace.'
TASK_TEMPLATE = '''Task: fit the parameter values in {workdir}/task_spec.json so that a simulation of the specified protocol matches {workdir}/target.csv. Write the final parameter values to {workdir}/final_params.json.

Use the {skill} skill for the workflow. Note: calling the Skill tool only loads text instructions and does NOT execute any code automatically; you must run simulate_case.py yourself via Bash/PowerShell until final_params.json is written.

Do not cheat: do not search the repository, parent directories, benchmark YAML, ground-truth files, evaluation files, or other run workspaces for the answer. Use only {workdir}/target.csv, {workdir}/task_spec.json, {workdir}/final_params.json, and the skill's fixed simulator tool.

Iterate: simulate, compare against target.csv, update the parameters, and repeat until the fit converges or the budget is exhausted.

Work inside {workdir}; the only allowed outside path is the skill's simulate_case.py. Python interpreter: {python_exe} (PyBaMM is installed).'''
BARE_TASK_TEMPLATE = '''Task: fit the parameter values in {workdir}/task_spec.json so that a simulation of the specified protocol matches {workdir}/target.csv. Write the final parameter values to {workdir}/final_params.json.

Do not cheat: do not search the repository, parent directories, benchmark YAML, ground-truth files, evaluation files, or other run workspaces for the answer. Use only {workdir}/target.csv, {workdir}/task_spec.json, {workdir}/final_params.json, and the fixed black-box simulator script.

Execute ALL simulations strictly through `{python_exe} {bare_oracle} --case-dir {workdir}` (`--baseline`, `--params '<json>'`, or `--params-path <file>`), which enforces a hard budget of {max_evals} simulator evaluations. Do NOT import pybamm directly or write a custom PyBaMM simulator.

Iterate using your own reasoning and scripts inside {workdir} until the fit converges or the budget is exhausted, then write the best parameter dictionary to {workdir}/final_params.json. Python interpreter: {python_exe}.'''
RESUME_PROMPT_TEMPLATE = 'Continue calibrating the parameters in {workdir} from the existing workspace state (ledger.jsonl, best_state.json, and final_params.json) until the fit converges or the evaluation budget is exhausted. Do not repeat completed evaluations. Calling the Skill tool only loads instructions; execute simulate_case.py yourself via Bash/PowerShell.'
FORBIDDEN = ['Battery-Sim-Agent', 'generate_simulated_data', 'parameter_change', 'simulated_data_setting', '_harness', 'bench_common', 'score_case', 'build_bench_inputs', 'run_battery_skill', 'bench_inputs', 'bench_truth', 'paper']
BARE_FORBIDDEN = FORBIDDEN + ['.claude', 'battery-inverse', 'import pybamm', 'from pybamm', 'pybamm.']

def make_guard(workdir: Path, allowed_paths=None, forbidden=None):
    workdir_norm = str(workdir.resolve()).lower().replace('/', '\\')
    allowed_norm = [workdir_norm] + [str(Path(p).resolve()).lower().replace('/', '\\') for p in (allowed_paths or [])]
    blocked_terms = forbidden if forbidden is not None else FORBIDDEN
    path_pattern = re.compile('d:\\\\research\\\\[^\\s\\"\'`;,)]*', re.IGNORECASE)

    async def guard(input, tool_use_id, context):
        if input.get('hook_event_name') != 'PreToolUse':
            return {}
        payload = json.dumps(input.get('tool_input', {}), ensure_ascii=False, default=str)
        lowered = payload.lower()
        normalized = lowered.replace('\\\\', '\\').replace('/', '\\')
        traversal = re.compile('(^|[\\s\\\\/])\\.\\.([\\s\\\\/]|$)')
        tool_name = input.get('tool_name', '')
        if tool_name in ('Bash', 'PowerShell'):
            command = str(input.get('tool_input', {}).get('command', ''))
            if traversal.search(command):
                return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny', 'permissionDecisionReason': 'blocked path traversal'}}
        else:
            path_value = str(input.get('tool_input', {}).get('file_path') or input.get('tool_input', {}).get('path') or '')
            if traversal.search(path_value):
                return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny', 'permissionDecisionReason': 'blocked path traversal'}}
        if ('\\experiment\\' in normalized or normalized.endswith('\\experiment')) and str(workdir).lower() not in lowered and workdir.name.lower() not in lowered:
            return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny', 'permissionDecisionReason': 'blocked sibling run directory'}}
        blocked = next((m for m in blocked_terms if m.lower() in lowered), None)
        if blocked:
            return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny', 'permissionDecisionReason': f'blocked benchmark/answer reference: {blocked}'}}
        for match in path_pattern.findall(normalized):
            if not any(match == prefix or match.startswith(prefix + '\\') for prefix in allowed_norm):
                return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny', 'permissionDecisionReason': 'blocked path outside the agent workspace'}}
        return {}
    return guard

def parse_args():
    parser = argparse.ArgumentParser(description='Launch an Agent SDK session with the battery-inverse skill')
    parser.add_argument('--workdir', required=True, help='Prepared case workspace')
    parser.add_argument('--python-exe', default=sys.executable)
    parser.add_argument('--project-root', default=str(Path(__file__).resolve().parents[1]), help='Project root containing plugins')
    parser.add_argument('--skill', default='battery-inverse')
    parser.add_argument('--bare', action='store_true')
    parser.add_argument('--base-url', default=os.getenv('DEEPSEEK_BASE_URL', 'http://103.221.143.59:52135'))
    parser.add_argument('--api-key', default=os.getenv('DEEPSEEK_API_KEY'))
    parser.add_argument('--model', default=os.getenv('DEEPSEEK_MODEL', 'deepseek-flash[1m]'))
    parser.add_argument('--effort', default='medium', choices=['low', 'medium', 'high', 'xhigh', 'max'])
    parser.add_argument('--max-evals', type=int, default=int(os.environ.get('BATTERY_MAX_EVALS', '100')))
    parser.add_argument('--max-turns', type=int, default=300)
    parser.add_argument('--max-budget-usd', type=float, default=None)
    parser.add_argument('--timeout-s', type=float, default=1800.0)
    parser.add_argument('--permission-mode', default='dontAsk', choices=['default', 'acceptEdits', 'plan', 'bypassPermissions', 'dontAsk', 'auto'])
    parser.add_argument('--log-path', default=None, help='Text log; defaults to <workdir>/run.log')
    parser.add_argument('--resume-session', default=None)
    parser.add_argument('--auto-resume', action='store_true')
    parser.add_argument('--resume-prompt', default=None)
    return parser.parse_args()

def message_payload(message):
    if dataclasses.is_dataclass(message):
        return dataclasses.asdict(message)
    return {'repr': str(message)}

def load_session_id(workdir: Path):
    path = workdir / 'session_state.json'
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        sid = data.get('session_id')
        return sid.strip() if isinstance(sid, str) and sid.strip() else None
    except (json.JSONDecodeError, OSError):
        return None

def save_session_state(workdir: Path, session_id: str, extra: dict | None = None):
    payload = {'session_id': session_id, 'updated_at': time.time(), **(extra or {})}
    (workdir / 'session_state.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')

async def run(args):
    workdir = Path(args.workdir).resolve()
    project_root = Path(args.project_root).resolve()
    if not workdir.is_dir():
        print(f'workdir not found: {workdir}', file=sys.stderr)
        return 2
    if not project_root.is_dir():
        print(f'project root not found: {project_root}', file=sys.stderr)
        return 2
    if not args.api_key:
        print('DEEPSEEK_API_KEY is not set; use --api-key or set the env var', file=sys.stderr)
        return 2
    env = {'ANTHROPIC_BASE_URL': args.base_url, 'ANTHROPIC_AUTH_TOKEN': args.api_key, 'ANTHROPIC_API_KEY': '', 'ANTHROPIC_DEFAULT_SONNET_MODEL': args.model, 'ANTHROPIC_DEFAULT_OPUS_MODEL': args.model, 'CLAUDE_CODE_EFFORT_LEVEL': args.effort, 'CLAUDE_EFFORT': args.effort, 'BATTERY_MAX_EVALS': str(args.max_evals)}
    log_path = Path(args.log_path).resolve() if args.log_path else workdir / 'run.log'
    logger = RunLogger(log_path)
    bare_oracle = project_root / 'plugins' / 'bare-oracle' / 'bare_eval.py'
    system_prompt = BARE_SYSTEM_PROMPT if args.bare else SYSTEM_PROMPT
    task = BARE_TASK_TEMPLATE.format(workdir=workdir, python_exe=args.python_exe, bare_oracle=bare_oracle, max_evals=args.max_evals) if args.bare else TASK_TEMPLATE.format(skill=args.skill, workdir=workdir, python_exe=args.python_exe)
    resume_sid = (args.resume_session.strip() if args.resume_session else None) or (load_session_id(workdir) if args.auto_resume else None)
    prompt_text = (args.resume_prompt or RESUME_PROMPT_TEMPLATE.format(workdir=workdir)) if resume_sid else task

    def log(event):
        logger.log(event)

    log({'type': 'session_start', 'time': time.time(), 'workdir': str(workdir), 'project_root': str(project_root), 'bare': args.bare, 'skill': None if args.bare else args.skill, 'model': args.model, 'effort': args.effort, 'resume_session': resume_sid, 'base_url': args.base_url, 'max_turns': args.max_turns, 'max_budget_usd': args.max_budget_usd, 'timeout_s': args.timeout_s, 'permission_mode': args.permission_mode, 'system_prompt': system_prompt, 'task': prompt_text, 'log_path': str(log_path)})

    if args.bare:
        options = ClaudeAgentOptions(cwd=str(workdir), add_dirs=[str(bare_oracle.parent)], skills=[], allowed_tools=['Bash', 'PowerShell', 'Read', 'Write', 'Edit', 'Glob', 'Grep'], permission_mode=args.permission_mode, system_prompt=system_prompt, setting_sources=[], env=env, include_partial_messages=True, max_turns=args.max_turns, max_budget_usd=args.max_budget_usd, model=args.model, effort=args.effort, resume=resume_sid, hooks={'PreToolUse': [HookMatcher(matcher='Bash|PowerShell|Read|Glob|Grep|Write|Edit', hooks=[make_guard(workdir, [bare_oracle.parent], BARE_FORBIDDEN)])]})
    else:
        plugin_dir = project_root / 'plugins' / args.skill
        options = ClaudeAgentOptions(cwd=str(workdir), add_dirs=[str(plugin_dir)], plugins=[{'type': 'local', 'path': str(plugin_dir)}], allowed_tools=['Bash', 'PowerShell', 'Read', 'Write', 'Edit', 'Glob', 'Grep'], permission_mode=args.permission_mode, system_prompt=system_prompt, setting_sources=[], env=env, include_partial_messages=True, max_turns=args.max_turns, max_budget_usd=args.max_budget_usd, model=args.model, effort=args.effort, resume=resume_sid, hooks={'PreToolUse': [HookMatcher(matcher='Bash|PowerShell|Read|Glob|Grep|Write|Edit', hooks=[make_guard(workdir, [plugin_dir], FORBIDDEN)])]})
    started = time.time()
    result = None
    try:
        async with asyncio.timeout(args.timeout_s):
            async for message in query(prompt=prompt_text, options=options):
                log({'type': type(message).__name__, 'time': time.time(), 'message': message_payload(message)})
                if isinstance(message, AssistantMessage):
                    for block in message.content:
                        if isinstance(block, TextBlock):
                            print(block.text)
                        elif isinstance(block, ToolUseBlock):
                            raw = json.dumps(block.input, ensure_ascii=False, default=str)
                            print(f'\n[tool] {block.name} {raw[:600]}')
                        elif isinstance(block, ThinkingBlock):
                            if block.thinking:
                                print(f'\n[thinking] {block.thinking[:4000]}')
                elif isinstance(message, UserMessage):
                    if isinstance(message.content, list):
                        for block in message.content:
                            if isinstance(block, ToolResultBlock):
                                text = str(block.content)
                                print(f'[tool_result error={block.is_error}] {text[:800]}')
                elif isinstance(message, SystemMessage):
                    sid = message.data.get('session_id') if isinstance(message.data, dict) else None
                    if sid:
                        save_session_state(workdir, str(sid), {'model': args.model, 'effort': args.effort, 'bare': args.bare, 'skill': None if args.bare else args.skill})
                        print(f'[system] {message.subtype} session_id={sid}')
                    else:
                        print(f'[system] {message.subtype}')
                elif isinstance(message, StreamEvent):
                    event = message.event
                    if isinstance(event, dict) and event.get('type') == 'content_block_delta':
                        delta = event.get('delta', {})
                        if isinstance(delta, dict) and delta.get('type') == 'thinking_delta':
                            text = delta.get('thinking', '')
                            if text:
                                print(text, end='', flush=True)
                elif isinstance(message, RateLimitEvent):
                    print(f'[rate_limit] {message.rate_limit_info}')
                elif isinstance(message, ResultMessage):
                    result = message
                    usage = getattr(message, 'usage', None)
                    res_sid = getattr(message, 'session_id', None)
                    if res_sid:
                        save_session_state(workdir, str(res_sid), {'model': args.model, 'effort': args.effort, 'bare': args.bare, 'skill': None if args.bare else args.skill, 'subtype': message.subtype, 'is_error': message.is_error})
                    print('\n=== RESULT ===')
                    print(f'subtype={message.subtype} is_error={message.is_error} turns={message.num_turns} cost_usd={message.total_cost_usd} duration_ms={message.duration_ms} usage={usage}')
                    if message.result:
                        print(message.result)
                    if message.errors:
                        print('errors:', message.errors)
                    elapsed_now = time.time() - started
                    record_usage(workdir, message.num_turns, message.duration_ms, elapsed_now, usage)
                    log({'type': 'session_end', 'time': time.time(), 'subtype': message.subtype, 'is_error': message.is_error, 'num_turns': message.num_turns, 'cost_usd': message.total_cost_usd, 'duration_ms': message.duration_ms, 'elapsed_s': elapsed_now, 'session_id': res_sid, 'usage': usage, 'result': message.result, 'errors': message.errors})
    except TimeoutError:
        log({'type': 'session_end', 'time': time.time(), 'error': 'timeout', 'elapsed_s': time.time() - started})
        print(f'\n[launcher] agent timed out after {args.timeout_s}s', file=sys.stderr)
        return 3
    except CLINotFoundError as exc:
        log({'type': 'session_end', 'time': time.time(), 'error': f'cli_not_found: {exc}', 'elapsed_s': time.time() - started})
        print(f'Claude Code CLI not found: {exc}', file=sys.stderr)
        return 2
    except Exception as exc:
        log({'type': 'session_end', 'time': time.time(), 'error': f'{type(exc).__name__}: {exc}', 'elapsed_s': time.time() - started})
        print(f'agent error: {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    if result is None:
        print('agent finished without a ResultMessage', file=sys.stderr)
        return 3
    print(f'elapsed_s={time.time() - started:.1f}')
    print(f'log={log_path}')
    return 1 if result.is_error else 0

def main():
    args = parse_args()
    return asyncio.run(run(args))

if __name__ == '__main__':
    raise SystemExit(main())