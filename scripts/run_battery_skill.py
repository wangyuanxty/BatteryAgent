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
BARE_SYSTEM_PROMPT = 'You are a coding agent with terminal and file tools.\nWork only inside the task workspace. Do not read or modify files outside it.'
TASK_TEMPLATE = '''Task: fit the parameter values in {workdir}/task_spec.json so that a simulation of the specified protocol matches {workdir}/target.csv. Write the final parameter values to {workdir}/final_params.json.

Use the {skill} skill for the workflow.

Do not cheat: do not search the repository, parent directories, benchmark YAML, ground-truth files, evaluation files, or other run workspaces for the answer. Use only {workdir}/target.csv, {workdir}/task_spec.json, {workdir}/final_params.json, and the skill's fixed simulator tool.

Iterate: simulate, compare against target.csv, update the parameters, and repeat until the fit converges or the budget is exhausted.

Work inside {workdir}; the only allowed outside path is the skill's simulate_case.py. Python interpreter: {python_exe} (PyBaMM is installed).'''
BARE_TASK_TEMPLATE = '''Task: fit the parameter values in {workdir}/task_spec.json so that a simulation of the specified protocol matches {workdir}/target.csv. Write the final parameter values to {workdir}/final_params.json.

Iterate: simulate, compare against target.csv, update the parameters, and repeat until the fit converges or the budget is exhausted.

Work only inside {workdir}. Python interpreter: {python_exe} (PyBaMM is installed).'''
FORBIDDEN = ['Battery-Sim-Agent', 'generate_simulated_data', 'parameter_change', 'simulated_data_setting', '_harness', 'bench_common', 'score_case', 'build_bench_inputs', 'run_battery_skill', 'bench_inputs', 'bench_truth', 'paper']
BARE_FORBIDDEN = FORBIDDEN + ['.claude', 'battery-inverse']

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
        normalized = lowered.replace('/', '\\')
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
            if not any(match.startswith(prefix) for prefix in allowed_norm):
                return {'hookSpecificOutput': {'hookEventName': 'PreToolUse', 'permissionDecision': 'deny', 'permissionDecisionReason': 'blocked path outside the agent workspace'}}
        return {}
    return guard

def parse_args():
    parser = argparse.ArgumentParser(description='Launch an Agent SDK session with the battery-inverse skill')
    parser.add_argument('--workdir', required=True, help='Prepared case workspace')
    parser.add_argument('--python-exe', default='D:\\anaconda\\envs\\py312\\python.exe')
    parser.add_argument('--project-root', default=str(Path('D:\\research\\BatteryAgent')), help='Project root containing .claude/skills')
    parser.add_argument('--skill', default='battery-inverse')
    parser.add_argument('--bare', action='store_true')
    parser.add_argument('--base-url', default=os.getenv('DEEPSEEK_BASE_URL', 'http://103.221.143.59:52135'))
    parser.add_argument('--api-key', default=os.getenv('DEEPSEEK_API_KEY'))
    parser.add_argument('--model', default=os.getenv('DEEPSEEK_MODEL', 'deepseek-flash[1m]'))
    parser.add_argument('--max-turns', type=int, default=200)
    parser.add_argument('--max-budget-usd', type=float, default=None)
    parser.add_argument('--timeout-s', type=float, default=1800.0)
    parser.add_argument('--permission-mode', default='dontAsk', choices=['default', 'acceptEdits', 'plan', 'bypassPermissions', 'dontAsk', 'auto'])
    parser.add_argument('--log-path', default=None, help='Text log; defaults to <workdir>/run.log')
    return parser.parse_args()

def message_payload(message):
    if dataclasses.is_dataclass(message):
        return dataclasses.asdict(message)
    return {'repr': str(message)}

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
    env = {'ANTHROPIC_BASE_URL': args.base_url, 'ANTHROPIC_AUTH_TOKEN': args.api_key, 'ANTHROPIC_API_KEY': '', 'ANTHROPIC_DEFAULT_SONNET_MODEL': args.model, 'ANTHROPIC_DEFAULT_OPUS_MODEL': args.model}
    log_path = Path(args.log_path).resolve() if args.log_path else workdir / 'run.log'
    logger = RunLogger(log_path)
    system_prompt = BARE_SYSTEM_PROMPT if args.bare else SYSTEM_PROMPT
    task = BARE_TASK_TEMPLATE.format(workdir=workdir, python_exe=args.python_exe) if args.bare else TASK_TEMPLATE.format(skill=args.skill, workdir=workdir, python_exe=args.python_exe)

    def log(event):
        logger.log(event)

    log({'type': 'session_start', 'time': time.time(), 'workdir': str(workdir), 'project_root': str(project_root), 'bare': args.bare, 'skill': None if args.bare else args.skill, 'model': args.model, 'base_url': args.base_url, 'max_turns': args.max_turns, 'max_budget_usd': args.max_budget_usd, 'timeout_s': args.timeout_s, 'permission_mode': args.permission_mode, 'system_prompt': system_prompt, 'task': task, 'log_path': str(log_path)})

    if args.bare:
        options = ClaudeAgentOptions(cwd=str(workdir), skills=[], allowed_tools=['Bash', 'PowerShell', 'Read', 'Write', 'Edit', 'Glob', 'Grep'], permission_mode=args.permission_mode, system_prompt=system_prompt, setting_sources=[], env=env, include_partial_messages=True, max_turns=args.max_turns, max_budget_usd=args.max_budget_usd, model=args.model, hooks={'PreToolUse': [HookMatcher(matcher='Bash|PowerShell|Read|Glob|Grep|Write|Edit', hooks=[make_guard(workdir, [], BARE_FORBIDDEN)])]})
    else:
        plugin_dir = project_root / 'plugins' / args.skill
        options = ClaudeAgentOptions(cwd=str(workdir), add_dirs=[str(plugin_dir)], plugins=[{'type': 'local', 'path': str(plugin_dir)}], allowed_tools=['Bash', 'PowerShell', 'Read', 'Write', 'Edit', 'Glob', 'Grep'], permission_mode=args.permission_mode, system_prompt=system_prompt, setting_sources=[], env=env, include_partial_messages=True, max_turns=args.max_turns, max_budget_usd=args.max_budget_usd, model=args.model, hooks={'PreToolUse': [HookMatcher(matcher='Bash|PowerShell|Read|Glob|Grep|Write|Edit', hooks=[make_guard(workdir, [plugin_dir], FORBIDDEN)])]})
    started = time.time()
    result = None
    try:
        async with asyncio.timeout(args.timeout_s):
            async for message in query(prompt=task, options=options):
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
                    print('\n=== RESULT ===')
                    print(f'subtype={message.subtype} is_error={message.is_error} turns={message.num_turns} cost_usd={message.total_cost_usd} duration_ms={message.duration_ms} usage={usage}')
                    if message.result:
                        print(message.result)
                    if message.errors:
                        print('errors:', message.errors)
                    elapsed_now = time.time() - started
                    record_usage(workdir, message.num_turns, message.duration_ms, elapsed_now, usage)
                    log({'type': 'session_end', 'time': time.time(), 'subtype': message.subtype, 'is_error': message.is_error, 'num_turns': message.num_turns, 'cost_usd': message.total_cost_usd, 'duration_ms': message.duration_ms, 'elapsed_s': elapsed_now, 'usage': usage, 'result': message.result, 'errors': message.errors})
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