import json
import time
from pathlib import Path


def _stamp(event):
    return time.strftime('[%H:%M:%S]', time.localtime(event.get('time', time.time())))


def render_event(event):
    kind = event.get('type')
    message = event.get('message', {})
    stamp = _stamp(event)

    if kind == 'session_start':
        parts = [f'{stamp} session_start', f"workdir={event.get('workdir')}", f"model={event.get('model')}", f"base_url={event.get('base_url')}"]
        if event.get('skill'):
            parts.append(f"skill={event.get('skill')}")
        if event.get('bare'):
            parts.append('bare=True')
        parts.append(f"max_turns={event.get('max_turns')}")
        parts.append(f"max_budget_usd={event.get('max_budget_usd')}")
        return ' '.join(parts)

    if kind == 'session_end':
        parts = [f'{stamp} session_end']
        for key in ('subtype', 'is_error', 'num_turns', 'cost_usd', 'duration_ms', 'elapsed_s', 'error'):
            if event.get(key) is not None:
                parts.append(f'{key}={event.get(key)}')
        if event.get('errors'):
            parts.append(f"errors={event.get('errors')}")
        return ' '.join(parts)

    if kind == 'AssistantMessage':
        lines = []
        for block in message.get('content', []) if isinstance(message, dict) else []:
            if not isinstance(block, dict):
                continue
            if 'thinking' in block:
                lines.append(f"{stamp} thinking: {block.get('thinking')}")
            elif 'text' in block:
                lines.append(f"{stamp} assistant: {block.get('text')}")
            elif 'name' in block and 'input' in block:
                lines.append(f"{stamp} tool {block.get('name')}: {json.dumps(block.get('input'), ensure_ascii=False, default=str)}")
        return '\n'.join(lines)

    if kind == 'UserMessage':
        content = message.get('content') if isinstance(message, dict) else None
        lines = []
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and 'tool_use_id' in block:
                    lines.append(f"{stamp} tool_result error={block.get('is_error')}: {block.get('content')}")
        elif isinstance(content, str) and content:
            lines.append(f'{stamp} user: {content}')
        return '\n'.join(lines)

    if kind == 'SystemMessage':
        subtype = message.get('subtype') if isinstance(message, dict) else None
        if subtype in ('status', 'thinking_tokens', 'hook_started', 'hook_response'):
            return None
        return f'{stamp} system: {subtype}'

    if kind == 'ResultMessage':
        parts = [f'{stamp} result']
        for key in ('subtype', 'is_error', 'num_turns', 'total_cost_usd', 'duration_ms'):
            if message.get(key) is not None:
                parts.append(f'{key}={message.get(key)}')
        if message.get('result'):
            parts.append(f"result={message.get('result')}")
        if message.get('errors'):
            parts.append(f"errors={message.get('errors')}")
        return ' '.join(parts)

    if kind == 'RateLimitEvent':
        return f'{stamp} rate_limit'

    if kind in ('StreamEvent', 'HookEventMessage'):
        return None

    return f'{stamp} {kind}'


class RunLogger:
    def __init__(self, text_path):
        self.text_path = Path(text_path)
        self.text_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event):
        text = render_event(event)
        if text:
            with open(self.text_path, 'a', encoding='utf-8') as handle:
                handle.write(text + '\n')