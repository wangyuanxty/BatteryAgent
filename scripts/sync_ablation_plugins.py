import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'plugins'
SRC_SCRIPTS = ROOT / 'battery-inverse' / 'skills' / 'battery-inverse' / 'scripts'

ABLATIONS = {
    'battery-inverse-no-tr': {
        'sync': ['sim_core.py', 'physics_ops.py', 'sensitivity_diag.py', 'simulate_case.py'],
        'forbid_files': ['trust_region_step.py', 'active_protocol.py'],
        'forbid_words': ['trust_region_step', '--propose', '--candidate-index', 'candidates.json'],
    },
    'battery-inverse-no-jacobian': {
        'sync': ['sim_core.py', 'physics_ops.py', 'simulate_case.py'],
        'forbid_files': ['sensitivity_diag.py', 'active_protocol.py'],
        'forbid_words': ['sensitivity_diag', '--diagnose', 'confounded_pairs', 'residual_alignment', 'Fisher'],
    },
    'battery-inverse-no-noharm': {
        'sync': ['sim_core.py', 'physics_ops.py', 'sensitivity_diag.py', 'trust_region_step.py', 'simulate_case.py'],
        'forbid_files': ['active_protocol.py'],
        'forbid_words': ['No-Harm', 'best_state.json'],
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    errors = []
    for name, cfg in ABLATIONS.items():
        skill_dir = ROOT / name / 'skills' / name
        scripts_dir = skill_dir / 'scripts'
        local_errors = []
        for fn in cfg['sync']:
            shutil.copy2(SRC_SCRIPTS / fn, scripts_dir / fn)
            if sha256(SRC_SCRIPTS / fn) != sha256(scripts_dir / fn):
                local_errors.append(f'{name}: hash mismatch for {fn}')
        for fn in cfg['forbid_files']:
            if (scripts_dir / fn).exists():
                local_errors.append(f'{name}: forbidden file exists: {fn}')
        skill_text = (skill_dir / 'SKILL.md').read_text(encoding='utf-8')
        for word in cfg['forbid_words']:
            if word in skill_text:
                local_errors.append(f'{name}: forbidden keyword in SKILL.md: {word}')
        if local_errors:
            errors.extend(local_errors)
        else:
            print(f'OK {name}: synced {len(cfg["sync"])} scripts, 0 forbidden files/keywords')
    if errors:
        for err in errors:
            print(f'FAIL: {err}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
