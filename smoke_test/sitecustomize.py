"""Test-time patches injected via PYTHONPATH.

Everything in this file lives outside the cloned repo. It:
1. overrides exp.SEARCH_ROUNDS via BATTERY_SMOKE_ROUNDS;
2. filters non-numeric "parameter groups" out of LLM responses, because the
   repo's gather_level_dicts() also collects analysis dicts whose values are
   explanatory strings;
3. optionally caps how many parameter groups one round simulates via
   BATTERY_SMOKE_MAX_GROUPS, keeping the smoke test short.
"""
import os

try:
    import utils.exp as _uexp
except Exception:  # pragma: no cover - only active when repo is on PYTHONPATH
    _uexp = None

try:
    import utils.llm as _ullm
except Exception:  # pragma: no cover
    _ullm = None


if _uexp is not None:
    _orig_get_configs = _uexp.get_configs

    def _get_configs(config_type="exp", config_name="all", config_path=None):
        if config_path is None:
            cfg = _orig_get_configs(config_type=config_type, config_name=config_name)
        else:
            cfg = _orig_get_configs(
                config_type=config_type,
                config_name=config_name,
                config_path=config_path,
            )

        rounds = os.environ.get("BATTERY_SMOKE_ROUNDS")
        if config_type == "exp" and rounds and isinstance(cfg, dict):
            cfg = dict(cfg)
            cfg["SEARCH_ROUNDS"] = int(rounds)
        return cfg

    _uexp.get_configs = _get_configs


if _ullm is not None:
    _orig_get_groups = _ullm.call_llm_for_params_to_update

    def _clean_groups(groups):
        cleaned = []
        for group in groups or []:
            numeric = {
                key: value
                for key, value in group.items()
                if isinstance(value, (int, float)) and not isinstance(value, bool)
            }
            if numeric:
                cleaned.append(numeric)
        return cleaned

    def _call_llm_for_params_to_update(*args, **kwargs):
        response, groups = _orig_get_groups(*args, **kwargs)
        groups = _clean_groups(groups)
        cap = os.environ.get("BATTERY_SMOKE_MAX_GROUPS")
        if cap:
            groups = groups[: int(cap)]
        return response, groups

    _ullm.call_llm_for_params_to_update = _call_llm_for_params_to_update