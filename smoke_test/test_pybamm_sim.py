"""Run one PyBaMM simulation exactly as the first-cycle pipeline does."""
import os
import sys

import yaml

REPO = r"D:\research\BatteryAgent\Battery-Sim-Agent"
sys.path.insert(0, os.path.join(REPO, "battery_agent"))
os.chdir(REPO)

from utils.data import load_simulated_battery_data  # noqa: E402

YAML_PATH = os.path.join(REPO, "generate_simulated_data", "output",
                         "simulated_data_setting_single_new_filtered.yaml")


def main() -> int:
    with open(YAML_PATH, "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)
    case = settings[1]
    print("CASE:", case)
    data = load_simulated_battery_data(case, cycle_len=2)
    print("CYCLES:", len(data))
    for i, cycle in enumerate(data):
        print(f"cycle {i}: V points={len(cycle['voltage_in_V'])}, "
              f"I points={len(cycle['current_in_A'])}, "
              f"Q_end={cycle['discharge_capacity_in_Ah'][-1]:.6f} Ah")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())