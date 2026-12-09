"""Reference output of graph_evt_agent.onset (Graph-EVT-agent >= 0.2.0) for tests/dfa_onset_port_check.mjs.

Usage: GRAPH_EVT_AGENT=/path/to/Graph-EVT-agent python tests/make_dfa_onset_reference.py
Writes tests/fixtures/dfa_onset_reference.json: four synthetic 1-D series and, for every rule, the alarms,
the refined onset and the energy-CUSUM onset, plus the rolling statistic S_t and the DFA indicator D_t.
calibration="baseline" is used: the bootstrap draws from numpy's generator, which the page does not reproduce.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.environ.get("GRAPH_EVT_AGENT", str(Path(__file__).resolve().parents[2] / "Graph-EVT-agent")))
from graph_evt_agent import DFAOnsetConfig, EVTConfig, detect_dfa, energy_cusum_onset, refine_onset  # noqa: E402
from graph_evt_agent.synthetic import make_hurst_burst_episode, make_univariate_episode  # noqa: E402

SERIES = {
    "hurst_periodic": (make_hurst_burst_episode(seed=42), "fluctuation"),
    "hurst_white": (make_hurst_burst_episode(background="white", seed=3), "fluctuation"),
    "pulse_ar1": (make_univariate_episode(seed=1), "fluctuation"),
    "hurst_ar1_both": (make_hurst_burst_episode(background="ar1", seed=5), "both"),
}
RULES = ("amplitude", "dfa", "either", "both")


def number(value):
    if value is None:
        return None
    return int(value) if isinstance(value, (int, np.integer)) else (None if np.isnan(value) else float(value))


def main() -> None:
    out = {"evt": {"baseline_size": 400, "tail_quantile": 0.95, "alarm_probability": 0.999, "persistence": 3}, "series": []}
    evt = EVTConfig(400, top_k=1, persistence=3)
    for name, (episode, statistic) in SERIES.items():
        x = episode.values[:, 0]
        entry = {"name": name, "statistic": statistic, "x": x.tolist(), "cases": []}
        for rule in RULES:
            config = DFAOnsetConfig(rule=rule, calibration="baseline", statistic=statistic)
            detection = detect_dfa(x, evt, config)
            onset = refine_onset(x, detection, evt, config)
            cusum = energy_cusum_onset(x, 400, detection.alarm_time, detection.decision_time) if detection.detected else None
            case = {"rule": rule, "alarm": number(detection.alarm_time), "decision": number(detection.decision_time),
                    "amplitude_time": number(detection.amplitude_time), "dfa_time": number(detection.dfa_time),
                    "amplitude_threshold": number(detection.amplitude_threshold), "dfa_threshold": number(detection.dfa_threshold),
                    "onset": number(onset.onset_time), "accepted": bool(onset.accepted), "cusum": number(cusum)}
            if rule == "dfa":
                entry["statistic_column0"] = [number(v) for v in detection.rolling.statistic[:, 0]]
                entry["dfa_indicator"] = detection.dfa_indicator.tolist()
            entry["cases"].append(case)
        out["series"].append(entry)
    path = Path(__file__).resolve().parent / "fixtures" / "dfa_onset_reference.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {path} ({path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
