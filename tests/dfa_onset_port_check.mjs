// site/js/dfa_onset.js must reproduce graph_evt_agent.onset (Python, Graph-EVT-agent v0.2.0) on fixed 1-D series:
// the same alarms, refined onsets and energy-CUSUM onsets for every rule, and S_t, D_t to 1e-9.
// Thresholds may differ slightly (scipy genpareto.fit vs the page's Nelder–Mead GPD fit), so they are checked to 5 %.
// Reference: tests/fixtures/dfa_onset_reference.json, made by tests/make_dfa_onset_reference.py.
// Run from the repository root: node tests/dfa_onset_port_check.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { DFA_DEFAULTS, detectDfa, refineOnset, energyCusumOnset } from "../site/js/dfa_onset.js";

const ref = JSON.parse(readFileSync(fileURLToPath(new URL("./fixtures/dfa_onset_reference.json", import.meta.url)), "utf8"));
const evt = { baseline: ref.evt.baseline_size, tailQuantile: ref.evt.tail_quantile, alarmProbability: ref.evt.alarm_probability, persistence: ref.evt.persistence };
const rel = (a, b) => Math.abs(a - b) / Math.max(1e-9, Math.abs(b));
let failures = 0, checked = 0;
for (const s of ref.series) {
  const x = Float64Array.from(s.x);
  for (const want of s.cases) {
    const c = { ...DFA_DEFAULTS, rule: want.rule, calibration: "baseline", statistic: s.statistic };
    const d = detectDfa(x, evt, c), o = refineOnset(x, d, evt, c);
    const cusum = d.detected ? energyCusumOnset(x, evt.baseline, d.alarmTime, d.decisionTime) : null;
    const got = { alarm: d.alarmTime, decision: d.decisionTime, amplitude_time: d.ampTime, dfa_time: d.dfaTime, onset: o.onsetTime ?? null, accepted: !!o.accepted, cusum };
    const diffs = Object.keys(got).filter((k) => got[k] !== want[k]);
    if (rel(d.ampThreshold, want.amplitude_threshold) > 0.05) diffs.push("amplitude_threshold");
    if (rel(d.dThreshold, want.dfa_threshold) > 0.05) diffs.push("dfa_threshold");
    if (want.rule === "dfa") {
      let worstS = 0, worstD = 0;
      s.statistic_column0.forEach((v, t) => { if (v != null) worstS = Math.max(worstS, Math.abs(d.roll.stat[0][t] - v)); });
      s.dfa_indicator.forEach((v, t) => { worstD = Math.max(worstD, Math.abs(d.D[t] - v)); });
      if (worstS > 1e-9) diffs.push(`S_t ${worstS.toExponential(1)}`);
      if (worstD > 1e-9) diffs.push(`D_t ${worstD.toExponential(1)}`);
    }
    checked++; if (diffs.length) failures++;
    console.log(`${diffs.length ? "FAIL" : "ok  "} ${s.name.padEnd(15)} ${want.rule.padEnd(9)} alarm ${got.alarm} onset ${got.onset} cusum ${got.cusum}${diffs.length ? "  differs: " + diffs.join(", ") : ""}`);
  }
}
console.log(`${checked - failures}/${checked} cases match`);
process.exit(failures ? 1 : 0);
