// Section 9: EVT detection with DFA on one channel and onset refinement behind the alarm.
// JavaScript port of graph_evt_agent.onset (Graph-EVT-agent v0.2.0, commit 3f62dff):
// rolling_dfa, dfa_indicator, the bootstrap POT/GPD calibration, detect_dfa, refine_onset and
// energy_cusum_onset, plus synthetic.make_hurst_burst_episode / make_univariate_episode.
// Only the random generator differs from numpy, so seeds do not reproduce the Python samples.
import { makeRng, quantileSorted, gpdFit, gpdPpf, detect, fromSeries } from "./core.js";

export const DFA_DEFAULTS = {
  scales: [4, 8, 16], window: 64, arOrder: 8, statistic: "fluctuation", rule: "either",
  tailQuantile: 0.95, alarmProbability: 0.999, persistence: 3, lookback: 128, refine: true,
  calibration: "bootstrap", nBootstrap: 2000, randomState: 0,
};
const MIN_BASELINE_WINDOWS = 20;
export const minBaseline = (c) => (c.refine ? c.arOrder + 2 * c.window + MIN_BASELINE_WINDOWS : c.arOrder + c.window - 1 + MIN_BASELINE_WINDOWS);

const quantile = (values, q) => quantileSorted(Float64Array.from(values).sort(), q);
const median = (values) => quantile(values, 0.5);

/** evt.pot_threshold: u = q-quantile, GPD on the excesses, q_EVT = u + GPD⁻¹((γ − q)/(1 − q)). */
export function potThreshold(reference, q, gamma) {
  const sorted = Float64Array.from(reference).sort();
  const u = quantileSorted(sorted, q);
  const excess = [];
  for (const v of reference) if (v > u) excess.push(v - u);
  if (excess.length >= 5 && excess.some((v) => v > 0)) {
    const fit = gpdFit(excess);
    return u + gpdPpf((gamma - q) / (1 - q), fit.shape, fit.scale);
  }
  return quantileSorted(sorted, gamma);
}

/** evt.persistent_runs: starts t ≥ start of `persistence` consecutive hits. */
export function persistentRuns(hits, start, persistence) {
  const out = [];
  let run = 0;
  for (let t = 0; t < hits.length; t++) {
    run = hits[t] ? run + 1 : 0;
    const s = t - persistence + 1;
    if (run >= persistence && s >= start) out.push(s);
  }
  return out;
}

// ------------------------------------------------------------------ whitening
function solve(A, b) { // Gaussian elimination with partial pivoting, A is k×k (row-major arrays)
  const k = b.length, M = A.map((row, i) => [...row, b[i]]);
  for (let c = 0; c < k; c++) {
    let p = c;
    for (let r = c + 1; r < k; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c] || 1e-12;
    for (let r = 0; r < k; r++) {
      if (r === c) continue;
      const f = M[r][c] / d;
      for (let j = c; j <= k; j++) M[r][j] -= f * M[c][j];
    }
  }
  return M.map((row, i) => row[k] / (row[i] || 1e-12));
}
/** temporal._ar_innovations: least-squares AR(order) with intercept on the baseline; e_t = x_t − x̂_t for t ≥ order. */
export function arInnovations(x, B, order) {
  const k = order + 1, XtX = Array.from({ length: k }, () => new Array(k).fill(0)), Xty = new Array(k).fill(0);
  const row = new Array(k);
  for (let t = order; t < B; t++) {
    row[0] = 1;
    for (let lag = 0; lag < order; lag++) row[lag + 1] = x[t - lag - 1];
    for (let a = 0; a < k; a++) { Xty[a] += row[a] * x[t]; for (let b = 0; b < k; b++) XtX[a][b] += row[a] * row[b]; }
  }
  const beta = solve(XtX, Xty), e = new Float64Array(x.length);
  for (let t = order; t < x.length; t++) {
    let pred = beta[0];
    for (let lag = 0; lag < order; lag++) pred += beta[lag + 1] * x[t - lag - 1];
    e[t] = x[t] - pred;
  }
  return { e, beta };
}

// ------------------------------------------------------------------ DFA in one window
/** log F(s) per scale, α and the statistic columns of one window w[0..len). */
export function windowDfa(w, scales, kind) {
  const n = w.length;
  let m = 0;
  for (let i = 0; i < n; i++) m += w[i];
  m /= n;
  const profile = new Float64Array(n);
  let c = 0;
  for (let i = 0; i < n; i++) { c += w[i] - m; profile[i] = c; }
  const logF = scales.map((s) => {
    const count = Math.floor(n / s), xm = (s - 1) / 2;
    let sxx = 0;
    for (let i = 0; i < s; i++) sxx += (i - xm) ** 2;
    let ss = 0;
    for (let b = 0; b < count; b++) {
      let mean = 0;
      for (let i = 0; i < s; i++) mean += profile[b * s + i];
      mean /= s;
      let sxy = 0;
      for (let i = 0; i < s; i++) sxy += (i - xm) * (profile[b * s + i] - mean);
      const slope = sxy / sxx;
      for (let i = 0; i < s; i++) { const r = profile[b * s + i] - mean - slope * (i - xm); ss += r * r; }
    }
    return Math.log(Math.max(Math.sqrt(ss / (count * s)), 1e-12));
  });
  let alpha = NaN;
  if (scales.length >= 2) {
    const ls = scales.map(Math.log), lm = ls.reduce((a, b) => a + b, 0) / ls.length;
    let num = 0, den = 0;
    ls.forEach((v, i) => { num += (v - lm) * logF[i]; den += (v - lm) ** 2; });
    alpha = num / den;
  }
  const fluct = logF.reduce((a, b) => a + b, 0) / logF.length;
  const stat = kind === "alpha" ? [alpha] : kind === "both" ? [fluct, alpha] : [fluct];
  return { logF, alpha, stat };
}

/** onset.rolling_dfa: causal trailing-window DFA of baseline-AR innovations. Rows t < first_valid are NaN. */
export function rollingDfa(x, B, c) {
  const n = x.length, p = c.arOrder, w = c.window;
  const e = p ? arInnovations(x, B, p).e : Float64Array.from(x);
  const firstValid = p + w - 1, width = c.statistic === "both" ? 2 : 1;
  const logF = c.scales.map(() => new Float64Array(n).fill(NaN));
  const alpha = new Float64Array(n).fill(NaN);
  const stat = Array.from({ length: width }, () => new Float64Array(n).fill(NaN));
  for (let t = firstValid; t < n; t++) {
    const r = windowDfa(e.subarray(t - w + 1, t + 1), c.scales, c.statistic);
    r.logF.forEach((v, k) => { logF[k][t] = v; });
    alpha[t] = r.alpha;
    r.stat.forEach((v, k) => { stat[k][t] = v; });
  }
  return { e, firstValid, logF, alpha, stat, width };
}

/** _robust_z: max over columns of |v − med_B| / (1.4826 MAD_B); NaN → 0. `cols` and `base` are arrays of columns. */
function robustScaler(base) {
  return base.map((col) => {
    const loc = median(col);
    const scale = Math.max(1.4826 * median(Array.from(col, (v) => Math.abs(v - loc))), 1e-9);
    return { loc, scale };
  });
}
const zOf = (scalers, values) => {
  let best = 0;
  scalers.forEach(({ loc, scale }, k) => { const z = Math.abs(values[k] - loc) / scale; if (Number.isFinite(z) && z > best) best = z; });
  return best;
};

/** Statistic of nBootstrap × blocks independent windows drawn with replacement from the baseline innovations. */
function bootstrapStat(roll, B, c, blocks) {
  const pool = roll.e.subarray(c.arOrder, B), rng = makeRng(c.randomState, "dfa-bootstrap", blocks);
  const w = c.window, buf = new Float64Array(w), out = [];
  for (let i = 0; i < c.nBootstrap; i++) {
    const row = [];
    for (let b = 0; b < blocks; b++) {
      for (let j = 0; j < w; j++) buf[j] = pool[Math.floor(rng.uniform() * pool.length)];
      row.push(windowDfa(buf, c.scales, c.statistic).stat);
    }
    out.push(row);
  }
  return out;
}

/** onset.detect_dfa: amplitude EVT + POT/GPD on D_t, combined by rule (amplitude | dfa | either | both). */
export function detectDfa(x, evt, c) {
  const n = x.length, B = evt.baseline;
  let levels = [evt.alarmProbability, c.alarmProbability];
  if (c.rule === "either") levels = levels.map(Math.sqrt); // Šidák split
  const amp = detect(fromSeries(x), { baseline: B, tailQuantile: evt.tailQuantile, alarmProbability: levels[0], topK: 1, persistence: evt.persistence });

  const roll = rollingDfa(x, B, c);
  const baseCols = roll.stat.map((col) => col.slice(roll.firstValid, B));
  const scalers = robustScaler(baseCols);
  const D = new Float64Array(n);
  for (let t = 0; t < n; t++) D[t] = t < roll.firstValid ? 0 : zOf(scalers, roll.stat.map((col) => col[t]));
  let reference;
  if (c.calibration === "baseline") reference = D.slice(roll.firstValid, B);
  else reference = bootstrapStat(roll, B, c, 1).map((row) => zOf(scalers, row[0]));
  const dThreshold = potThreshold(reference, c.tailQuantile, levels[1]);

  const ampHits = Array.from(amp.indicator, (v) => v > amp.alarmThreshold);
  const dHits = Array.from(D, (v) => v > dThreshold);
  const ampRuns = persistentRuns(ampHits, B, evt.persistence), dRuns = persistentRuns(dHits, B, c.persistence);
  const ampTime = ampRuns.length ? ampRuns[0] : null, dfaTime = dRuns.length ? dRuns[0] : null;
  const cands = [];
  if (ampTime != null && (c.rule === "amplitude" || c.rule === "either")) cands.push([ampTime + evt.persistence - 1, ampTime]);
  if (dfaTime != null && (c.rule === "dfa" || c.rule === "either")) cands.push([dfaTime + c.persistence - 1, dfaTime]);
  let alarm = null, decision = null;
  if (cands.length) { cands.sort((a, b) => a[0] - b[0] || a[1] - b[1]); [decision, alarm] = cands[0]; }
  else if (c.rule === "both") {
    const pair = firstPair(ampRuns, evt.persistence - 1, dRuns, c.persistence - 1, c.window);
    if (pair) [alarm, decision] = pair;
  }
  return { rule: c.rule, detected: alarm != null, alarmTime: alarm, decisionTime: decision, ampTime, dfaTime,
    ampThreshold: amp.alarmThreshold, dThreshold, levels, ampIndicator: amp.indicator, D, roll, scalers };
}
function firstPair(a, lagA, b, lagB, tol) {
  let best = null;
  for (const sa of a) {
    const da = sa + lagA;
    if (best && da >= best[1]) break;
    const sb = b.find((s) => s + lagB >= da - tol);
    if (sb == null || sb + lagB > da + tol) continue;
    const decision = Math.max(da, sb + lagB);
    if (!best || decision < best[1]) best = [Math.min(sa, sb), decision];
  }
  return best;
}

/** onset.refine_onset: argmax of the standardised contrast C̃(τ) = z(S_{τ+w−1} − S_{τ−1}) behind the alarm. */
export function refineOnset(x, det, evt, c) {
  if (!det.detected) return { onsetTime: null, accepted: false, method: "no_alarm" };
  const fallback = { onsetTime: det.alarmTime, accepted: false, method: "persistence_correction", peak: NaN, threshold: NaN, taus: [], contrast: [] };
  if (!c.refine) return fallback;
  const n = x.length, B = evt.baseline, w = c.window, roll = det.roll, S = roll.stat;
  const contrastAt = (tau) => S.map((col) => col[tau + w - 1] - col[tau - 1]);
  const baseC = S.map(() => []);
  for (let tau = roll.firstValid + 1; tau < B - w + 1; tau++) contrastAt(tau).forEach((v, k) => baseC[k].push(v));
  const scalers = robustScaler(baseC);
  let reference;
  if (c.calibration === "baseline") {
    reference = baseC[0].map((_, i) => zOf(scalers, baseC.map((col) => col[i])));
  } else {
    reference = bootstrapStat(roll, B, c, 2).map(([s0, s1]) => zOf(scalers, s1.map((v, k) => v - s0[k])));
  }
  const threshold = potThreshold(reference, c.tailQuantile, c.alarmProbability);
  const low = Math.max(B, det.decisionTime - c.lookback), high = Math.min(det.alarmTime, n - w);
  if (high < low) return { ...fallback, threshold };
  const taus = [], contrast = [];
  for (let tau = low; tau <= high; tau++) { taus.push(tau); contrast.push(zOf(scalers, contrastAt(tau))); }
  let best = 0;
  for (let i = 1; i < contrast.length; i++) if (contrast[i] > contrast[best]) best = i;
  const peak = contrast[best], accepted = peak > threshold;
  return { onsetTime: accepted ? taus[best] : det.alarmTime, accepted, method: accepted ? "dfa" : "persistence_correction",
    peak, threshold, taus, contrast, low, high };
}

/** onset.energy_cusum_onset: Page's CUSUM on baseline-AR innovation energy, the plain-variance competitor. */
export function energyCusumOnset(x, B, alarmTime, decisionTime, { lookback = 128, arOrder = 8, drift = 0.5 } = {}) {
  let e;
  if (arOrder) e = arInnovations(x, B, arOrder).e;
  else { const m = median(x.slice(0, B)); e = Float64Array.from(x, (v) => v - m); }
  const base = e.slice(arOrder, B), mu = base.reduce((a, b) => a + b, 0) / base.length;
  const variance = Math.max(base.reduce((a, v) => a + (v - mu) ** 2, 0) / base.length, 1e-12);
  const start = Math.max(B, decisionTime - lookback);
  if (alarmTime < start) return alarmTime;
  let g = 0, lastZero = start - 1;
  for (let t = start; t <= alarmTime; t++) {
    g = Math.max(0, g + e[t] ** 2 / variance - (1 + drift));
    if (g === 0) lastZero = t;
  }
  return g === 0 ? alarmTime : lastZero + 1;
}

// ------------------------------------------------------------------ synthetic series
const cholCache = new Map();
/** Unit-variance fGn by Cholesky of its Toeplitz autocovariance (exact, like Davies–Harte). */
export function fractionalGaussianNoise(length, hurst, rng) {
  const key = `${length}|${hurst}`;
  let L = cholCache.get(key);
  if (!L) {
    const g = (k) => 0.5 * ((k + 1) ** (2 * hurst) - 2 * k ** (2 * hurst) + Math.abs(k - 1) ** (2 * hurst));
    L = Array.from({ length }, () => new Float64Array(length));
    for (let i = 0; i < length; i++) {
      for (let j = 0; j <= i; j++) {
        let s = g(Math.abs(i - j));
        for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
        L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
      }
    }
    if (cholCache.size > 8) cholCache.delete(cholCache.keys().next().value);
    cholCache.set(key, L);
  }
  const z = Array.from({ length }, () => rng.normal()), out = new Float64Array(length);
  for (let i = 0; i < length; i++) { let s = 0; for (let k = 0; k <= i; k++) s += L[i][k] * z[k]; out[i] = s; }
  return out;
}
const PERIODS = [50, 23, 11], AMPS = [1, 0.6, 0.4];
/** synthetic.make_hurst_burst_episode: background + M·σ·g(t − t₀)·η^H, H = 0.5 + ΔH. */
export function hurstBurst({ baseline = 400, length = 640, onset = null, magnitude = 2, deltaHurst = 0.4, width = 160, rise = 4,
  background = "periodic", arCoefficient = 0.5, seed = 0 }) {
  const rng = makeRng(seed, "hurst-burst");
  const t0 = onset ?? baseline + 40;
  const noise = Array.from({ length }, () => rng.normal());
  let sigma = 1;
  if (background === "ar1") { for (let i = 1; i < length; i++) noise[i] += arCoefficient * noise[i - 1]; sigma = 1 / Math.sqrt(1 - arCoefficient ** 2); }
  const x = Float64Array.from(noise), event = new Float64Array(length);
  if (background === "periodic") {
    const ph = PERIODS.map(() => rng.uniform() * 2 * Math.PI);
    for (let t = 0; t < length; t++) PERIODS.forEach((T, k) => { x[t] += AMPS[k] * Math.sin((2 * Math.PI * t) / T + ph[k]); });
  }
  const burst = fractionalGaussianNoise(width, 0.5 + deltaHurst, rng);
  if (magnitude > 0) {
    const taper = Math.max(1, Math.floor(width / 4));
    for (let i = 0; i < width && t0 + i < length; i++) {
      let env = Math.min(1, (i + 1) / rise);
      const j = i - (width - taper) + 1;
      if (j >= 1) env *= 0.5 * (1 + Math.cos((Math.PI * j) / taper));
      event[t0 + i] = magnitude * sigma * env * burst[i];
      x[t0 + i] += event[t0 + i];
    }
  }
  return { x, event, onset: magnitude > 0 ? t0 : null, baseline, sigma };
}
/** synthetic.make_univariate_episode: AR(1) with one linear-decay pulse of `amplitude` over `width` samples. */
export function shortPulse({ baseline = 400, length = 600, onset = null, amplitude = 8, width = 25, seed = 0 }) {
  const rng = makeRng(seed, "short-pulse");
  const x = new Float64Array(length), event = new Float64Array(length);
  x[0] = rng.normal();
  for (let i = 1; i < length; i++) x[i] = 0.5 * x[i - 1] + rng.normal();
  const t0 = onset ?? baseline + 20;
  if (amplitude > 0) for (let i = 0; i < width && t0 + i < length; i++) { event[t0 + i] = amplitude * (1 - (0.6 * i) / (width - 1)); x[t0 + i] += event[t0 + i]; }
  return { x, event, onset: amplitude > 0 ? t0 : null, baseline, sigma: 1 / Math.sqrt(0.75) };
}

/**
 * Methods a–e of the notebook benchmark (05_dfa_evt_1d): each returns [alarm, estimate].
 * a amplitude run start; b a + DFA refinement; c a + energy CUSUM; d DFA alarm alone; e rule "either" + DFA refinement.
 */
export function runMethods(x, evt, c) {
  const amp = detectDfa(x, evt, { ...c, rule: "amplitude" });
  const dfa = detectDfa(x, evt, { ...c, rule: "dfa" });
  const eith = detectDfa(x, evt, { ...c, rule: "either" });
  const cus = amp.detected ? energyCusumOnset(x, evt.baseline, amp.alarmTime, amp.decisionTime, { lookback: c.lookback, arOrder: c.arOrder }) : null;
  return {
    a: [amp.alarmTime, amp.alarmTime],
    b: [amp.alarmTime, amp.detected ? refineOnset(x, amp, evt, c).onsetTime : null],
    c: [amp.alarmTime, cus],
    d: [dfa.alarmTime, dfa.alarmTime],
    e: [eith.alarmTime, eith.detected ? refineOnset(x, eith, evt, c).onsetTime : null],
  };
}

// ------------------------------------------------------------------ the Hurst exponent and DFA
export const HURST_GRID = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95];
/**
 * Monte Carlo of one DFA window under a burst with Hurst exponent H.
 * Pure fGn η^H: mean log F(s) per scale and α (DFA recovers α ≈ H; F(s) ∝ s^H).
 * Window e = ε + M·η^H (white ε, as after whitening): effect size of each statistic against the
 * event-free window ε, |med S(burst) − med S(ε)| / (1.4826 MAD S(ε)) — the D_t a full window of the
 * burst would reach. Amplitude sees only the per-sample variance 1 + M², which does not depend on H.
 */
export function dfaVersusHurst({ window, scales, magnitude, draws = 240, seed = 0 }) {
  const rng = makeRng(seed, "dfa-vs-hurst", window, scales.join(","));
  const stats = (gen) => {
    const fl = [], al = [], logF = scales.map(() => 0);
    for (let i = 0; i < draws; i++) {
      const r = windowDfa(gen(), scales, "both");
      fl.push(r.stat[0]); al.push(r.stat[1]);
      r.logF.forEach((v, k) => { logF[k] += v / draws; });
    }
    return { fl, al, logF };
  };
  const robust = (arr) => { const m = median(arr); return { m, s: Math.max(1.4826 * median(arr.map((v) => Math.abs(v - m))), 1e-9) }; };
  const white = stats(() => Float64Array.from({ length: window }, () => rng.normal()));
  const wf = robust(white.fl), wa = robust(white.al);
  return HURST_GRID.map((H) => {
    const pure = stats(() => fractionalGaussianNoise(window, H, rng));
    const burst = stats(() => { const eta = fractionalGaussianNoise(window, H, rng); return Float64Array.from(eta, (v) => rng.normal() + magnitude * v); });
    const a = robust(pure.al);
    return {
      H, logF: pure.logF, alphaMean: a.m, alphaSd: a.s,
      effectFluct: Math.abs(median(burst.fl) - wf.m) / wf.s,
      effectAlpha: Math.abs(median(burst.al) - wa.m) / wa.s,
    };
  });
}

/**
 * One cell of the H sweep: `seeds` Hurst bursts with H = 0.5 + ΔH (ΔH < 0 is anti-persistent),
 * methods a–e. Per method: detection (alarm ≥ t*), errors |t̂ − t*| of the detected runs, within ±16.
 * The baseline is identical for every H with the same seed (the burst is drawn last), so the
 * thresholds q_EVT and q_D do not change along the sweep — only the event does.
 */
export function hurstSweepCell({ hurst, magnitude, rise = 4, background = "periodic", evt, c, seeds = 16, seed0 = 0 }) {
  const out = { a: [], b: [], c: [], d: [], e: [] };
  for (let s = seed0; s < seed0 + seeds; s++) {
    const ep = hurstBurst({ magnitude, deltaHurst: hurst - 0.5, rise, background, seed: s });
    const res = runMethods(ep.x, evt, c);
    for (const m of Object.keys(out)) {
      const [alarm, est] = res[m];
      out[m].push(alarm == null || alarm < ep.onset || est == null ? null : Math.abs(est - ep.onset));
    }
  }
  const summary = {};
  for (const [m, errs] of Object.entries(out)) {
    const hit = errs.filter((v) => v != null).sort((p, q) => p - q);
    summary[m] = { detection: hit.length / seeds, median: hit.length ? 0.5 * (hit[Math.floor((hit.length - 1) / 2)] + hit[Math.ceil((hit.length - 1) / 2)]) : NaN,
      within: errs.filter((v) => v != null && v <= 16).length / seeds };
  }
  return summary;
}
