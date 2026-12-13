import * as C from "./core.js";
import { LinePlot, BarPlot, Heatmap, RingGraph, fmt, color } from "./charts.js";
import { DFA_DEFAULTS, minBaseline, detectDfa, refineOnset, energyCusumOnset, windowDfa, hurstBurst, shortPulse, runMethods,
  HURST_GRID, dfaVersusHurst, hurstSweepCell, fractionalGaussianNoise } from "./dfa_onset.js";
import { noiseVsExtreme, repeatDecision, twoSidedTail, muR, gpdTail, normalSf, reciprocalHazard, penultimateShape, gaussianMeanExcess, gpdSurvival, normalPdf, bulkAnomalyExtreme, reachProbability, decisionTrace } from "./evt_basics.js";

const $ = (id) => document.getElementById(id);
const root = document.documentElement;
let lang = root.dataset.lang === "ru" ? "ru" : "en";
const L = (en, ru) => (lang === "ru" ? ru : en);
const ch = (j) => C.channelName(j);
const short = (j) => String(j).padStart(2, "0");
const pct = (v) => (Number.isFinite(v) ? `${Math.round(v * 100)}%` : "–");
const el = (tag, cls, text) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text != null) node.textContent = text;
  return node;
};

// ------------------------------------------------------------------ state
// Defaults are the notebooks' values: 1-d/01 + 1-d/03 for the 1-D series,
// scripts/generate_datasets.py + n-d/03 for the n-D recording. The n-D seed
// is 73 because this page's RNG is not numpy's: 73 gives the notebook's
// behaviour (alarm shortly after onset, correct source at persistence 1,
// a ring neighbour at persistence 2).
const DEFAULTS = {
  case: "nd",
  intro: { m: 0, sigma: 1, n: 2000, seed: 1, k: 3, event: false, amp: 6, baselineShare: 0.6, q: 0.95, a: 0.05, tail: "fit" },
  gpd: { u: 2, xi: 0.3 },
  mix: { n: 10000, rate: 0.01, shockShape: 0.35, shockScale: 1.5, seed: 3 },
  dec: { z: 4, logN: 3, a: 0.05, model: "gauss", compare: "lengths", xi: 0.3 },
  don: { source: "hurst", seed: 42, background: "periodic", magnitude: 2, deltaH: 0.4, rise: 4, amplitude: 8, baseline: 400, persistence: 3,
    alarmProbability: 0.999, rule: "either", statistic: "fluctuation", window: "64", scales: "4,8,16", arOrder: 8, lookback: 128, calibration: "bootstrap", refine: true },
  donH: { hurst: 0.9, metric: "within", method: "e" },
  sig: {
    n: 1500, seed: 42, periods: [300, 97, 41], amplitudes: [1, 0.6, 0.3], phases: [0, 0.3, 0.6],
    sigma: 0.3, hurst: 0.75, magnitude: 8, onset: 1000, duration: 150, envelope: "exp",
    use: { periodic: true, stochastic: true, fractal: true },
  },
  nd: { n: 1500, p: 12, source: 0, seed: 73, coupling: 0.7, dt: 0.02, hurst: 0.75, magnitude: 2, delay: 5, decay: 0.65, onset: 932, duration: 75 },
  evt1: { oracle: true, baseline: 1000, tailQuantile: 0.95, alarmProbability: 0.999, topK: 1, persistence: 3 },
  evtN: { oracle: true, baseline: 932, tailQuantile: 0.85, alarmProbability: 0.97, topK: 3, persistence: 1 },
  graph: { method: "ar", edgeThreshold: 0.35, arOrder: 2, surrogateCount: 99, edgeRule: "threshold", topK: 2, maxLag: 20, lagStep: 5 },
  mp: { mode: "gat", node: null },
  useModel: false,
  train: { recordings: 16, validation: 0.25, hidden: 8, epochs: 200, lr: 0.02, seed: 42 },
  evalb: { cases: 24, share1d: 0.3, shareNone: 0.25, oracle: true, earlyTolerance: 0, k: 3, seed: 7 },
  tg: { windowSize: 32, stride: 8, neighborhood: 1, context: true, records: 48, epochs: 200, hidden: 8 },
};
const state = structuredClone(DEFAULTS);
let model = null, modelVersion = 0, modelReport = null;
let temporalModel = null, temporalReport = null;

const resolve = (key) => (key.startsWith("@evt.") ? `${state.case === "1d" ? "evt1" : "evtN"}.${key.slice(5)}` : key);
function getPath(path) { return path.split(".").reduce((o, k) => o?.[k], state); }
function setPath(path, value) {
  const keys = path.split(".");
  const last = keys.pop();
  keys.reduce((o, k) => o[k], state)[last] = value;
}

// ----------------------------------------------------------- computations
function memo(fn) {
  let key = null, value;
  return (...args) => {
    const k = JSON.stringify(args);
    if (k !== key) { value = fn(...args); key = k; }
    return value;
  };
}
const getSig = memo((p) => C.additiveSeries(p));
const getNd = memo((p) => C.propagationSeries(p));
const sig = () => getSig(state.sig);
const nd = () => getNd(state.nd);
const graphConfig = () => ({ ...C.GRAPH_DEFAULTS, ...state.graph });
function evtConfig(which) {
  const e = which === "1d" ? state.evt1 : state.evtN;
  const onset = which === "1d" ? sig().onset : nd().onset;
  return { baseline: e.oracle ? onset : e.baseline, tailQuantile: e.tailQuantile, alarmProbability: e.alarmProbability, topK: e.topK, persistence: e.persistence };
}
const getRes1 = memo((sigP, evt) => C.runPipeline(C.fromSeries(getSig(sigP).values), { evt }));
const getResN = memo((ndP, evt, graph, version) => C.runPipeline(getNd(ndP), { evt, graph, processModel: version ? model : null }));
const res1 = () => getRes1(state.sig, evtConfig("1d"));
const resN = (withModel = false) => getResN(state.nd, evtConfig("nd"), graphConfig(), withModel && model ? modelVersion : 0);
const activeRes = () => (state.case === "1d" ? res1() : resN());

// --------------------------------------------------------------- controls
function bilingual(en, ru, target) {
  const a = el("span", null, en); a.lang = "en";
  const b = el("span", null, ru ?? en); b.lang = "ru";
  target.append(a, b);
}
function parseOptions(spec) {
  const split = (s) => { const i = s.indexOf(":"); return [s.slice(0, i), s.slice(i + 1)]; };
  return spec.split(";").map((item) => {
    const [enPart, ruPart] = item.split("|");
    const [value, en] = split(enPart);
    const ru = ruPart ? split(ruPart)[1] : en;
    return { value, en, ru };
  });
}
const decimals = (step) => (String(step).includes(".") ? String(step).split(".")[1].length : 0);
const DYNAMIC_MAX = {
  "sig.onset": () => state.sig.n - state.sig.duration,
  "sig.duration": () => Math.min(400, state.sig.n - 20),
  "nd.source": () => state.nd.p - 1,
  "nd.onset": () => state.nd.n - state.nd.duration - Math.floor(state.nd.p / 2) * state.nd.delay,
  "don.baseline": () => donMaxBaseline(),
  "@evt.baseline": () => (state.case === "1d" ? state.sig.n : state.nd.n) - 50,
};
const controls = [];

function buildControl(host) {
  const key = host.dataset.k, type = host.dataset.type || "range";
  const label = el("label");
  if (type === "range") {
    const top = el("span", "ctl-top");
    const name = el("span", "ctl-name");
    bilingual(host.dataset.en, host.dataset.ru, name);
    const out = el("output");
    top.append(name, out);
    const input = el("input");
    Object.assign(input, { type: "range", min: host.dataset.min, max: host.dataset.max, step: host.dataset.step });
    input.addEventListener("input", () => commit(key, parseFloat(input.value)));
    label.append(top, input);
    host.append(label);
    const digits = decimals(host.dataset.step);
    host._sync = () => {
      if (DYNAMIC_MAX[key]) input.max = DYNAMIC_MAX[key]();
      // With the oracle on, the effective baseline follows the true onset.
      const v = key === "@evt.baseline" ? evtConfig(state.case).baseline : getPath(resolve(key));
      input.value = v;
      out.textContent = Number(v).toFixed(digits);
    };
  } else if (type === "number") {
    const name = el("span", "ctl-name");
    bilingual(host.dataset.en, host.dataset.ru, name);
    const input = el("input");
    Object.assign(input, { type: "number", min: host.dataset.min, max: host.dataset.max, step: host.dataset.step });
    input.addEventListener("change", () => {
      const v = Math.min(+host.dataset.max, Math.max(+host.dataset.min, Math.round(+input.value || 0)));
      commit(key, v);
    });
    label.append(name, input);
    host.append(label);
    host._sync = () => { input.value = getPath(resolve(key)); };
  } else if (type === "toggle") {
    label.className = "switch";
    const input = el("input");
    input.type = "checkbox";
    input.setAttribute("role", "switch");
    input.addEventListener("change", () => commit(key, input.checked));
    label.append(input);
    if (host.dataset.en) { const name = el("span"); bilingual(host.dataset.en, host.dataset.ru, name); label.append(name); }
    else input.setAttribute("aria-label", key);
    host.append(label);
    host._sync = () => { input.checked = !!getPath(resolve(key)); };
  } else if (type === "seg") {
    host.classList.add("seg-ctl");
    if (host.dataset.en) { const name = el("span"); bilingual(host.dataset.en, host.dataset.ru, name); host.append(name); }
    const group = el("div", "seg");
    group.setAttribute("role", "group");
    const buttons = parseOptions(host.dataset.options).map((o) => {
      const b = el("button");
      b.type = "button";
      bilingual(o.en, o.ru, b);
      b.addEventListener("click", () => commit(key, o.value));
      group.append(b);
      return [b, o.value];
    });
    host.append(group);
    host._sync = () => { const v = getPath(resolve(key)); for (const [b, value] of buttons) b.setAttribute("aria-pressed", String(value === v)); };
  } else if (type === "select") {
    const name = el("span", "ctl-name");
    bilingual(host.dataset.en, host.dataset.ru, name);
    const select = el("select");
    const options = parseOptions(host.dataset.options);
    for (const o of options) { const opt = el("option"); opt.value = o.value; select.append(opt); }
    select.addEventListener("change", () => commit(key, select.value));
    label.append(name, select);
    host.append(label);
    host._sync = () => {
      options.forEach((o, i) => { select.options[i].textContent = lang === "ru" ? o.ru : o.en; });
      select.value = getPath(resolve(key));
    };
  }
  controls.push(host);
}
function syncControls() {
  for (const c of controls) c._sync();
  const e = state.case === "1d" ? state.evt1 : state.evtN;
  for (const c of controls) if (c.dataset.k === "@evt.baseline") c.classList.toggle("disabled", e.oracle);
}

function clampState() {
  const s = state.sig, n = state.nd;
  s.duration = Math.min(s.duration, s.n - 20);
  s.onset = Math.max(0, Math.min(s.onset, s.n - s.duration));
  n.source = Math.min(n.source, n.p - 1);
  n.onset = Math.max(0, Math.min(n.onset, DYNAMIC_MAX["nd.onset"]()));
  state.evt1.baseline = Math.max(50, Math.min(state.evt1.baseline, s.n - 50));
  state.evtN.baseline = Math.max(50, Math.min(state.evtN.baseline, n.n - 50));
  if (state.evt1.alarmProbability <= state.evt1.tailQuantile) state.evt1.alarmProbability = Math.min(0.9995, state.evt1.tailQuantile + 0.005);
  if (state.evtN.alarmProbability <= state.evtN.tailQuantile) state.evtN.alarmProbability = Math.min(0.9995, state.evtN.tailQuantile + 0.005);
}

function commit(key, value) {
  const path = resolve(key);
  setPath(path, value);
  if (path.endsWith(".baseline")) setPath(path.replace("baseline", "oracle"), false);
  if (path.endsWith(".oracle") && value) {
    const which = path.startsWith("evt1") ? "1d" : "nd";
    setPath(path.replace("oracle", "baseline"), which === "1d" ? sig().onset : nd().onset);
  }
  if (path === "mp.mode" || path === "mp.node") { syncControls(); invalidate("s5"); return; }
  if (path.startsWith("evalb.")) { syncControls(); evalDirty = true; invalidate("s6"); return; }
  if (path.startsWith("train.")) { syncControls(); return; }
  if (path.startsWith("tg.")) { syncControls(); invalidate("s8"); return; }
  if (path.startsWith("donH.")) { syncControls(); invalidate("s9"); return; }
  if (path.startsWith("don.")) {
    if (path === "don.source") state.don.baseline = value === "sig" ? Math.min(800, state.sig.onset) : 400;
    state.don.baseline = Math.max(minBaseline(donConfig(state.don).c), Math.min(state.don.baseline, donMaxBaseline()));
    donProbe = null; donBench = null;
    syncControls(); applyDfaSource(); invalidate("s9"); return;
  }
  if (path.startsWith("dec.")) { syncControls(); invalidate("s0"); return; }
  if (path.startsWith("mix.")) { syncControls(); invalidate("s0"); return; }
  if (path.startsWith("gpd.")) { syncControls(); invalidate("s0"); return; }
  if (path.startsWith("intro.")) { syncControls(); s0Repeat = null; invalidate("s0"); return; }
  clampState();
  syncControls();
  applyCase();
  invalidate();
}
function applyCase() { document.body.dataset.case = state.case; }

// ----------------------------------------------------- lazy section render
const visible = new Set(), dirty = new Set();
const renderers = {};
let frame = 0;
function invalidate(...ids) {
  for (const id of ids.length ? ids : Object.keys(renderers)) dirty.add(id);
  if (!frame) frame = requestAnimationFrame(flush);
}
function flush() {
  frame = 0;
  for (const id of [...dirty]) {
    if (!visible.has(id)) continue;
    dirty.delete(id);
    try { renderers[id](); } catch (error) { console.error(id, error); }
  }
}

// ------------------------------------------------------------- utilities
function seqColor(f) {
  const parse = (hex) => [1, 3, 5].map((i) => parseInt(hex.trim().slice(i, i + 2), 16));
  const lo = parse(color("--seq-lo")), hi = parse(color("--seq-hi"));
  f = Math.max(0, Math.min(1, f));
  return `rgb(${lo.map((v, k) => Math.round(v + (hi[k] - v) * f)).join(",")})`;
}
const seqInk = (f) => (f > 0.55 ? (root.dataset.theme === "dark" || (!root.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches) ? "#0b0b0b" : "#ffffff") : "--ink");
function tile(label, value, sub, cls = "") {
  const t = el("div", "tile");
  t.append(el("div", "t-label", label), el("div", `t-value ${cls}`, value));
  if (sub) t.append(el("div", "t-sub", sub));
  return t;
}
function table(target, head, rows, highlight = () => false) {
  const t = $(target);
  t.replaceChildren();
  const thead = el("thead"), tr = el("tr");
  for (const h of head) tr.append(el("th", null, h));
  thead.append(tr);
  const tbody = el("tbody");
  rows.forEach((row, r) => {
    const line = el("tr", highlight(r) ? "hl" : null);
    for (const cell of row) {
      const td = el("td");
      if (cell && typeof cell === "object" && "text" in cell) { td.textContent = cell.text; if (cell.cls) td.className = cell.cls; } else td.textContent = cell;
      line.append(td);
    }
    tbody.append(line);
  });
  t.append(thead, tbody);
}
const argmax = (a) => Array.from(a).reduce((best, v, i, arr) => (v > arr[best] ? i : best), 0);

// ============================================================ 0 — what EVT is
const p0 = {
  series: new LinePlot("p0-series", { height: 230 }),
  collected: new LinePlot("p0-collected", { height: 200 }),
  tail: new LinePlot("p0-tail", { height: 230 }),
  gpdSurv: new LinePlot("p0-gpd-surv", { height: 230 }),
  gpdMe: new LinePlot("p0-gpd-me", { height: 230 }),
  gpdTs: new LinePlot("p0-gpd-ts", { height: 220 }),
  gpdSorted: new LinePlot("p0-gpd-sorted", { height: 200 }),
  gpdHist: new LinePlot("p0-gpd-hist", { height: 200 }),
  mixTs: new LinePlot("p0-mix-ts", { height: 250 }),
  mixHist: new LinePlot("p0-mix-hist", { height: 230 }),
  mixSurv: new LinePlot("p0-mix-surv", { height: 230 }),
  mixGpd: new LinePlot("p0-mix-gpd", { height: 220 }),
  decPi: new LinePlot("p0-dec-pi", { height: 230 }),
  decMax: new LinePlot("p0-dec-max", { height: 230 }),
  decLevel: new LinePlot("p0-dec-level", { height: 230 }),
};
const getIntro = memo((o) => noiseVsExtreme(o));
let s0Repeat = null;
const verdict = (e) => (e.extreme ? L("EVT extreme", "экстремум EVT") : L("noise anomaly", "аномалия шума"));
const dotColor = (e) => (e.extreme ? "--critical" : "--series-2");
renderers.s0 = () => {
  const o = state.intro, d = getIntro(o), { m, sigma, k } = o;
  const ex = d.exceed, extremes = ex.filter((e) => e.extreme), test = ex.filter((e) => !e.inBaseline);
  const qx = d.qEvt;

  const tiles = $("s0-tiles");
  tiles.replaceChildren(
    tile(L(`Outside m ± ${fmt(k, 1)}σ`, `За m ± ${fmt(k, 1)}σ`), String(ex.length),
      L(`expected n·α = ${fmt(d.expectedOutside, 1)} ± ${fmt(d.sdOutside, 1)}`, `ожидается n·α = ${fmt(d.expectedOutside, 1)} ± ${fmt(d.sdOutside, 1)}`)),
    tile("α(k) = P(|Z| > k)", fmt(d.alpha, 4), L(`ARL₀ = 1/α = ${fmt(d.arl0Band, 0)} samples`, `ARL₀ = 1/α = ${fmt(d.arl0Band, 0)} отсчётов`)),
    tile(L("GPD of the baseline", "GPD фона"), d.fitted ? `ξ̂ = ${fmt(d.fit.shape, 3)}` : "—",
      !d.fitted ? L(`only ${d.excessCount} excesses: no fit; ξ = 0, σ̂ = 1 assumed`, `превышений всего ${d.excessCount}: подгонки нет; принято ξ = 0, σ̂ = 1`) : L(`σ̂ = ${fmt(d.fit.scale, 3)}, u = ${fmt(d.u, 2)}, ${d.excessCount} excesses`, `σ̂ = ${fmt(d.fit.scale, 3)}, u = ${fmt(d.u, 2)}, превышений: ${d.excessCount}`)),
    tile(L("EVT level q_EVT (in σ)", "Уровень EVT q_EVT (в σ)"), fmt(qx, 2),
      L(`p = (1 − a)^(1/N) = ${fmt(d.p, 6)}, N = ${d.N}`, `p = (1 − a)^(1/N) = ${fmt(d.p, 6)}, N = ${d.N}`)),
    tile(L("EVT extremes in the test part", "Экстремумы EVT в тесте"), String(extremes.filter((e) => !e.inBaseline).length),
      L(`of ${test.length} anomalies after the baseline`, `из ${test.length} аномалий после фона`), extremes.some((e) => !e.inBaseline) ? (o.event ? "ok" : "bad") : (o.event ? "bad" : "ok")),
  );

  // Series with the bands.
  const upper = (c) => m + c * sigma, lower = (c) => m - c * sigma;
  const points = ex.map((e) => ({ x: e.t, y: e.x, color: dotColor(e), r: e.extreme ? 4 : 3.5 }));
  const bands = [{ x0: 0, x1: d.B, color: "--band-neutral" }];
  if (d.onset != null) bands.push({ x0: d.onset, x1: d.onset + d.duration, color: "--band" });
  p0.series.update({
    n: d.n, series: [{ y: d.x, color: "--series-1", width: 1 }], points, bands,
    hlines: [
      { y: m, color: "--axis" },
      { y: upper(k), color: "--ink-2", dash: [5, 4], label: `m + ${fmt(k, 1)}σ` },
      { y: lower(k), color: "--ink-2", dash: [5, 4], label: `m − ${fmt(k, 1)}σ`, below: true },
      { y: upper(qx), color: "--critical", label: `m + q_EVT·σ` },
      { y: lower(qx), color: "--critical", label: `m − q_EVT·σ`, below: true },
    ],
    vlines: [{ x: d.B, color: "--muted", dash: [3, 3], label: `B = ${d.B}` }],
    xLabel: L("sample t", "отсчёт t"),
    tooltip: (i) => {
      const z = d.z[i], out = z > k;
      return {
        title: `t = ${i}${i < d.B ? L(" · baseline", " · фон") : ""}`,
        rows: [
          { value: fmt(d.x[i], 3), label: "x", color: "--series-1" },
          { value: fmt(z, 2), label: "|z| = |x − m|/σ" },
          { value: out ? (z > qx ? L("EVT extreme", "экстремум EVT") : L("anomaly", "аномалия")) : L("inside the band", "внутри полосы"), label: "" },
        ],
      };
    },
  });
  const share = (ex.length / d.n) * 100;
  $("s0-series-text").textContent = L(
    `${ex.length} of ${d.n} values (${fmt(share, 2)} %) lie outside m ± ${fmt(k, 1)}σ; a Gaussian predicts ${fmt(d.alpha * 100, 2)} %. ` +
      `${extremes.length ? `${extremes.length} of them are above the EVT level ${fmt(qx, 2)}σ.` : `None of them reaches the EVT level ${fmt(qx, 2)}σ: they are all anomalies of the noise.`}`,
    `${ex.length} из ${d.n} значений (${fmt(share, 2)} %) лежат за m ± ${fmt(k, 1)}σ; гауссов закон предсказывает ${fmt(d.alpha * 100, 2)} %. ` +
      `${extremes.length ? `${extremes.length} из них выше уровня EVT ${fmt(qx, 2)}σ.` : `Ни одно не достигает уровня EVT ${fmt(qx, 2)}σ: все они — аномалии шума.`}`,
  );

  // Collected exceedances.
  const zmax = Math.max(qx, k, ...ex.map((e) => e.z));
  const exTip = (i) => {
    const e = ex[i];
    if (!e) return null;
    return {
      title: `t = ${e.t}${e.inBaseline ? L(" · baseline", " · фон") : ""}${e.fromEvent ? L(" · burst", " · всплеск") : ""}`,
      rows: [
        { value: fmt(e.z, 2), label: "|z|", color: dotColor(e) },
        { value: fmt(e.tailNormal, 3), label: L("Gaussian P(|Z| > z)", "гаусс P(|Z| > z)") },
        { value: fmt(e.tailGpd, 3), label: L("GPD P̂(z)", "GPD P̂(z)") },
        { value: fmt(e.pi, 3), label: L("π: noise reaches it in N", "π: шум достигнет за N") },
        { value: verdict(e), label: "" },
      ],
    };
  };
  p0.collected.update({
    n: Math.max(1, ex.length), series: [], xDomain: [-0.5, Math.max(ex.length - 0.5, 0.5)], yDomain: [k - 0.15, zmax + 0.35],
    points: ex.map((e, i) => ({ x: i, y: e.z, color: dotColor(e), r: 4.5 })),
    hlines: [
      { y: k, color: "--ink-2", dash: [5, 4], label: `k = ${fmt(k, 1)}`, side: "left" },
      { y: k + 1 / k, color: "--muted", dash: [2, 3], label: L(`k + 1/k: mean noise overshoot`, `k + 1/k: среднее превышение шума`), side: "left" },
      { y: qx, color: "--critical", label: `q_EVT = ${fmt(qx, 2)}` },
    ],
    xFormat: (v) => (Number.isInteger(v) && ex[v] ? `t=${ex[v].t}` : ""),
    tooltip: exTip,
  });
  const meanOver = ex.length ? ex.reduce((s, e) => s + e.z - k, 0) / ex.length : NaN;
  $("s0-collected-stat").textContent = L(
    `mean overshoot ${fmt(meanOver, 2)}σ (Gaussian ≈ ${fmt(1 / k, 2)}σ)`,
    `среднее превышение ${fmt(meanOver, 2)}σ (гаусс ≈ ${fmt(1 / k, 2)}σ)`,
  );
  // A long record with a narrow band has thousands of exceedances; list the largest ones.
  const shown = ex.length > 300 ? ex.slice().sort((p, q) => q.z - p.z).slice(0, 300).sort((p, q) => p.t - q.t) : ex;
  table("s0-table",
    ["t", "x", "|z|", L("part", "часть"), L("Gaussian tail", "гаусс. хвост"), "P̂(z)", "N·P̂", "π", L("verdict", "вердикт")],
    shown.map((e) => [String(e.t), fmt(e.x, 3), fmt(e.z, 2), e.inBaseline ? L("baseline", "фон") : L("test", "тест"),
      fmt(e.tailNormal, 3), fmt(e.tailGpd, 3), fmt(e.expected, 2), fmt(e.pi, 3), { text: verdict(e), cls: e.extreme ? "best" : "" }]),
    (r) => shown[r].extreme);
  $("s0-table-note").textContent = ex.length > shown.length
    ? L(`The ${shown.length} largest of ${ex.length} values are listed.`, `Показаны ${shown.length} наибольших из ${ex.length} значений.`) : "";

  // Tail on a log scale.
  const zTop = zmax + 0.5, G = 160, grid = Array.from({ length: G }, (_, i) => d.u + ((zTop - d.u) * i) / (G - 1));
  const floor = Math.min(1e-7, (1 - d.p) / 10);
  const gpdLine = grid.map((z) => { const v = gpdTail(z, d.u, o.q, d.fit.shape, d.fit.scale); return v > 0 ? v : NaN; });
  const gaussLine = grid.map((z) => twoSidedTail(z));
  const clampY = (v) => Math.max(floor, v || floor);
  p0.tail.update({
    n: G, x: (i) => grid[i], logY: true, yDomain: [floor, 1 - o.q],
    series: [{ y: gpdLine, color: "--series-1", width: 2 }, { y: gaussLine, color: "--ink-2", width: 1.25, dash: [5, 4] }],
    points: [
      ...d.survival.filter((_, i) => i % Math.max(1, Math.floor(d.survival.length / 80)) === 0).map((s) => ({ x: s.z, y: s.s, color: "--muted", r: 2.5 })),
      ...test.map((e) => ({ x: e.z, y: clampY(e.tailGpd), color: dotColor(e), r: 4 })),
    ],
    hlines: [{ y: 1 - d.p, color: "--critical", dash: [4, 3], label: `1 − p ≈ a/N = ${fmt(1 - d.p, 2)}` }],
    vlines: [{ x: k, color: "--ink-2", dash: [5, 4], label: `k` }, { x: qx, color: "--critical", label: "q_EVT", row: 1 }],
    xLabel: "z", xFormat: (v) => fmt(v, 1),
    tooltip: (i) => ({ title: `z = ${fmt(grid[i], 2)}`, rows: [
      { value: fmt(gpdLine[i], 3), label: "GPD P̂", color: "--series-1" },
      { value: fmt(gaussLine[i], 3), label: L("Gaussian", "гаусс"), color: "--ink-2" },
      { value: fmt(Number.isFinite(gpdLine[i]) ? 1 / gpdLine[i] : Infinity, 0), label: L("return period, samples", "период повторяемости, отсчётов") },
    ] }),
  });
  const trueQ = (() => { let lo = 0, hi = 12; for (let i = 0; i < 60; i++) { const mid = (lo + hi) / 2; if (twoSidedTail(mid) > 1 - d.p) lo = mid; else hi = mid; } return lo; })();
  $("s0-tail-text").textContent = L(
    `Below the red dashed line a value is rarer than a/N per sample: noise reaches it in the test part with probability < a. ` +
      `With the exact Gaussian tail q_EVT would be ${fmt(trueQ, 2)}σ; the fitted GPD gives ${fmt(qx, 2)}σ${!d.fitted ? " (nothing was fitted: too few excesses; raise n or lower q)" : d.fit.shape < -0.02 ? " (ξ̂ < 0 bends the tail down too early)" : ""}.`,
    `Ниже красной пунктирной линии значение реже, чем a/N на отсчёт: шум достигает его в тестовой части с вероятностью < a. ` +
      `По точному гауссову хвосту q_EVT был бы ${fmt(trueQ, 2)}σ; подогнанная GPD даёт ${fmt(qx, 2)}σ${!d.fitted ? " (подгонки не было: слишком мало превышений; увеличьте n или уменьшите q)" : d.fit.shape < -0.02 ? " (ξ̂ < 0 слишком рано загибает хвост вниз)" : ""}.`,
  );

  // ARL₀ table of the kσ rule.
  const ks = [...new Set([2, 2.5, 3, 3.5, 4, +k.toFixed(1)])].sort((a, b) => a - b);
  table("s0-arl", ["k", "α(k)", "r = 1", "r = 2", "r = 3"],
    ks.map((kk) => { const al = twoSidedTail(kk); return [fmt(kk, 1), fmt(al, 4), ...[1, 2, 3].map((r) => fmt(muR(al, r), 0))]; }),
    (r) => Math.abs(ks[r] - k) < 1e-9);

  renderGpd(d);
  renderGpdReading(d);
  renderMix();
  renderDecisionTrace(d);
  renderDecision(d);
  $("s0-repeat-stat").textContent = s0Repeat
    ? L(
      `${s0Repeat.draws} records: ±${fmt(k, 1)}σ crossed ${fmt(s0Repeat.band, 1)} times per record; a false EVT extreme in ${pct(s0Repeat.falseRate)} of event-free records (nominal ${pct(o.a)})` +
        (s0Repeat.hitRate != null ? `; the burst called extreme in ${pct(s0Repeat.hitRate)}.` : "."),
      `${s0Repeat.draws} записей: ±${fmt(k, 1)}σ пересечена ${fmt(s0Repeat.band, 1)} раз на запись; ложный экстремум EVT в ${pct(s0Repeat.falseRate)} записей без события (номинально ${pct(o.a)})` +
        (s0Repeat.hitRate != null ? `; всплеск назван экстремумом в ${pct(s0Repeat.hitRate)}.` : "."),
    )
    : L("Checks the level a: how often pure noise produces a false EVT extreme.", "Проверяет уровень a: как часто чистый шум даёт ложный экстремум EVT.");
};
/** A small probability as "1 in N", which is easier to compare than 10^-k. */
const oneIn = (P) => (!(P > 0) ? L("never", "никогда") : P > 0.5 ? `${fmt(100 * P, 0)} %` : L(`1 in ${fmtN(1 / P)}`, `1 из ${fmtN(1 / P)}`));

// How to read the GPD: the same excess, in units of σ̃, under different shapes; and how well ξ̂ is known.
function renderGpdReading(d) {
  const steps = [1, 2, 3, 5, 10], { shape, scale } = d.fit, m = d.excessCount;
  const rows = [
    { name: "ξ = −0.2", xi: -0.2 }, { name: "ξ = 0", xi: 0 }, { name: "ξ = 0.3", xi: 0.3 },
    { name: L(`your ξ = ${fmt(state.gpd.xi, 2)}`, `ваша ξ = ${fmt(state.gpd.xi, 2)}`), xi: state.gpd.xi },
    ...(d.fitted && shape > -0.5 ? [{ name: L(`this record, ξ̂ = ${fmt(shape, 3)}`, `эта запись, ξ̂ = ${fmt(shape, 3)}`), xi: shape, own: true }] : []),
  ];
  table("s0-gpd-read",
    [L("shape", "форма"), ...steps.map((s) => `y = ${s}σ̃`), L("mean excess", "среднее превышение"), L("endpoint", "конечная точка")],
    rows.map(({ name, xi }) => [name, ...steps.map((s) => oneIn(gpdSurvival(s, xi, 1))), `${fmt(1 / (1 - xi), 2)}σ̃`, xi < -1e-9 ? `${fmt(-1 / xi, 1)}σ̃` : "∞"]),
    (r) => !!rows[r].own);
  const se = (1 + shape) / Math.sqrt(Math.max(1, m));
  // The usual standard error of the MLE holds only for ξ > −1/2.
  const regular = d.fitted && shape > -0.5;
  $("s0-gpd-read-text").textContent = !d.fitted
    ? L(`This record: n = ${d.n} leaves a baseline of ${d.B} samples and only ${m} excesses over u = ${fmt(d.u, 2)}. Two parameters cannot be estimated from that, so nothing is fitted. Raise n.`,
      `Эта запись: при n = ${d.n} в фоне ${d.B} отсчётов и всего ${m} превышений над u = ${fmt(d.u, 2)}. Два параметра по ним не оценить, поэтому подгонки нет. Увеличьте n.`)
    : L(`This record: n = ${d.n}, baseline B = ${d.B}, m = ${m} excesses over u = ${fmt(d.u, 2)}; ξ = ${fmt(shape, 3)}, σ̂ = ${fmt(scale, 3)}. ` +
        (state.intro.tail === "gumbel" ? `The shape is fixed at 0, so only σ̂ (the mean excess) is estimated. `
          : regular ? `The standard error of ξ̂ is about (1 + ξ̂)/√m = ${fmt(se, 3)}. ` : `A fit with ξ̂ ≤ −0.5 from so few points is not reliable: the likelihood puts the endpoint near the largest excess. `) +
        `Move “Length n”: about ${fmt(100 * (1 - state.intro.q), 0)} % of the baseline feeds the fit, so 100 times more data makes ξ̂ about 10 times more precise.`,
      `Эта запись: n = ${d.n}, фон B = ${d.B}, m = ${m} превышений над u = ${fmt(d.u, 2)}; ξ = ${fmt(shape, 3)}, σ̂ = ${fmt(scale, 3)}. ` +
        (state.intro.tail === "gumbel" ? `Форма зафиксирована на 0, оценивается только σ̂ (среднее превышение). `
          : regular ? `Стандартная ошибка ξ̂ — около (1 + ξ̂)/√m = ${fmt(se, 3)}. ` : `Подгонка с ξ̂ ≤ −0.5 по такому числу точек ненадёжна: правдоподобие ставит конечную точку рядом с наибольшим превышением. `) +
        `Подвигайте «Длина n»: в подгонку идёт около ${fmt(100 * (1 - state.intro.q), 0)} % фона, поэтому в 100 раз больше данных даёт примерно в 10 раз более точную ξ̂.`);
}

// The decision written out for two values: A, the largest noise value of the test part; B, the burst (or one of its size).
function renderDecisionTrace(d) {
  const o = state.intro, { a, k } = o;
  let zA = 0, tA = null, zB = 0, tB = null;
  for (let t = d.B; t < d.n; t++) {
    if (d.burst[t] > 0) { if (d.z[t] > zB) { zB = d.z[t]; tB = t; } } else if (d.z[t] > zA) { zA = d.z[t]; tA = t; }
  }
  if (tB === null) zB = o.amp;
  const A = decisionTrace(d, zA, o), B = decisionTrace(d, zB, o);
  const name = (v) => ({ extreme: L("EVT extreme", "экстремум EVT"), anomaly: L("noise anomaly", "аномалия шума"), bulk: L("inside the band", "внутри полосы") })[v];
  const row = (step, ask, f) => [step, { text: ask, cls: "ask" }, f(A), f(B)];
  const verdictCell = (r) => ({ text: name(r.verdict), cls: "best" });
  table("s0-trace", [L("step", "шаг"), L("question it answers", "на какой вопрос отвечает"),
    L(`A: largest noise value, t = ${tA}`, `A: наибольшее значение шума, t = ${tA}`),
    tB === null ? L(`B: hypothetical value of ${fmt(zB, 1)}σ`, `B: гипотетическое значение ${fmt(zB, 1)}σ`) : L(`B: peak of the burst, t = ${tB}`, `B: пик всплеска, t = ${tB}`)], [
    row("z = |x − m|/σ", L("How far from the mean, in σ?", "Как далеко от среднего, в σ?"), (r) => fmt(r.z, 2)),
    row(`z > k = ${fmt(k, 1)}`, L("Outside the band? This makes it an anomaly, nothing more.", "За полосой? Это делает его аномалией, и только."), (r) => (r.z > k ? L("yes", "да") : L("no", "нет"))),
    row(`y = z − u, u = ${fmt(d.u, 2)}`, L("How far past the tail threshold?", "Как далеко за порогом хвоста?"), (r) => (r.y === null ? L("not in the tail", "не в хвосте") : fmt(r.y, 2))),
    row("S(y) = (1 + ξ̂y/σ̂)^(−1/ξ̂)", L("Of background values that pass u, what share goes this far?", "Какая доля значений фона, прошедших u, заходит так далеко?"), (r) => (r.beyond === null ? "—" : fmt(r.beyond, 4))),
    row("P̂ = (1 − q)·S(y)", L("How often does one background sample reach z?", "Как часто один отсчёт фона достигает z?"), (r) => oneIn(r.tail)),
    row(`N·P̂, N = ${d.N}`, L("How many such values should the test part contain?", "Сколько таких значений ожидается в тестовой части?"), (r) => fmt(r.expected, 3)),
    row("π = 1 − (1 − P̂)^N", L("How likely is at least one, from background alone?", "Насколько вероятно хотя бы одно от одного фона?"), (r) => fmt(r.pi, 3)),
    row(L(`π against a = ${fmt(a, 2)}`, `π против a = ${fmt(a, 2)}`), L("Can the background explain it?", "Может ли фон его объяснить?"), verdictCell),
    row(L("check: π, exact Gaussian", "проверка: π, точный гаусс"), L("Known only here, because we made the noise ourselves.", "Известно только здесь: шум мы создали сами."), (r) => fmt(r.piNormal, 3)),
  ], (r) => r === 7);

  const why = (r, en, ru) => (r.verdict === "extreme"
    ? L(`${en}: ${fmt(r.z, 2)}σ is above q_EVT = ${fmt(d.qEvt, 2)}σ. ${r.pi > 0 ? `Background alone would reach it in a test part of ${d.N} samples with probability ${fmt(r.pi, 3)}, less than a = ${fmt(a, 2)}` : `The fitted background tail ends before it (π = 0 < a = ${fmt(a, 2)})`}, so it is called an extreme.`,
      `${ru}: ${fmt(r.z, 2)}σ выше q_EVT = ${fmt(d.qEvt, 2)}σ. ${r.pi > 0 ? `Один фон достиг бы его в тестовой части из ${d.N} отсчётов с вероятностью ${fmt(r.pi, 3)}, меньше a = ${fmt(a, 2)}` : `Подогнанный хвост фона кончается раньше (π = 0 < a = ${fmt(a, 2)})`}, поэтому оно названо экстремумом.`)
    : L(`${en}: ${fmt(r.z, 2)}σ is ${r.verdict === "anomaly" ? `outside ±${fmt(k, 1)}σ but` : `inside ±${fmt(k, 1)}σ and`} below q_EVT = ${fmt(d.qEvt, 2)}σ. Background alone reaches it with probability ${fmt(r.pi, 2)}, not less than a = ${fmt(a, 2)}, so no event is needed to explain it.`,
      `${ru}: ${fmt(r.z, 2)}σ ${r.verdict === "anomaly" ? `за ±${fmt(k, 1)}σ, но` : `внутри ±${fmt(k, 1)}σ и`} ниже q_EVT = ${fmt(d.qEvt, 2)}σ. Один фон достигает его с вероятностью ${fmt(r.pi, 2)}, не меньше a = ${fmt(a, 2)}, поэтому для объяснения событие не нужно.`));
  const notes = [why(A, "A", "A"), why(B, "B", "B")];
  if (A.verdict === "extreme") notes.push(L("A is pure noise, so this is a false extreme: the fitted tail is too short here.", "A — чистый шум, то есть это ложный экстремум: подогнанный хвост здесь слишком короткий."));
  if (tB !== null && B.verdict !== "extreme") notes.push(L("B is a real event, so this is a miss: the burst is no larger than what noise can make.", "B — реальное событие, то есть это пропуск: всплеск не больше того, что может дать шум."));
  if (B.beyond === 0 || A.beyond === 0) notes.push(L("“Never” comes from ξ̂ < 0: the fitted tail ends before this value. It is a property of the fit, not proof that noise cannot get there.", "«Никогда» следует из ξ̂ < 0: подогнанный хвост кончается раньше этого значения. Это свойство подгонки, а не доказательство, что шум туда не доходит."));
  if (!d.fitted) notes.push(L(`Only ${d.excessCount} excesses: nothing was fitted, ξ = 0 and σ̂ = 1 are assumed, so treat both verdicts with caution.`, `Превышений всего ${d.excessCount}: подгонки не было, приняты ξ = 0 и σ̂ = 1, поэтому к обоим вердиктам относитесь осторожно.`));
  $("s0-trace-text").replaceChildren(...notes.map((t) => el("p", "hint", t)));
}
// Decision explorer: one candidate |z| against the largest value of N background samples.
const DEC_MODELS = ["gauss", "fit", "gumbel", "heavy"];
const DEC_COLOR = { gauss: "--ink", fit: "--series-1", gumbel: "--series-3", heavy: "--series-7" };
const decName = (m) => ({ gauss: L("Gaussian", "гаусс"), fit: "GPD ξ̂", gumbel: "GPD ξ = 0", heavy: L("heavy", "тяжёлый") })[m];
/** Two-sided background tail P(|Z| > z) for each model; below the threshold the GPD models use the Gaussian. */
function decTail(model, d, q, xi) {
  if (model === "fit") return (z) => (z <= d.u ? twoSidedTail(z) : gpdTail(z, d.u, q, d.fit.shape, d.fit.scale));
  if (model === "gumbel") return (z) => (z <= d.u ? twoSidedTail(z) : gpdTail(z, d.u, q, 0, d.meanExcess));
  if (model === "heavy") { const t2 = twoSidedTail(2), s2 = reciprocalHazard(2); return (z) => (z < 2 ? twoSidedTail(z) : t2 * gpdSurvival(z - 2, xi, s2)); }
  return twoSidedTail;
}
const decPi = reachProbability;
/** z*(N): P(z*) = 1 − (1 − a)^(1/N). */
function decLevel(tail, N, a) {
  const target = -Math.expm1(Math.log1p(-a) / N);
  let lo = 0, hi = 1e7;
  for (let i = 0; i < 120; i++) { const mid = (lo + hi) / 2; if (tail(mid) > target) lo = mid; else hi = mid; }
  return (lo + hi) / 2;
}
/** Largest N for which z is still an extreme: (1 − P)^N ≥ 1 − a. */
const decMaxN = (P, a) => (P <= 0 ? Infinity : Math.log1p(-a) / Math.log1p(-P));
const fmtN = (N) => (!Number.isFinite(N) ? "∞" : N >= 1e5 ? N.toExponential(1) : String(Math.round(N)));

function renderDecision(d) {
  const o = state.dec, q = state.intro.q, N = Math.round(10 ** o.logN), a = o.a, z0 = o.z;
  const tails = Object.fromEntries(DEC_MODELS.map((m) => [m, decTail(m, d, q, o.xi)]));
  const tail = tails[o.model];
  const P = tail(z0), pi = decPi(P, N), zs = decLevel(tail, N, a), nMax = decMaxN(P, a);
  const extreme = pi < a;

  $("s0-dec-tiles").replaceChildren(
    tile(L("Tail probability P(|Z| > z)", "Хвостовая вероятность P(|Z| > z)"), fmt(P, 3), decName(o.model)),
    tile(L("Return period 1/P", "Период повторяемости 1/P"), fmtN(1 / P), L("samples per such value", "отсчётов на одно такое значение")),
    tile(L("Expected count N·P", "Ожидаемое число N·P"), fmt(N * P, 3), L(`in N = ${fmtN(N)}`, `за N = ${fmtN(N)}`)),
    tile("π(z)", fmt(pi, 3), L(`vs a = ${fmt(a, 3)}`, `против a = ${fmt(a, 3)}`), extreme ? "bad" : "ok"),
    tile(L("Extreme level z*(N)", "Уровень экстремума z*(N)"), fmt(zs, 2), L(`3σ crossings expected: ${fmt(N * twoSidedTail(3), 2)}`, `ожидается пересечений 3σ: ${fmt(N * twoSidedTail(3), 2)}`)),
    tile(L("Still extreme up to N", "Экстремум до N"), fmtN(nMax), L("longer records make it ordinary", "в более длинной записи оно обычное")),
  );
  const v = $("s0-dec-verdict");
  v.className = `dec-verdict${extreme ? " extreme" : ""}`;
  v.textContent = extreme
    ? L(`|z| = ${fmt(z0, 2)} in a record of ${fmtN(N)}: EXTREME VALUE. Pure background would reach it with probability π = ${fmt(pi, 3)} < a = ${fmt(a, 3)}; it lies above z* = ${fmt(zs, 2)}.`,
      `|z| = ${fmt(z0, 2)} в записи длины ${fmtN(N)}: ЭКСТРЕМАЛЬНОЕ ЗНАЧЕНИЕ. Чистый фон достиг бы его с вероятностью π = ${fmt(pi, 3)} < a = ${fmt(a, 3)}; оно выше z* = ${fmt(zs, 2)}.`)
    : L(`|z| = ${fmt(z0, 2)} in a record of ${fmtN(N)}: ANOMALY OF THE NOISE${z0 > 3 ? " (it does cross 3σ)" : ""}. The background reaches it with probability π = ${fmt(pi, 3)} ≥ a = ${fmt(a, 3)}; an extreme would need |z| > ${fmt(zs, 2)}.`,
      `|z| = ${fmt(z0, 2)} в записи длины ${fmtN(N)}: АНОМАЛИЯ ШУМА${z0 > 3 ? " (хотя 3σ пересечена)" : ""}. Фон достигает его с вероятностью π = ${fmt(pi, 3)} ≥ a = ${fmt(a, 3)}; для экстремума нужно |z| > ${fmt(zs, 2)}.`);

  // Faint comparison curves: { tail, N, a, color, label }.
  const LENGTHS = [1e2, 1e3, 1e4, 1e5, 1e6], LEVELS = [0.01, 0.05, 0.2];
  const faint = o.compare === "lengths" ? LENGTHS.map((n) => ({ tail, N: n, a, color: DEC_COLOR[o.model], label: `N = 10${["²", "³", "⁴", "⁵", "⁶"][LENGTHS.indexOf(n)]}` }))
    : o.compare === "models" ? DEC_MODELS.filter((m) => m !== o.model).map((m) => ({ tail: tails[m], N, a, color: DEC_COLOR[m], label: decName(m) }))
      : LEVELS.map((lv) => ({ tail, N, a: lv, color: DEC_COLOR[o.model], label: `a = ${lv}` }));

  // ① π(z)
  const zHi = Math.min(60, Math.max(9, z0 + 1.5, decLevel(tail, N, Math.min(a, 0.01)) * 1.15));
  const G = 500, gz = Array.from({ length: G }, (_, i) => 1 + ((zHi - 1) * i) / (G - 1));
  const piOf = (c) => gz.map((z) => decPi(c.tail(z), c.N));
  const mainPi = piOf({ tail, N });
  p0.decPi.update({
    n: G, x: (i) => gz[i], yDomain: [0, 1.02],
    bands: [{ x0: zs, x1: zHi, color: "--band-critical" }],
    series: [...faint.map((c) => ({ y: piOf(c), color: c.color, width: 1, alpha: 0.4, noDot: true })), { y: mainPi, color: DEC_COLOR[o.model], width: 2.5 }],
    hlines: [...(o.compare === "levels" ? LEVELS.map((lv) => ({ y: lv, color: "--muted", dash: [2, 3] })) : []), { y: a, color: "--critical", dash: [5, 4], label: `a = ${fmt(a, 3)}`, side: "left" }],
    vlines: [{ x: 3, color: "--ink-2", dash: [4, 3], label: "3σ" }, { x: zs, color: "--critical", label: `z* = ${fmt(zs, 2)}`, row: 1 }, { x: z0, color: "--series-2", label: L("candidate", "кандидат"), row: 2 }],
    points: [{ x: z0, y: pi, color: extreme ? "--critical" : "--series-2", r: 5 }],
    xLabel: "|z|", xFormat: (x) => fmt(x, 1),
    tooltip: (i) => ({ title: `|z| = ${fmt(gz[i], 2)}`, rows: [
      { value: fmt(mainPi[i], 3), label: `π, ${decName(o.model)}, N = ${fmtN(N)}`, color: DEC_COLOR[o.model] },
      ...faint.map((c) => ({ value: fmt(decPi(c.tail(gz[i]), c.N), 3), label: c.label, color: c.color })),
      { value: mainPi[i] < a ? L("extreme", "экстремум") : L("anomaly / bulk", "аномалия / масса"), label: "" },
    ] }),
  });

  // ② max-of-N density: d/dz (1 − P(z))^N
  const cdfMax = (c) => gz.map((z) => Math.exp(c.N * Math.log1p(-Math.min(c.tail(z), 1 - 1e-15))));
  const dens = (c) => { const F = cdfMax(c); return F.map((_, i) => (i === 0 ? 0 : (F[i] - F[i - 1]) / (gz[i] - gz[i - 1]))); };
  const mainD = dens({ tail, N });
  const faintD = o.compare === "levels" ? [] : faint.map(dens);
  const shade = [];
  for (let i = 1; i < G; i++) if (gz[i] >= z0) shade.push({ x0: gz[i - 1], x1: gz[i], y0: 0, y1: mainD[i], color: extreme ? "--band-critical" : "--band" });
  const dTop = Math.max(...mainD) * 1.15 || 1;
  p0.decMax.update({
    n: G, x: (i) => gz[i], yDomain: [0, dTop],
    bands: shade,
    series: [...faintD.map((y, j) => ({ y, color: faint[j].color, width: 1, alpha: 0.4, noDot: true })), { y: mainD, color: DEC_COLOR[o.model], width: 2.5 }],
    vlines: [{ x: z0, color: "--series-2", label: L(`candidate · π = ${fmt(pi, 3)}`, `кандидат · π = ${fmt(pi, 3)}`) }, { x: zs, color: "--critical", label: "z*", row: 1 },
      ...(o.compare === "levels" ? LEVELS.map((lv) => ({ x: decLevel(tail, N, lv), color: "--muted", dash: [2, 3] })) : [])],
    xLabel: L("largest |z| of N noise samples", "наибольшее |z| из N отсчётов шума"), xFormat: (x) => fmt(x, 1),
    tooltip: (i) => ({ title: `|z| = ${fmt(gz[i], 2)}`, rows: [
      { value: fmt(mainD[i], 3), label: L("density of the maximum", "плотность максимума"), color: DEC_COLOR[o.model] },
      { value: fmt(decPi(tail(gz[i]), N), 3), label: L("P(max > z) = π", "P(max > z) = π") },
    ] }),
  });

  // ③ z*(N) over N
  const NG = 120, ns = Array.from({ length: NG }, (_, i) => 10 ** (1 + (6 * i) / (NG - 1)));
  const lvl = (c) => ns.map((n) => decLevel(c.tail, n, c.a));
  const mainL = lvl({ tail, a });
  const faintL = o.compare === "lengths" ? [] : faint.map(lvl);
  const lTop = Math.max(z0, ...mainL, ...faintL.flat()) * 1.08;
  p0.decLevel.update({
    n: NG, x: (i) => ns[i], logX: true, yDomain: [0, lTop],
    bands: Number.isFinite(nMax) && nMax > 10 ? [{ x0: 10, x1: Math.min(nMax, 1e7), y0: 0, y1: lTop, color: "--band-critical" }] : nMax >= 1e7 ? [{ x0: 10, x1: 1e7, color: "--band-critical" }] : [],
    series: [...faintL.map((y, j) => ({ y, color: faint[j].color, width: 1, alpha: 0.45, noDot: true })), { y: mainL, color: DEC_COLOR[o.model], width: 2.5 }],
    hlines: [{ y: 3, color: "--ink-2", dash: [5, 4], label: L("3σ rule: the same for every N", "правило 3σ: одно для любого N"), side: "left" },
      { y: z0, color: "--series-2", label: L(`candidate ${fmt(z0, 2)}`, `кандидат ${fmt(z0, 2)}`) }],
    vlines: [{ x: N, color: "--ink", dash: [3, 3], label: `N = ${fmtN(N)}` }],
    xLabel: "N",
    tooltip: (i) => ({ title: `N = ${fmtN(ns[i])}`, rows: [
      { value: fmt(mainL[i], 2), label: `z*, ${decName(o.model)}`, color: DEC_COLOR[o.model] },
      ...faintL.map((y, j) => ({ value: fmt(y[i], 2), label: faint[j].label, color: faint[j].color })),
      { value: fmt(ns[i] * twoSidedTail(3), 2), label: L("3σ crossings by pure noise", "пересечений 3σ чистым шумом") },
    ] }),
  });
  $("s0-dec-level-text").textContent = L(
    `Red zone: record lengths for which |z| = ${fmt(z0, 2)} is an extreme (N ≤ ${fmtN(nMax)}). z*(N) grows roughly like √(2 ln N) for a Gaussian and like N^ξ for a heavy tail, ` +
      `while the 3σ line stays flat — so a long record always has 3σ crossings that are not extremes.`,
    `Красная зона: длины записи, при которых |z| = ${fmt(z0, 2)} — экстремум (N ≤ ${fmtN(nMax)}). z*(N) растёт примерно как √(2 ln N) для гаусса и как N^ξ для тяжёлого хвоста, ` +
      `а линия 3σ остаётся плоской — поэтому в длинной записи всегда есть пересечения 3σ, которые не экстремумы.`,
  );

  const rowsN = [...new Set([1e2, 1e3, 1e4, 1e5, 1e6, 1e7, N])].sort((x, y) => x - y);
  table("s0-dec-table", ["N", ...DEC_MODELS.map(decName), L("3σ crossings", "пересеч. 3σ")],
    rowsN.map((n) => [fmtN(n), ...DEC_MODELS.map((m) => ({ text: fmt(decLevel(tails[m], n, a), 2), cls: m === o.model ? "best" : "" })), fmt(n * twoSidedTail(3), 1)]),
    (r) => rowsN[r] === N);
}
// Bulk / anomaly / extreme on a record of Gaussian noise plus Pareto shocks.
const getMix = memo((o) => bulkAnomalyExtreme(o));
const MIX_COLOR = ["--series-1", "--series-2", "--critical"];
const mixName = (c) => [L("bulk", "основная масса"), L("anomaly", "аномалия"), L("extreme (EVT)", "экстремум (EVT)")][c];
function renderMix() {
  const { m, sigma, k, a } = state.intro;
  const d = getMix({ ...state.mix, m, sigma, k, a });
  const { n, z, cls, zStar } = d;
  const fit = d.extremeFit, th = d.theoryExtreme;

  $("s0-mix-tiles").replaceChildren(
    tile(L("Robust background", "Робастный фон"), `m̂ = ${fmt(d.mHat * 1, 2)}, σ̂ = ${fmt(d.sHat, 2)}`, L(`true m = ${fmt(m, 2)}, σ = ${fmt(sigma, 2)}`, `истинные m = ${fmt(m, 2)}, σ = ${fmt(sigma, 2)}`)),
    tile(L("Extreme level z*", "Уровень экстремума z*"), fmt(zStar, 2), L(`noise of length ${n} passes it with prob. a = ${fmt(a, 2)}`, `шум длины ${n} проходит его с вер. a = ${fmt(a, 2)}`)),
    tile(L("Anomalies", "Аномалии"), String(d.counts[1]), L(`pure noise would give ${fmt(d.expectedAnomalies, 1)}`, `чистый шум дал бы ${fmt(d.expectedAnomalies, 1)}`)),
    tile(L("Extremes", "Экстремумы"), String(d.counts[2]), L(`pure noise would give ${fmt(d.expectedNoiseExtremes, 2)}`, `чистый шум дал бы ${fmt(d.expectedNoiseExtremes, 2)}`)),
    tile(L("GPD of the extremes", "GPD экстремумов"), fit ? `ξ̂ = ${fmt(fit.shape, 2)}` : "—",
      fit ? L(`σ̂ = ${fmt(fit.scale, 2)}; true ξ₀ = ${fmt(th.shape, 2)}, σ̃ = ${fmt(th.scale, 2)}`, `σ̂ = ${fmt(fit.scale, 2)}; истинные ξ₀ = ${fmt(th.shape, 2)}, σ̃ = ${fmt(th.scale, 2)}`)
        : L("fewer than 5 extremes: no fit", "меньше 5 экстремумов: подгонки нет")),
  );

  // ① time series
  const points = [];
  for (let t = 0; t < n; t++) {
    if (d.shock[t] !== 0) points.push({ x: t, y: z[t], color: "--ink", r: 6 });
    if (cls[t]) points.push({ x: t, y: z[t], color: MIX_COLOR[cls[t]], r: cls[t] === 2 ? 4 : 3 });
  }
  const zAbsMax = Math.max(zStar + 1, ...Array.from(z, Math.abs));
  p0.mixTs.update({
    n, yDomain: [-zAbsMax * 1.05, zAbsMax * 1.05],
    series: [{ y: z, color: "--series-1", width: 1, alpha: 0.6 }], points,
    hlines: [
      { y: k, color: "--ink-2", dash: [5, 4], label: `+k = ${fmt(k, 1)}`, side: "left" },
      { y: -k, color: "--ink-2", dash: [5, 4], label: `−k`, side: "left", below: true },
      { y: zStar, color: "--critical", label: `+z* = ${fmt(zStar, 2)}` },
      { y: -zStar, color: "--critical", label: `−z*`, below: true },
    ],
    xLabel: L("sample t", "отсчёт t"),
    tooltip: (i) => ({ title: `t = ${i}`, rows: [
      { value: fmt(z[i], 2), label: "z = (x − m̂)/σ̂", color: MIX_COLOR[cls[i]] },
      { value: mixName(cls[i]), label: "" },
      { value: d.shock[i] !== 0 ? L("yes", "да") : L("no", "нет"), label: L("true shock", "истинный удар") },
    ] }),
  });

  // ② histogram of z, log count, against the Gaussian count n·w·φ(z)
  const w = 0.25, lo = -Math.ceil(zAbsMax / w) * w, bins = Math.round((2 * -lo) / w);
  const counts = new Array(bins).fill(0);
  for (const v of z) counts[Math.min(bins - 1, Math.max(0, Math.floor((v - lo) / w)))]++;
  const bandColor = (c) => { const az = Math.abs(c); return az > zStar ? "--critical" : az > k ? "--series-2" : "--series-1"; };
  const G = 240, gx = Array.from({ length: G }, (_, i) => lo + (-2 * lo * i) / (G - 1));
  const gaussCount = gx.map((v) => n * w * normalPdf(v));
  const floorC = 0.4;
  p0.mixHist.update({
    n: G, x: (i) => gx[i], logY: true, yDomain: [floorC, Math.max(...counts) * 2],
    bands: counts.map((c, b) => (c ? { x0: lo + b * w + 0.02, x1: lo + (b + 1) * w - 0.02, y0: floorC, y1: c, color: bandColor(lo + (b + 0.5) * w) } : null)).filter(Boolean),
    series: [{ y: gaussCount.map((v) => (v >= floorC * 0.5 ? v : NaN)), color: "--ink", width: 1.5, dash: [5, 4] }],
    vlines: [{ x: -k, color: "--ink-2", dash: [4, 3] }, { x: k, color: "--ink-2", dash: [4, 3] }, { x: -zStar, color: "--critical" }, { x: zStar, color: "--critical", label: "z*" }],
    xLabel: "z", xFormat: (v) => fmt(v, 0),
    tooltip: (i) => {
      const b = Math.min(bins - 1, Math.max(0, Math.floor((gx[i] - lo) / w)));
      return { title: `z ∈ [${fmt(lo + b * w, 2)}, ${fmt(lo + (b + 1) * w, 2)})`, rows: [
        { value: String(counts[b]), label: L("values", "значений"), color: bandColor(lo + (b + 0.5) * w) },
        { value: fmt(n * w * normalPdf(lo + (b + 0.5) * w), 2), label: L("Gaussian expects", "гаусс ожидает"), color: "--ink" },
      ] };
    },
  });

  // ③ tail P(|Z| > z): empirical points by class, Gaussian curve, GPD of the extremes
  const tail = [];
  for (let t = 0; t < n; t++) if (cls[t]) tail.push({ az: Math.abs(z[t]), c: cls[t] });
  tail.sort((p, q) => q.az - p.az);
  const nExt = d.counts[2];
  const sx0 = Math.min(k, zStar) - 0.2, sx1 = Math.max(zStar + 1, tail[0]?.az ?? 0) * 1.03;
  const S = 200, sx = Array.from({ length: S }, (_, i) => sx0 + ((sx1 - sx0) * i) / (S - 1));
  const gaussSurv = sx.map((v) => twoSidedTail(v));
  const gpdSurvLine = sx.map((v) => (fit && v >= zStar ? (nExt / n) * gpdSurvival(v - zStar, fit.shape, fit.scale) : NaN));
  const yLo = 0.3 / n;
  p0.mixSurv.update({
    n: S, x: (i) => sx[i], logY: true, yDomain: [yLo, Math.max(twoSidedTail(sx0), (tail.length + 1) / n) * 1.5],
    series: [
      { y: gaussSurv.map((v) => (v > yLo * 0.1 ? v : NaN)), color: "--ink", width: 1.5, dash: [5, 4] },
      { y: gpdSurvLine.map((v) => (v > 0 ? v : NaN)), color: "--series-7", width: 2 },
    ],
    points: tail.map((p, i) => ({ x: p.az, y: (i + 1) / n, color: MIX_COLOR[p.c], r: p.c === 2 ? 3.5 : 3 })),
    vlines: [{ x: k, color: "--ink-2", dash: [4, 3], label: "k" }, { x: zStar, color: "--critical", label: "z*", row: 1 }],
    hlines: [{ y: 1 / n, color: "--muted", dash: [2, 3], label: L("1/n: once per record", "1/n: раз за запись") }],
    xLabel: "|z|", xFormat: (v) => fmt(v, 0),
    tooltip: (i) => ({ title: `|z| = ${fmt(sx[i], 2)}`, rows: [
      { value: fmt(gaussSurv[i], 3), label: L("Gaussian P(|Z| > z)", "гаусс P(|Z| > z)"), color: "--ink" },
      { value: fmt(n * gaussSurv[i], 3), label: L("Gaussian count expected in n", "ожидаемое число по гауссу за n") },
      { value: fmt(gpdSurvLine[i], 3), label: "GPD", color: "--series-7" },
      { value: String(tail.filter((p) => p.az > sx[i]).length), label: L("observed values above", "наблюдено значений выше") },
    ] }),
  });

  // ④ collected extremes: excess histogram, fitted GPD, true GPD of the shocks, Gaussian excess over z*
  const ex = d.extremeExcess, span = Math.max(1, ...ex) * 1.05;
  const nb = Math.max(5, Math.min(20, Math.round(Math.sqrt(ex.length) * 1.5)));
  const bw = span / nb, hc = new Array(nb).fill(0);
  for (const y of ex) hc[Math.min(nb - 1, Math.floor(y / bw))]++;
  const hd = hc.map((c) => c / Math.max(1, ex.length) / bw);
  const Y = 160, ys = Array.from({ length: Y }, (_, i) => (span * i) / (Y - 1));
  const fitPdf = ys.map((y) => (fit ? C.gpdPdf(y, fit.shape, fit.scale) : NaN));
  const truePdf = ys.map((y) => C.gpdPdf(y, th.shape, th.scale));
  const gaussPdfEx = ys.map((y) => normalPdf(zStar + y) / normalSf(zStar));
  const top = Math.max(0.05, ...hd, ...fitPdf.filter(Number.isFinite), ...truePdf) * 1.25;
  p0.mixGpd.update({
    n: Y, x: (i) => ys[i], yDomain: [0, top],
    bands: hd.map((v, b) => ({ x0: b * bw + bw * 0.04, x1: (b + 1) * bw - bw * 0.04, y0: 0, y1: v, color: "--band" })),
    series: [
      { y: gaussPdfEx, color: "--ink", width: 1.5 },
      { y: truePdf, color: "--muted", width: 1.25, dash: [5, 4] },
      { y: fitPdf, color: "--series-7", width: 2 },
    ],
    xLabel: L("excess y over z* (in σ)", "превышение y над z* (в σ)"), xFormat: (v) => fmt(v, 1),
    tooltip: (i) => {
      const b = Math.min(nb - 1, Math.floor(ys[i] / bw));
      return { title: `y = ${fmt(ys[i], 2)}`, rows: [
        { value: String(hc[b]), label: L("extremes in this bin", "экстремумов в корзине") },
        { value: fmt(fitPdf[i], 3), label: L("fitted GPD", "подогнанная GPD"), color: "--series-7" },
        { value: fmt(truePdf[i], 3), label: L("true GPD", "истинная GPD"), color: "--muted" },
        { value: fmt(gaussPdfEx[i], 3), label: L("Gaussian over z*", "гаусс над z*"), color: "--ink" },
      ] };
    },
  });

  const c = d.confusion, noiseBulk = n - d.shocks - c.noiseAnomaly - c.noiseExtreme;
  table("s0-mix-table", ["", mixName(0), mixName(1), mixName(2)], [
    [L(`true shocks (${d.shocks})`, `истинные удары (${d.shocks})`), String(c.shockBulk), String(c.shockAnomaly), { text: String(c.shockExtreme), cls: "best" }],
    [L(`pure noise (${n - d.shocks})`, `чистый шум (${n - d.shocks})`), String(noiseBulk), String(c.noiseAnomaly), { text: String(c.noiseExtreme), cls: c.noiseExtreme ? "best" : "" }],
  ]);
  const hz = normalPdf(zStar) / normalSf(zStar);
  $("s0-mix-text").textContent = L(
    `Rule: a value is an extreme only if Gaussian noise of length n would reach it with probability below a; then |z| > z* = ${fmt(zStar, 2)}. ` +
      `${c.shockExtreme} of ${d.shocks} shocks pass it and ${c.noiseExtreme} noise values do (expected ${fmt(d.expectedNoiseExtremes, 2)}). ` +
      `${c.shockAnomaly + c.shockBulk} smaller shocks stay among the anomalies or the bulk: one value cannot be told from noise when it is no larger than what noise makes. ` +
      (fit ? `Collected, the extremes fit a GPD with ξ̂ = ${fmt(fit.shape, 2)}${fit.shape > 0 ? " > 0, a heavy Pareto tail" : ""}; ` : `Fewer than 5 extremes: nothing to fit, as expected for pure noise. `) +
      `Gaussian noise over z* would give excesses of only about 1/z* ≈ ${fmt(1 / zStar, 2)}σ (its density starts at ${fmt(hz, 1)}, off the top of ④).`,
    `Правило: значение — экстремум, только если гауссов шум длины n достиг бы его с вероятностью меньше a; тогда |z| > z* = ${fmt(zStar, 2)}. ` +
      `Его проходят ${c.shockExtreme} из ${d.shocks} ударов и ${c.noiseExtreme} значений шума (ожидается ${fmt(d.expectedNoiseExtremes, 2)}). ` +
      `${c.shockAnomaly + c.shockBulk} меньших ударов остаются среди аномалий или основной массы: одно значение нельзя отличить от шума, если оно не больше того, что даёт шум. ` +
      (fit ? `Вместе экстремумы ложатся на GPD с ξ̂ = ${fmt(fit.shape, 2)}${fit.shape > 0 ? " > 0 — тяжёлый хвост Парето" : ""}; ` : `Меньше 5 экстремумов: подгонять нечего, как и должно быть для чистого шума. `) +
      `Гауссов шум над z* дал бы превышения всего около 1/z* ≈ ${fmt(1 / zStar, 2)}σ (его плотность начинается с ${fmt(hz, 1)}, выше края ④).`,
  );
}
// The record of section 0 with its tails beyond ±u, the excesses as stems, and their histogram against the GPD.
const getTailFit = memo((excess) => (excess.length >= 5 ? C.gpdFit(excess) : null));
function renderTailSeries(d) {
  const { u } = state.gpd, { m, sigma } = state.intro;
  const zs = Float64Array.from(d.x, (v) => (v - m) / sigma);
  const stemColor = (t) => (d.burst[t] > 0 ? "--critical" : t < d.B ? "--series-2" : "--series-7");
  const stems = [], excess = [];
  for (let t = 0; t < d.n; t++) {
    const z = zs[t];
    if (Math.abs(z) <= u) continue;
    stems.push({ x: t, y0: Math.sign(z) * u, y1: z, color: stemColor(t), width: 2 });
    if (t < d.B) excess.push(Math.abs(z) - u);
  }
  const zTop = Math.max(u + 1, ...Array.from(zs, Math.abs)) * 1.05;
  p0.gpdTs.update({
    n: d.n, yDomain: [-zTop, zTop],
    series: [{ y: zs, color: "--muted", width: 1, alpha: 0.55 }],
    bands: [{ x0: 0, x1: d.n, y0: u, y1: zTop, color: "--band" }, { x0: 0, x1: d.n, y0: -zTop, y1: -u, color: "--band" }],
    stems,
    hlines: [
      { y: u, color: "--series-2", label: `+u = ${fmt(u, 1)}` },
      { y: -u, color: "--series-2", label: `−u`, below: true },
    ],
    vlines: [{ x: d.B, color: "--ink-2", dash: [3, 3], label: L(`baseline | test`, `фон | тест`) }],
    xLabel: L("sample t", "отсчёт t"),
    tooltip: (i) => {
      const z = zs[i], out = Math.abs(z) > u;
      return { title: `t = ${i}`, rows: [
        { value: fmt(z, 2), label: "z", color: "--muted" },
        { value: out ? fmt(Math.abs(z) - u, 3) : "—", label: L("excess y = |z| − u", "превышение y = |z| − u"), color: out ? stemColor(i) : null },
      ] };
    },
  });

  // Stems sorted by length: the shape of the tail before any histogram.
  const sorted = excess.slice().sort((a, b) => b - a);
  const yTop = Math.max(0.5, sorted[0] || 0) * 1.1;
  p0.gpdSorted.update({
    n: Math.max(1, sorted.length), series: [], xDomain: [-0.5, Math.max(sorted.length - 0.5, 0.5)], yDomain: [0, yTop],
    stems: sorted.map((y, i) => ({ x: i, y0: 0, y1: y, color: "--series-2", width: Math.max(1, Math.min(6, 300 / Math.max(1, sorted.length))) })),
    hlines: [{ y: gaussianMeanExcess(u), color: "--ink-2", dash: [4, 3], label: L(`Gaussian mean excess e(u) = ${fmt(gaussianMeanExcess(u), 2)}`, `среднее превышение гаусса e(u) = ${fmt(gaussianMeanExcess(u), 2)}`) }],
    xLabel: L("rank", "ранг"), xFormat: (v) => fmt(v + 1, 0),
    tooltip: (i) => (sorted[i] == null ? null : { title: L(`rank ${i + 1}`, `ранг ${i + 1}`), rows: [{ value: fmt(sorted[i], 3), label: L("excess y", "превышение y"), color: "--series-2" }] }),
  });

  // Histogram as density with the Gaussian excess density and the fitted GPD.
  const fit = getTailFit(excess);
  const a = reciprocalHazard(u), base = normalSf(u);
  const span = Math.max(4 * a, sorted[0] || 0) * 1.05;
  const bins = Math.max(6, Math.min(24, Math.round(Math.sqrt(excess.length) * 1.6)));
  const w = span / bins, counts = new Array(bins).fill(0);
  for (const y of excess) counts[Math.min(bins - 1, Math.floor(y / w))]++;
  const dens = counts.map((c) => c / Math.max(1, excess.length) / w);
  const G = 120, ys = Array.from({ length: G }, (_, i) => (span * i) / (G - 1));
  const gaussPdf = ys.map((y) => Math.exp(-0.5 * (u + y) ** 2) / Math.sqrt(2 * Math.PI) / base);
  const gpdPdfLine = ys.map((y) => (fit ? C.gpdPdf(y, fit.shape, fit.scale) : NaN));
  const top = Math.max(...dens, ...gaussPdf, ...gpdPdfLine.filter(Number.isFinite)) * 1.1;
  p0.gpdHist.update({
    n: G, x: (i) => ys[i], yDomain: [0, top],
    bands: dens.map((v, b) => ({ x0: b * w + w * 0.04, x1: (b + 1) * w - w * 0.04, y0: 0, y1: v, color: "--band" })),
    series: [{ y: gaussPdf, color: "--ink", width: 2 }, { y: gpdPdfLine, color: "--series-1", width: 2 }],
    xLabel: L("excess y (in σ)", "превышение y (в σ)"), xFormat: (v) => fmt(v, 2),
    tooltip: (i) => {
      const b = Math.min(bins - 1, Math.floor(ys[i] / w));
      return { title: `y = ${fmt(ys[i], 2)}σ`, rows: [
        { value: `${counts[b]}`, label: L(`stems in [${fmt(b * w, 2)}, ${fmt((b + 1) * w, 2)})`, `отрезков в [${fmt(b * w, 2)}, ${fmt((b + 1) * w, 2)})`) },
        { value: fmt(gaussPdf[i], 3), label: L("Gaussian density", "плотность гаусса"), color: "--ink" },
        { value: fmt(gpdPdfLine[i], 3), label: L("GPD density", "плотность GPD"), color: "--series-1" },
      ] };
    },
  });
  const expected = d.B * 2 * base;
  const burstStems = stems.filter((st) => d.burst[st.x] > 0).length;
  $("s0-gpd-ts-text").textContent = L(
    `${stems.length} of ${d.n} values leave ±${fmt(u, 1)}σ; ${excess.length} of them are in the baseline (a Gaussian expects ${fmt(expected, 1)}). ` +
      `The rest of the record, ${fmt(100 * (1 - stems.length / d.n), 1)} %, never enters the tail model. ` +
      (fit ? `The GPD fitted to the ${excess.length} baseline stems has ξ̂ = ${fmt(fit.shape, 3)}, σ̂ = ${fmt(fit.scale, 3)}; the Gaussian theory says ξ_u = ${fmt(penultimateShape(u), 3)}, σ̃ = ${fmt(a, 3)}. ` : `Fewer than 5 baseline stems: no GPD fit; lower u or raise n. `) +
      `Short stems are many, long ones are rare, and the histogram falls off smoothly — that one decaying shape, and not the whole bell curve, is what the GPD describes.` +
      (burstStems ? ` The ${burstStems} red stems of the burst are not in the fit; they lie far out where the fitted tail is almost zero.` : ""),
    `${stems.length} из ${d.n} значений выходят за ±${fmt(u, 1)}σ; ${excess.length} из них — в фоне (гаусс ожидает ${fmt(expected, 1)}). ` +
      `Остальная запись, ${fmt(100 * (1 - stems.length / d.n), 1)} %, в модель хвоста не попадает. ` +
      (fit ? `GPD по ${excess.length} отрезкам фона: ξ̂ = ${fmt(fit.shape, 3)}, σ̂ = ${fmt(fit.scale, 3)}; гауссова теория даёт ξ_u = ${fmt(penultimateShape(u), 3)}, σ̃ = ${fmt(a, 3)}. ` : `Меньше 5 отрезков в фоне: GPD не подгоняется; снизьте u или увеличьте n. `) +
      `Коротких отрезков много, длинных мало, и гистограмма плавно спадает — именно эту одну убывающую форму, а не весь колокол, описывает GPD.` +
      (burstStems ? ` ${burstStems} красных отрезков всплеска в подгонку не входят; они лежат далеко, где подогнанный хвост почти нулевой.` : ""),
  );
}
// GPD subsection: the exact Gaussian excess tail against GPDs with the matched scale σ̃ = a(u).
function renderGpd(d) {
  renderTailSeries(d);
  const { u, xi } = state.gpd;
  const a = reciprocalHazard(u), xiU = penultimateShape(u), base = normalSf(u);
  const G = 160, yMax = 12 * a, ys = Array.from({ length: G }, (_, i) => (yMax * i) / (G - 1));
  const pos = (v) => (v > 0 ? v : NaN);
  const gauss = ys.map((y) => pos(normalSf(u + y) / base));
  const exp0 = ys.map((y) => gpdSurvival(y, 0, a));
  const pen = ys.map((y) => pos(gpdSurvival(y, xiU, a)));
  const mine = ys.map((y) => pos(gpdSurvival(y, xi, a)));
  p0.gpdSurv.update({
    n: G, x: (i) => ys[i], logY: true, yDomain: [1e-10, 1],
    series: [
      { y: gauss, color: "--ink", width: 2 },
      { y: exp0, color: "--muted", width: 1.25, dash: [5, 4] },
      { y: pen, color: "--series-3", width: 1.5 },
      { y: mine, color: "--series-1", width: 2 },
    ],
    xLabel: L("excess y (in σ)", "превышение y (в σ)"), xFormat: (v) => fmt(v, 1),
    tooltip: (i) => ({ title: `y = ${fmt(ys[i], 2)}σ`, rows: [
      { value: fmt(gauss[i], 3), label: L("Gaussian", "гаусс"), color: "--ink" },
      { value: fmt(exp0[i], 3), label: "ξ = 0", color: "--muted" },
      { value: fmt(pen[i], 3), label: `ξ_u = ${fmt(xiU, 3)}`, color: "--series-3" },
      { value: fmt(mine[i], 3), label: `ξ = ${fmt(xi, 2)}`, color: "--series-1" },
    ] }),
  });
  const V = 140, vs = Array.from({ length: V }, (_, i) => 0.5 + (5.5 * i) / (V - 1));
  const meLine = (shape) => vs.map((v) => (v < u || shape >= 1 ? NaN : (a + shape * (v - u)) / (1 - shape)));
  const gme = vs.map(gaussianMeanExcess);
  p0.gpdMe.update({
    n: V, x: (i) => vs[i], yDomain: [0, Math.max(1.6, ...meLine(xi).filter(Number.isFinite)) * 1.05],
    series: [
      { y: gme, color: "--ink", width: 2 },
      { y: vs.map((v) => (v < u ? NaN : a)), color: "--muted", width: 1.25, dash: [5, 4] },
      { y: meLine(xiU), color: "--series-3", width: 1.5 },
      { y: meLine(xi), color: "--series-1", width: 2 },
      { y: vs.map((v) => 1 / v), color: "--axis", width: 1, dash: [2, 3], noDot: true },
    ],
    vlines: [{ x: u, color: "--ink-2", dash: [4, 3], label: `u = ${fmt(u, 1)}` }],
    xLabel: L("level v (in σ)", "уровень v (в σ)"), xFormat: (v) => fmt(v, 1),
    tooltip: (i) => ({ title: `v = ${fmt(vs[i], 2)}σ`, rows: [
      { value: fmt(gme[i], 3), label: L("Gaussian e(v)", "гаусс e(v)"), color: "--ink" },
      { value: fmt(1 / vs[i], 3), label: "1/v", color: "--axis" },
      { value: fmt(meLine(xi)[i], 3), label: L(`GPD ξ = ${fmt(xi, 2)}`, `GPD ξ = ${fmt(xi, 2)}`), color: "--series-1" },
    ] }),
  });

  // Where would one more 1-in-a-million excess lie under each law?
  const level = (surv) => { let lo = 0, hi = 200; for (let i = 0; i < 80; i++) { const mid = (lo + hi) / 2; if (surv(mid) > 1e-6) lo = mid; else hi = mid; } return lo; };
  const yG = level((y) => normalSf(u + y) / base), y0 = level((y) => gpdSurvival(y, 0, a)), yMine = level((y) => gpdSurvival(y, xi, a));
  $("s0-gpd-tiles").replaceChildren(
    tile(L("Matched scale σ̃(u) = a(u)", "Согласованный масштаб σ̃(u) = a(u)"), fmt(a, 3), L(`≈ 1/u = ${fmt(1 / u, 3)}`, `≈ 1/u = ${fmt(1 / u, 3)}`)),
    tile(L("Penultimate shape ξ_u", "Предпредельная форма ξ_u"), fmt(xiU, 3), L(`≈ −1/u² = ${fmt(-1 / (u * u), 3)}`, `≈ −1/u² = ${fmt(-1 / (u * u), 3)}`)),
    tile(L("Fitted ξ̂ in the record above", "Подогнанная ξ̂ в записи выше"), d.fitted ? fmt(d.fit.shape, 3) : "—",
      L(`u = ${fmt(d.u, 2)}σ there, ξ_u(${fmt(d.u, 2)}) = ${fmt(penultimateShape(d.u), 3)}`, `там u = ${fmt(d.u, 2)}σ, ξ_u(${fmt(d.u, 2)}) = ${fmt(penultimateShape(d.u), 3)}`)),
    tile(L("1-in-10⁶ excess over u", "Превышение 1 на 10⁶ над u"), `${fmt(yG, 2)}σ`,
      L(`Gaussian; ξ = 0: ${fmt(y0, 2)}σ, your ξ: ${fmt(yMine, 2)}σ`, `гаусс; ξ = 0: ${fmt(y0, 2)}σ, ваша ξ: ${fmt(yMine, 2)}σ`)),
  );
  $("s0-gpd-text").textContent = L(
    `At u = ${fmt(u, 1)}σ the exact Gaussian curve bends below the exponential (ξ = 0) and follows the penultimate GPD ξ_u = ${fmt(xiU, 3)} closely. ` +
      `With ξ = ${fmt(xi, 2)} ${xi > 0 ? "the tail is heavy: an excess the Gaussian makes once in a million samples is " + fmt(yMine / yG, 1) + "× larger" : xi < 0 ? "the tail has an endpoint at " + fmt(a / -xi, 2) + "σ above u" : "the tail is the Gumbel limit itself"}. ` +
      `Right panel: the Gaussian mean excess falls like 1/v, a Pareto tail (ξ > 0) rises — this "mean residual life" plot is the usual way to see the tail type and choose u.`,
    `При u = ${fmt(u, 1)}σ точная гауссова кривая загибается ниже экспоненты (ξ = 0) и близко идёт по предпредельной GPD ξ_u = ${fmt(xiU, 3)}. ` +
      `При ξ = ${fmt(xi, 2)} ${xi > 0 ? "хвост тяжёлый: превышение, которое гаусс даёт раз на миллион отсчётов, в " + fmt(yMine / yG, 1) + " раза больше" : xi < 0 ? "у хвоста есть конечная точка " + fmt(a / -xi, 2) + "σ над u" : "хвост совпадает с пределом Гумбеля"}. ` +
      `Справа: среднее превышение гаусса падает как 1/v, у хвоста Парето (ξ > 0) — растёт; такой график «средней остаточной жизни» — обычный способ увидеть тип хвоста и выбрать u.`,
  );
}
$("s0-repeat").addEventListener("click", () => {
  const b = $("s0-repeat");
  b.disabled = true;
  $("s0-repeat-stat").textContent = L("running…", "считаю…");
  setTimeout(() => {
    try { s0Repeat = repeatDecision(state.intro, 200); } finally { b.disabled = false; }
    invalidate("s0");
  }, 20);
});

// ============================================================ 1 — signal
const p1 = {
  periodic: new LinePlot("p1-periodic", { height: 90, group: "s1", hideX: true }),
  noise: new LinePlot("p1-noise", { height: 80, group: "s1", hideX: true }),
  fractal: new LinePlot("p1-fractal", { height: 110, group: "s1", hideX: true }),
  sum: new LinePlot("p1-sum", { height: 170, group: "s1" }),
  psd: new LinePlot("p1-psd", { height: 200 }),
  dfa: new LinePlot("p1-dfa", { height: 200 }),
};
renderers.s1 = () => {
  const s = sig(), n = s.n, use = state.sig.use;
  const tooltip = (i) => ({
    title: `t = ${i}`,
    rows: [
      { value: fmt(s.periodic[i]), label: L("periodic", "периодика"), color: "--series-3" },
      { value: fmt(s.stochastic[i]), label: L("stochastic", "стохастика"), color: "--muted" },
      { value: fmt(s.fractal[i]), label: L("fractal", "фрактал"), color: "--series-2" },
      { value: fmt(s.values[i]), label: "x(t)", color: "--series-1" },
    ],
  });
  const band = [{ x0: s.onset, x1: s.onset + s.duration, color: "--band" }];
  const off = (on) => (on ? 1 : 0.3);
  p1.periodic.update({ n, series: [{ y: s.periodic, color: "--series-3", alpha: off(use.periodic) }], tooltip });
  p1.noise.update({ n, series: [{ y: s.stochastic, color: "--muted", width: 1, alpha: off(use.stochastic) }], tooltip });
  p1.fractal.update({
    n, series: [{ y: s.fractal, color: "--series-2", alpha: off(use.fractal) }], bands: band, tooltip,
    vlines: [{ x: s.onset, color: "--ink", dash: [4, 3], label: `t₀ = ${s.onset}` }],
  });
  p1.sum.update({ n, series: [{ y: s.values, color: "--series-1", width: 1.25 }], bands: band, tooltip, xLabel: L("sample t", "отсчёт t") });

  const long = C.coloredNoise(2048, state.sig.hurst, C.makeRng(state.sig.seed, "hurst-demo"));
  const sp = C.spectrum(long), d = C.dfa(long, [8, 16, 32, 64, 128, 256]);
  const H = state.sig.hurst, theory = 1 - 2 * H;
  const mid = Math.floor(sp.bins.length / 2), anchor = sp.bins[mid];
  p1.psd.update({
    n: sp.bins.length, x: (i) => sp.bins[i].f, logX: true, logY: true,
    series: [
      { y: sp.bins.map((b) => 10 ** (sp.intercept + sp.slope * Math.log10(b.f))), color: "--series-2", width: 2 },
      { y: sp.bins.map((b) => anchor.power * (b.f / anchor.f) ** theory), color: "--ink", width: 1.25, dash: [5, 4] },
    ],
    points: sp.bins.map((b) => ({ x: b.f, y: b.power, color: "--series-2", r: 3.5 })),
    xLabel: L("frequency f", "частота f"),
    tooltip: (i) => ({ title: `f = ${fmt(sp.bins[i].f, 4)}`, rows: [{ value: fmt(sp.bins[i].power, 3), label: L("mean power", "средняя мощность"), color: "--series-2" }] }),
  });
  p1.dfa.update({
    n: d.points.length, x: (i) => d.points[i].s, logX: true, logY: true,
    series: [
      { y: d.points.map((q) => 10 ** (d.intercept + d.alpha * Math.log10(q.s))), color: "--series-2", width: 2 },
      { y: d.points.map((q) => d.points[0].F * (q.s / d.points[0].s) ** H), color: "--ink", width: 1.25, dash: [5, 4] },
    ],
    points: d.points.map((q) => ({ x: q.s, y: q.F, color: "--series-2", r: 4 })),
    xLabel: L("scale s", "масштаб s"),
    tooltip: (i) => ({ title: `s = ${d.points[i].s}`, rows: [{ value: fmt(d.points[i].F, 3), label: "F(s)", color: "--series-2" }] }),
  });
  $("s1-hurst-stat").textContent = L(
    `PSD slope ${fmt(sp.slope)} (theory ${fmt(theory)}) · DFA α = ${fmt(d.alpha)} (H = ${fmt(H)}) · dashed = theory`,
    `наклон PSD ${fmt(sp.slope)} (теория ${fmt(theory)}) · DFA α = ${fmt(d.alpha)} (H = ${fmt(H)}) · пунктир — теория`,
  );
};

// ============================================================ 2 — cases
const p2 = {
  one: new LinePlot("p2-1d", { height: 200 }),
  ring: new RingGraph("p2-ring", { height: 300 }),
  lanes: new LinePlot("p2-lanes", { height: 380, left: 70 }),
};
renderers.s2 = () => {
  const s = sig();
  p2.one.update({
    n: s.n, series: [{ y: s.values, color: "--series-1", width: 1.25 }],
    bands: [{ x0: s.onset, x1: s.onset + s.duration, color: "--band" }], xLabel: L("sample t", "отсчёт t"),
    tooltip: (i) => ({ title: `t = ${i}`, rows: [{ value: fmt(s.values[i]), label: "x(t)", color: "--series-1" }] }),
  });
  const d = nd(), p = d.p;
  const gains = d.hops.map((h) => state.nd.decay ** h);
  p2.ring.update({
    n: p, label: short,
    fill: (i) => seqColor(gains[i]), labelColor: (i) => seqInk(gains[i]),
    ring: (i) => (i === d.source ? { color: "--ink", width: 3 } : null),
    badge: (i) => `+${d.delays[i]}`,
    edges: Array.from({ length: p }, (_, i) => ({ a: i, b: (i + 1) % p, w: 0.3, color: "--axis" })),
    center: [L("ring topology", "кольцевая топология"), `Δ = ${state.nd.delay}, γ = ${state.nd.decay}`],
    tooltip: (i) => ({
      title: ch(i) + (i === d.source ? L(" · source", " · источник") : ""),
      rows: [
        { value: `${d.hops[i]}`, label: L("ring hops from source", "хопов от источника") },
        { value: `+${d.delays[i]}`, label: L("arrival delay, samples", "задержка прихода, отсчёты") },
        { value: fmt(gains[i], 3), label: L("burst gain γ^hops", "усиление γ^hops") },
        { value: `${d.onset + d.delays[i]}`, label: L("burst arrives at t", "всплеск приходит в t") },
      ],
    }),
  });
  let peak = 1;
  for (const v of d.v) peak = Math.max(peak, Math.abs(v));
  const spacing = Math.max(2.4, 1.15 * peak);
  const offset = (j) => (p - 1 - j) * spacing;
  const columns = Array.from({ length: p }, (_, j) => C.column(d, j));
  p2.lanes.update({
    n: d.n, series: columns.map((y, j) => ({ y, offset: offset(j), color: j === d.source ? "--series-1" : "--ink-2", width: j === d.source ? 1.4 : 1, noDot: true })),
    bands: columns.map((_, j) => ({ x0: d.onset + d.delays[j], x1: d.onset + d.delays[j] + d.duration, y0: offset(j) - spacing / 2, y1: offset(j) + spacing / 2, color: "--band" })),
    yDomain: [-spacing / 2 - 0.2, offset(0) + spacing / 2 + 0.2],
    yTicks: columns.map((_, j) => ({ v: offset(j), label: (j === d.source ? "★ " : "") + ch(j).replace("channel_", "ch ") })),
    xLabel: L("sample t", "отсчёт t"),
    tooltip: (i, ypx) => {
      const g = p2.lanes.g;
      const value = g.y1 - ((ypx - g.top) / (g.height - g.top - g.bottom)) * (g.y1 - g.y0);
      const j = Math.max(0, Math.min(p - 1, p - 1 - Math.round(value / spacing)));
      const inside = d.mask[i * p + j] === 1;
      return {
        title: `${ch(j)} · t = ${i}`,
        rows: [
          { value: fmt(d.v[i * p + j]), label: L("observed", "наблюдение"), color: "--series-1" },
          { value: fmt(d.background[i * p + j]), label: L("Kuramoto background", "фон Курамото"), color: "--muted" },
          { value: fmt(d.injected[i * p + j]), label: inside ? L("burst (in window)", "всплеск (в окне)") : L("burst", "всплеск"), color: "--series-2" },
        ],
      };
    },
  });
};

// ============================================================ 3 — EVT
const p3 = {
  indicator: new LinePlot("p3-indicator", { height: 250 }),
  gpd: new LinePlot("p3-gpd", { height: 200 }),
  rank: new BarPlot("p3-rank", { height: 210 }),
  heat: new Heatmap("p3-heat", { height: 260, left: 92 }),
};
// Synthetic ground truth of the active case; null when nothing was injected.
function truth() {
  if (state.case === "1d") {
    const injected = state.sig.use.fractal && state.sig.magnitude > 0;
    return { onset: injected ? sig().onset : null, source: null };
  }
  const injected = state.nd.magnitude > 0;
  return { onset: injected ? nd().onset : null, source: injected ? nd().source : null };
}
renderers.s3 = () => {
  const r = activeRes(), det = r.detection, tr = truth(), B = det.config.baseline;
  const isNd = state.case === "nd";
  const tiles = $("s3-tiles");
  tiles.replaceChildren();
  const delay = det.detected && tr.onset != null ? det.timeIndex - tr.onset : null;
  tiles.append(
    tile(L("Alarm t_EVT", "Тревога t_EVT"), det.detected ? String(det.timeIndex) : L("none", "нет"), L(`baseline B = ${B}`, `фон B = ${B}`), det.detected === (tr.onset != null) ? "" : "bad"),
    tile(L("Delay vs true onset", "Задержка от истинного начала"), delay == null ? "–" : `${delay >= 0 ? "+" : ""}${delay}`,
      tr.onset == null ? L("nothing injected", "ничего не впрыснуто") : delay == null ? "" : delay < 0 ? L("alarm before the onset", "тревога раньше начала") : L("samples after t₀", "отсчётов после t₀"), delay != null && delay < 0 ? "bad" : ""),
    tile(L("Alarm threshold q_EVT", "Порог тревоги q_EVT"), fmt(det.alarmThreshold, 3), `u = ${fmt(det.u, 3)}`),
  );
  if (isNd && state.nd.magnitude === 0) {
    // Nothing injected: there is no true source, only a false alarm or a correct rejection.
    tiles.append(
      tile(L("Estimated source ŝ", "Оценка источника ŝ"), r.ranking ? ch(r.ranking.source) : "–", L("ranking of background drift", "ранжирование дрейфа фона")),
      tile(L("True source", "Истинный источник"), "—", L("nothing injected (magnitude 0)", "ничего не впрыснуто (амплитуда 0)")),
      tile(L("Verdict", "Вердикт"), det.detected ? L("! false alarm", "! ложная тревога") : L("✓ correct rejection", "✓ верный отказ"),
        det.detected ? L("background drift is rare relative to the baseline", "дрейф фона редок относительно фона") : L("no alarm without an event", "нет тревоги без события"), det.detected ? "bad" : "ok"),
    );
  } else if (isNd) {
    const est = r.ranking ? r.ranking.source : null;
    const ok = est === tr.source;
    tiles.append(
      tile(L("Estimated source ŝ", "Оценка источника ŝ"), est == null ? "–" : ch(est), est == null ? L("no ranking without an alarm", "нет ранжирования без тревоги") : `P = ${fmt(r.ranking.probabilities[est], 3)}`),
      tile(L("True source", "Истинный источник"), ch(tr.source), L("synthetic label", "синтетическая метка")),
      tile(L("Verdict", "Вердикт"), est == null ? "–" : ok ? L("✓ correct", "✓ верно") : L("✕ wrong", "✕ неверно"),
        est == null ? "" : ok ? L("argmax hits the source", "argmax попал в источник") : L(`true source rank ${1 + Array.from(r.ranking.probabilities).filter((v) => v > r.ranking.probabilities[tr.source]).length}`, `ранг истинного источника ${1 + Array.from(r.ranking.probabilities).filter((v) => v > r.ranking.probabilities[tr.source]).length}`), est == null ? "" : ok ? "ok" : "bad"),
    );
  } else {
    tiles.append(tile(L("Planner stop", "Остановка планировщика"), "1-D", "single_channel_cannot_localize"));
  }

  const ind = det.indicator, n = ind.length;
  let top = det.alarmThreshold * 1.6;
  for (let t = 0; t < n; t++) top = Math.max(top, ind[t]);
  p3.indicator.update({
    n, series: [{ y: ind, color: "--series-1", width: 1.25 }],
    bands: [{ x0: 0, x1: B, color: "--band-neutral" }],
    hlines: [{ y: det.u, color: "--muted", dash: [4, 3], label: `u = ${fmt(det.u)}`, side: "left", below: true }, { y: det.alarmThreshold, color: "--critical", width: 1.5, label: `q_EVT = ${fmt(det.alarmThreshold)}` }],
    vlines: [
      tr.onset != null ? { x: tr.onset, color: "--ink", dash: [4, 3], label: `t₀ = ${tr.onset}` } : {},
      det.detected ? { x: det.timeIndex, color: "--critical", width: 2, label: `t_EVT = ${det.timeIndex}`, row: 1 } : {},
    ],
    yDomain: [0, top * 1.05], xLabel: L("sample t", "отсчёт t"),
    tooltip: (i) => ({
      title: `t = ${i}${i < B ? L(" · baseline", " · фон") : ""}`,
      rows: [{ value: fmt(ind[i], 3), label: isNd ? `I_t (top-${Math.min(det.config.topK, r.profile.n_channels)})` : "z_t", color: "--series-1" },
        { value: ind[i] > det.alarmThreshold ? L("above q_EVT", "выше q_EVT") : L("below q_EVT", "ниже q_EVT"), label: "" }],
    }),
  });

  // GPD tail fit on a shared grid: histogram density (step) + fitted density
  const ex = det.excess, gpd = det.gpd;
  if (ex.length) {
    const xmax = Math.max(Math.max(...ex) * 1.1, gpd ? det.alarmThreshold - det.u : 0) * 1.05 || 1;
    const G = 160, bins = Math.max(6, Math.min(16, Math.round(Math.sqrt(ex.length) * 1.5)));
    const counts = new Float64Array(bins);
    for (const y of ex) counts[Math.min(bins - 1, Math.floor((y / xmax) * bins))]++;
    const width = xmax / bins;
    const hist = new Float64Array(G), dens = new Float64Array(G);
    for (let i = 0; i < G; i++) {
      const x = (i / (G - 1)) * xmax;
      hist[i] = counts[Math.min(bins - 1, Math.floor((x / xmax) * bins))] / (ex.length * width);
      dens[i] = gpd ? C.gpdPdf(x, gpd.shape, gpd.scale) : NaN;
    }
    p3.gpd.update({
      n: G, x: (i) => (i / (G - 1)) * xmax,
      series: [{ y: hist, color: "--series-1", width: 1.25, alpha: 0.8 }, { y: dens, color: "--series-2", width: 2 }],
      vlines: gpd ? [{ x: det.alarmThreshold - det.u, color: "--critical", label: "q_EVT − u" }] : [],
      xLabel: "y = I − u",
      tooltip: (i) => ({ title: `y = ${fmt((i / (G - 1)) * xmax, 3)}`, rows: [{ value: fmt(hist[i], 3), label: L("empirical density", "эмпирическая плотность"), color: "--series-1" }, { value: fmt(dens[i], 3), label: L("GPD density", "плотность GPD"), color: "--series-2" }] }),
    });
  }
  const bounded = gpd && gpd.shape < -0.9
    ? L(" ξ ≈ −1 means a bounded tail (GPD → uniform): oscillator values never exceed |sin| ≤ 1, so the baseline has no heavy tail to extrapolate.",
      " ξ ≈ −1 означает ограниченный хвост (GPD → равномерное): значения осцилляторов не превышают |sin| ≤ 1, поэтому у фона нет тяжёлого хвоста для экстраполяции.")
    : "";
  $("s3-gpd-text").textContent = gpd
    ? L(`${ex.length} baseline excesses over u. MLE: ξ = ${fmt(gpd.shape, 3)}, σ = ${fmt(gpd.scale, 3)}. The alarm level is the GPD quantile at (p − q)/(1 − q) = ${fmt(gpd.conditional, 3)}; blue = empirical density, orange = fitted GPD.${bounded}`,
      `${ex.length} превышений фона над u. MLE: ξ = ${fmt(gpd.shape, 3)}, σ = ${fmt(gpd.scale, 3)}. Уровень тревоги — квантиль GPD при (p − q)/(1 − q) = ${fmt(gpd.conditional, 3)}; синяя линия — эмпирическая плотность, оранжевая — подогнанная GPD.${bounded}`)
    : L("Fewer than 5 excesses: the empirical p-quantile of the baseline indicator is used instead of a GPD.", "Меньше 5 превышений: вместо GPD используется эмпирический p-квантиль фонового индикатора.");

  if (isNd && r.ranking) {
    const d = nd(), prob = r.ranking.probabilities, est = r.ranking.source;
    p3.rank.update({
      labels: Array.from({ length: d.p }, (_, j) => short(j)),
      groups: [{ values: prob, color: "--series-1" }],
      emphasis: (i) => (i === est ? 1 : 0.5),
      valueLabels: (i) => i === est || i === d.source,
      marks: (i) => [i === est ? "ŝ" : "", i === d.source ? "★" : ""].filter(Boolean).join(" "),
      tooltip: (i) => ({ title: ch(i), rows: [{ value: fmt(prob[i], 3), label: "P(source)" }, ...C.FEATURE_NAMES.map((f, k) => ({ value: fmt(r.ranking.features[i * 5 + k], 2), label: f }))] }),
    });
    const t0 = det.timeIndex, a = Math.max(0, t0 - 40), b = Math.min(d.n, t0 + 60);
    let zmax = 2;
    for (let t = a; t < b; t++) for (let j = 0; j < d.p; j++) zmax = Math.max(zmax, det.z[t * d.p + j]);
    $("s3-heat-scale").textContent = `|z|: 0 → ${fmt(zmax, 1)}`;
    p3.heat.update({
      rows: d.p, cols: b - a, vmax: zmax,
      value: (row, c) => det.z[(a + c) * d.p + row],
      rowLabel: (row) => (row === d.source ? "★ " : "") + ch(row),
      colLabel: (c) => { const rel = a + c - t0; return rel === 0 ? "t_EVT" : `${rel > 0 ? "+" : ""}${rel}`; },
      xTicks: Array.from({ length: b - a }, (_, c) => c).filter((c) => (a + c - t0) % 20 === 0),
      marks: [{ c: t0 - a, color: "--critical" }, ...(tr.onset != null && tr.onset >= a && tr.onset < b ? [{ c: tr.onset - a, color: "--ink", dash: [3, 3] }] : [])],
      tooltip: (row, c) => ({
        title: `${ch(row)} · t = ${a + c} (${a + c - t0 >= 0 ? "+" : ""}${a + c - t0})`,
        rows: [{ value: fmt(det.z[(a + c) * d.p + row], 2), label: "|z|" }, { value: d.mask[(a + c) * d.p + row] ? L("yes", "да") : L("no", "нет"), label: L("inside the channel's event window", "внутри окна события канала") }],
      }),
    });
    table("s3-features", [L("channel", "канал"), ...C.FEATURE_NAMES, "P"],
      Array.from({ length: d.p }, (_, j) => [ch(j) + (j === est ? " ŝ" : "") + (j === d.source ? " ★" : ""), ...C.FEATURE_NAMES.map((_, k) => fmt(r.ranking.features[j * 5 + k], 2)), fmt(prob[j], 3)]),
      (j) => j === est);
  } else if (isNd) {
    p3.rank.update({ labels: [], groups: [{ values: [], color: "--series-1" }] });
  }

  // Specification sensitivity, as in notebooks */05
  const note = $("s3-spec-note");
  if (isNd) {
    const parts = [1, 2, 3].map((r0) => {
      const res = C.runPipeline(nd(), { evt: { ...evtConfig("nd"), persistence: r0 }, graph: graphConfig() });
      if (!res.detection.detected) return `r=${r0}: ${L("no alarm", "нет тревоги")}`;
      const s0 = res.ranking.source;
      return `r=${r0}: t=${res.detection.timeIndex}, ŝ=${short(s0)} ${s0 === nd().source ? "✓" : "✕"}`;
    });
    note.textContent = L(`Persistence sensitivity (n-d/05): ${parts.join(" · ")}`, `Чувствительность к устойчивости (n-d/05): ${parts.join(" · ")}`);
  } else {
    note.textContent = L("1-D notebook spec (1-d/03): q = 0.95, p = 0.999, r = 3; the baseline ends at the known onset (oracle-assisted).",
      "Спецификация 1-D (1-d/03): q = 0.95, p = 0.999, r = 3; фон заканчивается на известном начале (oracle-assisted).");
  }
};

// ============================================================ 4 — pipeline
let animating = 0;
function flowNodes(svg) { return Object.fromEntries([...svg.querySelectorAll("[data-node]")].map((g) => [g.dataset.node, g])); }
function flowEdges(svg) { return Object.fromEntries([...svg.querySelectorAll("[data-edge]")].map((p) => [p.dataset.edge, p])); }
function pipelineRoute(r) {
  const nodes = ["input", "inspect_input", "check_stationarity", "detect_evt", "decision"];
  const edges = ["input-inspect", "inspect-stationarity", "stationarity-evt", "evt-decision"];
  if (r.plan.stop_reason) { nodes.push("stop"); edges.push("decision-stop"); return { nodes, edges }; }
  nodes.push("build_baseline_graph", "rank_source");
  edges.push("decision-graph", "graph-rank");
  if (r.process) { nodes.push("infer_gnn_gat_process"); edges.push("rank-learned", "learned-output"); } else edges.push("rank-output");
  nodes.push("output");
  return { nodes, edges };
}
function paintFlow(r, upto = Infinity) {
  const svg = $("flow"), nodes = flowNodes(svg), edges = flowEdges(svg), route = pipelineRoute(r);
  for (const [name, g] of Object.entries(nodes)) {
    const index = route.nodes.indexOf(name);
    g.classList.remove("done", "active", "skipped", "stopped");
    if (index < 0) g.classList.add("skipped");
    else if (index < upto) g.classList.add(name === "stop" ? "stopped" : "done");
    else if (index === upto) g.classList.add("active");
  }
  for (const [name, p] of Object.entries(edges)) {
    const index = route.edges.indexOf(name);
    p.classList.toggle("on", index >= 0 && index < upto);
  }
  $("flow-stop-reason").textContent = r.plan.stop_reason || "—";
  return route;
}
function pipelineResult() { return state.case === "1d" ? res1() : resN(state.useModel); }
function renderTrace(r, upto = Infinity) {
  const list = $("s4-trace");
  list.replaceChildren();
  r.trace.forEach((step, i) => {
    const li = el("li", i >= upto ? "pending" : step.action === "stop" ? "stop" : "");
    li.append(el("span", "i", String(i + 1)), el("span", "a", step.action), el("span", "m", step.message));
    list.append(li);
  });
}
function renderPlan(r) {
  const plan = r.plan;
  $("s4-plan").textContent = JSON.stringify({
    route: plan.route, baseline_stationary: plan.baseline_stationary, initial_actions: plan.initial_actions,
    completed_actions: plan.completed_actions, stop_reason: plan.stop_reason,
  }, null, 2);
  const e = r.detection.config, isNd = r.profile.n_channels > 1;
  const lines = [
    "from graph_evt_agent import (",
    "    EVTConfig, GraphConfig, GraphEVTPipeline)",
    "",
    "pipeline = GraphEVTPipeline(",
    `    EVTConfig(baseline_size=${e.baseline},`,
    `              tail_quantile=${e.tailQuantile},`,
    `              alarm_probability=${e.alarmProbability},`,
    `              top_k=${e.topK}, persistence=${e.persistence}),`,
    `    graph=GraphConfig(method="${state.graph.method}",`,
    ...(C.DEPENDENCE_METHODS[state.graph.method]
      ? [`                      edge_rule="${state.graph.edgeRule}", top_k_edges=${state.graph.topK},`,
         `                      max_lag=${state.graph.maxLag}, lag_step=${state.graph.lagStep},`]
      : []),
    `                      edge_threshold=${state.graph.edgeThreshold}),`,
  ];
  if (isNd && r.process) lines.push("    process_model=model,  # section 5 / n-d/09");
  lines.push(")", "result = pipeline.run_detailed(values)", `# values.shape == (${r.profile.n_time}, ${r.profile.n_channels})`, "result.plan.completed_actions");
  $("s4-code").textContent = lines.join("\n");
  const d = r.detection;
  let status = d.detected ? L(`alarm at t = ${d.timeIndex}`, `тревога в t = ${d.timeIndex}`) : L("no alarm", "нет тревоги");
  if (state.case === "nd" && state.nd.magnitude === 0) {
    status += d.detected ? L(" — nothing was injected: a false alarm from background drift", " — ничего не впрыснуто: ложная тревога из-за дрейфа фона") : L(" — correct: nothing was injected", " — верно: ничего не впрыснуто");
  }
  if (r.ranking) status += ` · ŝ = ${r.names[r.ranking.source]}`;
  if (r.process) status += ` · GNN ${short(r.process.gnnSource)} / GAT ${short(r.process.gatSource)}`;
  $("s4-status").textContent = status;
}
renderers.s4 = () => {
  if (animating) return;
  const r = pipelineResult();
  paintFlow(r);
  renderTrace(r);
  renderPlan(r);
};
function animatePipeline() {
  const r = pipelineResult(), token = ++animating;
  const route = pipelineRoute(r);
  renderPlan(r);
  let step = 0;
  const tick = () => {
    if (token !== animating) return;
    paintFlow(r, step);
    const traceIndex = Math.max(0, route.nodes.slice(0, step + 1).filter((n) => !["input", "decision", "output"].includes(n)).length);
    renderTrace(r, traceIndex);
    if (step <= route.nodes.length) { step++; setTimeout(tick, 480); } else { animating = 0; renderers.s4(); }
  };
  tick();
}
$("s4-run").addEventListener("click", animatePipeline);
document.querySelectorAll("[data-scenario]").forEach((b) => b.addEventListener("click", () => {
  const kind = b.dataset.scenario;
  animating = 0;
  if (kind === "1d") state.case = "1d";
  else {
    state.case = "nd";
    if (kind === "nd-none") state.nd.magnitude = 0;
    else if (state.nd.magnitude === 0) state.nd.magnitude = DEFAULTS.nd.magnitude;
  }
  state.useModel = kind === "nd-model";
  if (state.useModel && !model) trainProcessModel(true);
  // Switching the case re-lays out section 3 above; keep this section still.
  const anchor = $("s4"), before = anchor.getBoundingClientRect().top;
  syncControls(); applyCase(); invalidate();
  requestAnimationFrame(() => {
    flush();
    window.scrollBy(0, anchor.getBoundingClientRect().top - before);
    animatePipeline();
  });
}));

// ============================================================ 5 — GNN/GAT
const p5 = {
  ring: new RingGraph("p5-ring", { height: 320 }),
  loss: new LinePlot("p5-loss", { height: 190 }),
  acc: new LinePlot("p5-acc", { height: 190 }),
  compare: new BarPlot("p5-compare", { height: 220 }),
};
let previewModel = null, previewKey = null;
function currentEpisode() {
  const r = resN();
  if (!r.ranking) return null;
  return { r, ep: C.episodeFromDense(r.ranking.features, 5, r.graph.adjacency, nd().source) };
}
function modelFor(ep) {
  if (model) return { m: model, trained: true };
  const key = JSON.stringify([state.nd, evtConfig("nd"), state.graph]);
  if (key !== previewKey) { previewModel = new C.GraphProcessModel({ hiddenDim: state.train.hidden, randomState: state.train.seed }).begin([ep]); previewKey = key; }
  return { m: previewModel, trained: false };
}
function renderMessagePassing() {
  const cur = currentEpisode();
  const info = $("s5-node");
  info.replaceChildren();
  if (!cur) {
    p5.ring.update({ n: 0, label: short, edges: [] });
    info.append(el("p", "hint", L("No alarm on the current n-D recording, so there is no episode to pass messages on. Raise the magnitude in section 2 or relax the spec in section 3.",
      "На текущей n-D записи нет тревоги, поэтому нет эпизода для передачи сообщений. Увеличьте амплитуду в разделе 2 или ослабьте спецификацию в разделе 3.")));
    return;
  }
  const { r, ep } = cur, p = ep.N, source = nd().source;
  const { m, trained } = modelFor(ep);
  const pred = m.predict(ep);
  const mode = state.mp.mode;
  const node = state.mp.node != null && state.mp.node < p ? state.mp.node : r.ranking.source;
  const prob = mode === "gat" ? pred.gatProbabilities : pred.gnnProbabilities;
  const best = argmax(prob), pmax = Math.max(...prob);
  const weightsOf = (i) => {
    const { idx, w } = ep.nbr[i];
    if (mode === "gat") return Array.from(idx, (j, k) => ({ j, w: pred.attention[i][k] }));
    const total = w.reduce((a, b) => a + b, 0);
    return Array.from(idx, (j, k) => ({ j, w: w[k] / total }));
  };
  const focus = weightsOf(node);
  const edges = [];
  for (let a = 0; a < p; a++) for (let b = a + 1; b < p; b++) {
    if (!r.graph.adjacency[a * p + b]) continue;
    const touching = a === node || b === node;
    const other = a === node ? b : a;
    const w = touching ? focus.find((f) => f.j === other)?.w ?? 0 : 0;
    edges.push({ a, b, w: touching ? Math.min(1, 0.15 + 2 * w) : 0.05, color: touching ? (mode === "gat" ? "--series-3" : "--series-2") : "--axis" });
  }
  p5.ring.update({
    n: p, label: short, selected: node,
    fill: (i) => seqColor(prob[i] / pmax), labelColor: (i) => seqInk(prob[i] / pmax),
    ring: (i) => (i === best ? { color: "--ink", width: 3 } : null),
    badge: (i) => (i === source ? "★" : ""),
    edges,
    center: [mode === "gat" ? (trained ? L("GAT attention", "внимание GAT") : L("GAT, untrained", "GAT, не обучена")) : (trained ? "GNN" : L("GNN, untrained", "GNN, не обучена")), L("click a node", "кликните узел")],
    onClick: (i) => commit("mp.node", i),
    tooltip: (i) => ({ title: ch(i) + (i === source ? " ★" : ""), rows: [
      { value: fmt(pred.gnnProbabilities[i], 3), label: "P_GNN", color: "--series-2" },
      { value: fmt(pred.gatProbabilities[i], 3), label: "P_GAT", color: "--series-3" },
      { value: fmt(C.heuristicProbabilities(ep.x, 5)[i], 3), label: L("P_heuristic", "P_эвристика"), color: "--series-1" },
    ] }),
  });
  $("s5-mp-hint").textContent = mode === "gat"
    ? L(`Edges from the selected node are drawn with width ∝ α_ij — what the GAT ${trained ? "learned" : "starts with (random a₁, a₂)"} for this episode. Fill = P_GAT, ring = argmax, ★ = true source.`,
      `Рёбра выбранного узла — ширина ∝ α_ij: то, что GAT ${trained ? "выучила" : "имеет на старте (случайные a₁, a₂)"} на этом эпизоде. Заливка = P_GAT, обводка = argmax, ★ = истинный источник.`)
    : L(`GNN neighbours count equally: Â = D⁻¹(A + I) gives every neighbour weight 1/|N(i)|. Fill = P_GNN, ring = argmax, ★ = true source.${trained ? "" : " Train in the card below."}`,
      `В GNN соседи равноправны: Â = D⁻¹(A + I) даёт каждому вес 1/|N(i)|. Заливка = P_GNN, обводка = argmax, ★ = истинный источник.${trained ? "" : " Обучите в карточке ниже."}`);
  info.append(el("h4", null, `${ch(node)}${node === source ? " ★" : ""}${node === best ? "  (argmax)" : ""}`));
  const raw = Array.from({ length: 5 }, (_, k) => ep.x[node * 5 + k]);
  const agg = new Float64Array(5);
  for (const { j, w } of focus) for (let k = 0; k < 5; k++) agg[k] += w * ep.x[j * 5 + k];
  const tbl = el("table", "data");
  const head = el("tr");
  for (const h of [L("feature", "признак"), "x_i", mode === "gat" ? "Σ α_ij x_j" : "(Âx)_i"]) head.append(el("th", null, h));
  const thead = el("thead"); thead.append(head);
  const tbody = el("tbody");
  C.FEATURE_NAMES.forEach((f, k) => { const tr = el("tr"); tr.append(el("td", null, f), el("td", null, fmt(raw[k], 2)), el("td", null, fmt(agg[k], 2))); tbody.append(tr); });
  tbl.append(thead, tbody);
  info.append(tbl, el("div", "panel-label", mode === "gat" ? L("Attention α_ij over N(i) (sums to 1)", "Внимание α_ij по N(i) (сумма 1)") : L("Mean weights 1/|N(i)|", "Веса среднего 1/|N(i)|")));
  const maxW = Math.max(...focus.map((f) => f.w));
  for (const { j, w } of [...focus].sort((a, b) => b.w - a.w)) {
    const row = el("div", `wbar ${mode}`);
    const bar = el("div", "bar");
    bar.style.width = `${(w / maxW) * 100}%`;
    const holder = el("div"); holder.append(bar);
    row.append(el("span", null, (j === node ? L("self ", "сам ") : "") + ch(j).replace("channel_", "ch ")), holder, el("span", "v", fmt(w, 3)));
    info.append(row);
  }
  // Three rankers on the current episode
  const heur = C.heuristicProbabilities(ep.x, 5);
  const groups = [{ values: heur, color: "--series-1", label: L("heuristic", "эвристика") }];
  if (trained) groups.push({ values: pred.gnnProbabilities, color: "--series-2", label: "GNN" }, { values: pred.gatProbabilities, color: "--series-3", label: "GAT" });
  p5.compare.update({
    labels: Array.from({ length: p }, (_, j) => short(j)), groups, yMax: 1,
    marks: (i) => (i === source ? "★" : ""),
    tooltip: (i) => ({ title: ch(i) + (i === source ? " ★" : ""), rows: groups.map((g) => ({ value: fmt(g.values[i], 3), label: g.label, color: g.color })) }),
  });
  const verdict = (w) => (argmax(w) === source ? "✓" : "✕");
  $("s5-compare-note").textContent = trained
    ? L(`argmax: heuristic ${short(argmax(heur))} ${verdict(heur)} · GNN ${short(pred.gnnSource)} ${verdict(pred.gnnProbabilities)} · GAT ${short(pred.gatSource)} ${verdict(pred.gatProbabilities)}. One episode is an anecdote — the validation table above is the evidence.`,
      `argmax: эвристика ${short(argmax(heur))} ${verdict(heur)} · GNN ${short(pred.gnnSource)} ${verdict(pred.gnnProbabilities)} · GAT ${short(pred.gatSource)} ${verdict(pred.gatProbabilities)}. Один эпизод — анекдот; доказательство — таблица валидации выше.`)
    : L("Only the transparent heuristic until a model is trained.", "Пока модель не обучена, показана только прозрачная эвристика.");
}
function renderCurves(m, plots, statusId, metricsFn) {
  const h = m.history;
  if (!h || !h.epoch.length) return;
  const n = h.epoch.length, x = (i) => h.epoch[i];
  plots.loss.update({
    n, x, xLabel: L("epoch", "эпоха"),
    series: [
      { y: h.gnn_train_loss, color: "--series-2" }, { y: h.gnn_val_loss, color: "--series-2", dash: [5, 4] },
      { y: h.gat_train_loss, color: "--series-3" }, { y: h.gat_val_loss, color: "--series-3", dash: [5, 4] },
    ],
    tooltip: (i) => ({ title: L(`epoch ${h.epoch[i]}`, `эпоха ${h.epoch[i]}`), rows: [
      { value: fmt(h.gnn_train_loss[i], 3), label: L("GNN train", "GNN обучение"), color: "--series-2" }, { value: fmt(h.gnn_val_loss[i], 3), label: L("GNN val", "GNN валидация"), color: "--series-2" },
      { value: fmt(h.gat_train_loss[i], 3), label: L("GAT train", "GAT обучение"), color: "--series-3" }, { value: fmt(h.gat_val_loss[i], 3), label: L("GAT val", "GAT валидация"), color: "--series-3" },
    ] }),
  });
  const heurAcc = metricsFn ? metricsFn() : null;
  plots.acc.update({
    n, x, xLabel: L("epoch", "эпоха"), yDomain: [0, 1.02],
    series: [
      { y: h.gnn_train_accuracy, color: "--series-2" }, { y: h.gnn_val_accuracy, color: "--series-2", dash: [5, 4] },
      { y: h.gat_train_accuracy, color: "--series-3" }, { y: h.gat_val_accuracy, color: "--series-3", dash: [5, 4] },
    ],
    hlines: heurAcc != null ? [{ y: heurAcc, color: "--series-1", dash: [2, 3], label: L(`heuristic (val) ${fmt(heurAcc)}`, `эвристика (вал.) ${fmt(heurAcc)}`) }] : [],
    tooltip: (i) => ({ title: L(`epoch ${h.epoch[i]}`, `эпоха ${h.epoch[i]}`), rows: [
      { value: pct(h.gnn_train_accuracy[i]), label: L("GNN train", "GNN обучение"), color: "--series-2" }, { value: pct(h.gnn_val_accuracy[i]), label: L("GNN val", "GNN валидация"), color: "--series-2" },
      { value: pct(h.gat_train_accuracy[i]), label: L("GAT train", "GAT обучение"), color: "--series-3" }, { value: pct(h.gat_val_accuracy[i]), label: L("GAT val", "GAT валидация"), color: "--series-3" },
    ] }),
  });
  $(statusId).textContent = L(`epoch ${m.step}/${m.config.epochs} · ${m.train.length} train / ${m.validation.length} validation episodes`,
    `эпоха ${m.step}/${m.config.epochs} · ${m.train.length} обучающих / ${m.validation.length} валидационных эпизодов`);
}
function metricsTable(target, report, extraCols = null) {
  if (!report) { $(target).replaceChildren(); return; }
  const methods = [["heuristic", L("heuristic", "эвристика")], ["gnn", "GNN"], ["gat", "GAT"]];
  const best = Math.max(...methods.map(([k]) => report[k].top1));
  table(target, [L("validation", "валидация"), "n", "Top-1", "Top-3", "MRR", "NLL", ...(extraCols ? extraCols.head : [])],
    methods.map(([k, name]) => [name, String(report[k].n), { text: pct(report[k].top1), cls: report[k].top1 === best ? "best" : "" }, pct(report[k].topk), fmt(report[k].mrr, 3), fmt(report[k].nll, 2), ...(extraCols ? extraCols.row(k) : [])]));
}
function buildTrainingEpisodes() {
  const episodes = [];
  const t = state.train, n0 = state.nd;
  const evt = { baseline: 300, tailQuantile: 0.9, alarmProbability: 0.99, topK: 3, persistence: 2 };
  for (let r = 0; r < t.recordings; r++) {
    const rec = C.propagationRecording({ p: n0.p, seed: t.seed * 1000 + r, coupling: n0.coupling, dt: n0.dt, hurst: n0.hurst, magnitude: Math.max(n0.magnitude, 0.5), delay: n0.delay, decay: n0.decay });
    for (const e of C.labelRecording(rec, evt, graphConfig(), `rec_${r}`)) if (e.source !== null) episodes.push(C.episodeFromDense(e.features, 5, e.adjacency, e.source, e.group));
  }
  return episodes;
}
let training = 0;
function trainProcessModel(sync = false) {
  const t = state.train;
  const episodes = buildTrainingEpisodes();
  if (episodes.length < 4) {
    $("s5-train-status").textContent = L("Too few detected episodes — raise the magnitude in section 2.", "Слишком мало обнаруженных эпизодов — увеличьте амплитуду в разделе 2.");
    return;
  }
  const split = C.splitEpisodes(episodes, t.validation, t.seed);
  const m = new C.GraphProcessModel({ hiddenDim: t.hidden, epochs: t.epochs, learningRate: t.lr, randomState: t.seed }).begin(split.train, split.validation);
  const finish = () => {
    const sources = split.validation.map((e) => e.source);
    const preds = split.validation.map((e) => m.predict(e));
    modelReport = {
      heuristic: C.rankingMetrics(split.validation.map((e) => C.heuristicProbabilities(e.x, 5)), sources),
      gnn: C.rankingMetrics(preds.map((q) => q.gnnProbabilities), sources),
      gat: C.rankingMetrics(preds.map((q) => q.gatProbabilities), sources),
    };
    model = m; modelVersion++;
    renderCurves(m, p5, "s5-train-status", () => modelReport.heuristic.top1);
    metricsTable("s5-metrics", modelReport);
    $("s5-train").disabled = false;
    evalDirty = true;
    invalidate("s4", "s5", "s6");
  };
  if (sync) { while (m.epoch()) { /* train now */ } finish(); return; }
  const token = ++training;
  $("s5-train").disabled = true;
  const step = () => {
    if (token !== training) return;
    const start = performance.now();
    let more = true;
    while (more && performance.now() - start < 22) more = m.epoch();
    renderCurves(m, p5, "s5-train-status", null);
    if (more) requestAnimationFrame(step); else finish();
  };
  requestAnimationFrame(step);
}
$("s5-train").addEventListener("click", () => trainProcessModel());
let s5Started = false;
renderers.s5 = () => {
  renderMessagePassing();
  if (model) { renderCurves(model, p5, "s5-train-status", () => modelReport.heuristic.top1); metricsTable("s5-metrics", modelReport); }
  if (!s5Started) { s5Started = true; trainProcessModel(); }
};

// ============================================================ 6 — orchestration
const GUARD = "Опирайся только на JSON. Не изменяй численные результаты. Отделяй статистическую редкость от причинности и явно отмечай ограничения.";
function evidence(r) {
  const d = r.detection;
  let mn = Infinity, mx = -Infinity;
  for (const v of d.indicator) { mn = Math.min(mn, v); mx = Math.max(mx, v); }
  const round = (v, k = 4) => +v.toFixed(k);
  const payload = {
    input_profile: { kind: r.profile.kind, n_time: r.profile.n_time, n_channels: r.profile.n_channels, channel_names: r.profile.n_channels > 4 ? [...r.profile.channel_names.slice(0, 3), "…"] : r.profile.channel_names, missing: 0, regular_time: true },
    execution_plan: r.plan,
    detection: { detected: d.detected, time_index: d.timeIndex, alarm_threshold: round(d.alarmThreshold), indicator_min: round(mn), indicator_max: round(mx), indicator_length: d.indicator.length },
    graph: null, ranking: null,
  };
  if (r.graph) {
    let lo = Infinity, hi = -Infinity;
    for (const v of r.graph.dependence) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    payload.graph = { method: r.graph.method, node_count: r.graph.p, undirected_edge_count: C.edgeCount(r.graph), dependence_min: round(lo), dependence_max: round(hi) };
  }
  if (r.ranking) {
    const k = Math.min(10, r.ranking.order.length);
    payload.ranking = { node_ids: r.ranking.order.slice(0, k), probabilities: r.ranking.order.slice(0, k).map((j) => round(r.ranking.probabilities[j])) };
  }
  if (r.process) payload.learned_process = { gnn_source: r.process.gnnSource, gat_source: r.process.gatSource, gnn_probabilities: Array.from(r.process.gnnProbabilities, (v) => round(v, 3)), gat_probabilities: Array.from(r.process.gatProbabilities, (v) => round(v, 3)) };
  return payload;
}
function teamMessages(r) {
  const ev = evidence(r), d = r.detection, tr = truth(), isNd = r.profile.n_channels > 1;
  const skipReason = !isNd ? ["одномерный вход", "one-dimensional input"] : !d.detected ? ["экстремальное событие не обнаружено", "no extreme event detected"] : null;
  const delay = d.detected ? d.timeIndex - tr.onset : null;
  const top = r.ranking ? r.ranking.order.slice(0, 3).map((j) => `${short(j)} (${fmt(r.ranking.probabilities[j], 2)})`).join(", ") : "";
  const sorted = r.ranking ? Array.from(r.ranking.probabilities).sort((a, b) => b - a) : [];
  const msgs = [
    { node: "input", who: L("Input agent", "Агент входа"), sys: "Ты агент проверки входных данных.",
      reply: L(`Route ${r.plan.route}: ${r.profile.kind} input, ${r.profile.n_time} samples × ${r.profile.n_channels} channel(s); regular time axis, no missing values. Baseline of ${d.config.baseline} samples is ${r.plan.baseline_stationary ? "approximately stationary" : "non-stationary"} by the planner's rule.`,
        `Маршрут ${r.plan.route}: вход ${r.profile.kind}, ${r.profile.n_time} отсчётов × ${r.profile.n_channels} канал(ов); регулярная ось времени, пропусков нет. Фон из ${d.config.baseline} отсчётов по правилу планировщика ${r.plan.baseline_stationary ? "приблизительно стационарен" : "нестационарен"}.`) },
    { node: "evt", who: L("EVT agent", "Агент EVT"), sys: "Ты агент EVT-детекции.",
      reply: d.detected
        ? L(`Persistent POT/GPD exceedance at t = ${d.timeIndex} (threshold ${fmt(d.alarmThreshold, 3)}, indicator ${fmt(ev.detection.indicator_min, 2)}–${fmt(ev.detection.indicator_max, 2)}); ${tr.onset == null ? "no event was injected, so this is a false alarm" : `${delay >= 0 ? `${delay} samples after` : `${-delay} samples before`} the labelled onset ${tr.onset}`}. This is statistical rarity relative to the baseline, not evidence of a cause.`,
          `Устойчивое превышение POT/GPD в t = ${d.timeIndex} (порог ${fmt(d.alarmThreshold, 3)}, индикатор ${fmt(ev.detection.indicator_min, 2)}–${fmt(ev.detection.indicator_max, 2)}); ${tr.onset == null ? "событие не впрыскивалось, значит, это ложная тревога" : `${delay >= 0 ? `через ${delay} отсчётов после` : `за ${-delay} отсчётов до`} размеченного начала ${tr.onset}`}. Это статистическая редкость относительно фона, а не доказательство причины.`)
        : L(`No persistent exceedance of ${fmt(d.alarmThreshold, 3)} after the baseline; the route stops with no_evt_detected.`, `Нет устойчивого превышения ${fmt(d.alarmThreshold, 3)} после фона; маршрут останавливается: no_evt_detected.`) },
    { node: "graph", who: L("Graph agent", "Агент графа"), sys: "Ты агент графовых зависимостей.", skip: skipReason,
      reply: r.graph ? L(`${ev.graph.method}: ${ev.graph.undirected_edge_count} undirected edges among ${ev.graph.node_count} nodes, dependence ${fmt(ev.graph.dependence_min, 2)}–${fmt(ev.graph.dependence_max, 2)}. Built on the baseline only and frozen before t_EVT, so the event cannot leak into the edges. The graph is a dependence hypothesis, not a causal map.`,
        `${ev.graph.method}: ${ev.graph.undirected_edge_count} неориентированных рёбер на ${ev.graph.node_count} узлах, зависимость ${fmt(ev.graph.dependence_min, 2)}–${fmt(ev.graph.dependence_max, 2)}. Построен только по фону и зафиксирован до t_EVT, поэтому событие не утекает в рёбра. Граф — гипотеза зависимости, а не причинная карта.`) : "" },
    { node: "loc", who: L("Localization agent", "Агент локализации"), sys: "Ты агент локализации.", skip: skipReason,
      reply: r.ranking ? L(`Top candidates: ${top}; margin ${fmt(sorted[0] - sorted[1], 2)}.${r.process ? ` Learned models: GNN → ${short(r.process.gnnSource)}, GAT → ${short(r.process.gatSource)}.` : ""} The ranking rewards early, strong responses supported by graph neighbours; it is a hypothesis about the initial source, not proof of a physical cause.`,
        `Лидеры: ${top}; отрыв ${fmt(sorted[0] - sorted[1], 2)}.${r.process ? ` Обученные модели: GNN → ${short(r.process.gnnSource)}, GAT → ${short(r.process.gatSource)}.` : ""} Ранжирование поощряет ранний сильный отклик, поддержанный соседями по графу; это гипотеза о начальном источнике, а не доказательство физической причины.`) : "" },
  ];
  const est = r.ranking ? r.ranking.source : null;
  msgs.push({ node: "coord", who: L("Coordinator", "Координатор"), sys: "Ты координатор команды.", final: true,
    reply: !d.detected ? L("No extreme event relative to the chosen baseline. Nothing to localize; consider the baseline and spec before concluding there is no event.", "Экстремального события относительно выбранного фона нет. Локализовать нечего; прежде чем утверждать отсутствие события, проверьте фон и спецификацию.")
      : !isNd ? L(`Extreme event detected at t = ${d.timeIndex}. With one channel the source is not identifiable; report detection time and tail probability, or use a temporal graph to localize the onset window.`, `Экстремальное событие обнаружено в t = ${d.timeIndex}. С одним каналом источник не идентифицируем; сообщите момент детекции и хвостовую вероятность или используйте временной граф для локализации окна начала.`)
      : L(`Event at t = ${d.timeIndex}; estimated initial source ${ch(est)} (P = ${fmt(r.ranking.probabilities[est], 2)})${tr.source != null ? `, which ${est === tr.source ? "matches" : "does not match"} the synthetic label ${ch(tr.source)}` : ""}. Check robustness to persistence, tail quantile and graph method before any conclusion; one run is not a benchmark.`,
        `Событие в t = ${d.timeIndex}; оценка начального источника — ${ch(est)} (P = ${fmt(r.ranking.probabilities[est], 2)})${tr.source != null ? `, что ${est === tr.source ? "совпадает" : "не совпадает"} с синтетической меткой ${ch(tr.source)}` : ""}. Перед выводами проверьте устойчивость к persistence, квантилю хвоста и методу графа; один запуск — не benchmark.`) });
  return msgs;
}
function renderTranscript(msgs, upto = Infinity) {
  const box = $("s6-transcript");
  box.replaceChildren();
  msgs.forEach((m, i) => {
    const card = el("div", `msg${m.skip ? " skip" : ""}${m.final ? " final" : ""}${i >= upto ? " hidden" : ""}`);
    const who = el("div", "who");
    who.append(el("b", null, m.who), el("span", "sys", `system: "${m.sys} ${GUARD.slice(0, 38)}…"`));
    const reply = el("div", "reply");
    reply.textContent = m.skip ? `Пропущено: ${m.skip[0]}.${lang === "en" ? ` — skipped: ${m.skip[1]}.` : ""}` : m.reply;
    card.append(who, reply);
    box.append(card);
  });
}
function paintTeam(msgs, upto = Infinity) {
  const svg = $("team"), nodes = flowNodes(svg), edges = flowEdges(svg);
  const order = ["pipeline", "evidence", "input", "evt", "graph", "loc", "coord", "report"];
  const skipped = new Set(msgs.filter((m) => m.skip).map((m) => m.node));
  order.forEach((name, i) => {
    const g = nodes[name];
    g.classList.remove("done", "active", "skipped");
    if (skipped.has(name)) g.classList.add("skipped");
    else if (i < upto) g.classList.add("done");
    else if (i === upto) g.classList.add("active");
  });
  const edgeStep = { "pipe-evidence": 1, "evidence-input": 2, "evidence-evt": 3, "evidence-graph": 4, "evidence-loc": 5, "input-coord": 6, "evt-coord": 6, "graph-coord": 6, "loc-coord": 6, "coord-report": 7 };
  for (const [name, p] of Object.entries(edges)) {
    const target = name.split("-")[1], source = name.split("-")[0];
    const dead = skipped.has(target) || skipped.has(source);
    p.classList.toggle("on", !dead && edgeStep[name] <= upto);
  }
}
let teamAnimating = 0;
function renderTeam() {
  const r = state.case === "1d" ? res1() : resN(!!model);
  $("s6-evidence").textContent = JSON.stringify(evidence(r), null, 2);
  $("s6-evidence-case").textContent = state.case === "1d" ? "1-D" : "n-D";
  if (teamAnimating) return;
  const msgs = teamMessages(r);
  renderTranscript(msgs);
  paintTeam(msgs);
}
$("s6-team-run").addEventListener("click", () => {
  const r = state.case === "1d" ? res1() : resN(!!model);
  const msgs = teamMessages(r), token = ++teamAnimating;
  let step = 0;
  const tick = () => {
    if (token !== teamAnimating) return;
    paintTeam(msgs, step);
    renderTranscript(msgs, Math.max(0, step - 1));
    if (step < 8) { step++; setTimeout(tick, 520); } else { teamAnimating = 0; renderTeam(); }
  };
  tick();
});

const OUTCOME_STYLE = {
  hit: { icon: "✓", en: "hit", ru: "попадание" },
  correct_rejection: { icon: "○", en: "correct rejection", ru: "верный отказ" },
  miss: { icon: "✕", en: "miss", ru: "пропуск" },
  early_alarm: { icon: "«", en: "early alarm", ru: "ранняя тревога" },
  false_alarm: { icon: "!", en: "false alarm", ru: "ложная тревога" },
};
let evalDirty = true, evalCases = null;
function runEvaluation() {
  const b = state.evalb, rng = C.makeRng(b.seed, "batch");
  const cases = [];
  for (let i = 0; i < b.cases; i++) {
    const is1d = rng.uniform() < b.share1d, hasEvent = rng.uniform() >= b.shareNone, onset = rng.int(330, 450);
    // Oracle: the baseline ends at the (pseudo-)onset, as in notebooks 07/10.
    const baseline = b.oracle ? onset : 300;
    if (is1d) {
      const s = C.additiveSeries({ ...state.sig, n: 600, seed: b.seed * 1000 + i, onset, duration: 60, magnitude: hasEvent ? state.sig.magnitude : 0 });
      cases.push({ id: `case_${i}`, data: C.fromSeries(s.values), eventTime: hasEvent ? onset : null, source: null, opts: { evt: { ...evtConfig("1d"), baseline } } });
    } else {
      const source = rng.int(0, state.nd.p - 1);
      const d = C.propagationSeries({ ...state.nd, n: 600, seed: b.seed * 1000 + i, source, onset, duration: 30, magnitude: hasEvent ? Math.max(state.nd.magnitude, 0.5) : 0 });
      cases.push({ id: `case_${i}`, data: d, eventTime: hasEvent ? onset : null, source: hasEvent ? source : null, opts: { evt: { ...evtConfig("nd"), baseline }, graph: graphConfig(), processModel: model } });
    }
  }
  evalCases = cases.map((c) => C.evaluateCase(c, c.opts, b.earlyTolerance));
  evalDirty = false;
}
function renderEvaluation() {
  if (evalDirty || !evalCases) runEvaluation();
  const legend = $("s6-outcome-legend");
  legend.replaceChildren();
  for (const [key, s] of Object.entries(OUTCOME_STYLE)) {
    const k = el("span", "key");
    const sw = el("span", `case-chip ${key}`, s.icon);
    sw.style.cssText = "width:20px;height:20px;font-size:11px;border-width:2px";
    k.append(sw, el("span", null, lang === "ru" ? s.ru : s.en));
    legend.append(k);
  }
  const grid = $("s6-cases");
  grid.replaceChildren();
  for (const c of evalCases) {
    const chip = el("div", `case-chip ${c.outcome}`, OUTCOME_STYLE[c.outcome].icon);
    chip.append(el("span", "r", c.route === "1-d" ? "1" : "n"));
    const parts = [`${c.id} · ${c.route} · ${lang === "ru" ? OUTCOME_STYLE[c.outcome].ru : OUTCOME_STYLE[c.outcome].en}`,
      `${L("true onset", "истинное начало")}: ${c.eventTime ?? "—"} · ${L("alarm", "тревога")}: ${c.detected ?? "—"}${c.delay != null ? ` (+${c.delay})` : ""}`];
    if (c.source != null) parts.push(`${L("true source", "истинный источник")}: ${short(c.source)} · ${Object.entries(c.predicted).map(([m, v]) => `${m} → ${short(v)}${c.ranks[m] ? ` (rank ${c.ranks[m]})` : ""}`).join(", ")}`);
    if (c.stop_reason) parts.push(`stop_reason: ${c.stop_reason}`);
    chip.title = parts.join("\n");
    chip.tabIndex = 0;
    chip.setAttribute("aria-label", parts.join(". "));
    grid.append(chip);
  }
  const k = state.evalb.k, summary = C.summarize(evalCases, k);
  const routes = Object.keys(summary);
  const metrics = [
    ["cases", L("cases", "случаев")], ["hit", L("hit", "попадание")], ["miss", L("miss", "пропуск")], ["early_alarm", L("early alarm", "ранняя тревога")],
    ["false_alarm", L("false alarm", "ложная тревога")], ["correct_rejection", L("correct rejection", "верный отказ")],
    ["detection_rate", L("detection rate", "доля обнаружений")], ["false_alarm_rate", L("false-alarm rate", "доля ложных тревог")], ["mean_delay", L("mean delay", "средняя задержка")],
    ...["heuristic", "gnn", "gat"].flatMap((m) => [[`${m}_n`, `${m} n`], [`${m}_top1`, `${m} Top-1`], [`${m}_top${k}`, `${m} Top-${k}`], [`${m}_mrr`, `${m} MRR`]]),
  ];
  const show = (key, v) => (v == null || (typeof v === "number" && !Number.isFinite(v)) ? "–" : /rate|top|mrr/.test(key) ? fmt(v, 2) : key === "mean_delay" ? fmt(v, 1) : String(v));
  table("s6-summary", [L("summary()", "summary()"), ...routes],
    metrics.filter(([key]) => routes.some((r) => key in summary[r])).map(([key, name]) => [name, ...routes.map((r) => show(key, summary[r][key]))]));
}
$("s6-eval-run").addEventListener("click", () => { evalDirty = true; renderEvaluation(); });
renderers.s6 = () => { renderTeam(); evalDirty = true; renderEvaluation(); };

// ============================================================ 7 — graph hypotheses
const METHODS7 = ["ar", "dfa", "kuramoto", "ensemble", "corr", "partial", "xcorr", "pwxcorr", "granger"];
const p7 = Object.fromEntries(METHODS7.map((m) => [m, new RingGraph(`p7-${m}`, { height: 250 })]));
renderers.s7 = () => {
  const d = nd(), r = resN(), det = r.detection, B = det.config.baseline, base = C.slice(d, 0, B);
  const stationary = C.approximatelyStationary(base);
  const rows = [];
  const tiles = $("s7-tiles");
  tiles.replaceChildren(
    tile(L("Baseline stationarity", "Стационарность фона"), stationary ? L("≈ stationary", "≈ стационарен") : L("non-stationary", "нестационарен"), L("4 chunks: mean range < σ, variance ratio < 4", "4 куска: размах средних < σ, отношение дисперсий < 4")),
    tile(L("auto picks", "auto выбирает"), stationary ? "AR" : "DFA ∩ Kuramoto", L("planner rule from the method", "правило планировщика из метода")),
    tile(L("Alarm used for ranking", "Тревога для ранжирования"), det.detected ? `t = ${det.timeIndex}` : L("none", "нет"), L(`baseline B = ${B}`, `фон B = ${B}`)),
  );
  for (const method of METHODS7) {
    const g = C.buildGraph(base, { ...graphConfig(), method });
    const ranking = det.detected ? C.rankSources(d, det.timeIndex, g.adjacency, det.location, det.scale) : null;
    const prob = ranking ? ranking.probabilities : new Float64Array(d.p);
    const pmax = Math.max(1e-9, ...prob);
    const edges = [];
    let depSum = 0;
    for (let a = 0; a < d.p; a++) for (let b = a + 1; b < d.p; b++) {
      depSum += g.dependence[a * d.p + b];
      if (g.adjacency[a * d.p + b]) edges.push({ a, b, w: Math.max(0.05, Math.min(1, g.dependence[a * d.p + b])), color: "--muted" });
    }
    const pairs = (d.p * (d.p - 1)) / 2;
    p7[method].update({
      n: d.p, label: short,
      fill: (i) => seqColor(prob[i] / pmax), labelColor: (i) => seqInk(prob[i] / pmax),
      ring: (i) => (ranking && i === ranking.source ? { color: "--ink", width: 3 } : null),
      badge: (i) => (i === d.source ? "★" : ""),
      edges,
      tooltip: (i) => ({ title: ch(i) + (i === d.source ? " ★" : ""), rows: [
        { value: fmt(prob[i], 3), label: "P(source)" },
        { value: String(edges.filter((e) => e.a === i || e.b === i).length), label: L("edges", "рёбер") },
      ] }),
    });
    document.querySelector(`[data-g="${method}"]`).textContent = L(`${edges.length} edges`, `${edges.length} рёбер`);
    const rank = ranking ? 1 + Array.from(prob).filter((v) => v > prob[d.source]).length : null;
    rows.push([g.method, String(edges.length), fmt(edges.length / pairs, 2), fmt(depSum / pairs, 3), ranking ? ch(ranking.source) : "–", ranking ? fmt(prob[d.source], 3) : "–", rank == null ? "–" : { text: String(rank), cls: rank === 1 ? "best" : "" }]);
  }
  table("s7-table", [L("graph", "граф"), L("edges", "рёбра"), L("density", "плотность"), L("mean dependence", "средняя зависимость"), "ŝ", L("P(true source)", "P(ист. источник)"), L("rank of true", "ранг истинного")], rows);
};

// ============================================================ 8 — temporal graph
const p8 = {
  series: new LinePlot("p8-series", { height: 170, group: "s8" }),
  pred: new LinePlot("p8-pred", { height: 150, group: "s8" }),
  loss: new LinePlot("p8-loss", { height: 180 }),
  acc: new LinePlot("p8-acc", { height: 180 }),
};
const temporalConfig = () => ({ windowSize: state.tg.windowSize, stride: state.tg.stride, neighborhood: state.tg.neighborhood, baseline: 300, context: state.tg.context, arOrder: 8, horizons: [32, 64, 128] });
let temporalKey = null;
function drawNodeStrip(graph, target, preds) {
  const canvas = $("p8-nodes"), g = p8.series.g;
  if (!g) return;
  const dpr = window.devicePixelRatio || 1, width = canvas.parentElement.clientWidth, height = 76;
  canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const w = state.tg.windowSize, cx = (i) => g.px(graph.starts[i] + w / 2), y = 30;
  let pk = 1;
  for (let i = 0; i < graph.N; i++) pk = Math.max(pk, graph.features[i * graph.F]);
  ctx.strokeStyle = color("--axis"); ctx.lineWidth = 1;
  for (let i = 0; i < graph.N; i++) for (const j of graph.nbr[i].idx) {
    if (j <= i) continue;
    const a = cx(i), b = cx(j);
    ctx.beginPath(); ctx.moveTo(a, y); ctx.quadraticCurveTo((a + b) / 2, y - 6 - 5 * (j - i), b, y); ctx.stroke();
  }
  const r = Math.max(1.6, Math.min(4, (g.px(state.tg.stride) - g.px(0)) / 2.4));
  for (let i = 0; i < graph.N; i++) {
    ctx.fillStyle = seqColor(Math.log1p(graph.features[i * graph.F]) / Math.log1p(pk));
    ctx.beginPath(); ctx.arc(cx(i), y, r, 0, 2 * Math.PI); ctx.fill();
  }
  ctx.strokeStyle = color("--series-2"); ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(cx(target), y, r + 3, 0, 2 * Math.PI); ctx.stroke();
  ctx.font = '10px system-ui, sans-serif'; ctx.textAlign = "center"; ctx.textBaseline = "top";
  preds.forEach(([name, idx, tok], k) => {
    ctx.fillStyle = color(tok);
    ctx.fillText(`▲ ${name}`, cx(idx), y + r + 3 + k * 11);
  });
  ctx.fillStyle = color("--muted"); ctx.textAlign = "left";
  ctx.fillText(L(`${graph.N} nodes · ${graph.F} features`, `${graph.N} узлов · ${graph.F} признаков`), g.left, 2);
}
function renderTemporal() {
  const s = sig(), cfg = temporalConfig();
  const graph = C.temporalGraph(s.values, cfg);
  const target = C.temporalEpisode(graph, s.onset, cfg.windowSize).source;
  const w = cfg.windowSize, ts = graph.starts[target];
  p8.series.update({
    n: s.n, series: [{ y: s.values, color: "--series-1", width: 1.1 }],
    bands: [{ x0: 0, x1: cfg.baseline, color: "--band-neutral" }, { x0: ts, x1: ts + w, color: "--band" }],
    vlines: [{ x: s.onset, color: "--ink", dash: [4, 3], label: `t₀ = ${s.onset}` }], hideX: true,
    tooltip: (i) => ({ title: `t = ${i} · ${L("window", "окно")} #${Math.floor(i / cfg.stride)}`, rows: [{ value: fmt(s.values[i]), label: "x(t)", color: "--series-1" }] }),
  });
  const fresh = temporalModel && temporalKey === JSON.stringify([cfg.windowSize, cfg.stride, cfg.neighborhood, cfg.context]);
  const preds = [];
  const ep = C.temporalEpisode(graph, s.onset, w);
  const heur = C.heuristicProbabilities(graph.features, graph.F);
  preds.push([L("heuristic", "эвристика"), argmax(heur), "--series-1"]);
  if (fresh) {
    const q = temporalModel.predict(ep);
    preds.push(["GNN", q.gnnSource, "--series-2"], ["GAT", q.gatSource, "--series-3"]);
  }
  let lo = Infinity, hi = -Infinity;
  for (const v of s.values) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const span = hi - lo || 1, laneH = span / preds.length;
  p8.pred.update({
    n: s.n, series: [{ y: s.values, color: "--muted", width: 1 }], yDomain: [lo, hi],
    bands: preds.map(([, idx, tok], k) => ({ x0: graph.starts[idx], x1: graph.starts[idx] + w, y0: hi - (k + 1) * laneH, y1: hi - k * laneH, color: tok })),
    vlines: [{ x: s.onset, color: "--ink", dash: [4, 3] }], xLabel: L("sample t", "отсчёт t"),
    tooltip: (i) => ({ title: `t = ${i}`, rows: preds.map(([name, idx, tok]) => ({ value: `[${graph.starts[idx]}, ${graph.starts[idx] + w})`, label: name, color: tok })) }),
  });
  requestAnimationFrame(() => drawNodeStrip(graph, target, preds));
  const describe = ([name, idx]) => {
    const a = graph.starts[idx], hit = a <= s.onset && s.onset < a + w, inEvent = a < s.onset + s.duration && a + w > s.onset;
    return `${name} → [${a}, ${a + w}) ${hit ? L("contains t₀ ✓", "содержит t₀ ✓") : inEvent ? L("inside the event, not the onset", "внутри события, но не начало") : L("outside the event ✕", "вне события ✕")}`;
  };
  $("s8-pred-note").textContent = `${L("Target", "Цель")}: [${ts}, ${ts + w}) · ${preds.map(describe).join(" · ")}${fresh ? "" : L(" · train below to add GNN/GAT", " · обучите ниже, чтобы добавить GNN/GAT")}`;
  if (cfg.baseline >= s.onset) $("s8-pred-note").textContent += L(" · ⚠ onset is inside the 300-sample baseline", " · ⚠ начало внутри фона из 300 отсчётов");
}
let temporalTraining = 0;
function trainTemporal() {
  const cfg = temporalConfig(), t = state.tg;
  const crop = C.makeRng(42, "crop");
  const episodes = [];
  for (let r = 0; r < t.records; r++) {
    const s = C.additiveSeries({ ...state.sig, n: 1500, onset: null, duration: null, seed: 2000 + r });
    const c = crop.int(0, 499);
    const values = s.values.slice(c);
    const g = C.temporalGraph(values, cfg);
    episodes.push(C.temporalEpisode(g, s.onset - c, cfg.windowSize, `rec_${r}`));
  }
  const split = C.splitEpisodes(episodes, 0.25, 42);
  const m = new C.GraphProcessModel({ hiddenDim: t.hidden, epochs: t.epochs, learningRate: 0.02, randomState: 42 }).begin(split.train, split.validation);
  const token = ++temporalTraining;
  $("s8-train").disabled = true;
  const step = () => {
    if (token !== temporalTraining) return;
    const start = performance.now();
    let more = true;
    while (more && performance.now() - start < 24) more = m.epoch(2);
    renderCurves(m, p8, "s8-train-status", null);
    if (more) { requestAnimationFrame(step); return; }
    const sources = split.validation.map((e) => e.source);
    const preds = split.validation.map((e) => m.predict(e));
    const lists = { heuristic: split.validation.map((e) => C.heuristicProbabilities(e.x, e.F)), gnn: preds.map((q) => q.gnnProbabilities), gat: preds.map((q) => q.gatProbabilities) };
    temporalReport = Object.fromEntries(Object.entries(lists).map(([k, v]) => [k, { ...C.rankingMetrics(v, sources), within1: v.filter((w, e) => Math.abs(argmax(w) - sources[e]) <= 1).length / sources.length }]));
    temporalModel = m;
    temporalKey = JSON.stringify([cfg.windowSize, cfg.stride, cfg.neighborhood, cfg.context]);
    renderCurves(m, p8, "s8-train-status", () => temporalReport.heuristic.top1);
    metricsTable("s8-metrics", temporalReport, { head: [L("±1 window", "±1 окно")], row: (k) => [pct(temporalReport[k].within1)] });
    $("s8-train").disabled = false;
    renderTemporal();
  };
  requestAnimationFrame(step);
}
$("s8-train").addEventListener("click", trainTemporal);
let s8Started = false;
renderers.s8 = () => {
  renderTemporal();
  if (temporalModel) { renderCurves(temporalModel, p8, "s8-train-status", () => temporalReport.heuristic.top1); metricsTable("s8-metrics", temporalReport, { head: [L("±1 window", "±1 окно")], row: (k) => [pct(temporalReport[k].within1)] }); }
  if (!s8Started) { s8Started = true; trainTemporal(); }
};

// ============================================================ 9 — DFA onset (1-D)
const DON_COLORS = ["--series-1", "--series-2", "--series-3"];
function donConfig(d) {
  const scales = d.scales.split(",").map(Number);
  let window = Number(d.window);
  const bumped = window < 4 * Math.max(...scales);
  if (bumped) window = 4 * Math.max(...scales);
  const c = { ...DFA_DEFAULTS, scales, window, arOrder: d.arOrder, statistic: d.statistic, rule: d.rule, lookback: d.lookback,
    calibration: d.calibration, refine: d.refine };
  return { c, bumped };
}
function donSeries(d, sigParams, seed = d.seed, withEvent = true) {
  if (d.source === "pulse") return shortPulse({ amplitude: withEvent ? d.amplitude : 0, seed });
  if (d.source === "sig") {
    const s = C.additiveSeries({ ...sigParams, seed, use: { ...sigParams.use, fractal: withEvent && sigParams.use.fractal } });
    return { x: Float64Array.from(s.values), event: Float64Array.from(s.fractal), onset: withEvent && sigParams.use.fractal ? s.onset : null };
  }
  const magnitude = d.source === "noise" || !withEvent ? 0 : d.magnitude;
  return hurstBurst({ magnitude, deltaHurst: d.deltaH, rise: d.rise, background: d.background, seed });
}
const donMaxBaseline = () => {
  const n = state.don.source === "sig" ? state.sig.n : state.don.source === "pulse" ? 600 : 640;
  const onset = state.don.source === "sig" ? state.sig.onset : state.don.source === "pulse" ? 420 : state.don.source === "hurst" ? 440 : n;
  return Math.min(onset, n - donConfig(state.don).c.window - 1);
};
const getDon = memo((d, sigParams) => {
  const { c, bumped } = donConfig(d);
  const series = donSeries(d, sigParams);
  const x = series.x, n = x.length;
  const B = Math.max(minBaseline(c), Math.min(d.baseline, n - c.window - 1));
  const evt = { baseline: B, tailQuantile: 0.95, alarmProbability: d.alarmProbability, persistence: d.persistence };
  const det = detectDfa(x, evt, c);
  const ref = refineOnset(x, det, evt, c);
  const amp = c.rule === "amplitude" ? det : detectDfa(x, evt, { ...c, rule: "amplitude" });
  const cusum = amp.detected ? energyCusumOnset(x, B, amp.alarmTime, amp.decisionTime, { lookback: c.lookback, arOrder: c.arOrder }) : null;
  return { x, n, series, c, bumped, B, evt, det, ref, amp, cusum };
});
const p9 = {
  series: new LinePlot("p9-series", { height: 220, group: "s9", onHover: (i) => setProbe(i) }),
  logf: new LinePlot("p9-logf", { height: 150, group: "s9", onHover: (i) => setProbe(i) }),
  alpha: new LinePlot("p9-alpha", { height: 110, group: "s9", onHover: (i) => setProbe(i) }),
  amp: new LinePlot("p9-amp", { height: 120, group: "s9", onHover: (i) => setProbe(i) }),
  d: new LinePlot("p9-d", { height: 140, group: "s9", onHover: (i) => setProbe(i) }),
  contrast: new LinePlot("p9-contrast", { height: 210 }),
  loglog: new LinePlot("p9-loglog", { height: 210 }),
};
let donProbe = null, donBench = null, donSweep = null, donHeat = null;
function setProbe(i) { donProbe = i; renderDonProbe(); }
const sgn = (v) => (v == null ? "–" : `${v >= 0 ? "+" : ""}${v}`);
const errOf = (t, r) => (t == null || r.series.onset == null ? null : t - r.series.onset);
function applyDfaSource() {
  document.querySelectorAll("[data-dfa-src]").forEach((node) => { node.hidden = !node.dataset.dfaSrc.split(" ").includes(state.don.source); });
}

renderers.s9 = () => {
  const r = getDon(state.don, state.sig), { x, n, series, c, B, det, ref, amp, cusum } = r;
  const t0 = series.onset;
  const unit = L("samples", "отсчётов");
  $("s9-tiles").replaceChildren(
    tile(L("True onset t*", "Истинное начало t*"), t0 == null ? "—" : String(t0), t0 == null ? L("no event injected", "событие не впрыснуто") : L(`baseline B = ${B}`, `фон B = ${B}`)),
    tile(L("Amplitude run start", "Начало амплитудной серии"), det.ampTime == null ? "—" : sgn(errOf(det.ampTime, r)), det.ampTime == null ? L("no amplitude alarm", "нет амплитудной тревоги") : L(`t = ${det.ampTime}; error vs t*`, `t = ${det.ampTime}; ошибка к t*`), t0 != null && det.ampTime != null && det.ampTime < t0 ? "bad" : ""),
    tile(L("DFA run start", "Начало серии DFA"), det.dfaTime == null ? "—" : sgn(errOf(det.dfaTime, r)), det.dfaTime == null ? L("no DFA alarm", "нет тревоги DFA") : L(`t = ${det.dfaTime}`, `t = ${det.dfaTime}`), t0 != null && det.dfaTime != null && det.dfaTime < t0 ? "bad" : ""),
    tile(L(`Alarm, rule "${c.rule}"`, `Тревога, правило «${c.rule}»`), det.detected ? String(det.alarmTime) : "—", det.detected ? L(`decided at τ_r = ${det.decisionTime}`, `решение в τ_r = ${det.decisionTime}`) : L("no alarm", "тревоги нет")),
    tile(L("Refined onset t̂", "Уточнённое начало t̂"), ref.onsetTime == null ? "—" : sgn(errOf(ref.onsetTime, r)), ref.onsetTime == null ? "" : L(`t̂ = ${ref.onsetTime}; ${ref.method === "dfa" ? "DFA contrast accepted" : "fallback τ_r − r + 1"}`, `t̂ = ${ref.onsetTime}; ${ref.method === "dfa" ? "контраст DFA принят" : "запасной τ_r − r + 1"}`), ref.method === "dfa" ? "ok" : ""),
    tile(L("Energy CUSUM onset", "Начало по CUSUM энергии"), cusum == null ? "—" : sgn(errOf(cusum, r)), cusum == null ? L("needs an amplitude alarm", "нужна амплитудная тревога") : `t = ${cusum}`),
  );

  const bands = [{ x0: 0, x1: B, color: "--band-neutral" }];
  if (t0 != null) {
    let last = t0;
    for (let t = t0; t < n; t++) if (series.event[t] !== 0) last = t;
    bands.push({ x0: t0, x1: last, color: "--band" });
  }
  const marks = [
    t0 != null && { x: t0, color: "--ink", dash: [4, 3], label: "t*", row: 0 },
    det.ampTime != null && { x: det.ampTime, color: "--series-2", label: L("amp", "амп."), row: 1 },
    det.dfaTime != null && { x: det.dfaTime, color: "--series-7", label: "DFA", row: 2 },
    ref.onsetTime != null && { x: ref.onsetTime, color: "--series-3", width: 2.5, label: "t̂", row: 3 },
    cusum != null && { x: cusum, color: "--muted", dash: [5, 3], label: "CUSUM", row: 4 },
  ].filter(Boolean);
  const tStar = t0 == null ? [] : [{ x: t0, color: "--ink", dash: [4, 3] }];
  const tip = (extra) => (i) => ({ title: `t = ${i}${i < B ? L(" · baseline", " · фон") : ""}`, rows: [
    { value: fmt(x[i], 3), label: "x", color: "--series-1" }, ...extra(i),
  ] });
  p9.series.update({ n, series: [{ y: x, color: "--series-1", width: 1 }], bands, vlines: marks, xLabel: L("sample t", "отсчёт t"),
    tooltip: tip((i) => (series.event[i] ? [{ value: fmt(series.event[i], 3), label: L("injected event", "впрыснутое событие"), color: "--series-2" }] : [])) });
  const roll = det.roll;
  $("s9-logf-legend").replaceChildren(...c.scales.map((s, k) => {
    const key = el("span", "key"), sw = el("span", "swatch line");
    sw.style.background = `var(${DON_COLORS[k]})`;
    key.append(sw, el("span", null, `log F(${s})`));
    return key;
  }));
  p9.logf.update({ n, series: roll.logF.map((y, k) => ({ y, color: DON_COLORS[k], width: 1.25 })), bands: bands.slice(0, 1), vlines: tStar, hideX: false,
    tooltip: (i) => ({ title: `t = ${i}`, rows: roll.logF.map((y, k) => ({ value: fmt(y[i], 3), label: `log F(${c.scales[k]})`, color: DON_COLORS[k] })) }) });
  p9.alpha.update({ n, series: [{ y: roll.alpha, color: "--ink", width: 1.25 }], hlines: [{ y: 0.5, color: "--muted", dash: [3, 3], label: "α = 0.5" }], bands: bands.slice(0, 1), vlines: tStar,
    tooltip: (i) => ({ title: `t = ${i}`, rows: [{ value: fmt(roll.alpha[i], 3), label: "α", color: "--ink" }] }) });
  p9.amp.update({ n, series: [{ y: det.ampIndicator, color: "--series-2", width: 1 }], hlines: [{ y: det.ampThreshold, color: "--critical", label: `q_EVT = ${fmt(det.ampThreshold, 2)}` }],
    bands: bands.slice(0, 1), vlines: [...tStar, ...(det.ampTime != null ? [{ x: det.ampTime, color: "--series-2" }] : [])],
    tooltip: (i) => ({ title: `t = ${i}`, rows: [{ value: fmt(det.ampIndicator[i], 2), label: "|z|", color: "--series-2" }, { value: det.ampIndicator[i] > det.ampThreshold ? L("above q_EVT", "выше q_EVT") : "", label: "" }] }) });
  p9.d.update({ n, series: [{ y: det.D, color: "--series-7", width: 1.25 }], hlines: [{ y: det.dThreshold, color: "--critical", label: `q_D = ${fmt(det.dThreshold, 2)}` }],
    bands: bands.slice(0, 1), vlines: [...tStar, ...(det.dfaTime != null ? [{ x: det.dfaTime, color: "--series-7" }] : [])], xLabel: L("sample t (window end)", "отсчёт t (конец окна)"),
    tooltip: (i) => ({ title: `t = ${i}`, rows: [{ value: fmt(det.D[i], 2), label: "D_t", color: "--series-7" }, { value: det.D[i] > det.dThreshold ? L("above q_D", "выше q_D") : "", label: "" }] }) });
  $("s9-levels").textContent = L(`per-detector γ: ${det.levels.map((v) => fmt(v, 5)).join(" / ")}${c.rule === "either" ? " (Šidák √γ)" : ""}`,
    `γ на детектор: ${det.levels.map((v) => fmt(v, 5)).join(" / ")}${c.rule === "either" ? " (Шидак √γ)" : ""}`);
  $("s9-detect-text").textContent = L(
    `Amplitude: ${det.ampTime == null ? "no alarm" : `run starts at ${det.ampTime}`}. DFA: ${det.dfaTime == null ? "no alarm" : `run starts at ${det.dfaTime}`} (D_t uses the trailing ${c.window} samples, so it reacts only once the window holds enough of the event). ` +
      `Threshold q_D is fitted on ${c.calibration === "bootstrap" ? `${c.nBootstrap} independent bootstrap windows of the baseline innovations` : "the overlapping baseline windows (too low: ≈3 % false exceedances in the library benchmark)"}.`,
    `Амплитуда: ${det.ampTime == null ? "тревоги нет" : `серия начинается в ${det.ampTime}`}. DFA: ${det.dfaTime == null ? "тревоги нет" : `серия начинается в ${det.dfaTime}`} (D_t использует последние ${c.window} отсчётов, поэтому реагирует, только когда окно вмещает достаточно события). ` +
      `Порог q_D строится по ${c.calibration === "bootstrap" ? `${c.nBootstrap} независимым бутстрэп-окнам инноваций фона` : "перекрывающимся окнам фона (слишком низкий: ≈3 % ложных превышений в бенчмарке библиотеки)"}.`,
  );

  // contrast
  if (ref.taus && ref.taus.length) {
    p9.contrast.update({
      n: ref.taus.length, x: (i) => ref.taus[i], series: [{ y: ref.contrast, color: "--series-3", width: 2 }],
      hlines: [{ y: ref.threshold, color: "--critical", dash: [5, 4], label: L(`accept above ${fmt(ref.threshold, 2)}`, `принять выше ${fmt(ref.threshold, 2)}`) }],
      vlines: [...(t0 != null ? [{ x: t0, color: "--ink", dash: [4, 3], label: "t*" }] : []), { x: ref.onsetTime, color: "--series-3", width: 2.5, label: "t̂", row: 1 }, { x: det.alarmTime, color: "--ink-2", dash: [2, 3], label: L("run start", "начало серии"), row: 2 }],
      xLabel: "τ", xFormat: (v) => fmt(v, 0),
      tooltip: (i) => ({ title: `τ = ${ref.taus[i]}`, rows: [{ value: fmt(ref.contrast[i], 2), label: "C̃(τ)", color: "--series-3" }] }),
    });
  } else {
    p9.contrast.update({ n: 2, series: [{ y: [0, 0], color: "--axis" }], yDomain: [0, 1] });
  }
  $("s9-contrast-text").textContent = !det.detected
    ? L("No alarm, nothing to refine.", "Тревоги нет — уточнять нечего.")
    : !c.refine ? L("Refinement is off: the onset is the run start τ_r − r + 1.", "Уточнение выключено: начало — начало серии τ_r − r + 1.")
      : !ref.taus.length ? L("The search window is empty (the alarm is too close to the baseline or the end).", "Окно поиска пусто (тревога слишком близко к фону или к концу ряда).")
        : L(`Search τ ∈ [${ref.low}, ${ref.high}] (L = ${c.lookback} before the decision, up to the run start). Peak C̃ = ${fmt(ref.peak, 2)} ${ref.accepted ? ">" : "≤"} ${fmt(ref.threshold, 2)}: ${ref.accepted ? `onset moved to ${ref.onsetTime}` : "rejected, the run start is kept"}. It uses up to w − 1 = ${c.window - 1} samples after the alarm, so the refined onset is retrospective.`,
          `Поиск τ ∈ [${ref.low}, ${ref.high}] (L = ${c.lookback} до решения, до начала серии). Пик C̃ = ${fmt(ref.peak, 2)} ${ref.accepted ? ">" : "≤"} ${fmt(ref.threshold, 2)}: ${ref.accepted ? `начало сдвинуто в ${ref.onsetTime}` : "отвергнуто, сохраняется начало серии"}. Используется до w − 1 = ${c.window - 1} отсчётов после тревоги, поэтому уточнённое начало ретроспективно.`);
  $("s9-spec-note").textContent = r.bumped ? L(`Window raised to ${c.window} = 4·max(s), so every scale has four boxes.`, `Окно увеличено до ${c.window} = 4·max(s), чтобы у каждого масштаба было четыре окна.`)
    : L(`Library defaults: scales 4, 8, 16; w = 64; AR(8); bootstrap; rule "either". Minimum baseline here: ${minBaseline(c)}.`, `Умолчания библиотеки: масштабы 4, 8, 16; w = 64; AR(8); бутстрэп; правило «either». Минимальный фон здесь: ${minBaseline(c)}.`);
  renderDonProbe();
  renderDonBench();
  renderDonHurst();
};
function renderDonProbe() {
  const r = getDon(state.don, state.sig), { n, c, B, det, ref, series } = r, roll = det.roll, w = c.window;
  let tau = donProbe ?? ref.onsetTime ?? series.onset ?? det.alarmTime ?? Math.floor(n * 0.7);
  tau = Math.max(w, Math.min(n - w, tau));
  const before = windowDfa(roll.e.subarray(tau - w, tau), c.scales, c.statistic), after = windowDfa(roll.e.subarray(tau, tau + w), c.scales, c.statistic);
  const baseMed = roll.logF.map((col) => { const v = Array.from(col.slice(roll.firstValid, B)).filter(Number.isFinite).sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; });
  const K = c.scales.length;
  p9.loglog.update({
    n: K, x: (i) => c.scales[i], logX: true, logY: true,
    series: [
      { y: baseMed.map(Math.exp), color: "--muted", width: 1.5, dash: [4, 3] },
      { y: before.logF.map(Math.exp), color: "--series-1", width: 2 },
      { y: after.logF.map(Math.exp), color: "--critical", width: 2 },
    ],
    points: [...before.logF.map((v, i) => ({ x: c.scales[i], y: Math.exp(v), color: "--series-1", r: 4 })), ...after.logF.map((v, i) => ({ x: c.scales[i], y: Math.exp(v), color: "--critical", r: 4 }))],
    xLabel: L("scale s", "масштаб s"), xFormat: (v) => fmt(v, 0),
    tooltip: (i) => ({ title: `s = ${c.scales[i]}`, rows: [
      { value: fmt(Math.exp(baseMed[i]), 3), label: L("baseline median F", "медиана фона F"), color: "--muted" },
      { value: fmt(Math.exp(before.logF[i]), 3), label: "F, [τ − w, τ)", color: "--series-1" },
      { value: fmt(Math.exp(after.logF[i]), 3), label: "F, [τ, τ + w)", color: "--critical" },
    ] }),
  });
  const S = (o) => o.logF.reduce((a, b) => a + b, 0) / o.logF.length;
  $("s9-probe").textContent = L(`τ = ${tau}: α ${fmt(before.alpha, 2)} → ${fmt(after.alpha, 2)}, mean log F ${fmt(S(before), 2)} → ${fmt(S(after), 2)}`,
    `τ = ${tau}: α ${fmt(before.alpha, 2)} → ${fmt(after.alpha, 2)}, средний log F ${fmt(S(before), 2)} → ${fmt(S(after), 2)}`);
}
function renderDonBench() {
  const status = $("s9-bench-status");
  if (!donBench) { $("s9-bench-table").replaceChildren(); status.textContent = L("not run yet", "ещё не запускался"); return; }
  if (donBench.running) { status.textContent = L(`running… ${donBench.done}/${donBench.total}`, `считаю… ${donBench.done}/${donBench.total}`); return; }
  const { rows, seeds, noEvent } = donBench;
  status.textContent = L(`${seeds} seeds`, `${seeds} seed`);
  const name = { a: L("a · amplitude run start", "a · начало амплитудной серии"), b: L("b · a + DFA refinement", "b · a + уточнение DFA"), c: L("c · a + energy CUSUM", "c · a + CUSUM энергии"),
    d: L("d · DFA alarm alone", "d · только тревога DFA"), e: L("e · either + DFA refinement", "e · either + уточнение DFA") };
  table("s9-bench-table", [L("method", "метод"), L("detection", "обнаружение"), L("median |error|", "медиана |ошибки|"), L("within ±16", "в пределах ±16"), L("false alarms (no event)", "ложные тревоги (без события)")],
    Object.keys(rows).map((m) => [name[m], noEvent ? "—" : pct(rows[m].detection), noEvent ? "—" : fmt(rows[m].median, 1), noEvent ? "—" : pct(rows[m].within), pct(rows[m].falseAlarm)]),
    (i) => i === 4);
}
$("s9-bench").addEventListener("click", () => {
  const d = structuredClone(state.don), sigParams = structuredClone(state.sig), seeds = 40;
  const base = getDon(d, sigParams), { c, evt } = base;
  const noEvent = d.source === "noise";
  const errs = { a: [], b: [], c: [], d: [], e: [] }, fa = { a: 0, d: 0, e: 0 };
  donBench = { running: true, done: 0, total: seeds };
  $("s9-bench").disabled = true;
  renderDonBench();
  let seed = 0;
  const step = () => {
    try {
      const withEvent = donSeries(d, sigParams, seed, true), clean = donSeries(d, sigParams, seed, false);
      if (!noEvent) {
        const res = runMethods(withEvent.x, evt, c);
        for (const m of Object.keys(errs)) {
          const [alarm, est] = res[m];
          errs[m].push(alarm == null || alarm < withEvent.onset || est == null ? null : Math.abs(est - withEvent.onset));
        }
      }
      for (const [m, rule] of [["a", "amplitude"], ["d", "dfa"], ["e", "either"]]) if (detectDfa(clean.x, evt, { ...c, rule }).detected) fa[m]++;
    } catch (error) { console.error(error); }
    seed++;
    donBench.done = seed;
    renderDonBench();
    if (seed < seeds) { setTimeout(step, 0); return; }
    const rows = {};
    for (const m of Object.keys(errs)) {
      const hit = errs[m].filter((v) => v != null).sort((p, q) => p - q);
      rows[m] = { detection: hit.length / seeds, median: hit.length ? hit[Math.floor((hit.length - 1) / 2)] * 0.5 + hit[Math.ceil((hit.length - 1) / 2)] * 0.5 : NaN,
        within: errs[m].filter((v) => v != null && v <= 16).length / seeds, falseAlarm: fa[m === "b" || m === "c" ? "a" : m] / seeds };
    }
    donBench = { running: false, rows, seeds, noEvent };
    $("s9-bench").disabled = false;
    renderDonBench();
  };
  setTimeout(step, 20);
});

// ------------------------------------------------------------ 9 — the Hurst exponent, detailed view
const SWEEP_H = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95], HEAT_M = [4, 3, 2, 1.5, 1, 0.5];
const METHOD_COLORS = { a: "--series-2", b: "--series-1", c: "--muted", d: "--series-7", e: "--series-3" };
const METHOD_NAMES = () => ({ a: L("a · amplitude", "a · амплитуда"), b: L("b · a + DFA refine", "b · a + уточнение DFA"), c: L("c · a + CUSUM", "c · a + CUSUM"),
  d: L("d · DFA alone", "d · только DFA"), e: L("e · either + refine", "e · either + уточнение") });
const p9h = {
  paths: new LinePlot("p9h-paths", { height: 190 }),
  logf: new LinePlot("p9h-logf", { height: 190 }),
  alpha: new LinePlot("p9h-alpha", { height: 190 }),
  effect: new LinePlot("p9h-effect", { height: 190 }),
  sweep: new LinePlot("p9h-sweep", { height: 220 }),
  heat: new Heatmap("p9h-heat", { height: 230, left: 64 }),
};
const getHurstMc = memo((window, scales, magnitude) => dfaVersusHurst({ window, scales, magnitude }));
const getHurstPaths = memo((hurst, seed) => {
  const rng = C.makeRng(seed, "hurst-paths");
  return { white: fractionalGaussianNoise(160, 0.5, rng), eta: fractionalGaussianNoise(160, hurst, rng) };
});
/** Settings the sweeps share with the main figure: always the Hurst burst, baseline clamped to its series. */
function hurstSweepSetup() {
  const d = structuredClone(state.don), { c } = donConfig(d);
  const B = Math.max(minBaseline(c), Math.min(d.baseline, 440));
  return { d, c, evt: { baseline: B, tailQuantile: 0.95, alarmProbability: d.alarmProbability, persistence: d.persistence } };
}
const sweepKey = (d) => JSON.stringify([d.magnitude, d.rise, d.background, d.baseline, d.persistence, d.alarmProbability, d.statistic, d.window, d.scales, d.arOrder, d.lookback, d.calibration, d.refine]);
const metricText = (m, v) => (m === "median" ? fmt(v, 1) : pct(v));

function renderDonHurst() {
  const h = state.donH, d = state.don, { c } = donConfig(d);
  const mc = getHurstMc(c.window, c.scales, d.magnitude), H = h.hurst;
  const gi = HURST_GRID.reduce((b, v, i) => (Math.abs(v - H) < Math.abs(HURST_GRID[b] - H) ? i : b), 0), g = mc[gi];
  const det = getDon(state.don, state.sig).det, qD = det.dThreshold;
  const iWhite = HURST_GRID.indexOf(0.5);
  const mainS = c.statistic === "alpha" ? "effectAlpha" : "effectFluct";
  const strongest = c.statistic === "both" ? Math.max(g.effectFluct, g.effectAlpha) : g[mainS];
  $("s9h-stat").textContent = L(`w = ${c.window}, s = ${c.scales.join(", ")}, M = ${fmt(d.magnitude, 2)}`, `w = ${c.window}, s = ${c.scales.join(", ")}, M = ${fmt(d.magnitude, 2)}`);
  $("s9h-tiles").replaceChildren(
    tile(L("Burst H", "H всплеска"), fmt(H, 2), H < 0.5 ? L("anti-persistent", "антиперсистентный") : H === 0.5 ? L("white", "белый") : L("persistent", "персистентный")),
    tile(L("α in one window", "α в одном окне"), `${fmt(g.alphaMean, 2)} ± ${fmt(g.alphaSd, 2)}`, L("median ± robust σ, pure η^H", "медиана ± робастная σ, чистый η^H")),
    tile(L("log F signal", "сигнал log F"), fmt(g.effectFluct, 1), L(`robust σ; white burst ${fmt(mc[iWhite].effectFluct, 1)}`, `робастных σ; белый всплеск ${fmt(mc[iWhite].effectFluct, 1)}`), g.effectFluct > qD ? "ok" : "bad"),
    tile(L("α signal", "сигнал α"), fmt(g.effectAlpha, 1), L("robust σ", "робастных σ"), g.effectAlpha > qD ? "ok" : "bad"),
    tile(L("Threshold q_D", "Порог q_D"), fmt(qD, 2), L("from the main figure", "из основного рисунка")),
  );
  const v = $("s9h-verdict");
  v.classList.toggle("extreme", strongest > qD);
  v.textContent = strongest > qD && strongest < 1.5 * qD
    ? L(`With H = ${fmt(H, 2)} a full window of the burst lifts D_t only to ≈ ${fmt(strongest, 1)}, just above q_D = ${fmt(qD, 2)}: DFA sees the event late, after most of the window is filled, and the contrast step is small, so the refined start is often off.`,
      `При H = ${fmt(H, 2)} полное окно всплеска поднимает D_t лишь до ≈ ${fmt(strongest, 1)}, чуть выше q_D = ${fmt(qD, 2)}: DFA видит событие поздно, когда окно почти заполнено, а ступенька контраста мала, поэтому уточнённое начало часто смещено.`)
    : strongest > qD
    ? L(`With H = ${fmt(H, 2)} a full window of the burst lifts D_t to ≈ ${fmt(strongest, 1)} > q_D = ${fmt(qD, 2)}: the DFA detector can see the event, and the onset contrast has a step to find.`,
      `При H = ${fmt(H, 2)} полное окно всплеска поднимает D_t до ≈ ${fmt(strongest, 1)} > q_D = ${fmt(qD, 2)}: детектор DFA видит событие, и у контраста начала есть ступенька, которую можно найти.`)
    : L(`With H = ${fmt(H, 2)} a full window of the burst gives only ≈ ${fmt(strongest, 1)} ≤ q_D = ${fmt(qD, 2)}: DFA cannot see this burst, and the start can only come from the amplitude run.`,
      `При H = ${fmt(H, 2)} полное окно всплеска даёт лишь ≈ ${fmt(strongest, 1)} ≤ q_D = ${fmt(qD, 2)}: DFA не видит этот всплеск, и начало может дать только амплитудная серия.`);

  // ① paths
  const paths = getHurstPaths(H, d.seed);
  p9h.paths.update({ n: 160, series: [{ y: paths.white, color: "--muted", width: 1, offset: 3.5 }, { y: paths.eta, color: "--series-3", width: 1.5 }],
    yTicks: [{ v: 3.5, label: "H = 0.5" }, { v: 0, label: `H = ${fmt(H, 2)}` }], xLabel: L("sample", "отсчёт"),
    tooltip: (i) => ({ title: `t = ${i}`, rows: [{ value: fmt(paths.white[i], 2), label: "H = 0.5", color: "--muted" }, { value: fmt(paths.eta[i], 2), label: `H = ${fmt(H, 2)}`, color: "--series-3" }] }) });
  // ② mean log F(s) vs H, one line per scale
  const nG = HURST_GRID.length, gx = (i) => HURST_GRID[i], hMark = [{ x: H, color: "--ink", dash: [4, 3], label: `H = ${fmt(H, 2)}` }];
  p9h.logf.update({ n: nG, x: gx, series: c.scales.map((s, k) => ({ y: mc.map((r) => r.logF[k]), color: DON_COLORS[k % 3], width: 2 })),
    points: c.scales.map((s, k) => ({ x: H, y: g.logF[k], color: DON_COLORS[k % 3], r: 4 })), vlines: hMark, xLabel: "H",
    tooltip: (i) => ({ title: `H = ${fmt(gx(i), 2)}`, rows: c.scales.map((s, k) => ({ value: fmt(mc[i].logF[k], 3), label: `log F(${s})`, color: DON_COLORS[k % 3] })) }) });
  // ③ α vs H
  p9h.alpha.update({ n: nG, x: gx, series: [
    { y: HURST_GRID, color: "--muted", width: 1, dash: [3, 3] },
    { y: mc.map((r) => r.alphaMean + r.alphaSd), color: "--series-1", width: 1, alpha: 0.5 },
    { y: mc.map((r) => r.alphaMean - r.alphaSd), color: "--series-1", width: 1, alpha: 0.5 },
    { y: mc.map((r) => r.alphaMean), color: "--series-1", width: 2 },
  ], vlines: hMark, points: [{ x: H, y: g.alphaMean, color: "--series-1", r: 4 }], xLabel: L("true H", "истинный H"),
    tooltip: (i) => ({ title: `H = ${fmt(gx(i), 2)}`, rows: [{ value: `${fmt(mc[i].alphaMean, 2)} ± ${fmt(mc[i].alphaSd, 2)}`, label: L("α (one window)", "α (одно окно)"), color: "--series-1" }, { value: fmt(gx(i), 2), label: L("α = H line", "линия α = H"), color: "--muted" }] }) });
  // ④ effect sizes vs q_D
  p9h.effect.update({ n: nG, x: gx, series: [
    { y: mc.map((r) => r.effectFluct), color: "--series-3", width: 2 },
    { y: mc.map((r) => r.effectAlpha), color: "--series-1", width: 2 },
  ], hlines: [{ y: qD, color: "--critical", dash: [5, 4], label: `q_D = ${fmt(qD, 2)}` }], vlines: hMark, yDomain: [0, Math.max(qD * 1.2, ...mc.map((r) => r.effectFluct)) * 1.05], xLabel: "H",
    tooltip: (i) => ({ title: `H = ${fmt(gx(i), 2)}`, rows: [{ value: fmt(mc[i].effectFluct, 2), label: L("log F (fluctuation)", "log F (флуктуация)"), color: "--series-3" }, { value: fmt(mc[i].effectAlpha, 2), label: "α", color: "--series-1" }] }) });
  const peak = mc.reduce((b, r) => (r.effectFluct > b.effectFluct ? r : b));
  const nAbove = mc.filter((r) => r.effectFluct > qD).length, firstBelow = mc.find((r) => r.H > peak.H && r.effectFluct <= qD);
  const crossEn = nAbove === mc.length ? " and stays above q_D on the whole grid" : nAbove === 0 ? " and stays below q_D for every H: this M is too small for DFA" : firstBelow ? ` and drops below q_D from H = ${fmt(firstBelow.H, 2)}` : " and is above q_D only near its peak";
  const crossRu = nAbove === mc.length ? " и на всей сетке выше q_D" : nAbove === 0 ? " и ниже q_D при любом H: для DFA это M слишком мало" : firstBelow ? ` и опускается ниже q_D с H = ${fmt(firstBelow.H, 2)}` : " и выше q_D только около максимума";
  $("s9h-effect-text").textContent = L(
    `Green: |Δ median log F| of a window e = ε + M·η^H against a white window, in robust σ of the event-free windows (≈ the D_t a full burst window reaches). Blue: the same for α. ` +
      `log F peaks at H ≈ ${fmt(peak.H, 2)} (${fmt(peak.effectFluct, 1)})${crossEn}; α ${mc.some((r) => r.effectAlpha > qD) ? "crosses q_D only at high H" : "never reaches q_D"}. Lower M to see the green curve meet the red line.`,
    `Зелёная: |Δ медианы log F| окна e = ε + M·η^H против белого окна, в робастных σ окон без события (≈ D_t, которого достигает полное окно всплеска). Синяя: то же для α. ` +
      `log F максимален при H ≈ ${fmt(peak.H, 2)} (${fmt(peak.effectFluct, 1)})${crossRu}; α ${mc.some((r) => r.effectAlpha > qD) ? "пересекает q_D только при большом H" : "до q_D не доходит"}. Уменьшите M, чтобы зелёная кривая встретила красную линию.`);

  renderHurstSweep();
  renderHurstHeat();
}

function renderHurstSweep() {
  const h = state.donH, status = $("s9h-sweep-status"), names = METHOD_NAMES();
  $("s9h-sweep-legend").replaceChildren(...Object.keys(METHOD_COLORS).map((m) => {
    const key = el("span", "key"), sw = el("span", "swatch line");
    sw.style.background = `var(${METHOD_COLORS[m]})`;
    key.append(sw, el("span", null, names[m]));
    return key;
  }));
  if (!donSweep || donSweep.running) {
    status.textContent = donSweep ? L(`running… ${donSweep.done}/${donSweep.total}`, `считаю… ${donSweep.done}/${donSweep.total}`) : L("not run yet", "ещё не запускался");
    p9h.sweep.update({ n: 2, x: (i) => [0.3, 0.95][i], series: [{ y: [NaN, NaN], color: "--axis" }], yDomain: [0, 1], xLabel: "H" });
    $("s9h-sweep-text").textContent = L("Press the button: every H uses the same 20 seeds, so the baseline and both thresholds are identical along the sweep — only the burst changes.",
      "Нажмите кнопку: для каждого H используются одни и те же 20 seed, поэтому фон и оба порога вдоль прогона одинаковы — меняется только всплеск.");
    return;
  }
  const stale = donSweep.key !== sweepKey(state.don);
  status.textContent = L(`${donSweep.seeds} seeds per H${stale ? " · settings changed, run again" : ""}`, `${donSweep.seeds} seed на H${stale ? " · настройки изменились, запустите снова" : ""}`);
  const rows = donSweep.rows, ms = Object.keys(METHOD_COLORS), metric = h.metric;
  const yMax = metric === "median" ? Math.max(20, ...rows.flatMap((r) => ms.map((m) => (Number.isFinite(r[m].median) ? r[m].median : 0)))) * 1.08 : 1.02;
  p9h.sweep.update({ n: SWEEP_H.length, x: (i) => SWEEP_H[i],
    series: ms.map((m) => ({ y: rows.map((r) => r[m][metric]), color: METHOD_COLORS[m], width: m === "e" ? 2.5 : 1.75, dash: m === "c" ? [5, 3] : undefined })),
    points: ms.flatMap((m) => rows.map((r, i) => ({ x: SWEEP_H[i], y: r[m][metric], color: METHOD_COLORS[m], r: m === "e" ? 3.5 : 2.5 }))).filter((p) => Number.isFinite(p.y)),
    hlines: metric === "median" ? [{ y: 16, color: "--muted", dash: [3, 3], label: "±16" }] : [],
    vlines: [{ x: h.hurst, color: "--ink", dash: [4, 3], label: `H = ${fmt(h.hurst, 2)}` }],
    yDomain: [0, yMax], yTicks: metric === "median" ? undefined : [0, 0.25, 0.5, 0.75, 1].map((v) => ({ v, label: pct(v) })), xLabel: "H",
    tooltip: (i) => ({ title: `H = ${fmt(SWEEP_H[i], 2)} (ΔH = ${fmt(SWEEP_H[i] - 0.5, 2)})`, rows: ms.map((m) => ({ value: metricText(metric, rows[i][m][metric]), label: names[m], color: METHOD_COLORS[m] })) }) });
  const e = rows.map((r) => r.e.within), best = Math.max(...e), iBest = e.indexOf(best), last = rows[rows.length - 1];
  $("s9h-sweep-text").textContent = L(
    `Method e: onset within ±16 in ${pct(best)} of seeds at its best (H = ${fmt(SWEEP_H[iBest], 2)}) and ${pct(last.e.within)} at H = 0.95; amplitude (a) detects ${pct(Math.min(...rows.map((r) => r.a.detection)))}–${pct(Math.max(...rows.map((r) => r.a.detection)))} whatever H is. ` +
      `What moves with H is the DFA part: the detection of d and the precision of the refinement, both through the log F signal of panel ④.`,
    `Метод e: начало в пределах ±16 в ${pct(best)} seed в лучшей точке (H = ${fmt(SWEEP_H[iBest], 2)}) и ${pct(last.e.within)} при H = 0,95; амплитуда (a) обнаруживает ${pct(Math.min(...rows.map((r) => r.a.detection)))}–${pct(Math.max(...rows.map((r) => r.a.detection)))} при любом H. ` +
      `С H меняется DFA-часть: обнаружение у d и точность уточнения — обе через сигнал log F из панели ④.`);
}

function renderHurstHeat() {
  const h = state.donH, status = $("s9h-heat-status"), m = h.method, names = METHOD_NAMES();
  if (!donHeat || donHeat.running) {
    status.textContent = donHeat ? L(`running… ${donHeat.done}/${donHeat.total} cells`, `считаю… ${donHeat.done}/${donHeat.total} ячеек`) : L("not run yet (≈ 10 s)", "ещё не запускался (≈ 10 с)");
    p9h.heat.update({ rows: HEAT_M.length, cols: SWEEP_H.length, value: () => 0, vmax: 1, rowLabel: (r) => `M = ${HEAT_M[r]}`, colLabel: (cI) => fmt(SWEEP_H[cI], 2),
      xTicks: SWEEP_H.map((_, i) => i), tooltip: () => ({ title: L("not run yet", "ещё не запускался"), rows: [] }) });
    $("s9h-heat-text").textContent = L("Rows: burst magnitude M (in σ of the background); columns: H of the burst. The other settings are taken from the controls of section 9.",
      "Строки: величина всплеска M (в σ фона); столбцы: H всплеска. Остальные настройки берутся из элементов управления раздела 9.");
    return;
  }
  const stale = donHeat.key !== JSON.stringify([...JSON.parse(sweepKey(state.don)).slice(1)]);
  status.textContent = L(`${names[m]} · ${donHeat.seeds} seeds per cell${stale ? " · settings changed, run again" : ""}`, `${names[m]} · ${donHeat.seeds} seed на ячейку${stale ? " · настройки изменились, запустите снова" : ""}`);
  const cell = (r, cI) => donHeat.cells[r][cI][m];
  const col = SWEEP_H.indexOf(SWEEP_H.reduce((b, v) => (Math.abs(v - h.hurst) < Math.abs(b - h.hurst) ? v : b)));
  p9h.heat.update({ rows: HEAT_M.length, cols: SWEEP_H.length, value: (r, cI) => cell(r, cI).within, vmax: 1,
    rowLabel: (r) => `M = ${HEAT_M[r]}`, colLabel: (cI) => `H ${fmt(SWEEP_H[cI], 2)}`, xTicks: SWEEP_H.map((_, i) => i),
    cellText: (r, cI) => pct(cell(r, cI).within), marks: [{ c: col, color: "--ink", dash: [4, 3] }],
    tooltip: (r, cI) => ({ title: `M = ${HEAT_M[r]}, H = ${fmt(SWEEP_H[cI], 2)}`, rows: [
      { value: pct(cell(r, cI).within), label: L("within ±16", "в пределах ±16") },
      { value: pct(cell(r, cI).detection), label: L("detection", "обнаружение") },
      { value: fmt(cell(r, cI).median, 1), label: L("median |error|", "медиана |ошибки|") },
    ] }) });
  const minM = (cI) => { let found = null; for (let r = HEAT_M.length - 1; r >= 0; r--) if (cell(r, cI).within >= 0.75) { found = HEAT_M[r]; break; } return found; };
  const mW = minM(SWEEP_H.indexOf(0.5)), mP = minM(SWEEP_H.indexOf(0.9));
  $("s9h-heat-text").textContent = L(
    `Smallest M at which ${names[m]} places the onset within ±16 in ≥ 75 % of seeds: ${mW == null ? "none on the grid" : `M = ${mW}`} for a white burst (H = 0.5), ${mP == null ? "none on the grid" : `M = ${mP}`} for H = 0.9. ` +
      "A persistent burst needs a larger amplitude for its source to be located, because less of its variance falls on the scales DFA measures.",
    `Наименьшее M, при котором ${names[m]} ставит начало в пределах ±16 в ≥ 75 % seed: ${mW == null ? "на сетке нет" : `M = ${mW}`} для белого всплеска (H = 0,5), ${mP == null ? "на сетке нет" : `M = ${mP}`} для H = 0,9. ` +
      "Персистентному всплеску нужна большая амплитуда, чтобы его источник нашёлся: на масштабы, которые измеряет DFA, приходится меньше его дисперсии.");
}

$("s9h-sweep").addEventListener("click", () => {
  const { d, c, evt } = hurstSweepSetup(), seeds = 20, key = sweepKey(d);
  donSweep = { running: true, done: 0, total: SWEEP_H.length };
  $("s9h-sweep").disabled = true;
  renderHurstSweep();
  const rows = [];
  let i = 0;
  const step = () => {
    try { rows.push(hurstSweepCell({ hurst: SWEEP_H[i], magnitude: d.magnitude, rise: d.rise, background: d.background, evt, c, seeds })); }
    catch (error) { console.error(error); rows.push(null); }
    i++;
    donSweep.done = i;
    if (i < SWEEP_H.length) { renderHurstSweep(); setTimeout(step, 0); return; }
    donSweep = { running: false, rows, seeds, key };
    $("s9h-sweep").disabled = false;
    renderHurstSweep();
  };
  setTimeout(step, 20);
});
$("s9h-heat").addEventListener("click", () => {
  const { d, c, evt } = hurstSweepSetup(), seeds = 10, key = JSON.stringify([...JSON.parse(sweepKey(d)).slice(1)]);
  const total = HEAT_M.length * SWEEP_H.length, cells = HEAT_M.map(() => []);
  donHeat = { running: true, done: 0, total };
  $("s9h-heat").disabled = true;
  renderHurstHeat();
  let k = 0;
  const step = () => {
    const r = Math.floor(k / SWEEP_H.length), cI = k % SWEEP_H.length;
    try { cells[r][cI] = hurstSweepCell({ hurst: SWEEP_H[cI], magnitude: HEAT_M[r], rise: d.rise, background: d.background, evt, c, seeds }); }
    catch (error) { console.error(error); }
    k++;
    donHeat.done = k;
    if (k < total) { renderHurstHeat(); setTimeout(step, 0); return; }
    donHeat = { running: false, cells, seeds, key };
    $("s9h-heat").disabled = false;
    renderHurstHeat();
  };
  setTimeout(step, 20);
});

// ------------------------------------------------------------ resets
document.querySelectorAll("[data-reset]").forEach((b) => b.addEventListener("click", () => {
  const what = b.dataset.reset;
  if (what === "don") { state.don = structuredClone(DEFAULTS.don); state.donH = structuredClone(DEFAULTS.donH); donProbe = null; donBench = null; donSweep = null; donHeat = null; applyDfaSource(); }
  if (what === "intro") { state.intro = structuredClone(DEFAULTS.intro); state.gpd = structuredClone(DEFAULTS.gpd); state.mix = structuredClone(DEFAULTS.mix); state.dec = structuredClone(DEFAULTS.dec); s0Repeat = null; }
  if (what === "sig") state.sig = structuredClone(DEFAULTS.sig);
  if (what === "nd") state.nd = structuredClone(DEFAULTS.nd);
  if (what === "evt") { state.evt1 = structuredClone(DEFAULTS.evt1); state.evtN = structuredClone(DEFAULTS.evtN); state.graph = structuredClone(DEFAULTS.graph); }
  clampState(); syncControls(); invalidate();
}));

// ------------------------------------------------------- language & theme
function setLang(next) {
  lang = next;
  root.dataset.lang = next;
  root.lang = next;
  document.title = L("Graph-EVT: from extreme to source", "Graph-EVT: от экстремума к источнику");
  try { localStorage.setItem("evt-lang", next); } catch (e) { /* storage unavailable */ }
  document.querySelectorAll("[data-set-lang]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.setLang === next)));
  syncControls();
  invalidate();
}
document.querySelectorAll("[data-set-lang]").forEach((b) => b.addEventListener("click", () => setLang(b.dataset.setLang)));
$("theme-toggle").addEventListener("click", () => {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  try { localStorage.setItem("evt-theme", root.dataset.theme); } catch (e) { /* storage unavailable */ }
  invalidate();
});
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => invalidate());

// --------------------------------------------------------------- startup
document.querySelectorAll(".ctl").forEach(buildControl);
applyDfaSource();
setLang(lang);
applyCase();
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    const id = e.target.dataset.section;
    if (e.isIntersecting) visible.add(id); else visible.delete(id);
  }
  if (!frame) frame = requestAnimationFrame(flush);
}, { rootMargin: "400px 0px" });
document.querySelectorAll("[data-section]").forEach((s) => io.observe(s));
const tocLinks = [...document.querySelectorAll(".toc a")];
const spy = new IntersectionObserver((entries) => {
  for (const e of entries) if (e.isIntersecting) tocLinks.forEach((a) => a.classList.toggle("current", a.getAttribute("href") === `#${e.target.id}`));
}, { rootMargin: "-45% 0px -50% 0px" });
document.querySelectorAll(".sec").forEach((s) => spy.observe(s));
invalidate();
