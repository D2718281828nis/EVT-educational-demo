// Section I: industry examples. Seven synthetic systems, one pipeline:
// P1 "when" = C.detect (POT/GPD alarm) with a checkable ARL₀, P2 "where" = C.rankSources on the system graph,
// audited with and without edges, P3 = a report that only copies the computed numbers.
// The pure functions (loadScenario, generate, analyse, audit, …) are exported for tests/industry_check.mjs;
// the page part runs only in a browser.
import * as C from "./core.js";
import { muR } from "./evt_basics.js";
import { LinePlot, BarPlot, Heatmap, fmt, color } from "./charts.js";

// ------------------------------------------------------------------ scenario
/** Index a scenario of site/data/industry_examples.json: ids → positions, adjacency with diagonal 1. */
export function loadScenario(json, id) {
  const s = json.scenarios.find((x) => x.id === id);
  if (!s) throw new Error(`unknown scenario ${id}`);
  const p = s.nodes.length;
  const index = new Map(s.nodes.map((nd, i) => [nd.id, i]));
  const A = new Float64Array(p * p);
  for (let i = 0; i < p; i++) A[i * p + i] = 1;
  for (const e of s.edges) {
    const a = index.get(e.a), b = index.get(e.b);
    A[a * p + b] = A[b * p + a] = 1;
  }
  const groupOf = s.nodes.map((nd) => nd.group);
  return { ...s, p, index, A, groupOf };
}

export function identity(p) {
  const I = new Float64Array(p * p);
  for (let i = 0; i < p; i++) I[i * p + i] = 1;
  return I;
}

/** Hop distances from `source` by breadth-first search on the adjacency (diagonal ignored). */
export function hopsFrom(A, p, source) {
  const hops = new Array(p).fill(Infinity);
  hops[source] = 0;
  const queue = [source];
  while (queue.length) {
    const a = queue.shift();
    for (let b = 0; b < p; b++) if (b !== a && A[a * p + b] && hops[b] === Infinity) { hops[b] = hops[a] + 1; queue.push(b); }
  }
  return hops;
}

/** Controls of a scenario at its defaults. */
export function defaultControls(sc) {
  const e = sc.event, d = sc.defaults;
  return {
    seed: 7, source: e.source, onset: e.onset, magnitude: e.magnitude, delay: e.delay, decay: e.decay,
    heavyTail: !!e.heavyTail, memory: sc.signal.memory, baseline: d.baseline, tailQuantile: d.tailQuantile,
    alarmProbability: d.alarmProbability, persistence: d.persistence, topK: d.topK, refractory: d.refractory, edges: true,
  };
}

// ----------------------------------------------------------------- generator
function student(rng, dof) {
  let chi = 0;
  for (let k = 0; k < dof; k++) { const z = rng.normal(); chi += z * z; }
  return rng.normal() / Math.sqrt(chi / dof) * Math.sqrt((dof - 2) / dof); // unit variance
}

/** AR(1) with unit stationary variance; Gaussian or Student-t innovations. */
function ar1(n, phi, rng, dof) {
  const out = new Float64Array(n), k = Math.sqrt(1 - phi * phi);
  const draw = () => (dof > 2 ? student(rng, dof) : rng.normal());
  out[0] = draw();
  for (let t = 1; t < n; t++) out[t] = phi * out[t - 1] + k * draw();
  return out;
}

/**
 * One synthetic recording: background per node = level + scale·(cycle + √(1−g)·own AR(1) + √g·group AR(1)),
 * where the shared group component makes nodes of one group alike (the cause of leakage). The event is a burst
 * with a sin² taper at the source, delayed by `delay` and damped by `decay` per hop of the system graph.
 * Same shape as C.propagationSeries: { n, p, v, background, mask, onset, source, hops }.
 */
export function generate(sc, c, { event = true } = {}) {
  const { n, p } = sc, sig = sc.signal, e = sc.event;
  const rng = C.makeRng(c.seed, sc.id);
  const source = sc.index.get(c.source);
  const hops = hopsFrom(sc.A, p, source);
  const g = sig.groupShare, phi = c.memory ?? sig.memory;
  const groups = new Map();
  for (const gr of sc.groups) groups.set(gr.id, ar1(n, phi, rng, sig.tailDof));
  const v = new Float64Array(n * p);
  const a = Math.sqrt(1 - g), b = Math.sqrt(g);
  for (let j = 0; j < p; j++) {
    const own = ar1(n, phi, rng, sig.tailDof), shared = groups.get(sc.groupOf[j]);
    for (let t = 0; t < n; t++) {
      const cycle = sig.cyclePeriod ? sig.cycleAmp * Math.sin(C.TAU * t / sig.cyclePeriod) : 0;
      v[t * p + j] = sig.level + sig.scale * (cycle + a * own[t] + b * shared[t]);
    }
  }
  const background = v.slice();
  const mask = new Uint8Array(n * p);
  const duration = e.duration;
  const onset = Math.round(c.onset);
  const starts = [];
  if (event) {
    const eventRng = C.makeRng(c.seed, sc.id, "event");
    const count = e.clustered ? e.clustered.count : 1, gap = e.clustered ? e.clustered.gap : 0;
    const taper = C.envelope(duration, "sin2");
    for (let k = 0; k < count; k++) {
      const start0 = onset + k * (duration + gap);
      starts.push(start0);
      const burst = c.heavyTail ? Float64Array.from({ length: duration }, () => student(eventRng, 3)) : C.coloredNoise(duration, 0.7, eventRng);
      for (let j = 0; j < p; j++) {
        if (!Number.isFinite(hops[j])) continue;
        const start = start0 + c.delay * hops[j], gain = c.decay ** hops[j];
        for (let i = 0; i < duration && start + i < n; i++) {
          // A rise with texture: mostly positive, rough where the burst is large.
          const add = sig.scale * c.magnitude * gain * taper[i] * Math.max(0, 1 + 0.45 * burst[i]);
          v[(start + i) * p + j] += add;
          if (add > 0) mask[(start + i) * p + j] = 1;
        }
      }
    }
  }
  const last = starts.length ? starts[starts.length - 1] + duration : onset;
  return { n, p, v, background, mask, onset, source, hops, duration, starts, eventEnd: last };
}

// ------------------------------------------------------------------ analysis
/** Robust top-k indicator of a record with location, scale and k frozen from an earlier detection. */
export function frozenIndicator(data, det) {
  const { n, p, v } = data, k = Math.min(det.config.topK, p), row = new Float64Array(p), out = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    for (let j = 0; j < p; j++) row[j] = Math.abs(v[t * p + j] - det.location[j]) / det.scale[j];
    row.sort();
    let s = 0;
    for (let i = p - k; i < p; i++) s += row[i];
    out[t] = s / k;
  }
  return out;
}

/** First time each node's |z| reaches `level` inside [from, to); ranks give the alarm order. */
export function responseOrder(data, det, from, to = data.n, level = 4) {
  const { n, p } = data;
  const first = new Array(p).fill(null);
  for (let t = Math.max(from, 0); t < Math.min(n, to); t++) for (let j = 0; j < p; j++) if (first[j] === null && det.z[t * p + j] >= level) first[j] = t;
  const order = first.map((t, j) => ({ t, j })).filter((x) => x.t !== null).sort((a, b) => a.t - b.t || a.j - b.j);
  const rank = new Array(p).fill(null);
  order.forEach((x, i) => { rank[x.j] = i + 1; });
  return { first, rank };
}

/**
 * P1 and P2 on one record: detection, declustered episodes, ARL₀ from μ_r(1 − p), the false-alarm check on an
 * event-free record (seed + 1, same length, frozen threshold), and the source ranking with and without edges.
 */
export function analyse(sc, c, data = generate(sc, c), check = generate(sc, { ...c, seed: c.seed + 1 }, { event: false })) {
  const det = C.detect(data, { baseline: c.baseline, tailQuantile: c.tailQuantile, alarmProbability: c.alarmProbability, topK: c.topK, persistence: c.persistence });
  const cfg = det.config;
  const exceed = 1 - cfg.alarmProbability;
  const arl0 = muR(exceed, cfg.persistence);
  const episodes = C.findEvents(det, c.refractory);
  // False-alarm check: the whole event-free record against the frozen threshold, counted in episodes.
  const chkIndicator = frozenIndicator(check, det);
  const chkEpisodes = C.findEvents({ config: { ...cfg, baseline: 0 }, indicator: chkIndicator, alarmThreshold: det.alarmThreshold }, c.refractory);
  const predicted = check.n / arl0;
  const consistent = chkEpisodes.length <= 2 * predicted + 2;
  const out = { data, check, det, cfg, episodes, arl0, exceed, chkIndicator, chkEpisodes, predicted, consistent };
  if (!det.detected) return { ...out, stop: "no_persistent_exceedance" };
  const t = det.timeIndex;
  const withEdges = C.rankSources(data, t, sc.A, det.location, det.scale);
  const noEdges = C.rankSources(data, t, identity(sc.p), det.location, det.scale);
  const main = c.edges ? withEdges : noEdges;
  // Response window: the event as it travels across the graph, plus one event duration.
  const maxHops = Math.max(...data.hops.filter(Number.isFinite));
  const order = responseOrder(data, det, Math.max(cfg.baseline, Math.min(t, data.onset) - 5), Math.max(t + 1, data.eventEnd + maxHops * c.delay + data.duration));
  return { ...out, t, delay: t - data.onset, withEdges, noEdges, main, estimate: main.source, order };
}

// --------------------------------------------------------------------- audit
/** Wilson 95 % interval for k successes of n. */
export function wilson(k, n, z = 1.959964) {
  if (!n) return [0, 1];
  const ph = k / n, d = 1 + z * z / n, centre = (ph + z * z / (2 * n)) / d;
  const half = (z / d) * Math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n));
  return [Math.max(0, centre - half), Math.min(1, centre + half)];
}

/** One audit replica: seed + i, onset jittered by up to ±duration/2; top-1 hit with and without edges. */
export function auditReplica(sc, c, i) {
  const jitter = C.makeRng(c.seed, sc.id, "audit", i);
  const half = Math.floor(sc.event.duration / 2);
  const rc = { ...c, seed: c.seed + i, onset: c.onset + jitter.int(-half, half) };
  const data = generate(sc, rc);
  const det = C.detect(data, { baseline: c.baseline, tailQuantile: c.tailQuantile, alarmProbability: c.alarmProbability, topK: c.topK, persistence: c.persistence });
  if (!det.detected) return { detected: false, edges: false, none: false };
  const src = data.source;
  return {
    detected: true,
    edges: C.rankSources(data, det.timeIndex, sc.A, det.location, det.scale).source === src,
    none: C.rankSources(data, det.timeIndex, identity(sc.p), det.location, det.scale).source === src,
  };
}

/** The rule fixed before the run: edges give accuracy only if their hit rate is higher and the intervals do not overlap. */
export function auditVerdict(hitsEdges, hitsNone, N) {
  const ciE = wilson(hitsEdges, N), ciN = wilson(hitsNone, N);
  const accuracy = hitsEdges > hitsNone && ciE[0] > ciN[1];
  return { ciE, ciN, accuracy };
}

export function audit(sc, c, N) {
  let he = 0, hn = 0, det = 0;
  for (let i = 1; i <= N; i++) { const r = auditReplica(sc, c, i); he += r.edges; hn += r.none; det += r.detected; }
  return { N, hitsEdges: he, hitsNone: hn, detected: det, ...auditVerdict(he, hn, N) };
}

// --------------------------------------------------------------- time format
/** Clock of a scenario: sample index → "day d, hh:mm[:ss]". */
export function clock(t, stepSeconds, lang = "en") {
  const s = Math.round(t * stepSeconds), d = Math.floor(s / 86400), r = s % 86400;
  const hh = String(Math.floor(r / 3600)).padStart(2, "0"), mm = String(Math.floor((r % 3600) / 60)).padStart(2, "0"), ss = String(r % 60).padStart(2, "0");
  const time = stepSeconds < 60 ? `${hh}:${mm}:${ss}` : `${hh}:${mm}`;
  return `${lang === "ru" ? "день" : "day"} ${d + 1}, ${time}`;
}

/** A duration in samples as a readable amount of the scenario's time. */
export function span(samples, stepSeconds, lang = "en") {
  const s = samples * stepSeconds;
  const units = lang === "ru"
    ? [[1, "с"], [60, "мин"], [3600, "ч"], [86400, "сут"], [604800, "нед."], [31557600, "г."]]
    : [[1, "s"], [60, "min"], [3600, "h"], [86400, "days"], [604800, "weeks"], [31557600, "years"]];
  let pick = units[0];
  for (const u of units) if (s / u[0] >= 1.5) pick = u;
  const v = s / pick[0];
  const num = v >= 100 ? Math.round(v).toLocaleString(lang === "ru" ? "ru-RU" : "en-US") : (Math.round(v * 10) / 10).toString();
  return `${lang === "ru" ? num.replace(".", ",") : num} ${pick[1]}`;
}

// ======================================================================= page
// Everything below draws section I; it runs only in a browser.

const GROUP_COLORS = ["--series-1", "--series-3", "--series-7", "--series-2"];
const LINE_COLORS = ["--series-1", "--series-2", "--series-3", "--series-7"];

if (typeof document !== "undefined" && document.getElementById("industry")) startPage();

function startPage() {
  const root = document.documentElement;
  const section = document.getElementById("industry");
  const $ = (id) => document.getElementById(id);
  const lang = () => (root.dataset.lang === "ru" ? "ru" : "en");
  const L = (en, ru) => (lang() === "ru" ? ru : en);
  const tx = (v) => (v == null ? "" : typeof v === "string" ? v : v[lang()] ?? v.en);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
  const num = (v, d = 2) => { const s = fmt(v, d); return lang() === "ru" ? s.replace(".", ",") : s; };
  const intFmt = (v) => Math.round(v).toLocaleString(lang() === "ru" ? "ru-RU" : "en-US");

  const ui = { json: null, sc: null, c: null, r: null, selected: null, picks: null, range: "event", auditToken: 0, audit: null, charts: {} };

  // ------------------------------------------------------------- startup
  function scenarioFromHash() {
    const m = /^#industry\/([\w-]+)/.exec(location.hash);
    return m && ui.json.scenarios.some((s) => s.id === m[1]) ? m[1] : null;
  }
  async function start() {
    try {
      const res = await fetch(section.dataset.url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      ui.json = await res.json();
    } catch (err) {
      $("in-tabs").textContent = L(`Could not load the scenarios: ${err.message}`, `Не удалось загрузить сценарии: ${err.message}`);
      return;
    }
    ui.charts.series = new LinePlot("in-series", { height: 230, left: 56 });
    ui.charts.heat = new Heatmap("in-heat", { height: 220, left: 56 });
    ui.charts.p1 = new LinePlot("in-p1-plot", { height: 250, left: 46 });
    ui.charts.bars = new BarPlot("in-p2-bars", { height: 220 });
    const aria = { series: "EVT feature of the selected nodes over time / EVT-признак выбранных узлов во времени",
      heat: "|z| of every node around the alarm / |z| всех узлов вокруг тревоги",
      p1: "EVT indicator with thresholds u and q_EVT / Индикатор EVT с порогами u и q_EVT",
      bars: "Source probabilities with and without edges / Вероятности источника с рёбрами и без" };
    for (const [k, label] of Object.entries(aria)) { ui.charts[k].canvas.setAttribute("role", "img"); ui.charts[k].canvas.setAttribute("aria-label", label); }
    bindStatic();
    select(scenarioFromHash() || ui.json.scenarios[0].id, false);
    if (scenarioFromHash()) section.scrollIntoView();
  }

  function select(id, writeHash = true) {
    ui.sc = loadScenario(ui.json, id);
    ui.c = defaultControls(ui.sc);
    ui.selected = ui.sc.index.get(ui.c.source);
    ui.picks = null;
    ui.audit = null; ui.auditToken++;
    if (writeHash) history.replaceState(null, "", `#industry/${id}`);
    buildControls();
    run();
  }

  let frame = 0;
  function run() {
    ui.auditToken++; ui.audit = null; // a running audit belongs to the old settings
    $("in-audit-progress").hidden = true; $("in-audit-status").textContent = "";
    ui.r = analyse(ui.sc, ui.c);
    if (!frame) frame = requestAnimationFrame(() => { frame = 0; render(); });
  }

  function render() {
    if (!ui.r) return;
    $("in-graph-tip").hidden = true;
    tabs(); graphLegend(); drawGraph(); dataCard(); picks(); series(); heat(); p1(); p2(); auditView(); leakage(); report(); syncControls();
  }

  // ---------------------------------------------------------------- tabs
  function tabs() {
    $("in-tabs").innerHTML = ui.json.scenarios.map((s) =>
      `<button type="button" role="tab" data-id="${s.id}" aria-pressed="${s.id === ui.sc.id}" aria-selected="${s.id === ui.sc.id}">${esc(tx(s.name))}</button>`).join("");
  }

  // --------------------------------------------------------------- graph
  const graph = { pos: [], hover: null };
  const groupIndex = (gid) => ui.sc.groups.findIndex((g) => g.id === gid);
  const groupName = (gid) => tx(ui.sc.groups.find((g) => g.id === gid)?.name);
  const nodeLabel = (j) => ui.sc.nodes[j].label;
  const probs = () => (ui.r.stop ? null : ui.r.main.probabilities);

  function graphLegend() {
    $("in-graph-legend").innerHTML = ui.sc.groups.map((g, i) =>
      `<span class="key"><span class="swatch box" style="border-color:var(${GROUP_COLORS[i % 4]});background:color-mix(in srgb, var(${GROUP_COLORS[i % 4]}) 14%, transparent)"></span>${esc(tx(g.name))}</span>`).join("") +
      `<span class="key">★ ${esc(L("true source", "истинный источник"))}</span>` +
      `<span class="key"><span class="swatch ring" style="border-color:var(--critical)"></span>ŝ ${esc(L("estimate", "оценка"))}</span>` +
      `<span class="key"><span class="swatch grad-seq"></span>P(j)</span>` +
      `<span class="key"><span class="swatch line dashed" style="border-color:var(--axis)"></span>${esc(L("tie line, valve, pier or cross-group link", "перемычка, задвижка, опора или связь между группами"))}</span>`;
  }

  function drawGraph() {
    const canvas = $("in-graph"), box = $("in-graph-box");
    const xs = ui.sc.nodes.map((nd) => nd.x), ys = ui.sc.nodes.map((nd) => nd.y);
    const bx0 = Math.min(...xs), bx1 = Math.max(...xs), by0 = Math.min(...ys), by1 = Math.max(...ys);
    const aspect = (by1 - by0 || 0.2) / (bx1 - bx0 || 1);
    const W = box.clientWidth || 600, dpr = window.devicePixelRatio || 1;
    const H = aspect < 0.05 ? 170 : Math.max(W < 500 ? 200 : 240, Math.min(360, W * aspect + 110));
    canvas.style.height = `${H}px`; canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const sc = ui.sc, p = sc.p, r = ui.r;
    const R = Math.max(10, Math.min(17, W / (p * 2.6)));
    const mx = R + 26, my = R + 30;
    // Fit the node box to the canvas, keeping the layout's proportions.
    const kx = (W - 2 * mx) / (bx1 - bx0 || 1), ky = by1 - by0 > 0.02 ? (H - 2 * my) / (by1 - by0) : Infinity;
    const k = Math.min(kx, ky);
    const ox = (W - k * (bx1 - bx0)) / 2, oy = (H - k * (by1 - by0)) / 2 + 6;
    graph.pos = sc.nodes.map((nd) => ({ x: ox + (nd.x - bx0) * k, y: oy + (nd.y - by0) * k }));
    graph.R = R;
    const font = (s, w = 400) => `${w} ${s}px system-ui, sans-serif`;
    // Group boxes.
    sc.groups.forEach((g, gi) => {
      const pts = graph.pos.filter((_, j) => sc.groupOf[j] === g.id);
      if (!pts.length) return;
      const pad = R + 9;
      const x0 = Math.min(...pts.map((q) => q.x)) - pad, x1 = Math.max(...pts.map((q) => q.x)) + pad;
      const y0 = Math.min(...pts.map((q) => q.y)) - pad - 12, y1 = Math.max(...pts.map((q) => q.y)) + pad;
      const col = color(GROUP_COLORS[gi % 4]);
      ctx.globalAlpha = 0.1; ctx.fillStyle = col;
      ctx.beginPath(); ctx.roundRect(x0, y0, x1 - x0, y1 - y0, 10); ctx.fill();
      ctx.globalAlpha = 0.7; ctx.strokeStyle = col; ctx.lineWidth = 1; ctx.stroke(); ctx.globalAlpha = 1;
      ctx.font = font(11, 600); ctx.fillStyle = color("--ink-2"); ctx.textAlign = "left"; ctx.textBaseline = "top";
      const gname = tx(g.name), gw = ctx.measureText(gname).width;
      ctx.fillText(gname, Math.max(2, Math.min(x0 + 6, W - gw - 2)), y0 + 3);
    });
    // Edges.
    for (const e of sc.edges) {
      const a = graph.pos[sc.index.get(e.a)], b = graph.pos[sc.index.get(e.b)];
      ctx.strokeStyle = color("--axis"); ctx.lineWidth = e.kind === "tie" ? 1.6 : 2;
      ctx.setLineDash(e.kind === "tie" ? [5, 4] : []);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke(); ctx.setLineDash([]);
      if (e.label) {
        // Labels of short horizontal ties go below the group boxes, where the nodes do not cover them.
        const flat = Math.abs(a.y - b.y) < R && Math.abs(a.x - b.x) < 6 * R;
        const label = tx(e.label), mxp = (a.x + b.x) / 2, myp = (a.y + b.y) / 2 + (flat ? R + 10 : 0);
        ctx.font = font(10); const w = ctx.measureText(label).width;
        ctx.fillStyle = color("--surface"); ctx.globalAlpha = 0.9; ctx.fillRect(mxp - w / 2 - 3, myp + 4, w + 6, 13); ctx.globalAlpha = 1;
        ctx.fillStyle = color("--muted"); ctx.textAlign = "center"; ctx.textBaseline = "top"; ctx.fillText(label, mxp, myp + 5);
      }
    }
    // Nodes: fill = P(j) on the sequential ramp, border = group colour.
    const P = probs(), pmax = P ? Math.max(...P) : 1;
    const lo = rgb(color("--seq-lo")), hi = rgb(color("--seq-hi"));
    sc.nodes.forEach((nd, j) => {
      const q = graph.pos[j];
      const f = P ? P[j] / pmax : 0, fill = lo.map((v, k) => Math.round(v + (hi[k] - v) * f));
      ctx.beginPath(); ctx.arc(q.x, q.y, R, 0, Math.PI * 2);
      ctx.fillStyle = `rgb(${fill.join(",")})`; ctx.fill();
      ctx.strokeStyle = color(GROUP_COLORS[groupIndex(nd.group) % 4]); ctx.lineWidth = 2.5; ctx.stroke();
      ctx.font = font(Math.max(9, Math.min(11, R * 0.7)), 600); ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillStyle = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2] > 140 ? "#0b0b0b" : "#ffffff";
      ctx.fillText(nd.label, q.x, q.y + 0.5);
      if (j === ui.selected) { ctx.setLineDash([3, 3]); ctx.strokeStyle = color("--ink"); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(q.x, q.y, R + 9, 0, Math.PI * 2); ctx.stroke(); ctx.setLineDash([]); }
      if (!r.stop && j === r.estimate) {
        ctx.strokeStyle = color("--critical"); ctx.lineWidth = 3; ctx.beginPath(); ctx.arc(q.x, q.y, R + 4.5, 0, Math.PI * 2); ctx.stroke();
        ctx.font = font(12, 700); ctx.fillStyle = color("--critical"); ctx.textAlign = "right"; ctx.textBaseline = "bottom"; ctx.fillText("ŝ", q.x - R - 2, q.y - R + 2);
      }
      if (j === r.data.source) {
        ctx.font = font(15); ctx.textAlign = "left"; ctx.textBaseline = "bottom";
        ctx.lineWidth = 3; ctx.strokeStyle = color("--surface"); ctx.strokeText("★", q.x + R - 3, q.y - R + 4);
        ctx.fillStyle = color("--ink"); ctx.fillText("★", q.x + R - 3, q.y - R + 4);
      }
      if (j === graph.hover) { ctx.strokeStyle = color("--ink-2"); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(q.x, q.y, R + 2, 0, Math.PI * 2); ctx.stroke(); }
    });
  }
  function rgb(hex) { const h = hex.replace("#", ""); return [0, 2, 4].map((i) => parseInt(h.slice(i, i + 2), 16)); }

  function graphHit(e) {
    const rect = $("in-graph").getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
    let best = null, bd = Infinity;
    graph.pos.forEach((q, j) => { const d = Math.hypot(q.x - x, q.y - y); if (d < (graph.R || 12) + 6 && d < bd) { bd = d; best = j; } });
    return { j: best, x, y };
  }
  function graphTip(j, x, y) {
    const tip = $("in-graph-tip");
    if (j == null) { tip.hidden = true; return; }
    const sc = ui.sc, r = ui.r, nd = sc.nodes[j], evtCh = sc.channels.find((c) => c.evt);
    const rows = [
      [L("group", "группа"), groupName(nd.group)],
      [L("EVT feature", "EVT-признак"), `${tx(sc.feature.name)}, ${tx(sc.feature.unit)}`],
      [L("channels", "каналы"), sc.channels.map((c) => tx(c.name)).join(", ")],
      [L("hops from the true source", "переходов от истинного источника"), String(r.data.hops[j])],
    ];
    if (!r.stop) {
      rows.push([L("P(source), with edges", "P(источник), с рёбрами"), num(r.withEdges.probabilities[j], 3)]);
      rows.push([L("P(source), no edges", "P(источник), без рёбер"), num(r.noEdges.probabilities[j], 3)]);
      const k = r.order.rank[j];
      rows.push([L("alarm order (|z| ≥ 4)", "порядок реакции (|z| ≥ 4)"), k ? `#${k}, ${clock(r.order.first[j], sc.stepSeconds, lang())}` : L("no response in the event window", "нет реакции в окне события")]);
    }
    tip.innerHTML = `<div class="tip-title"><b>${esc(nd.label)}</b>${j === r.data.source ? " ★" : ""}${!r.stop && j === r.estimate ? " ŝ" : ""}${evtCh ? "" : ""}</div>` +
      rows.map(([k, v]) => `<div class="tip-row"><span>${esc(k)}:</span><strong>${esc(v)}</strong></div>`).join("");
    tip.hidden = false;
    const W = $("in-graph-box").clientWidth, tw = tip.offsetWidth;
    tip.style.left = `${Math.max(4, x + 14 + tw > W - 4 ? x - tw - 14 : x + 14)}px`;
    tip.style.top = `${Math.max(4, y - 10)}px`;
  }

  // ----------------------------------------------------------- data card
  function dataCard() {
    const sc = ui.sc;
    $("in-path").innerHTML = sc.dataPath.map((b, i) => i === sc.dataPath.length - 1
      ? `<li><a href="#s4" title="${esc(L("Section 4: the agent pipeline", "Раздел 4: конвейер агента"))}">${esc(tx(b))}</a></li>` : `<li>${esc(tx(b))}</li>`).join("");
    const head = [L("Channel", "Канал"), L("Unit", "Ед."), L("Sensor", "Датчик"), L("Raw rate", "Исходная частота"), L("Rate used", "Используемая частота"), "EVT"];
    $("in-channels").innerHTML = `<thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` +
      sc.channels.map((c) => `<tr${c.evt ? ' class="hl"' : ""}><td>${esc(tx(c.name))}</td><td>${esc(tx(c.unit))}</td><td>${esc(tx(c.sensor))}</td><td>${esc(tx(c.rawRate))}</td><td>${esc(tx(c.rateUsed))}</td><td>${c.evt ? "●" : ""}</td></tr>`).join("") + "</tbody>";
    $("in-bg-text").innerHTML = `<b>${esc(L("Background window", "Окно фона"))}.</b> ${esc(tx(sc.background))}`;
    $("in-split-text").innerHTML = `<b>${esc(L("Split group", "Группа разбиения"))}.</b> ${esc(tx(sc.splitGroup))}`;
  }

  // --------------------------------------------------------- time series
  function candidatePicks() {
    const sc = ui.sc, r = ui.r, p = sc.p, src = r.data.source;
    const out = [];
    const add = (j, why) => { if (j != null && !out.some((o) => o.j === j)) out.push({ j, why }); };
    add(ui.selected, L("clicked node", "выбранный узел"));
    add(src, L("true source", "истинный источник"));
    if (!r.stop) add(r.estimate, L("estimate ŝ", "оценка ŝ"));
    for (let j = 0; j < p; j++) if (r.data.hops[j] === 1) add(j, L("neighbour of the source", "сосед источника"));
    const far = r.data.hops.reduce((best, h, j) => (h > r.data.hops[best] ? j : best), 0);
    add(far, L("far node", "дальний узел"));
    return out;
  }
  function picks() {
    const cands = candidatePicks();
    if (!ui.picks) {
      const far = cands[cands.length - 1].j;
      ui.picks = new Set(cands.filter((c, i) => i < 3 || c.j === far).slice(0, 4).map((c) => c.j));
    }
    ui.picks.add(ui.selected);
    while (ui.picks.size > 4) { const drop = [...ui.picks].find((j) => j !== ui.selected); ui.picks.delete(drop); }
    const order = [...ui.picks];
    $("in-picks").innerHTML = cands.map((c) => {
      const k = order.indexOf(c.j), on = k >= 0;
      return `<label class="in-pick"><input type="checkbox" data-j="${c.j}" ${on ? "checked" : ""} ${c.j === ui.selected ? "disabled" : ""}>` +
        `${on ? `<span class="swatch line" style="background:var(${LINE_COLORS[k]})"></span>` : ""}<b>${esc(nodeLabel(c.j))}</b> <span class="muted">${esc(c.why)}</span></label>`;
    }).join("") + `<span class="hint">${esc(L("up to 4 lines", "не более 4 линий"))}</span>`;
  }
  function windowRange() {
    const r = ui.r, d = r.data;
    if (ui.range === "all") return [0, d.n - 1];
    const spanSteps = Math.max(d.eventEnd - d.onset, 10);
    const lo = Math.max(0, Math.min(d.onset, r.t ?? d.onset) - 4 * spanSteps);
    const hi = Math.min(d.n - 1, d.eventEnd + Math.max(...d.hops.filter(Number.isFinite)) * ui.c.delay + 4 * spanSteps);
    return [lo, hi];
  }
  const shortClock = (t) => {
    const sc = ui.sc, s = Math.round(t * sc.stepSeconds), day = Math.floor(s / 86400) + 1, rr = s % 86400;
    const hh = String(Math.floor(rr / 3600)).padStart(2, "0"), mm = String(Math.floor((rr % 3600) / 60)).padStart(2, "0"), ss = String(rr % 60).padStart(2, "0");
    const multiDay = sc.n * sc.stepSeconds > 86400;
    const time = sc.stepSeconds < 60 ? `${hh}:${mm}:${ss}` : `${hh}:${mm}`;
    return multiDay ? `${L("d", "д")}${day} ${time}` : time;
  };
  function series() {
    const r = ui.r, d = r.data, p = d.p, [lo, hi] = windowRange(), n = hi - lo + 1, B = r.cfg.baseline;
    const order = [...ui.picks];
    const ys = order.map((j) => Float64Array.from({ length: n }, (_, i) => d.v[(lo + i) * p + j]));
    const unit = tx(ui.sc.feature.unit);
    ui.charts.series.update({
      n, x: (i) => lo + i, xFormat: shortClock,
      series: order.map((j, k) => ({ y: ys[k], color: LINE_COLORS[k], width: k === 0 ? 2 : 1.5, label: nodeLabel(j) })),
      bands: B > lo ? [{ x0: lo, x1: Math.min(B, hi), color: "--band-neutral" }] : [],
      vlines: [{ x: d.onset, color: "--ink", dash: [5, 4], label: "t*" }, r.stop ? null : { x: r.t, color: "--critical", label: "t_EVT", row: 1 }].filter(Boolean),
      yLabel: `${tx(ui.sc.feature.name)}${unit && unit !== "–" ? `, ${unit}` : ""}`,
      tooltip: (i) => ({ title: clock(lo + i, ui.sc.stepSeconds, lang()), rows: order.map((j, k) => ({ color: LINE_COLORS[k], value: num(ys[k][i], 3), label: ` ${nodeLabel(j)}` })) }),
    });
  }
  function heat() {
    const r = ui.r, d = r.data, sc = ui.sc, p = d.p;
    const rows = sc.nodes.map((_, j) => j).sort((a, b) => groupIndex(sc.groupOf[a]) - groupIndex(sc.groupOf[b]) || a - b);
    const centre = r.stop ? d.onset : r.t;
    const maxDelay = Math.max(...d.hops.filter(Number.isFinite)) * ui.c.delay;
    const W = Math.max(60, 2 * (d.eventEnd - d.onset + maxDelay));
    const bin = Math.max(1, Math.ceil(W / 60)), cols = Math.ceil(W / bin);
    const start = Math.max(0, Math.min(d.n - cols * bin, centre - Math.floor(cols * bin / 3)));
    const val = (row, col) => {
      let m = 0;
      for (let t = start + col * bin; t < Math.min(d.n, start + (col + 1) * bin); t++) m = Math.max(m, r.det.z[t * p + rows[row]]);
      return m;
    };
    const colOf = (t) => Math.floor((t - start) / bin);
    ui.charts.heat.update({
      rows: p, cols, vmax: 8, value: val, rowLabel: (row) => nodeLabel(rows[row]), colLabel: (col) => shortClock(start + col * bin),
      xTicks: [0, Math.floor(cols / 3), Math.floor((2 * cols) / 3)],
      marks: [{ c: colOf(d.onset), color: "--ink", dash: [4, 3] }, r.stop ? null : { c: colOf(r.t) }].filter((m) => m && m.c >= 0 && m.c < cols),
      tooltip: (row, col) => ({ title: `${nodeLabel(rows[row])} · ${groupName(sc.groupOf[rows[row]])}`, rows: [{ value: num(val(row, col), 2), label: ` max |z|, ${clock(start + col * bin, sc.stepSeconds, lang())}${bin > 1 ? ` + ${bin}` : ""}` }] }),
    });
    // Spread table.
    const head = [L("Node", "Узел"), L("Group", "Группа"), L("Hops from ★", "Переходов от ★"), L("First |z| ≥ 4", "Первый |z| ≥ 4"), L("Order", "Порядок")];
    const items = sc.nodes.map((nd, j) => j).sort((a, b) => (r.order?.first[a] ?? Infinity) - (r.order?.first[b] ?? Infinity));
    $("in-spread").innerHTML = `<thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` + items.map((j) =>
      `<tr${j === d.source ? ' class="hl"' : ""}><td>${esc(nodeLabel(j))}</td><td>${esc(groupName(sc.groupOf[j]))}</td><td>${d.hops[j]}</td>` +
      `<td>${r.order?.first[j] != null ? esc(clock(r.order.first[j], sc.stepSeconds, lang())) : "–"}</td><td>${r.order?.rank[j] ?? "–"}</td></tr>`).join("") + "</tbody>";
  }

  // ------------------------------------------------------------------ P1
  function tile(label, value, sub, cls = "") {
    return `<div class="tile"><div class="t-label">${label}</div><div class="t-value ${cls}">${value}</div>${sub ? `<div class="t-sub">${sub}</div>` : ""}</div>`;
  }
  function p1() {
    const r = ui.r, d = r.data, sc = ui.sc, det = r.det, B = r.cfg.baseline;
    $("in-p1-stop").hidden = !r.stop;
    ui.charts.p1.update({
      n: d.n, xFormat: shortClock,
      series: [{ y: det.indicator, color: "--series-1", width: 1.25, label: "I_t" }],
      bands: [{ x0: 0, x1: B, color: "--band-neutral" }],
      hlines: [{ y: det.u, color: "--muted", dash: [4, 3], label: "u", side: "left" }, { y: det.alarmThreshold, color: "--critical", label: "q_EVT" }],
      vlines: [{ x: d.onset, color: "--ink", dash: [5, 4], label: "t*" }, r.stop ? null : { x: r.t, color: "--critical", label: "t_EVT", row: 1 }].filter(Boolean),
      points: r.episodes.map((t) => ({ x: t, y: det.indicator[t], color: "--series-2", r: 4.5 })),
      tooltip: (i) => ({ title: clock(i, sc.stepSeconds, lang()), rows: [{ color: "--series-1", value: num(det.indicator[i], 2), label: " I_t" }, { color: "--critical", value: num(det.alarmThreshold, 2), label: " q_EVT" }] }),
    });
    const step = sc.stepSeconds, lg = lang();
    const hoursAbove = det.indicator.reduce((s, v, t) => s + (t >= B && v > det.alarmThreshold ? 1 : 0), 0);
    const tiles = [
      tile(L("True onset t*", "Истинное начало t*"), esc(clock(d.onset, step, lg)), `${L("sample", "отсчёт")} ${d.onset}`),
      tile(L("Alarm t<sub>EVT</sub>", "Тревога t<sub>EVT</sub>"), r.stop ? "–" : esc(clock(r.t, step, lg)), r.stop ? esc(L("no persistent exceedance", "нет устойчивого превышения")) : `${L("sample", "отсчёт")} ${r.t}`, r.stop ? "bad" : ""),
      tile(L("Delay t<sub>EVT</sub> − t*", "Задержка t<sub>EVT</sub> − t*"), r.stop ? "–" : `${r.delay}`, r.stop ? "" : `${L("samples", "отсчётов")} = ${esc(span(Math.abs(r.delay), step, lg))}${r.delay < 0 ? esc(L(" before the onset: an early alarm", " до начала: ранняя тревога")) : ""}`, !r.stop && r.delay < 0 ? "bad" : ""),
      tile(L("GPD of the background", "GPD фона"), det.gpd ? `ξ̂ = ${num(det.gpd.shape, 3)}` : "–", det.gpd ? `σ̃ = ${num(det.gpd.scale, 3)}, u = ${num(det.u, 2)}, ${det.excess.length} ${L("excesses", "превышений")}` : esc(L("too few excesses: empirical quantile", "мало превышений: эмпирический квантиль"))),
      tile("p, r, q", `${num(r.cfg.alarmProbability, 4)}, ${r.cfg.persistence}`, `q = ${num(r.cfg.tailQuantile, 2)}, top-k = ${r.cfg.topK}`),
      tile(L("Predicted ARL₀ = μ<sub>r</sub>(1 − p)", "Прогноз ARL₀ = μ<sub>r</sub>(1 − p)"), intFmt(r.arl0), `${L("samples", "отсчётов")} ≈ ${esc(span(r.arl0, step, lg))}`),
      tile(L("False alarms, event-free check", "Ложные тревоги, проверка без события"), `${r.chkEpisodes.length}`,
        `${L("predicted", "прогноз")} ${num(r.predicted, 2)} ${L("in", "за")} ${esc(span(r.check.n, step, lg))} ` +
        `<span class="badge ${r.consistent ? "good" : "critical"}">${r.consistent ? "✓ " + esc(L("consistent", "согласуется")) : "✗ " + esc(L("background not normal: the method says so", "фон ненормален: метод это сообщает"))}</span>`),
      tile(L("Episodes in this record", "Эпизодов в этой записи"), `${r.episodes.length}`, `${hoursAbove} ${L("samples above q<sub>EVT</sub>; refractory", "отсчётов выше q<sub>EVT</sub>; рефрактерный период")} ${ui.c.refractory}`),
    ];
    $("in-p1-tiles").innerHTML = tiles.join("");
    $("in-p1-text").textContent = tx(sc.p1);
    const eh = [L("Record", "Запись"), "#", L("Sample", "Отсчёт"), L("Time", "Время"), L("Relative to t*", "Относительно t*")];
    const rows = [...r.episodes.map((t, i) => [L("with event", "с событием"), i + 1, t, clock(t, step, lg), t - d.onset]),
      ...r.chkEpisodes.map((t, i) => [L("event-free check", "проверка без события"), i + 1, t, clock(t, step, lg), "–"])];
    $("in-episodes").innerHTML = `<thead><tr>${eh.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` +
      (rows.length ? rows.map((row) => `<tr>${row.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("") : `<tr><td colspan="5">${esc(L("no alarms", "тревог нет"))}</td></tr>`) + "</tbody>";
  }

  // ------------------------------------------------------------------ P2
  function p2() {
    const r = ui.r, sc = ui.sc;
    $("in-p2-stop").hidden = !r.stop;
    $("in-p2-bars").hidden = !!r.stop;
    $("in-p2-text").textContent = tx(sc.p2);
    if (r.stop) { $("in-features").innerHTML = ""; return; }
    const labels = sc.nodes.map((nd) => nd.label);
    ui.charts.bars.update({
      labels, groups: [{ values: r.withEdges.probabilities, color: "--series-1", label: "edges" }, { values: r.noEdges.probabilities, color: "--muted", label: "none" }],
      marks: (i) => `${i === r.data.source ? "★" : ""}${i === r.estimate ? "ŝ" : ""}`,
      tooltip: (i) => ({ title: `${labels[i]} · ${groupName(sc.groupOf[i])}`, rows: [
        { color: "--series-1", value: num(r.withEdges.probabilities[i], 3), label: ` ${L("with edges", "с рёбрами")}` },
        { color: "--muted", value: num(r.noEdges.probabilities[i], 3), label: ` ${L("no edges", "без рёбер")}` }] }),
    });
    const head = [L("Node", "Узел"), "peak", "energy", "latency", "degree", "neighbor", L("P, edges", "P, рёбра"), L("P, no edges", "P, без рёбер")];
    const f = r.withEdges.features, g = r.noEdges.features;
    $("in-features").innerHTML = `<thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` + sc.nodes.map((nd, j) =>
      `<tr${j === r.estimate ? ' class="hl"' : ""}><td>${esc(nd.label)}${j === r.data.source ? " ★" : ""}</td>${[0, 1, 2, 3, 4].map((k) => `<td>${num(f[j * 5 + k], 2)}</td>`).join("")}` +
      `<td>${num(r.withEdges.probabilities[j], 3)}</td><td>${num(r.noEdges.probabilities[j], 3)}</td></tr>`).join("") + "</tbody>";
    void g;
  }

  function auditView() {
    const host = $("in-audit-result"), a = ui.audit;
    if (!a) { host.innerHTML = `<p class="hint">${esc(L("Not run for these settings yet.", "Для этих настроек аудит ещё не запускался."))}</p>`; return; }
    const pct = (k) => `${Math.round((100 * k) / a.N)} %`;
    const ci = (c) => `[${Math.round(100 * c[0])}; ${Math.round(100 * c[1])}] %`;
    const bar = (lo, hi, k, col, y) => `<line x1="${8 + lo * 284}" x2="${8 + hi * 284}" y1="${y}" y2="${y}" stroke="var(${col})" stroke-width="6" stroke-linecap="round" opacity="0.35"/>` +
      `<circle cx="${8 + (k / a.N) * 284}" cy="${y}" r="5" fill="var(${col})" stroke="var(--surface)" stroke-width="2"/>`;
    host.innerHTML = `<div class="tiles in-tiles">` +
      tile(L("Top-1 hits, with edges", "Попадания top-1, с рёбрами"), `${a.hitsEdges} / ${a.N}`, `${pct(a.hitsEdges)}, 95 % ${ci(a.ciE)}`) +
      tile(L("Top-1 hits, no edges", "Попадания top-1, без рёбер"), `${a.hitsNone} / ${a.N}`, `${pct(a.hitsNone)}, 95 % ${ci(a.ciN)}`) + `</div>` +
      `<svg class="in-ci" viewBox="0 0 300 44" role="img" aria-label="${esc(L("Wilson intervals of the two hit rates", "Интервалы Уилсона для двух долей попаданий"))}">` +
      `<line x1="8" x2="292" y1="40" y2="40" stroke="var(--axis)"/>` + bar(a.ciE[0], a.ciE[1], a.hitsEdges, "--series-1", 12) + bar(a.ciN[0], a.ciN[1], a.hitsNone, "--muted", 28) + `</svg>` +
      `<p><span class="badge ${a.accuracy ? "good" : "serious"}">${a.accuracy ? "✓ " + esc(L("Edges give accuracy", "Рёбра дают точность"))
        : esc(L("No accuracy gain: we claim localisation and traceability, not accuracy", "Выигрыша в точности нет: заявляем локализацию и прослеживаемость, а не точность"))}</span></p>` +
      `<p class="hint">${esc(L(`Alarm found in ${a.detected} of ${a.N} replicas; a replica without an alarm counts as a miss for both.`, `Тревога найдена в ${a.detected} из ${a.N} записей; запись без тревоги считается промахом для обоих вариантов.`))}</p>`;
  }

  function runAudit() {
    const token = ++ui.auditToken, N = +$("in-audit-n").value, sc = ui.sc, c = { ...ui.c };
    let i = 0, he = 0, hn = 0, det = 0;
    const prog = $("in-audit-progress"), status = $("in-audit-status");
    prog.hidden = false; prog.max = N; prog.value = 0;
    ui.audit = null; auditView();
    const stepFn = () => {
      if (token !== ui.auditToken) return;
      const until = performance.now() + 25;
      while (i < N && performance.now() < until) {
        i++;
        const rr = auditReplica(sc, c, i);
        he += rr.edges; hn += rr.none; det += rr.detected;
      }
      prog.value = i; status.textContent = `${i} / ${N}`;
      if (i < N) { setTimeout(stepFn, 0); return; }
      prog.hidden = true; status.textContent = L(`done: ${N} recordings`, `готово: ${N} записей`);
      ui.audit = { N, hitsEdges: he, hitsNone: hn, detected: det, ...auditVerdict(he, hn, N) };
      auditView(); report();
    };
    setTimeout(stepFn, 0);
  }

  function leakage() {
    const sc = ui.sc;
    $("in-leak-text").textContent = tx(sc.leakage);
    const groups = sc.groups.slice(0, 3), per = 4, cell = 15, gap = 2;
    // Random split: a fixed interleaving cuts every group; grouped split: whole groups on each side.
    const cells = groups.flatMap((g, gi) => Array.from({ length: per }, (_, k) => ({ gi, k })));
    const randomTest = new Set([1, 4, 6, 9, 11]);
    const randomTrain = cells.filter((_, i) => !randomTest.has(i)), randomTestCells = cells.filter((_, i) => randomTest.has(i));
    const groupedTrain = cells.filter((cc) => cc.gi < groups.length - 1), groupedTest = cells.filter((cc) => cc.gi === groups.length - 1);
    const strip = (list, x, y) => list.map((cc, i) => `<rect x="${x + i * (cell + gap)}" y="${y}" width="${cell}" height="${cell}" rx="3" fill="var(${GROUP_COLORS[cc.gi % 4]})"/>`).join("");
    const row = (title, train, test, ok, y) => {
      const x0 = 120, x1 = x0 + train.length * (cell + gap) + 26;
      return `<text x="0" y="${y + 11}" class="in-svg-label">${esc(title)}</text>` +
        `<text x="${x0}" y="${y - 4}" class="in-svg-small">${esc(L("train", "обучение"))}</text>${strip(train, x0, y)}` +
        `<text x="${x1}" y="${y - 4}" class="in-svg-small">${esc(L("test", "тест"))}</text>${strip(test, x1, y)}` +
        `<text x="${x1 + test.length * (cell + gap) + 10}" y="${y + 11}" class="in-svg-verdict" fill="var(${ok ? "--good-ink" : "--critical"})">${ok ? "✓ " + esc(L("groups whole", "группы целые")) : "✗ " + esc(L("groups cut", "группы разрезаны"))}</text>`;
    };
    $("in-leak-svg").innerHTML = `<svg class="in-leak-svg" viewBox="0 0 560 96" role="img" aria-label="${esc(L("Random split versus grouped split", "Случайное разбиение против разбиения по группам"))}">` +
      row(L("random split", "случайное"), randomTrain, randomTestCells, false, 16) + row(L("grouped split", "по группам"), groupedTrain, groupedTest, true, 64) + `</svg>` +
      `<div class="legend">${groups.map((g, gi) => `<span class="key"><span class="swatch" style="background:var(${GROUP_COLORS[gi % 4]})"></span>${esc(tx(g.name))}</span>`).join("")}</div>`;
  }

  // ------------------------------------------------------------------ P3
  function report() {
    const r = ui.r, sc = ui.sc, lg = lang(), step = sc.stepSeconds;
    $("in-p3-text").textContent = tx(sc.p3);
    if (r.stop) {
      $("in-report").innerHTML = `<div class="stop-card"><code>stop_reason = "no_persistent_exceedance"</code><p>${esc(L("No alarm: there is nothing to report; the pipeline stops after detection.", "Тревоги нет: сообщать не о чем; конвейер останавливается после детекции."))}</p></div>`;
      $("in-check").innerHTML = "";
      return;
    }
    const s = r.estimate, P = r.main.probabilities[s];
    const items = [
      { key: L("alarm sample t_EVT", "отсчёт тревоги t_EVT"), value: r.t, digits: 0 },
      { key: L("persistence r", "устойчивость r"), value: r.cfg.persistence, digits: 0 },
      { key: L("alarm probability p", "вероятность тревоги p"), value: r.cfg.alarmProbability, digits: 4 },
      { key: L("P(ŝ)", "P(ŝ)"), value: P, digits: 3 },
      { key: L("ARL₀, samples", "ARL₀, отсчётов"), value: Math.round(r.arl0), digits: 0 },
    ];
    if (ui.audit) items.push({ key: L("audit hits with edges", "попаданий аудита с рёбрами"), value: ui.audit.hitsEdges, digits: 0 }, { key: L("audit hits without edges", "попаданий аудита без рёбер"), value: ui.audit.hitsNone, digits: 0 });
    const fixed = (it) => { const t = it.digits ? it.value.toFixed(it.digits) : String(it.value); return lang() === "ru" ? t.replace(".", ",") : t; };
    const v = (k) => `<span class="in-num" data-k="${k}">${fixed(items[k])}</span>`;
    const audit = ui.audit
      ? L(`Audit over ${ui.audit.N} recordings: ${v(5)} top-1 hits with edges and ${v(6)} without; ${ui.audit.accuracy ? "the edges give accuracy" : "no accuracy gain, so the graph is used for localisation and traceability"}.`,
        `Аудит на ${ui.audit.N} записях: ${v(5)} попаданий top-1 с рёбрами и ${v(6)} без рёбер; ${ui.audit.accuracy ? "рёбра дают точность" : "выигрыша в точности нет, поэтому граф используется для локализации и прослеживаемости"}.`)
      : L("Audit: not run yet for these settings.", "Аудит: для этих настроек ещё не запускался.");
    $("in-report").innerHTML = `<p><b>${esc(tx(sc.name))}.</b> ` + L(
      `Alarm at ${esc(clock(r.t, step, lg))} (sample ${v(0)}), after r = ${v(1)} exceedances in a row of the POT/GPD level with p = ${v(2)}. ` +
      `Most likely starting element: <b>${esc(nodeLabel(s))}</b> (${esc(groupName(sc.groupOf[s]))}), P = ${v(3)}${ui.c.edges ? ", ranked on the system graph" : ", ranked without edges"}. ` +
      `Expected wait for a false alarm under the background model: ${v(4)} samples (${esc(span(r.arl0, step, lg))}). ${audit} The operator decides.`,
      `Тревога в ${esc(clock(r.t, step, lg))} (отсчёт ${v(0)}) после r = ${v(1)} превышений подряд уровня POT/GPD при p = ${v(2)}. ` +
      `Наиболее вероятный начальный элемент: <b>${esc(nodeLabel(s))}</b> (${esc(groupName(sc.groupOf[s]))}), P = ${v(3)}${ui.c.edges ? ", ранжирование по графу системы" : ", ранжирование без рёбер"}. ` +
      `Ожидаемый интервал до ложной тревоги по модели фона: ${v(4)} отсчётов (${esc(span(r.arl0, step, lg))}). ${audit} Решение принимает оператор.`) + `</p>`;
    // Read every number back from the rendered report and compare it with the pipeline value.
    const nodes = [...$("in-report").querySelectorAll(".in-num")];
    const head = [L("Quantity", "Величина"), L("In the report", "В отчёте"), L("Pipeline value", "Значение конвейера"), L("Equal", "Совпадает")];
    $("in-check").innerHTML = `<thead><tr>${head.map((h) => `<th>${esc(h)}</th>`).join("")}</tr></thead><tbody>` + items.map((it, k) => {
      const shown = nodes.find((nd) => +nd.dataset.k === k)?.textContent ?? "";
      const parsed = parseFloat(shown.replace(/\s/g, "").replace(",", "."));
      const ok = Number.isFinite(parsed) && Math.abs(parsed - it.value) <= 0.5 * 10 ** -it.digits + 1e-12;
      return `<tr><td>${esc(it.key)}</td><td>${esc(shown)}</td><td>${esc(String(+it.value.toPrecision(8)))}</td><td class="${ok ? "in-ok" : "in-bad"}">${ok ? "✓" : "✗"}</td></tr>`;
    }).join("") + "</tbody>";
  }

  // ------------------------------------------------------------- controls
  const CONTROLS = () => {
    const sc = ui.sc, e = sc.event, count = e.clustered ? e.clustered.count : 1;
    const span0 = count * e.duration + (count - 1) * (e.clustered?.gap ?? 0);
    return [
      { head: ["Record", "Запись"] },
      { k: "seed", type: "number", min: 1, max: 999, en: "Seed", ru: "Seed" },
      { k: "source", type: "select", options: sc.nodes.map((nd) => [nd.id, nd.label]), en: "Source node", ru: "Узел-источник" },
      { k: "onset", min: Math.min(e.onset, Math.round(sc.defaults.baseline * 0.5)), max: sc.n - span0 - 1, step: 1, en: "Onset t* (sample)", ru: "Начало t* (отсчёт)", digits: 0 },
      { k: "magnitude", min: 1, max: 14, step: 0.5, en: "Event magnitude (in σ of the background)", ru: "Сила события (в σ фона)", digits: 1 },
      { k: "delay", min: 0, max: Math.max(10, 3 * e.delay), step: 1, en: "Delay per hop (samples)", ru: "Задержка на переход (отсчётов)", digits: 0 },
      { k: "decay", min: 0.2, max: 1, step: 0.05, en: "Decay per hop", ru: "Затухание на переход", digits: 2 },
      { k: "heavyTail", type: "toggle", en: "Heavy-tail burst (Student-t, 3 d.o.f.)", ru: "Тяжёлый хвост всплеска (Стьюдент, 3 ст. св.)" },
      { k: "memory", min: 0, max: 0.9, step: 0.05, en: "Background memory φ (AR(1))", ru: "Память фона φ (AR(1))", digits: 2,
        hint: ["Raise φ to make exceedances cluster: the event-free check then shows more false alarms than ARL₀ predicts.", "Увеличьте φ, чтобы превышения шли группами: проверка без события покажет больше ложных тревог, чем прогноз ARL₀."] },
      { head: ["POT / GPD", "POT / GPD"] },
      { k: "baseline", min: Math.round(sc.n * 0.1), max: sc.n - 50, step: 1, en: "Background B", ru: "Фон B", digits: 0 },
      { k: "tailQuantile", min: 0.8, max: 0.99, step: 0.01, en: "Tail quantile q", ru: "Квантиль хвоста q", digits: 2 },
      { k: "alarmProbability", min: 0.95, max: 0.9995, step: 0.0005, en: "Alarm probability p", ru: "Вероятность тревоги p", digits: 4 },
      { k: "persistence", min: 1, max: 5, step: 1, en: "Persistence r", ru: "Устойчивость r", digits: 0 },
      { k: "topK", min: 1, max: Math.min(4, sc.p), step: 1, en: "Top-k nodes in the indicator", ru: "Top-k узлов в индикаторе", digits: 0 },
      { k: "refractory", min: 1, max: Math.max(48, 4 * sc.defaults.refractory), step: 1, en: "Refractory period (episodes)", ru: "Рефрактерный период (эпизоды)", digits: 0 },
      { head: ["Ranking", "Ранжирование"] },
      { k: "edges", type: "toggle", en: "Use the system graph (edges on)", ru: "Использовать граф системы (рёбра включены)" },
    ];
  };
  function buildControls() {
    const host = $("in-controls");
    host.innerHTML = CONTROLS().map((ct) => {
      const both = ([en, ru]) => `<span lang="en">${esc(en)}</span><span lang="ru">${esc(ru)}</span>`;
      if (ct.head) return `<div class="ctl-head"><h3>${both(ct.head)}</h3></div>`;
      const name = `<span lang="en">${esc(ct.en)}</span><span lang="ru">${esc(ct.ru)}</span>`;
      let body;
      if (ct.type === "toggle") body = `<label class="switch"><input type="checkbox" role="switch" data-k="${ct.k}"> ${name}</label>`;
      else if (ct.type === "select") body = `<label><span class="ctl-name">${name}</span><select data-k="${ct.k}">${ct.options.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("")}</select></label>`;
      else if (ct.type === "number") body = `<label><span class="ctl-name">${name}</span><input type="number" data-k="${ct.k}" min="${ct.min}" max="${ct.max}" step="1"></label>`;
      else body = `<label><span class="ctl-top"><span class="ctl-name">${name}</span><output data-out="${ct.k}"></output></span><input type="range" data-k="${ct.k}" min="${ct.min}" max="${ct.max}" step="${ct.step}" data-digits="${ct.digits}"></label>`;
      return `<div class="in-ctl">${body}${ct.hint ? `<p class="hint">${both(ct.hint)}</p>` : ""}</div>`;
    }).join("") + `<button type="button" class="btn" id="in-reset"><span lang="en">Reset to scenario defaults</span><span lang="ru">Сбросить к параметрам сценария</span></button>`;
    syncControls();
  }
  function syncControls() {
    for (const input of $("in-controls").querySelectorAll("[data-k]")) {
      const v = ui.c[input.dataset.k];
      if (input.type === "checkbox") input.checked = !!v;
      else input.value = v;
      const out = $("in-controls").querySelector(`[data-out="${input.dataset.k}"]`);
      if (out) out.textContent = num(+v, +input.dataset.digits);
    }
  }

  // --------------------------------------------------------------- events
  function bindStatic() {
    $("in-tabs").addEventListener("click", (e) => { const b = e.target.closest("button[data-id]"); if (b && b.dataset.id !== ui.sc.id) select(b.dataset.id); });
    $("in-tabs").addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      const ids = ui.json.scenarios.map((s) => s.id), k = ids.indexOf(ui.sc.id);
      select(ids[(k + (e.key === "ArrowRight" ? 1 : ids.length - 1)) % ids.length]);
      requestAnimationFrame(() => $("in-tabs").querySelector(`[data-id="${ui.sc.id}"]`)?.focus());
    });
    $("in-controls").addEventListener("input", (e) => {
      const el = e.target.closest("[data-k]"); if (!el) return;
      const k = el.dataset.k;
      if (el.type === "checkbox") ui.c[k] = el.checked;
      else if (el.tagName === "SELECT") ui.c[k] = el.value;
      else if (el.type === "number") { const v = Math.round(+el.value); if (!Number.isFinite(v) || v < +el.min || v > +el.max) return; ui.c[k] = v; }
      else ui.c[k] = +el.value;
      if (k === "source") { ui.selected = ui.sc.index.get(ui.c.source); ui.picks = null; }
      run();
    });
    $("in-controls").addEventListener("click", (e) => { if (e.target.closest("#in-reset")) { const id = ui.sc.id; select(id, false); } });
    $("in-range").addEventListener("click", (e) => {
      const b = e.target.closest("button[data-v]"); if (!b) return;
      ui.range = b.dataset.v;
      $("in-range").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      series();
    });
    $("in-picks").addEventListener("change", (e) => {
      const cb = e.target.closest("input[data-j]"); if (!cb) return;
      const j = +cb.dataset.j;
      if (cb.checked) { ui.picks.add(j); if (ui.picks.size > 4) { const drop = [...ui.picks].find((x) => x !== ui.selected && x !== j); ui.picks.delete(drop); } } else ui.picks.delete(j);
      picks(); series();
    });
    const canvas = $("in-graph");
    canvas.addEventListener("pointermove", (e) => {
      const h = graphHit(e);
      if (h.j !== graph.hover) { graph.hover = h.j; drawGraph(); }
      canvas.style.cursor = h.j != null ? "pointer" : "";
      graphTip(h.j, h.x, h.y);
    });
    canvas.addEventListener("pointerleave", () => { graph.hover = null; $("in-graph-tip").hidden = true; drawGraph(); });
    canvas.addEventListener("click", (e) => {
      const h = graphHit(e); if (h.j == null) return;
      ui.selected = h.j; ui.picks.add(h.j);
      drawGraph(); picks(); series();
    });
    canvas.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
      e.preventDefault();
      ui.selected = (ui.selected + (e.key === "ArrowRight" ? 1 : ui.sc.p - 1)) % ui.sc.p; ui.picks.add(ui.selected);
      drawGraph(); picks(); series();
      const q = graph.pos[ui.selected]; graphTip(ui.selected, q.x, q.y);
    });
    $("in-audit-n").addEventListener("input", (e) => { $("in-audit-n-out").textContent = e.target.value; });
    $("in-audit-run").addEventListener("click", runAudit);
    new ResizeObserver(() => ui.r && drawGraph()).observe($("in-graph-box"));
    new MutationObserver(() => ui.r && render()).observe(root, { attributes: true, attributeFilter: ["data-lang", "data-theme"] });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => ui.r && render());
    window.addEventListener("hashchange", () => { const id = scenarioFromHash(); if (id && id !== ui.sc.id) select(id, false); });
  }

  // Lazy start: only when the section comes near the viewport (or the URL points at it).
  let started = false;
  const begin = () => { if (!started) { started = true; io.disconnect(); start(); } };
  const io = new IntersectionObserver((entries) => { if (entries.some((e) => e.isIntersecting)) begin(); }, { rootMargin: "600px 0px" });
  io.observe(section);
  if (location.hash.startsWith("#industry/")) begin();
  window.addEventListener("hashchange", () => { if (location.hash.startsWith("#industry/")) { begin(); section.scrollIntoView(); } });
}
