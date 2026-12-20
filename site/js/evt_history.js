// Section H: the history of extreme-value science as an interactive timeline.
// Data: site/data/evt_history.json, built by scripts/build_evt_history.py from the literature graph
// of Educational-Live-Demo (section "L Research problem and literature graph").
// x = publication year, row band = research stream, dashed orange arrow A → B = "A cites B".

const root = document.documentElement;
const $ = (id) => document.getElementById(id);
const lang = () => (root.dataset.lang === "ru" ? "ru" : "en");
const L = (en, ru) => (lang() === "ru" ? ru : en);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

const section = $("history");
const canvas = $("hx-canvas");
const ctx = canvas.getContext("2d");
const box = $("hx-canvas-box");
const tooltip = $("hx-tooltip");

// World geometry (before zoom).
// World units for lanes; the header (background markers, periods, year axis) is in screen pixels and stays on top.
const PX_YEAR = 16, PX_RANK = 28, ROW_H = 22, LANE_HEAD = 30, LANE_GAP = 10, ERA_H = 19, BG_H = 18, AXIS_H = 22, LEFT = 24, RIGHT = 60;
const PLAY_MS = 170;

const state = {
  data: null, works: [], byId: new Map(), out: new Map(), inc: new Map(), cites: [],
  scaleMode: "linear", lanes: new Set(), search: "", yearMin: null, yearMax: null, upTo: null,
  keyOnly: false, showCites: true, direction: "chain", hideUnrelated: true, background: true,
  selected: null, hover: null,
  pos: new Map(), laneBoxes: [], eraBoxes: [], bgBoxes: [], axisY: 0, headerH: 0, worldW: 0, worldH: 0, xOf: null, years: [],
  base: new Set(), visible: new Set(), related: null, edges: [], scale: 1, panX: 0, panY: 0, width: 0, height: 0,
  playing: null, fitted: false, screen: new Map(),
};

// ------------------------------------------------------------------ data
const radius = (w) => 3 + 1.65 * Math.sqrt(w.cited.length);
const firstAuthor = (w) => (w.authors.length ? String(w.authors[0]).split(",")[0].trim() : (w.id === "expansion_064" ? "Albeverio" : ""));
const shortLabel = (w) => `${firstAuthor(w) ? firstAuthor(w) + " " : ""}${w.year}`;
const laneOf = (id) => state.data.lanes.find((l) => l.id === id);
const laneIndex = (id) => state.data.lanes.findIndex((l) => l.id === id);

function prepare(data) {
  state.data = data;
  state.works = data.works.map((w) => ({ ...w, cites: [], cited: [] }));
  state.byId = new Map(state.works.map((w) => [w.id, w]));
  state.cites = data.cites.map(([a, b]) => ({ source: a, target: b }));
  for (const e of state.cites) {
    state.byId.get(e.source).cites.push(e.target);
    state.byId.get(e.target).cited.push(e.source);
  }
  for (const w of state.works) {
    w.search = [w.title, w.authors.join(" "), w.doi, w.year, w.zotero].join(" ").toLowerCase();
    w.key = !!w.note;
  }
  state.lanes = new Set(data.lanes.map((l) => l.id));
  const years = state.works.map((w) => w.year);
  state.minYear = Math.min(...years);
  state.maxYear = Math.max(...years);
  state.upTo = state.maxYear;
  const range = $("hx-upto");
  range.min = state.minYear; range.max = state.maxYear; range.value = state.maxYear;
  $("hx-year-min").placeholder = state.minYear; $("hx-year-max").placeholder = state.maxYear;
}

// ---------------------------------------------------------------- layout
// Rebuilt only when the year scale, the shown streams or the background markers change,
// so filtering, selecting and playing never move a work.
function layout() {
  const d = state.data;
  const bgYears = state.background ? d.background.map((b) => b.year) : [];
  const allYears = [...new Set([...state.works.map((w) => w.year), ...bgYears])].sort((a, b) => a - b);
  state.years = allYears;
  const y0 = state.background ? Math.min(allYears[0], 1925) : Math.floor(state.minYear / 5) * 5 - 1;
  const rank = new Map(allYears.map((y, i) => [y, i]));
  state.xOf = state.scaleMode === "linear"
    ? (year) => LEFT + (year - y0) * PX_YEAR
    : (year) => {
      // Equal width for every year that has a work; a year without one is interpolated.
      if (rank.has(year)) return LEFT + rank.get(year) * PX_RANK;
      let i = allYears.findIndex((y) => y > year);
      if (i <= 0) return LEFT + (i === 0 ? 0 : (allYears.length - 1) * PX_RANK);
      const a = allYears[i - 1], b = allYears[i];
      return LEFT + (i - 1 + (year - a) / (b - a)) * PX_RANK;
    };
  const xMax = state.xOf(Math.max(state.maxYear, 2026)) + RIGHT;
  let y = 6;  // header, screen pixels
  state.bgBoxes = [];
  if (state.background) {
    for (const b of d.background) state.bgBoxes.push({ ...b, x: state.xOf(b.year), y: y + BG_H / 2 });
    y += BG_H;
  }
  // Eras: greedy packing into rows.
  const rows = [];
  state.eraBoxes = d.eras.map((e) => {
    const x0 = state.xOf(e.from), x1 = state.xOf(e.to);
    let r = rows.findIndex((end) => end + 6 <= x0);
    if (r < 0) { r = rows.length; rows.push(x1); } else rows[r] = x1;
    return { ...e, x0, x1, row: r };
  });
  state.eraBoxes.forEach((e) => { e.y = y + e.row * ERA_H; });
  y += rows.length * ERA_H + 4;
  state.axisY = y + AXIS_H - 7;
  state.headerH = y + AXIS_H;
  y = 0;  // lanes, world units
  state.pos = new Map();
  state.laneBoxes = [];
  for (const lane of d.lanes) {
    if (!state.lanes.has(lane.id)) continue;
    const top = y;
    const rowsEnd = [];
    const items = state.works.filter((w) => w.lane === lane.id)
      .sort((a, b) => a.year - b.year || radius(b) - radius(a));
    for (const w of items) {
      const x = state.xOf(w.year), r = radius(w);
      let row = rowsEnd.findIndex((end) => end + 3 <= x - r);
      if (row < 0) { row = rowsEnd.length; rowsEnd.push(0); }
      rowsEnd[row] = x + r;
      state.pos.set(w.id, { x, y: top + LANE_HEAD + row * ROW_H + ROW_H / 2, r });
    }
    const h = LANE_HEAD + Math.max(1, rowsEnd.length) * ROW_H + LANE_GAP;
    state.laneBoxes.push({ lane, top, h, count: items.length });
    y += h;
  }
  state.worldW = xMax;
  state.worldH = y;
}

// --------------------------------------------------------------- filters
function closure(start, next) {
  const seen = new Set(), stack = [start];
  while (stack.length) {
    const id = stack.pop();
    for (const n of next(id)) if (!seen.has(n) && state.base.has(n)) { seen.add(n); stack.push(n); }
  }
  seen.delete(start);
  return seen;
}

function filter() {
  const q = state.search.trim().toLowerCase();
  const lo = state.yearMin ?? -Infinity, hi = Math.min(state.yearMax ?? Infinity, state.upTo ?? Infinity);
  state.base = new Set(state.works.filter((w) => state.lanes.has(w.lane) && w.year >= lo && w.year <= hi &&
    (!state.keyOnly || w.key) && (!q || w.search.includes(q))).map((w) => w.id));
  const sel = state.selected && state.byId.get(state.selected);
  if (sel && !state.lanes.has(sel.lane)) state.selected = null;
  state.related = null;
  state.edges = [];
  const visibleEdge = (e) => state.base.has(e.source) && state.base.has(e.target);
  if (state.selected) {
    const s = state.selected;
    const w = state.byId.get(s);
    state.base.add(s);
    let older, newer;
    if (state.direction === "chain") {
      older = closure(s, (id) => state.byId.get(id).cites);
      newer = closure(s, (id) => state.byId.get(id).cited);
    } else {
      older = new Set(state.direction === "incoming" ? [] : w.cites.filter((id) => state.base.has(id)));
      newer = new Set(state.direction === "outgoing" ? [] : w.cited.filter((id) => state.base.has(id)));
    }
    state.related = { older, newer };
    const upper = new Set([s, ...older]), lower = new Set([s, ...newer]);
    state.edges = state.cites.filter((e) => visibleEdge(e) && (state.direction === "chain"
      ? (upper.has(e.source) && older.has(e.target)) || (lower.has(e.target) && newer.has(e.source))
      : e.source === s || e.target === s));
    state.visible = state.hideUnrelated ? new Set([s, ...older, ...newer]) : new Set(state.base);
  } else {
    state.visible = new Set(state.base);
    state.edges = state.cites.filter(visibleEdge);
  }
  if (!state.showCites) state.edges = [];
  counters();
  nodeList();
  table();
  summary();
}

const isDim = (id) => state.selected && !state.hideUnrelated && id !== state.selected &&
  !state.related.older.has(id) && !state.related.newer.has(id);

// ---------------------------------------------------------------- colors
function palette() {
  const cs = getComputedStyle(section);
  const v = (n) => cs.getPropertyValue(n).trim();
  return {
    ink: v("--ink"), ink2: v("--ink-2"), muted: v("--muted"), axis: v("--axis"), grid: v("--grid"),
    surface: v("--surface"), surface2: v("--surface-2"), citation: v("--series-2"),
    lanes: state.data.lanes.map((_, i) => v(`--hx-lane-${i + 1}`)),
  };
}

// ------------------------------------------------------------------- draw
const sx = (x) => state.panX + x * state.scale;
const sy = (y) => state.headerH + state.panY + y * state.scale;
const nodeR = (r) => r * clamp(state.scale, 0.7, 1.5);

let frame = 0;
function draw() { if (!frame) frame = requestAnimationFrame(render); }

function arrow(a, b, rb, color, width, alpha) {
  const dx = b.x - a.x, dy = b.y - a.y, len = Math.hypot(dx, dy);
  if (len < 1) return;
  const bend = Math.min(60, len * 0.18);
  const cx = (a.x + b.x) / 2 + (-dy / len) * bend, cy = (a.y + b.y) / 2 + (dx / len) * bend;
  let tx = b.x - cx, ty = b.y - cy;
  const tl = Math.hypot(tx, ty) || 1; tx /= tl; ty /= tl;
  const ex = b.x - tx * (rb + 2), ey = b.y - ty * (rb + 2);
  ctx.globalAlpha = alpha;
  ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.quadraticCurveTo(cx, cy, ex, ey);
  ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash([5, 4]); ctx.stroke(); ctx.setLineDash([]);
  const s = Math.max(5, width * 4);
  ctx.beginPath(); ctx.moveTo(ex, ey);
  ctx.lineTo(ex - tx * s - ty * s * 0.5, ey - ty * s + tx * s * 0.5);
  ctx.lineTo(ex - tx * s + ty * s * 0.5, ey - ty * s - tx * s * 0.5);
  ctx.closePath(); ctx.fillStyle = color; ctx.fill();
  ctx.globalAlpha = 1;
}

function render() {
  frame = 0;
  if (!state.data) return;
  const p = palette();
  const W = state.width, H = state.height, dpr = window.devicePixelRatio || 1;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = p.surface; ctx.fillRect(0, 0, W, H);
  const top = state.headerH, bottom = Math.min(H, sy(state.worldH));

  // Lane bands.
  state.laneBoxes.forEach((b, i) => {
    if (i % 2 === 0) { ctx.fillStyle = p.surface2; ctx.fillRect(0, sy(b.top), W, b.h * state.scale); }
  });

  // Year grid.
  let ticks;
  if (state.scaleMode === "linear") {
    const pxYear = PX_YEAR * state.scale, step = pxYear > 22 ? 1 : pxYear > 9 ? 5 : 10;
    ticks = [];
    for (let y = Math.ceil(1920 / step) * step; y <= state.maxYear + 1; y += step) ticks.push(y);
  } else ticks = state.years;
  ctx.strokeStyle = p.grid; ctx.lineWidth = 1;
  for (const year of ticks) {
    const x = sx(state.xOf(year));
    if (x < -2 || x > W + 2) continue;
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke();
  }
  for (const b of state.bgBoxes) {
    const x = sx(b.x);
    ctx.strokeStyle = p.muted; ctx.setLineDash([2, 4]);
    ctx.beginPath(); ctx.moveTo(x, top); ctx.lineTo(x, bottom); ctx.stroke(); ctx.setLineDash([]);
  }

  // Year cursor of the "history up to" slider.
  const cursorX = state.upTo < state.maxYear ? sx(state.xOf(state.upTo + 0.5)) : null;
  if (cursorX != null) {
    ctx.fillStyle = p.surface; ctx.globalAlpha = 0.55; ctx.fillRect(cursorX, top, W - cursorX, bottom - top); ctx.globalAlpha = 1;
    ctx.strokeStyle = p.ink; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.moveTo(cursorX, top); ctx.lineTo(cursorX, bottom); ctx.stroke();
  }

  // Citation edges.
  const focus = state.selected || state.hover;
  const many = !state.selected && state.edges.length > 60;
  for (const e of state.edges) {
    if (!state.visible.has(e.source) || !state.visible.has(e.target)) continue;
    const a = state.pos.get(e.source), b = state.pos.get(e.target);
    if (!a || !b) continue;
    const touches = focus && (e.source === focus || e.target === focus);
    const alpha = state.selected ? 0.85 : touches ? 0.9 : many ? (state.hover ? 0.07 : 0.16) : 0.5;
    arrow({ x: sx(a.x), y: sy(a.y) }, { x: sx(b.x), y: sy(b.y) }, nodeR(b.r), p.citation, touches || state.selected ? 1.4 : 1, alpha);
  }

  // Works.
  state.screen = new Map();
  const labels = [];
  const order = [...state.visible].sort((a, b) => (a === focus) - (b === focus));
  for (const id of order) {
    const w = state.byId.get(id), q = state.pos.get(id);
    if (!q) continue;
    const x = sx(q.x), y = sy(q.y), r = nodeR(q.r);
    if (x < -30 || x > W + 30 || y < state.headerH - 10 || y > H + 30) continue;
    state.screen.set(id, { x, y, r });
    ctx.globalAlpha = isDim(id) ? 0.18 : 1;
    ctx.beginPath(); ctx.arc(x, y, r + 1.5, 0, Math.PI * 2); ctx.fillStyle = p.surface; ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fillStyle = p.lanes[laneIndex(w.lane)]; ctx.fill();
    if (w.key) { ctx.beginPath(); ctx.arc(x, y, r + 3, 0, Math.PI * 2); ctx.strokeStyle = p.ink2; ctx.lineWidth = 1.5; ctx.stroke(); }
    if (id === state.selected || id === state.hover) {
      ctx.beginPath(); ctx.arc(x, y, r + 5.5, 0, Math.PI * 2);
      ctx.strokeStyle = id === state.selected ? p.ink : p.muted; ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.globalAlpha = 1;
    if (!isDim(id)) labels.push({ id, w, x, y, r, force: id === state.selected || id === state.hover, want: w.key || state.scale > 1.45 || state.visible.size <= 30 });
  }
  // Labels: forced ones first, then milestones; skip any label that would overlap one already drawn.
  ctx.font = "11px system-ui, sans-serif"; ctx.textBaseline = "middle"; ctx.textAlign = "left";
  const placed = [];
  labels.sort((a, b) => b.force - a.force || b.w.key - a.w.key || b.r - a.r);
  for (const l of labels) {
    if (!l.force && !l.want) continue;
    const text = shortLabel(l.w), tw = ctx.measureText(text).width;
    const rect = { x0: l.x + l.r + 4, x1: l.x + l.r + 6 + tw, y0: l.y - 7, y1: l.y + 7 };
    if (!l.force && placed.some((o) => rect.x0 < o.x1 && rect.x1 > o.x0 && rect.y0 < o.y1 && rect.y1 > o.y0)) continue;
    placed.push(rect);
    ctx.lineWidth = 3; ctx.strokeStyle = p.surface; ctx.strokeText(text, rect.x0, l.y);
    ctx.fillStyle = l.force ? p.ink : p.ink2; ctx.fillText(text, rect.x0, l.y);
  }

  // Stream labels, pinned to the left edge.
  ctx.font = "600 12px system-ui, sans-serif"; ctx.textBaseline = "middle";
  state.laneBoxes.forEach((b) => {
    const y = sy(b.top) + Math.max(9, LANE_HEAD * state.scale / 2);
    if (y < state.headerH + 8 || y > H) return;
    const text = `${b.lane[lang()]} · ${b.count}`, tw = ctx.measureText(text).width;
    ctx.fillStyle = p.surface; ctx.globalAlpha = 0.88; ctx.fillRect(4, y - 9, tw + 26, 18); ctx.globalAlpha = 1;
    ctx.fillStyle = p.lanes[laneIndex(b.lane.id)]; ctx.beginPath(); ctx.arc(14, y, 5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = p.ink; ctx.fillText(text, 24, y);
  });

  header(p, ticks, cursorX);
}

// Header: background markers, periods and the year axis, pinned to the top of the canvas.
function header(p, ticks, cursorX) {
  const W = state.width, Hh = state.headerH;
  ctx.fillStyle = p.surface; ctx.fillRect(0, 0, W, Hh);
  ctx.strokeStyle = p.axis; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, Hh - 0.5); ctx.lineTo(W, Hh - 0.5); ctx.stroke();

  // Classical background markers: the label shrinks to the year when the next marker is close.
  ctx.font = "italic 11px system-ui, sans-serif"; ctx.textAlign = "left"; ctx.textBaseline = "middle";
  state.bgBoxes.forEach((b, i) => {
    const x = sx(b.x), next = state.bgBoxes[i + 1] ? sx(state.bgBoxes[i + 1].x) : W;
    ctx.strokeStyle = p.muted; ctx.setLineDash([2, 4]);
    ctx.beginPath(); ctx.moveTo(x, b.y + 5); ctx.lineTo(x, Hh); ctx.stroke(); ctx.setLineDash([]);
    ctx.beginPath(); ctx.arc(x, b.y, 4, 0, Math.PI * 2); ctx.lineWidth = 1.5; ctx.stroke();
    const room = next - x - 14;
    const name = b[lang()].split(":")[0];
    const text = ctx.measureText(`${b.year} · ${name}`).width <= room ? `${b.year} · ${name}` : String(b.year);
    if (ctx.measureText(text).width <= room) { ctx.fillStyle = p.muted; ctx.fillText(text, x + 7, b.y); }
  });

  // Periods.
  ctx.font = "11px system-ui, sans-serif";
  for (const e of state.eraBoxes) {
    const x0 = sx(e.x0), x1 = sx(e.x1), y = e.y, h = ERA_H - 4;
    if (x1 < 0 || x0 > W) continue;
    ctx.fillStyle = p.surface2; ctx.strokeStyle = p.axis; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.roundRect(x0, y, Math.max(2, x1 - x0), h, 4); ctx.fill(); ctx.stroke();
    const lx = Math.max(x0, 0) + 6, width = x1 - lx - 4;
    if (width > 24) {
      ctx.save(); ctx.beginPath(); ctx.rect(lx - 2, y, width, h); ctx.clip();
      ctx.fillStyle = p.ink2; ctx.fillText(`${e.from}–${e.to} · ${e[lang()]}`, lx, y + h / 2 + 0.5);
      ctx.restore();
    }
  }

  // Year axis.
  ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
  let lastX = -Infinity;
  for (const year of ticks) {
    const x = sx(state.xOf(year));
    if (x < 12 || x > W - 12) continue;
    const major = year % 10 === 0;
    if (x - lastX >= (major ? 30 : 34)) {
      ctx.fillStyle = major ? p.ink2 : p.muted;
      ctx.fillText(String(year), x, state.axisY);
      lastX = x;
    }
  }
  if (cursorX != null && cursorX > 0 && cursorX < W) {
    ctx.font = "600 12px system-ui, sans-serif"; ctx.textAlign = "left";
    const label = `≤ ${state.upTo}`, tw = ctx.measureText(label).width;
    ctx.fillStyle = p.ink; ctx.beginPath(); ctx.roundRect(cursorX - tw / 2 - 6, state.axisY - 13, tw + 12, 18, 4); ctx.fill();
    ctx.fillStyle = p.surface; ctx.fillText(label, cursorX - tw / 2, state.axisY);
  }
}

// -------------------------------------------------------------- viewport
function resize() {
  const r = box.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  state.width = r.width; state.height = r.height;
  canvas.width = Math.round(r.width * dpr); canvas.height = Math.round(r.height * dpr);
  if (state.data && !state.fitted) fit();
  draw();
}

function fit() {
  if (!state.worldW || !state.width) return;
  const s = clamp(Math.min((state.width - 16) / state.worldW, (state.height - state.headerH - 8) / state.worldH), 0.25, 3);
  state.scale = s;
  state.panX = (state.width - state.worldW * s) / 2;
  state.panY = 4;
  state.fitted = true;
  draw();
}

function zoomAt(x, y, f) {
  const s = clamp(state.scale * f, 0.25, 8);
  const oy = y - state.headerH;
  const wx = (x - state.panX) / state.scale, wy = (oy - state.panY) / state.scale;
  state.scale = s; state.panX = x - wx * s; state.panY = oy - wy * s;
  draw();
}

function centerOn(id) {
  const q = state.pos.get(id);
  if (!q) return;
  state.panX = state.width / 2 - q.x * state.scale;
  const lanesH = state.height - state.headerH;
  state.panY = clamp(lanesH / 2 - q.y * state.scale, Math.min(4, lanesH - state.worldH * state.scale - 4), 4);
  draw();
}

// Frame a set of works horizontally (the selected work and its chain); keep it readable.
function frameWorks(ids) {
  const xs = [...ids].map((id) => state.pos.get(id)?.x).filter((x) => x != null);
  if (!xs.length) return;
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const fitAll = Math.min((state.width - 16) / state.worldW, (state.height - state.headerH - 8) / state.worldH);
  state.scale = clamp((state.width - 160) / Math.max(x1 - x0, 1), Math.max(0.25, fitAll), 1.6);
  state.panX = state.width / 2 - ((x0 + x1) / 2) * state.scale;
  const ys = [...ids].map((id) => state.pos.get(id).y);
  const y0 = Math.min(...ys), y1 = Math.max(...ys), lanesH = state.height - state.headerH;
  state.panY = (y1 - y0) * state.scale < lanesH - 40 ? lanesH / 2 - ((y0 + y1) / 2) * state.scale : 4 - Math.max(0, y0 - 30) * state.scale;
  draw();
}

// ------------------------------------------------------------- selection
function select(id, { center = false } = {}) {
  state.selected = id || null;
  filter();
  details();
  if (id && center) {
    if (state.hideUnrelated && state.visible.size > 1) frameWorks(state.visible); else centerOn(id);
  }
  $("hx-node-select").value = id || "";
  draw();
}

function hit(x, y) {
  let best = null, bestD = Infinity;
  for (const [id, s] of state.screen) {
    const d = Math.hypot(s.x - x, s.y - y);
    if (d <= s.r + 5 && d < bestD) { best = id; bestD = d; }
  }
  if (best) return { kind: "work", id: best };
  for (const b of state.bgBoxes) if (Math.abs(sx(b.x) - x) <= 6 && y <= state.headerH) return { kind: "background", b };
  return null;
}

// ------------------------------------------------------------- DOM views
function counters() {
  const shownEdges = state.edges.filter((e) => state.visible.has(e.source) && state.visible.has(e.target)).length;
  $("hx-node-count").textContent = `${state.visible.size} / ${state.works.length}`;
  $("hx-citation-count").textContent = `${shownEdges} / ${state.cites.length}`;
  document.querySelectorAll("#hx-lanes button").forEach((b) => b.setAttribute("aria-pressed", String(state.lanes.has(b.dataset.lane))));
}

function workLine(w) { return `${w.year} · ${firstAuthor(w) || "—"} — ${w.title}`; }

function nodeList() {
  const sel = $("hx-node-select");
  const items = [...state.base].map((id) => state.byId.get(id)).sort((a, b) => a.year - b.year || laneIndex(a.lane) - laneIndex(b.lane));
  sel.innerHTML = `<option value="">— ${esc(L("choose a work", "выберите работу"))} —</option>` +
    items.map((w) => `<option value="${esc(w.id)}">${w.key ? "◉ " : ""}${esc(workLine(w).slice(0, 110))}</option>`).join("");
  sel.value = state.selected || "";
}

function table() {
  const body = $("hx-table-body");
  if (!$("hx-table").open) { body.dataset.stale = "1"; return; }
  body.dataset.stale = "";
  const rows = [...state.visible].map((id) => state.byId.get(id)).sort((a, b) => a.year - b.year || laneIndex(a.lane) - laneIndex(b.lane));
  body.innerHTML = rows.map((w) => `<tr><td>${w.year}</td><td>${esc(laneOf(w.lane)[lang()])}</td>
    <td><button type="button" class="hx-ref" data-id="${esc(w.id)}">${w.key ? "◉ " : ""}${esc(w.title)}</button></td>
    <td>${esc(firstAuthor(w))}${w.authors.length > 1 ? " et al." : ""}</td><td class="num">${w.cites.length}</td><td class="num">${w.cited.length}</td></tr>`).join("");
}

function summary() {
  const out = $("hx-summary");
  if (!state.selected) {
    out.textContent = L("No work selected. Click a circle, use the work list, or the arrow keys on the timeline.",
      "Работа не выбрана. Нажмите на кружок, выберите работу в списке или используйте стрелки на временной шкале.");
    return;
  }
  const w = state.byId.get(state.selected), { older, newer } = state.related;
  const chain = state.direction === "chain";
  out.textContent = L(
    `${shortLabel(w)}: ${older.size} earlier work${older.size === 1 ? "" : "s"} it ${chain ? "builds on through citation chains" : "cites directly"}, ` +
    `${newer.size} later work${newer.size === 1 ? "" : "s"} that ${chain ? "build on it" : "cite it directly"}.`,
    `${shortLabel(w)}: ${older.size} более ранних работ, на которые она ${chain ? "опирается по цепочкам цитирований" : "ссылается напрямую"}, ` +
    `${newer.size} более поздних работ, которые ${chain ? "опираются на неё" : "ссылаются на неё напрямую"}.`);
}

function refList(ids) {
  const items = ids.map((id) => state.byId.get(id)).sort((a, b) => a.year - b.year);
  if (!items.length) return `<p class="hx-missing">${esc(L("None inside this timeline.", "Нет внутри этой шкалы."))}</p>`;
  return `<ul class="hx-ref-list">${items.map((w) => `<li><span class="hx-dot" style="background:var(--hx-lane-${laneIndex(w.lane) + 1})"></span>` +
    `<button type="button" class="hx-ref" data-id="${esc(w.id)}">${esc(workLine(w))}</button></li>`).join("")}</ul>`;
}

function details(background) {
  const body = $("hx-details-body");
  if (background) {
    body.innerHTML = `<p class="hx-kicker">${esc(L("Classical background · not in the dissertation corpus", "Классический фон · не входит в корпус диссертации"))}</p>
      <h4 class="hx-title">${esc(background.year)} — ${esc(background[lang()])}</h4>
      <p class="hx-meta">${esc(L("Shown for orientation only: the timeline itself is built from the works cited in the 2.3.5 track, which start with these results already known.",
        "Показано только для ориентира: сама шкала построена по работам, цитируемым в треке 2.3.5, и эти результаты в ней считаются известными."))}</p>
      ${background.doi ? `<p class="hx-links"><a href="https://doi.org/${esc(background.doi)}" target="_blank" rel="noopener">DOI ${esc(background.doi)}</a></p>` : ""}`;
    return;
  }
  const w = state.selected && state.byId.get(state.selected);
  if (!w) {
    body.innerHTML = `<p class="hx-missing">${esc(L("Select a work to see its stream, metadata, what it added, its abstract and its citations inside the timeline.",
      "Выберите работу, чтобы увидеть её направление, метаданные, вклад, аннотацию и цитирования внутри шкалы."))}</p>`;
    return;
  }
  const lane = laneOf(w.lane), i = laneIndex(w.lane) + 1;
  const authors = w.authors.length > 8 ? `${w.authors.slice(0, 8).join("; ")}; et al.` : w.authors.join("; ");
  const link = w.doi ? `<a href="https://doi.org/${esc(w.doi)}" target="_blank" rel="noopener">DOI ${esc(w.doi)}</a>`
    : w.url ? `<a href="${esc(w.url)}" target="_blank" rel="noopener">${esc(L("Link", "Ссылка"))}</a>` : "";
  const methods = w.methods.map((m) => `<li><b>${esc(m)}</b> — ${esc(state.data.methods[m]?.[lang()] || "")}</li>`).join("");
  body.innerHTML = `<p class="hx-kicker"><span class="hx-dot" style="background:var(--hx-lane-${i})"></span>${esc(lane[lang()])} · ${w.year}</p>
    <h4 class="hx-title">${esc(w.title)}</h4>
    <p class="hx-meta">${esc(authors || L("Authors not available", "Авторы не указаны"))}</p>
    ${w.note ? `<p class="hx-note"><b>◉ ${esc(L("Milestone", "Веха"))}.</b> ${esc(w.note[lang()])}</p>` : ""}
    <p class="hx-links">${link}${w.zotero ? `<span>Zotero: <code>${esc(w.zotero)}</code></span>` : ""}
      ${w.positions.length ? `<span>${esc(L("Positions", "Положения"))}: ${esc(w.positions.join(", "))}</span>` : ""}</p>
    ${methods ? `<h5>${esc(L("Dissertation methods it supports", "Методы диссертации, которые она поддерживает"))}</h5><ul class="hx-methods">${methods}</ul>` : ""}
    <h5>${esc(L("Abstract", "Аннотация"))}</h5>
    ${w.abstract ? `<p class="hx-abstract">${esc(w.abstract)}</p>` : `<p class="hx-missing">${esc(L("No abstract in OpenAlex, Crossref or PubMed.", "Аннотации нет в OpenAlex, Crossref и PubMed."))}</p>`}
    <h5>${esc(L("Builds on: works it cites", "Опирается на: работы, которые она цитирует"))} (${w.cites.length})</h5>${refList(w.cites)}
    <h5>${esc(L("Built upon by: works that cite it", "На неё опираются: работы, которые её цитируют"))} (${w.cited.length})</h5>${refList(w.cited)}`;
}

function showTooltip(h, x, y) {
  if (!h) { tooltip.hidden = true; return; }
  if (h.kind === "background") {
    tooltip.innerHTML = `<b>${h.b.year} · ${esc(h.b[lang()])}</b><div class="hx-tip-meta">${esc(L("Classical background, not in the cited corpus", "Классический фон, не входит в цитируемый корпус"))}</div>`;
  } else {
    const w = state.byId.get(h.id);
    tooltip.innerHTML = `<b>${esc(w.title)}</b><div class="hx-tip-meta">${esc(firstAuthor(w))}${w.authors.length > 1 ? " et al." : ""}, ${w.year} · ${esc(laneOf(w.lane)[lang()])}</div>
      <div class="hx-tip-meta">${esc(L(`cites ${w.cites.length} · cited by ${w.cited.length} in this timeline`, `цитирует ${w.cites.length} · цитируют ${w.cited.length} в этой шкале`))}</div>`;
  }
  tooltip.hidden = false;
  const tw = tooltip.offsetWidth, th = tooltip.offsetHeight;
  tooltip.style.left = `${clamp(x + 14, 4, state.width - tw - 4)}px`;
  tooltip.style.top = `${y + 14 + th > state.height ? y - th - 10 : y + 14}px`;
}

function laneButtons() {
  const wrap = $("hx-lanes");
  wrap.innerHTML = state.data.lanes.map((l, i) => {
    const n = state.works.filter((w) => w.lane === l.id).length;
    return `<button type="button" data-lane="${esc(l.id)}" aria-pressed="${state.lanes.has(l.id)}"><span class="hx-dot" style="background:var(--hx-lane-${i + 1})"></span>${esc(l[lang()])} <span class="muted">${n}</span></button>`;
  }).join("");
}

function refreshText() {
  document.querySelectorAll("#hx-direction option").forEach((o) => { o.textContent = o.dataset[lang()]; });
  if (!state.data) return;
  laneButtons(); filter(); details(); draw();
}

// ----------------------------------------------------------------- events
function relayout(keepView) {
  layout();
  if (!keepView) fit();
  filter();
  draw();
}

function stopPlay() {
  if (state.playing) clearInterval(state.playing);
  state.playing = null;
  $("hx-play").textContent = "▶";
  $("hx-play").setAttribute("aria-label", L("Play the history", "Проиграть историю"));
}

function setUpTo(y) {
  state.upTo = y;
  $("hx-upto").value = y;
  $("hx-upto-value").textContent = y;
  filter(); draw();
}

function bind() {
  $("hx-scale").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-v]"); if (!b) return;
    state.scaleMode = b.dataset.v;
    $("hx-scale").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    relayout(false);
  });
  $("hx-lanes").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-lane]"); if (!b) return;
    const id = b.dataset.lane;
    if (state.lanes.has(id)) { if (state.lanes.size > 1) state.lanes.delete(id); } else state.lanes.add(id);
    relayout(false);
  });
  $("hx-search").addEventListener("input", (e) => { state.search = e.target.value; filter(); draw(); });
  const year = (el) => { const v = parseInt(el.value, 10); return Number.isFinite(v) ? v : null; };
  $("hx-year-min").addEventListener("input", (e) => { state.yearMin = year(e.target); filter(); draw(); });
  $("hx-year-max").addEventListener("input", (e) => { state.yearMax = year(e.target); filter(); draw(); });
  $("hx-key").addEventListener("change", (e) => { state.keyOnly = e.target.checked; filter(); draw(); });
  $("hx-cites").addEventListener("change", (e) => { state.showCites = e.target.checked; filter(); draw(); });
  $("hx-hide").addEventListener("change", (e) => { state.hideUnrelated = e.target.checked; filter(); draw(); });
  $("hx-direction").addEventListener("change", (e) => { state.direction = e.target.value; filter(); draw(); });
  $("hx-background").addEventListener("change", (e) => { state.background = e.target.checked; relayout(false); });
  $("hx-upto").addEventListener("input", (e) => { stopPlay(); setUpTo(parseInt(e.target.value, 10)); });
  $("hx-play").addEventListener("click", () => {
    if (state.playing) { stopPlay(); return; }
    if (state.upTo >= state.maxYear) setUpTo(state.minYear);
    $("hx-play").textContent = "❚❚";
    $("hx-play").setAttribute("aria-label", L("Pause", "Пауза"));
    state.playing = setInterval(() => {
      if (state.upTo >= state.maxYear) { stopPlay(); return; }
      setUpTo(state.upTo + 1);
    }, matchMedia("(prefers-reduced-motion: reduce)").matches ? PLAY_MS * 3 : PLAY_MS);
  });
  $("hx-zoom-in").addEventListener("click", () => zoomAt(state.width / 2, state.height / 2, 1.3));
  $("hx-zoom-out").addEventListener("click", () => zoomAt(state.width / 2, state.height / 2, 1 / 1.3));
  $("hx-fit").addEventListener("click", fit);
  $("hx-reset").addEventListener("click", () => {
    stopPlay();
    Object.assign(state, { scaleMode: "linear", search: "", yearMin: null, yearMax: null, keyOnly: false, showCites: true,
      direction: "chain", hideUnrelated: true, background: true, selected: null, hover: null });
    state.lanes = new Set(state.data.lanes.map((l) => l.id));
    $("hx-search").value = ""; $("hx-year-min").value = ""; $("hx-year-max").value = "";
    $("hx-key").checked = false; $("hx-cites").checked = true; $("hx-hide").checked = true; $("hx-background").checked = true;
    $("hx-direction").value = "chain";
    $("hx-scale").querySelectorAll("button").forEach((x) => x.setAttribute("aria-pressed", String(x.dataset.v === "linear")));
    state.upTo = state.maxYear; $("hx-upto").value = state.maxYear; $("hx-upto-value").textContent = state.maxYear;
    relayout(false); details();
  });
  $("hx-node-select").addEventListener("change", (e) => select(e.target.value, { center: true }));
  section.addEventListener("click", (e) => {
    const b = e.target.closest(".hx-ref"); if (!b) return;
    select(b.dataset.id, { center: true });
  });
  $("hx-table").addEventListener("toggle", () => { if ($("hx-table").open && $("hx-table-body").dataset.stale) table(); });

  // Canvas: drag to pan, click to select, ctrl/⌘ + wheel or pinch to zoom, horizontal wheel to pan.
  let drag = null;
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    drag = { x: e.offsetX, y: e.offsetY, panX: state.panX, panY: state.panY, moved: false };
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag) {
      const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y;
      if (Math.hypot(dx, dy) > 4) drag.moved = true;
      if (drag.moved) { state.panX = drag.panX + dx; state.panY = drag.panY + dy; tooltip.hidden = true; draw(); return; }
    }
    const h = hit(e.offsetX, e.offsetY);
    const id = h && h.kind === "work" ? h.id : null;
    if (id !== state.hover) { state.hover = id; draw(); }
    canvas.style.cursor = h ? "pointer" : "";
    showTooltip(h, e.offsetX, e.offsetY);
  });
  canvas.addEventListener("pointerup", (e) => {
    if (drag && !drag.moved) {
      const h = hit(e.offsetX, e.offsetY);
      if (!h) select(null);
      else if (h.kind === "work") select(h.id === state.selected ? null : h.id, { center: h.id !== state.selected && state.hideUnrelated });
      else { select(null); details(h.b); }
    }
    drag = null;
  });
  canvas.addEventListener("pointerleave", () => { state.hover = null; tooltip.hidden = true; draw(); });
  canvas.addEventListener("wheel", (e) => {
    if (e.ctrlKey || e.metaKey) {
      e.preventDefault();
      zoomAt(e.offsetX, e.offsetY, Math.exp(-e.deltaY * 0.01));
    } else if (Math.abs(e.deltaX) > Math.abs(e.deltaY)) {
      e.preventDefault();
      state.panX -= e.deltaX; draw();
    }
  }, { passive: false });
  canvas.addEventListener("keydown", (e) => {
    const list = [...state.base].map((id) => state.byId.get(id)).filter((w) => state.pos.has(w.id))
      .sort((a, b) => a.year - b.year || laneIndex(a.lane) - laneIndex(b.lane) || state.pos.get(a.id).y - state.pos.get(b.id).y);
    const cur = state.selected ? list.findIndex((w) => w.id === state.selected) : -1;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      if (!list.length) return;
      const next = cur < 0 ? 0 : clamp(cur + (e.key === "ArrowRight" ? 1 : -1), 0, list.length - 1);
      select(list[next].id, { center: true });
    } else if ((e.key === "ArrowUp" || e.key === "ArrowDown") && cur >= 0) {
      const me = state.pos.get(state.selected), dir = e.key === "ArrowDown" ? 1 : -1;
      const cands = list.filter((w) => dir * (state.pos.get(w.id).y - me.y) > 1);
      if (!cands.length) return;
      cands.sort((a, b) => {
        const pa = state.pos.get(a.id), pb = state.pos.get(b.id);
        return Math.abs(pa.y - me.y) * 4 + Math.abs(pa.x - me.x) - (Math.abs(pb.y - me.y) * 4 + Math.abs(pb.x - me.x));
      });
      select(cands[0].id, { center: true });
    } else if (e.key === "Escape") select(null);
    else if (e.key === "+" || e.key === "=") zoomAt(state.width / 2, state.height / 2, 1.3);
    else if (e.key === "-") zoomAt(state.width / 2, state.height / 2, 1 / 1.3);
    else if (e.key === "0") fit();
    else return;
    e.preventDefault();
  });

  new ResizeObserver(resize).observe(box);
  new MutationObserver(() => { stopPlayLabel(); refreshText(); }).observe(root, { attributes: true, attributeFilter: ["data-lang", "data-theme"] });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", draw);
}

function stopPlayLabel() {
  $("hx-play").setAttribute("aria-label", state.playing ? L("Pause", "Пауза") : L("Play the history", "Проиграть историю"));
}

// ------------------------------------------------------------------ start
async function start() {
  try {
    const res = await fetch(section.dataset.url);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    prepare(await res.json());
    $("hx-upto-value").textContent = state.maxYear;
    laneButtons();
    layout();
    resize();
    fit();
    filter();
    details();
    $("hx-loading").hidden = true;
  } catch (err) {
    $("hx-loading").innerHTML = `<span class="hx-error">${esc(L("Could not load the timeline data", "Не удалось загрузить данные шкалы"))}: ${esc(err.message)}</span>`;
  }
}

if (section) {
  bind();
  refreshText();
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); start(); }
  }, { rootMargin: "600px 0px" });
  io.observe(section);
}
