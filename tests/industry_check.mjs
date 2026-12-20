// Section I (industry examples) must be self-consistent and must work with its defaults:
// for every scenario of site/data/industry_examples.json the graph is valid and connected, every text exists in
// both languages (and the Russian text has no long dash), generate is deterministic, the default record raises an
// alarm inside the event, and the top-1 source with edges is the true source. Also μ_r(0.01, 2) = 10100.
// Run from the repository root: node tests/industry_check.mjs
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { loadScenario, defaultControls, generate, analyse, audit, hopsFrom } from "../site/js/industry.js";
import { muR } from "../site/js/evt_basics.js";

const path = (p) => fileURLToPath(new URL(p, import.meta.url));
const json = JSON.parse(readFileSync(path("../site/data/industry_examples.json"), "utf8"));
let failures = 0, checked = 0;
const check = (ok, what) => { checked++; if (!ok) { failures++; console.log(`FAIL ${what}`); } };

// Every {en, ru} pair in a scenario: both present, Russian without "—".
function texts(v, where, out = []) {
  if (Array.isArray(v)) v.forEach((x, i) => texts(x, `${where}[${i}]`, out));
  else if (v && typeof v === "object") {
    if ("en" in v || "ru" in v) out.push([where, v]);
    else for (const [k, x] of Object.entries(v)) texts(x, `${where}.${k}`, out);
  }
  return out;
}

check(Math.abs(muR(0.01, 2) - 10100) < 1e-6, `muR(0.01, 2) = ${muR(0.01, 2)}, expected 10100`);
check(json.scenarios.length === 7, `seven scenarios, found ${json.scenarios.length}`);
check(new Set(json.scenarios.map((s) => s.id)).size === json.scenarios.length, "scenario ids unique");

for (const raw of json.scenarios) {
  const id = raw.id, sc = loadScenario(json, id), ids = sc.nodes.map((n) => n.id), groups = new Set(sc.groups.map((g) => g.id));
  check(new Set(ids).size === ids.length, `${id}: node ids unique`);
  for (const e of sc.edges) check(sc.index.has(e.a) && sc.index.has(e.b), `${id}: edge ${e.a}–${e.b} refers to existing nodes`);
  check(sc.index.has(sc.event.source), `${id}: source ${sc.event.source} exists`);
  for (const n of sc.nodes) check(groups.has(n.group), `${id}: group ${n.group} of ${n.id} exists`);
  check(hopsFrom(sc.A, sc.p, 0).every(Number.isFinite), `${id}: graph connected`);
  for (const [where, t] of texts(raw, id)) {
    check(typeof t.en === "string" && t.en.trim() !== "" && typeof t.ru === "string" && t.ru.trim() !== "", `${where}: both languages present`);
    check(typeof t.ru !== "string" || !t.ru.includes("—"), `${where}: no "—" in Russian text`);
  }
  check(sc.channels.filter((c) => c.evt).length === 1, `${id}: exactly one EVT channel`);

  const c = defaultControls(sc);
  const a = generate(sc, c), b = generate(sc, c);
  check(a.v.length === b.v.length && a.v.every((x, i) => x === b.v[i]), `${id}: generate deterministic for a fixed seed`);
  const r = analyse(sc, c, a);
  const end = sc.event.onset + sc.event.duration;
  check(!r.stop && r.t >= sc.event.onset && r.t <= end, `${id}: alarm ${r.t} in [${sc.event.onset}, ${end}]`);
  check(!r.stop && sc.nodes[r.withEdges.source].id === sc.event.source,
    `${id}: top-1 with edges ${r.stop ? "–" : sc.nodes[r.withEdges.source].id}, true source ${sc.event.source}`);
  const au = audit(sc, c, 10);
  check(au.N === 10 && au.ciE[0] <= au.hitsEdges / 10 + 1e-9 && au.hitsEdges / 10 <= au.ciE[1] + 1e-9, `${id}: audit returns hits inside their Wilson interval`);
}

// New Russian text in the module and in the section markup: no long dash.
const js = readFileSync(path("../site/js/industry.js"), "utf8");
const html = readFileSync(path("../site/index.html"), "utf8");
const section = html.slice(html.indexOf('<section class="sec" id="industry"'), html.indexOf("</section>", html.indexOf('id="industry"')));
check(section.length > 0, "section I found in index.html");
check(!js.includes("—"), 'no "—" in site/js/industry.js');
check(!section.includes("—"), 'no "—" in section I of index.html');

console.log(failures ? `${failures} of ${checked} checks failed` : `industry examples: all ${checked} checks passed`);
process.exit(failures ? 1 : 0);
