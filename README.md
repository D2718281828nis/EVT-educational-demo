# EVT Educational Demo

**RU:** Учебный репозиторий о том, как теория экстремальных значений (EVT) в
сочетании с графом зависимостей и GNN/GAT позволяет не только обнаружить
экстремальное событие, но и найти **его начальный источник** (канал в
многоканальном ряду или окно начала события в одномерном).

**EN:** An educational repository showing how Extreme Value Theory (EVT),
combined with a dependence graph and GNN/GAT, detects an extreme event *and*
locates its **initial source** (a channel in multichannel data, or the onset
window in a one-dimensional series).

> Все данные синтетические; результаты нельзя использовать для инженерных,
> финансовых или клинических решений. / All data are synthetic; results must
> not be used for engineering, financial, or clinical decisions.

## Содержимое / Contents

| Путь / Path | Описание / Description |
|---|---|
| [how-new-aaproach-EVT-works.md](how-new-aaproach-EVT-works.md) | Двуязычное описание нового подхода (1-D и n-D) / Bilingual description of the approach |
| [EVT_THEORY.md](EVT_THEORY.md) | Теоретические основы EVT / EVT theory background |
| [MISTRAL_VSCODE.md](MISTRAL_VSCODE.md) | Настройка LLM-режима в VS Code / LLM mode setup in VS Code |
| [demo/evt-educational-demo/](demo/evt-educational-demo/) | Код, данные и ноутбуки / Code, data, and notebooks |

## Интерактивные страницы / Interactive pages

[**Graph-EVT: from extreme to source**](https://d2718281828nis.github.io/EVT-educational-demo/) —
двуязычный (RU/EN) интерактивный гид по главной идее репозитория: аддитивный вход
(периодика + стохастика + фрактальный шум Хёрста), случаи 1-D и n-D, EVT-детекция и начальный
источник, конвейер агента, как работают GNN и GAT, оркестрация агентов, конкурирующие графы и
временной граф для 1-D. Все параметры — слайдеры, всё считается в браузере. / A bilingual (RU/EN)
interactive guide to the main idea: the additive input (periodic + stochastic + Hurst fractal noise),
1-D vs n-D cases, EVT detection and the initial source, the agent pipeline, how GNN and GAT work,
agent orchestration, competing graph hypotheses and the 1-D temporal graph. Every parameter is a
slider; everything is computed in the browser.

[**Kuramoto Propagation Explorer**](https://d2718281828nis.github.io/EVT-educational-demo/kuramoto/) —
12 осцилляторов Курамото из `notebooks/n-d/01_dataset_audit.ipynb`: меняйте частоту ω и фазу φ
каждого узла, момент и параметры шума в `channel_00` и смотрите, как событие распространяется
по кольцу. / 12 Kuramoto oscillators from the n-D audit notebook: tune each node's ω and φ, the
onset and parameters of the noise added to `channel_00`, and watch the event propagate.

The guide ([site/](site/)) uses JavaScript ports of `graph_evt_agent` and `data_generator.py`
([site/js/core.js](site/js/core.js)); only the random generator differs from numpy. The five dependence measures of
Graph-EVT-agent (`corr`, `partial`, `xcorr`, `pwxcorr`, `granger`; section 7 and the graph selector) are in
[site/js/graph_methods.js](site/js/graph_methods.js); `node tests/graph_methods_port_check.mjs` compares them with the
Python library on a fixed input (fixture made by `tests/make_graph_reference.py`). Section 0 (“What EVT is”,
[site/js/evt_basics.js](site/js/evt_basics.js)) takes Gaussian noise with parameters m and σ, collects the values
outside ±kσ and fits a generalised Pareto law (POT/GPD) on the baseline. It then shows that these values are ordinary
anomalies of the noise and not extreme values in the EVT sense, unless a real burst is added. A subsection explains
how to read the GPD (what σ̃ and ξ do, how they are fitted) and the Gaussian tail: limit ξ = 0, the penultimate shape
ξ<sub>u</sub> ≈ −1/u² and the mean excess ≈ 1/u. A step-by-step table then shows how the algorithm separates a noise anomaly
from an EVT extreme. The record length n goes from 100 to 50000. Section 9
([site/js/dfa_onset.js](site/js/dfa_onset.js)) ports `graph_evt_agent.onset` of Graph-EVT-agent v0.2.0 (commit `3f62dff`):
rolling DFA as a second 1-D detector and the onset search behind the alarm; `node tests/dfa_onset_port_check.mjs`
compares it with the Python release (fixture made by `tests/make_dfa_onset_reference.py`). Its Hurst view
measures how the burst's H changes detection and onset error (sweep over H, map of M × H). Section H
([site/js/evt_history.js](site/js/evt_history.js)) is an interactive timeline of how the science of extremes developed:
138 works from the dissertation literature review (track 2.3.5) in six research streams, with confirmed "A cites B" edges.
It uses the same prepared graph as section "L Research problem and literature graph" of
[Educational-Live-Demo](https://d2718281828nis.github.io/Educational-Live-Demo/). `python scripts/build_evt_history.py ../Educational-Live-Demo/data`
rebuilds [site/data/evt_history.json](site/data/evt_history.json) from that graph; the script holds the stream assignment and the milestone notes.

Раздел I «Отраслевые примеры» ([site/js/industry.js](site/js/industry.js), сценарии в
[site/data/industry_examples.json](site/data/industry_examples.json)) применяет один и тот же конвейер к семи условным
системам: энергосеть, реанимация, мост, ЦОД, нефтепровод, насосная станция, межбанковские платежи. Для каждой показаны граф,
каналы и путь данных, П1 «когда» (POT/GPD-тревога и проверяемый ARL₀ = μ<sub>r</sub>(1 − p) против числа ложных тревог на
записи без события), П2 «где» (ранжирование источника с рёбрами и без, аудит с интервалами Уилсона, ловушка утечки) и П3 (отчёт,
числа которого сверяются с конвейером). Все системы синтетические: размеры, частоты и числа выбраны для объяснения метода.
`node tests/industry_check.mjs` проверяет сценарии и их параметры по умолчанию. / Section I "Industry examples" applies the same
pipeline to seven illustrative systems (power grid, ICU, bridge, data centre, oil pipeline, pumping station, interbank
payments): the system graph, channels and data path, P1 "when" (POT/GPD alarm and a checkable ARL₀ = μ<sub>r</sub>(1 − p) against
false alarms on an event-free record), P2 "where" (source ranking with and without edges, an audit with Wilson intervals, the
leakage trap) and P3 (a report whose numbers are checked against the pipeline). All systems are synthetic illustrations;
`node tests/industry_check.mjs` checks the scenarios and their defaults.

The Explorer
([site/kuramoto/](site/kuramoto/)) runs the repository's own `data_generator.py` via Pyodide.
[.github/workflows/pages.yml](.github/workflows/pages.yml) deploys both
(Settings → Pages → Source: **GitHub Actions**). Local preview from the repository root:
`python -m http.server` → <http://localhost:8000/site/>.

## Подход в трёх шагах / The approach in three steps

1. **EVT-детекция / EVT detection** — робастная стандартизация по фону, POT/GPD-порог, момент устойчивого превышения. / robust baseline standardization, POT/GPD threshold, time of persistent exceedance.
2. **Граф / Graph** — гипотеза зависимости (AR, DFA, Kuramoto-вейвлет); в 1-D узлы — временные окна. / a dependence hypothesis (AR, DFA, Kuramoto-wavelet); in 1-D the nodes are time windows.
3. **GAT-локализация / GAT localization** — вероятности источника по узлам и оценка argmax. / source probabilities per node and an argmax estimate.

## Быстрый старт / Quick start

```bash
python -m venv demo/evt-educational-demo/.venv
source demo/evt-educational-demo/.venv/bin/activate
python -m pip install -r demo/evt-educational-demo/requirements.txt
python -m pip install --no-deps -e demo/evt-educational-demo

cd demo/evt-educational-demo
python scripts/generate_datasets.py --seed 42 --points 1500   # данные / data
jupyter lab                                                    # ноутбуки / notebooks
python -m pytest -q                                            # тесты / tests
```

Ноутбуки / Notebooks:

- `notebooks/1-d/` — одномерный ряд, 9 ноутбуков (включая временной граф GNN/GAT) / one-dimensional series, 9 notebooks (including temporal-graph GNN/GAT);
- `notebooks/n-d/` — многоканальный ряд, 10 ноутбуков (включая итоговую фигуру детекции и источника в `07`) / multichannel series, 10 notebooks (including the final detection-and-source figure in `07`).

Подробности, генерация данных и опциональный LLM-режим (`MISTRAL_API_KEY` только
через окружение) — в [README модуля](demo/evt-educational-demo/README.md). /
Details, data generation, and the optional LLM mode (`MISTRAL_API_KEY` via the
environment only) are in the [module README](demo/evt-educational-demo/README.md).

## Зависимости / Dependencies

EVT-конвейер берётся из [Graph-EVT-agent](https://github.com/D2718281828nis/Graph-EVT-agent) и не копируется в ноутбуки. / The EVT pipeline comes from Graph-EVT-agent and is not copied into the notebooks.
