"""Build site/data/evt_history.json: the history-of-EVT timeline (section H of the guide).

The works, their metadata, abstracts and the confirmed "A cites B" edges come from the
prepared literature graph of the 2.3.5 dissertation track, published in Educational-Live-Demo
(data/literature-graph.json and data/literature-details.json; the same graph as section
"L Research problem and literature graph" of https://d2718281828nis.github.io/Educational-Live-Demo/).
That graph is built from position_task_method_articles.md and the recursive citation expansion
(citation_expansion_analysis.md).

This script only chooses which works belong to the history of extreme-value science and
puts each into one stream (lane). It does not add citation edges: an edge is kept only when
both ends are in the timeline and the source graph has it as a confirmed citation.

Usage:
    python scripts/build_evt_history.py ../Educational-Live-Demo/data
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "site" / "data" / "evt_history.json"

LANES = [
    {"id": "theory", "en": "Statistical foundations: EVT, alarm thresholds, null models",
     "ru": "Статистические основы: EVT, пороги тревоги, нулевые модели"},
    {"id": "outliers", "en": "Outlier and anomaly detection", "ru": "Выбросы и обнаружение аномалий"},
    {"id": "seizure", "en": "Seizure detection and prediction", "ru": "Обнаружение и прогноз приступов"},
    {"id": "source", "en": "Locating the source of the event", "ru": "Поиск источника события"},
    {"id": "transitions", "en": "Critical transitions and early warning", "ru": "Критические переходы и ранние предупреждения"},
    {"id": "extremes", "en": "Extreme events in complex systems, EVT meets ML",
     "ru": "Экстремальные события в сложных системах, EVT и ML"},
]

# Works of the dissertation graph, by stream. Works outside these lists are left out
# (they belong to other methods, or are datasets and tools, not part of this history).
STREAMS = {
    "theory": [
        "v35-169", "feller1968", "balkema_residual_1974", "pickands_statistical_1975", "champ_exact_1987",
        "davison_models_1990", "expansion_014", "v35-172", "expansion_017", "expansion_023",
        "mcneil_estimation_2000", "expansion_037", "coles_introduction_2001", "v35-170", "v35-171",
    ],
    "outliers": [
        "expansion_002", "expansion_003", "expansion_019", "v35-150", "v35-148", "scholkopf_estimating_2001",
        "expansion_043", "expansion_049", "expansion_050", "expansion_055", "v35-149", "chandola_anomaly_2009",
        "expansion_082", "expansion_085", "expansion_089", "siffer_anomaly_2017", "su_robust_2019",
        "audibert_usad_2020", "schmidl_anomaly_2022", "garg_evaluation_2022", "tuli_tranad_2022",
        "pang_deep_2022", "blazquez-garcia_review_2022", "bouman_autoencoders_2025",
    ],
    "seizure": [
        "expansion_001", "expansion_004", "expansion_005", "expansion_009", "expansion_010", "expansion_011",
        "expansion_012", "expansion_013", "expansion_015", "expansion_016", "expansion_018", "expansion_020",
        "expansion_021", "expansion_022", "expansion_024", "expansion_025", "expansion_026", "expansion_028",
        "expansion_029", "expansion_030", "expansion_031", "expansion_032", "expansion_033", "expansion_036",
        "expansion_038", "expansion_040", "expansion_044", "expansion_047", "adeli_analysis_2003",
        "expansion_051", "expansion_054", "expansion_056", "expansion_057", "expansion_058", "expansion_059",
        "expansion_060", "expansion_061", "expansion_062", "expansion_063", "v35-160", "expansion_066",
        "zandi_entropy-based_2009", "expansion_069", "expansion_072", "v35-162", "expansion_083",
        "fergus_automatic_2015", "ulate-campos_automated_2016", "v35-161", "expansion_100",
        "siddiqui_review_2020", "expansion_156", "sanjay_balaji_patient-specific_2025",
        "herbozo_contreras_kaneeg_2025", "wu_neural_2025", "xiang_synchronization-based_2025",
    ],
    "source": [
        "expansion_008", "expansion_042", "bartolomei_epileptogenicity_2008", "kiss_characterization_2008",
        "expansion_081", "jehi_epileptogenic_2018", "v35-163", "v35-165", "v35-164",
    ],
    "transitions": [
        "expansion_052", "expansion_068", "scheffer_early-warning_2009", "ditlevsen_tipping_2010",
        "expansion_073", "scheffer_anticipating_2012", "ashwin_tipping_2012", "expansion_076", "expansion_077",
        "expansion_079", "expansion_080", "expansion_086", "guttal_lack_2016", "diks_critical_2018",
        "wilkat_no_2019", "maturana_critical_2020", "george_early_2023",
    ],
    "extremes": [
        "peng_mosaic_1994", "kantelhardt_multifractal_2002", "jardine_review_2006", "v35-159", "expansion_064",
        "saxena_damage_2008", "kritzman_skulls_2010", "si_remaining_2011", "v35-158", "v35-157",
        "karpov_noise_2021", "karpov_extreme_2022", "koymov_machine_2022", "kandanaarachchi2023",
        "karpov_evaluation_2023", "grubov_two-stage_2024", "grubov_harnessing_2025",
    ],
}

# Short notes for the milestones: what each work added. They are shown in the details card
# and mark the work as a key node (always labelled).
NOTES = {
    "v35-169": ("Page introduces the CUSUM scheme and the average run length (ARL) as the measure of a sequential alarm: how long the in-control process runs before a false alarm.",
                "Пейдж вводит схему CUSUM и среднюю длину серии (ARL) как меру последовательной тревоги: сколько процесс без нарушения работает до ложной тревоги."),
    "balkema_residual_1974": ("Balkema and de Haan show that the excess over a high level converges to a generalised Pareto law: one half of the Pickands–Balkema–de Haan theorem behind POT.",
                              "Балкема и де Хаан показывают, что превышение над высоким уровнем сходится к обобщённому закону Парето: половина теоремы Пикандса–Балкемы–де Хаана, на которой стоит POT."),
    "pickands_statistical_1975": ("Pickands proves the GPD approximation for excesses over a high threshold and proposes an estimator of the tail index from upper order statistics.",
                                  "Пикандс доказывает аппроксимацию превышений над высоким порогом законом GPD и предлагает оценку хвостового индекса по верхним порядковым статистикам."),
    "davison_models_1990": ("Davison and Smith turn the theorem into the peaks-over-threshold (POT) method: GPD models for exceedances, threshold choice, covariates and dependent data.",
                            "Дэвисон и Смит превращают теорему в метод превышений порога (POT): модели GPD для превышений, выбор порога, ковариаты и зависимые данные."),
    "mcneil_estimation_2000": ("McNeil and Frey fit a GPD to the residuals of a GARCH model: conditional EVT for a heteroscedastic series, the two-step scheme still used for financial risk.",
                               "Макнил и Фрай подгоняют GPD к остаткам модели GARCH: условная EVT для гетероскедастичного ряда — двухшаговая схема, которая до сих пор используется для финансового риска."),
    "coles_introduction_2001": ("Coles' textbook makes block maxima (GEV), POT/GPD, return levels and threshold diagnostics a standard toolkit.",
                                "Учебник Коулза делает блочные максимумы (GEV), POT/GPD, уровни возврата и диагностику порога стандартным инструментарием."),
    "v35-171": ("Ferro and Segers estimate the extremal index from inter-exceedance times: extremes of a dependent series come in clusters, and the clusters must be counted, not the points.",
                "Ферро и Сегерс оценивают экстремальный индекс по интервалам между превышениями: экстремумы зависимого ряда идут кластерами, и считать нужно кластеры, а не точки."),
    "expansion_014": ("Theiler and co-authors introduce surrogate data: a statistic is compared with its distribution under a null model that keeps the linear properties of the series.",
                      "Тейлер и соавторы вводят суррогатные данные: статистика сравнивается с её распределением при нулевой модели, сохраняющей линейные свойства ряда."),
    "expansion_005": ("Gotman's automatic seizure recognition in long EEG records: the first widely used detector, and the start of the false-alarm problem in monitoring.",
                      "Автоматическое распознавание приступов Готмана в длительных записях ЭЭГ: первый широко используемый детектор и начало проблемы ложных тревог при мониторинге."),
    "expansion_028": ("Lehnertz and Elger report that nonlinear measures of intracranial EEG change minutes before seizures: the start of the seizure-prediction wave.",
                      "Ленертц и Эльгер сообщают, что нелинейные меры внутричерепной ЭЭГ меняются за минуты до приступа: начало волны прогноза приступов."),
    "expansion_057": ("Kreuz and co-authors propose measure-profile surrogates: a prediction claim must beat a null model before it counts.",
                      "Кройц и соавторы предлагают суррогаты профиля меры: заявленный прогноз засчитывается, только если он лучше нулевой модели."),
    "v35-160": ("Mormann and co-authors review two decades of seizure prediction: early optimism did not survive statistical validation on long records.",
                "Морманн и соавторы подводят итог двух десятилетий прогноза приступов: ранний оптимизм не выдержал статистической проверки на длинных записях."),
    "v35-148": ("LOF scores how isolated a point is relative to the density of its neighbours: a local, distribution-free outlier score.",
                "LOF оценивает, насколько точка изолирована относительно плотности её соседей: локальная оценка выброса без предположений о распределении."),
    "v35-149": ("Isolation Forest isolates anomalies with random splits: anomalies need fewer splits. It scores rarity, but does not give a false-alarm rate by itself.",
                "Isolation Forest изолирует аномалии случайными разбиениями: аномалии отделяются быстрее. Метод оценивает редкость, но сам не задаёт частоту ложных тревог."),
    "chandola_anomaly_2009": ("Chandola, Banerjee and Kumar's survey fixes the vocabulary: point, contextual and collective anomalies.",
                              "Обзор Чандолы, Банерджи и Кумара закрепляет терминологию: точечные, контекстные и коллективные аномалии."),
    "siffer_anomaly_2017": ("SPOT/DSPOT: a streaming peaks-over-threshold detector. The alarm threshold comes from a GPD fit to the stream's own tail, for a chosen risk, without labels.",
                            "SPOT/DSPOT: потоковый детектор превышений порога. Порог тревоги берётся из GPD, подогнанного к хвосту самого потока, для заданного риска и без разметки."),
    "expansion_068": ("Dakos and co-authors find rising autocorrelation (critical slowing down) before abrupt climate shifts in paleo records.",
                      "Дакос и соавторы находят рост автокорреляции (критическое замедление) перед резкими климатическими сдвигами в палеозаписях."),
    "scheffer_early-warning_2009": ("Scheffer and co-authors present generic early-warning signals of critical transitions: slowing down, rising variance and autocorrelation, flickering.",
                                    "Шеффер и соавторы описывают общие ранние признаки критических переходов: замедление, рост дисперсии и автокорреляции, мерцание."),
    "expansion_077": ("Kramer and co-authors show that seizures end through a critical transition, with slowing down and rising correlation before termination.",
                      "Крамер и соавторы показывают, что приступы завершаются через критический переход: перед окончанием растут замедление и корреляции."),
    "wilkat_no_2019": ("Wilkat, Rings and Lehnertz find no evidence of critical slowing down before human seizures: an early-warning indicator must be tested, not assumed.",
                       "Вилкат, Рингс и Ленертц не находят критического замедления перед приступами у человека: ранний индикатор нужно проверять, а не предполагать."),
    "v35-159": ("Lehnertz describes epileptic seizures as extreme events of the brain, joining epileptology with the physics of extremes.",
                "Ленертц описывает эпилептические приступы как экстремальные события мозга, соединяя эпилептологию с физикой экстремумов."),
    "expansion_064": ("Albeverio, Jentsch and Kantz collect extreme events across nature and society: the same questions about tails and precursors in very different systems.",
                      "Альбеверио, Йенч и Канц собирают экстремальные события в природе и обществе: одни и те же вопросы о хвостах и предвестниках в очень разных системах."),
    "v35-158": ("Sornette and Ouillon: dragon-kings are extremes that lie outside the power-law tail of the rest of the events, created by a different mechanism.",
                "Сорнетт и Уийон: «короли-драконы» — экстремумы вне степенного хвоста остальных событий, порождённые другим механизмом."),
    "v35-157": ("Farazmand and Sapsis review the mechanisms of extreme events and methods of predicting them.",
                "Фаразманд и Сапсис дают обзор механизмов экстремальных событий и методов их прогноза."),
    "karpov_noise_2021": ("Karpov and co-authors show that noise amplification precedes extreme epileptic events in human EEG.",
                          "Карпов и соавторы показывают, что усиление шума предшествует экстремальным эпилептическим событиям в ЭЭГ человека."),
    "karpov_extreme_2022": ("EVT-guided seizure detection without labels: EEG features that behave as extremes during seizures go to a one-class SVM trained on one subject (83 patients, 77% sensitivity, 12% precision).",
                            "Обнаружение приступов по идеям EVT без разметки: признаки ЭЭГ с экстремальным поведением во время приступов подаются в одноклассовый SVM, обученный на одном испытуемом (83 пациента, чувствительность 77%, точность 12%)."),
    "kandanaarachchi2023": ("EVT on a network: hierarchical prediction of each node's traffic, then an EVT threshold on the deviations finds the anomalous nodes with fewer false positives, close to this guide's question “where”.",
                            "EVT в сети: иерархический прогноз трафика каждого узла, затем EVT-порог на отклонениях находит аномальные узлы с меньшим числом ложных срабатываний — близко к вопросу «где» этого гида."),
    "peng_mosaic_1994": ("Peng and co-authors introduce detrended fluctuation analysis (DFA), the long-range-correlation measure behind section 9.",
                         "Пэн и соавторы вводят анализ флуктуаций без тренда (DFA) — меру дальних корреляций, на которой стоит раздел 9."),
    "bartolomei_epileptogenicity_2008": ("Bartolomei and co-authors' epileptogenicity index ranks sEEG channels by how early and how strongly fast activity appears: a numerical answer to “where did it start”.",
                                         "Индекс эпилептогенности Бартоломеи и соавторов ранжирует каналы сЭЭГ по тому, насколько рано и сильно появляется быстрая активность: числовой ответ на вопрос «где началось»."),
    "v35-164": ("Neural fragility: the seizure onset zone is found from how easily a fitted linear network model of the iEEG becomes unstable.",
                "Нейронная хрупкость: зона начала приступа определяется по тому, насколько легко подогнанная линейная сетевая модель иЭЭГ теряет устойчивость."),
}

# Classical results that the dissertation corpus does not cite; drawn as dashed markers.
BACKGROUND = [
    {"year": 1928, "en": "Fisher and Tippett: three limit forms of the maximum",
     "ru": "Фишер и Типпет: три предельные формы максимума", "doi": "10.1017/S0305004100015681"},
    {"year": 1943, "en": "Gnedenko: proof of the extremal types theorem",
     "ru": "Гнеденко: доказательство теоремы о типах экстремумов", "doi": "10.2307/1968974"},
    {"year": 1958, "en": "Gumbel: Statistics of Extremes", "ru": "Гумбель: «Статистика экстремумов»", "doi": None},
]

ERAS = [
    {"from": 1954, "to": 1990, "en": "Thresholds and tails: CUSUM, ARL, POT/GPD", "ru": "Пороги и хвосты: CUSUM, ARL, POT/GPD"},
    {"from": 1976, "to": 2010, "en": "Automatic seizure detection", "ru": "Автоматическое обнаружение приступов"},
    {"from": 1998, "to": 2007, "en": "Seizure prediction: claims, then validation", "ru": "Прогноз приступов: заявления, затем проверка"},
    {"from": 2000, "to": 2014, "en": "Outlier mining", "ru": "Поиск выбросов в данных"},
    {"from": 2003, "to": 2023, "en": "Critical slowing down and early warning", "ru": "Критическое замедление и ранние предупреждения"},
    {"from": 2006, "to": 2026, "en": "Extreme events across systems", "ru": "Экстремальные события в разных системах"},
    {"from": 2016, "to": 2026, "en": "Deep and streaming anomaly detection; EVT + ML", "ru": "Глубокое и потоковое обнаружение аномалий; EVT + ML"},
]

METHODS = {
    "M1": ("Background run length to false alarm (ARL0) and alarm shift", "Средняя длина фона до ложной тревоги и смещение момента тревоги"),
    "M2": ("Source identifiability condition", "Условие идентифицируемости источника"),
    "M3": ("Estimate of quality inflation Δ", "Оценка завышения качества Δ"),
    "M4": ("Graph value criterion", "Критерий ценности графа"),
    "M5": ("Rule of not merging estimates", "Правило несведения оценок"),
    "M6": ("Numerical fidelity of the agent layer", "Числовая верность агентного слоя"),
    "M7": ("Episode labelling and the limit of pseudo-labelling", "Разметка эпизодов и предел псевдоразметки"),
    "M8": ("Structural control of the graph by perturbations", "Структурный контроль графа возмущениями"),
    "M9": ("Robustness of the conclusion to specification", "Устойчивость вывода к спецификации"),
}


def main(data_dir: Path) -> None:
    graph = json.loads((data_dir / "literature-graph.json").read_text(encoding="utf-8"))
    details = json.loads((data_dir / "literature-details.json").read_text(encoding="utf-8"))["details"]
    nodes = {n["id"]: n for n in graph["nodes"]}

    lane_of: dict[str, str] = {}
    for lane, ids in STREAMS.items():
        for i in ids:
            if i in lane_of:
                raise SystemExit(f"{i} is in two streams: {lane_of[i]} and {lane}")
            if i not in nodes or nodes[i]["type"] != "bibliography_source":
                raise SystemExit(f"{i} is not a source of the literature graph")
            if not nodes[i].get("year"):
                raise SystemExit(f"{i} has no year")
            lane_of[i] = lane
    for i in NOTES:
        if i not in lane_of:
            raise SystemExit(f"note for {i}, which is not in the timeline")

    methods: dict[str, set[str]] = {}
    for e in graph["edges"]:
        if e["type"] == "thematically_supports" and e["target"] in lane_of:
            methods.setdefault(e["target"], set()).add(e["source"])
    cites = sorted({(e["source"], e["target"]) for e in graph["edges"]
                    if e["type"] == "cites" and e["source"] in lane_of and e["target"] in lane_of})

    works = []
    for i, lane in lane_of.items():
        n, d = nodes[i], details.get(i, {})
        note = NOTES.get(i)
        works.append({
            "id": i, "year": n["year"], "lane": lane, "title": " ".join(n["title"].split()),
            "authors": n.get("authors") or [], "doi": n.get("doi") or "", "url": n.get("url") or "",
            "zotero": n.get("zotero_key") or "", "type": n.get("entry_type") or "",
            "positions": n.get("positions") or [], "methods": sorted(methods.get(i, [])),
            "abstract": (d.get("abstract") or "").strip(),
            "note": {"en": note[0], "ru": note[1]} if note else None,
        })
    works.sort(key=lambda w: (w["year"], w["title"].lower()))

    out = {
        "schema_version": 1,
        "meta": {
            "source": "Educational-Live-Demo data/literature-graph.json + literature-details.json (track 2.3.5)",
            "source_meta": {k: graph["meta"].get(k) for k in ("collection", "collection_key", "source_document")},
            "built": dt.date.today().isoformat(),
            "citation_policy": "An edge A -> B means A cites B, confirmed in OpenAlex, Crossref or PubMed; only edges with both ends in the timeline are kept.",
            "counts": {"works": len(works), "cites": len(cites)},
        },
        "lanes": LANES, "eras": ERAS, "background": BACKGROUND,
        "methods": {k: {"en": v[0], "ru": v[1]} for k, v in METHODS.items()},
        "works": works, "cites": [list(c) for c in cites],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}: {len(works)} works, {len(cites)} citations, "
          f"{sum(1 for w in works if w['abstract'])} abstracts, {OUT.stat().st_size // 1024} KiB")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]))
