"""Verify report links and sign published economic result tables, search budgets and validation receipts."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import re
from urllib.parse import unquote
from xml.etree import ElementTree

import pandas as pd
from .build import sha256,write_json

SERIES=[
    ("Базовая защита GC","development_v1/learning_v2/summary.csv","development_v1/native_audit_learning_v2.json"),
    ("Стоимость спреда GC","friction_v1/mechanical_accounts.csv","friction_v1/receipt.json"),
    ("Скользящий стоп после волн","dynamic_search_v1/evaluation_summary.csv","dynamic_search_v1/frozen.json"),
    ("При первом пробое стопа","development_v1/stop_frontier_v1/portfolio.csv","development_v1/stop_frontier_v1/report.json"),
    ("Форма и жизнь диапазона","zone_models_v1/report/canonical_quality.csv","zone_models_v1/report/receipt.json"),
    ("Будущий оборот без общих цен с прошлым","zone_overlap_v1/summary.csv","zone_overlap_v1/receipt.json"),
    ("Цена оборотов по ширине и спреду","zone_price_map_v1/state_price_map.csv","zone_price_map_v1/receipt.json"),
    ("Сопоставимые предыдущие обороты","matched_iterations_v1/effects.csv","matched_iterations_v1/receipt.json"),
    ("Наклонная геометрия","tilt_comparison_v2/matched_shapes.csv","tilt_comparison_v2/receipt.json"),
    ("Адаптация к часам","clock_admission_v1/paired_week_intervals.csv","clock_admission_v1/receipt.json"),
    ("Экспертный приор","corridor_prior_v1/summary.csv","corridor_prior_v1/receipt.json"),
    ("Память своей стороны","side_memory_v1/summary.csv","side_memory_v1/receipt.json"),
    ("Эвристический поиск правил","rule_search_v1/summary.csv","rule_search_v1/receipt.json"),
    ("Начать сейчас или позднее","entry_timing_v1/summary.csv","entry_timing_v1/receipt.json"),
    ("Длинная игра при ограничениях","rotation_game_v2/report/account_summary.csv","rotation_game_v2/report/receipt.json"),
    ("Цель в центре или у дальней стенки","rotation_game_v2/optional/report","rotation_optional_independent_v1/optional_rotation_audit.json"),
    ("FIFO после появления сигнала","passive_learning_v1","passive_independent_v1/native_fifo_audit.json"),
    ("FIFO с заранее выставленной заявкой","resting_policy_v2/summary.csv","resting_exact_comparison_v2/receipt.json"),
    ("Цена защиты и контроль давности выхода","protection_frontier_v1/frontier.csv","protection_frontier_v1/receipt.json"),
    ("Оракул XAUUSD M1","spot_oracle_v1/annual_phase_cost.csv","spot_oracle_v1/complete.json"),
    ("Три года после заморозки XAUUSD M1","spot_frozen_evaluation_v1/three_years.csv","spot_frozen_evaluation_v1/evaluation_complete.json"),
    ("Часы США, сопоставленные годы","spot_clock_2023_25_v1/release_effects.csv","spot_clock_2023_25_v1/sensitivity_receipt.json"),
    ("Экономика на глубине cTrader","spot_depth_policy_v1/score_100ms_0.20/summary.csv","spot_depth_independent_v1/receipt.json"),
    ("Цена видимого объёма cTrader","spot_depth_size_v1/size_summary.csv","spot_depth_size_v1/receipt.json"),
    ("Одинаковые частоты тактик cTrader","spot_depth_sensitivity_v1/activity_control.csv","spot_depth_sensitivity_v1/receipt.json"),
    ("Атлас XAUUSD","spot_depth_atlas_v1/atlas.html","spot_depth_atlas_v1/receipt.json"),
    ("Прямая котировка XAUUSD и верх книги","spot_depth_spot_parity_v1/source_comparison.csv","spot_depth_spot_parity_v1/audit_receipt.json"),
    ("Разметка сильного выхода и риска собственной сделки","spot_wall_risk_v1/review/portfolio.csv","spot_wall_risk_v1/independent_verification.json"),
    ("Перенос фильтра крупных потерь","spot_tail_secondary_v1/score/paired_differences.csv","spot_tail_secondary_v1/secondary_raw_audit.json"),
    ("Бюджет потери выигрышей при защите","profit_protection_budget_v1/risk_cash_frontier.csv","profit_protection_budget_v1/receipt.json"),
    ("Достижимость целей качества к моменту выбора","profit_sequence_v1/development_risk_prefix/risk_denominators.csv","profit_sequence_v1/development_risk_prefix/receipt.json"),
    ("Шесть графиков и независимость чтения","profit_sequence_v1/blind_cases_v1/reveal/native_execution.csv","profit_sequence_v1/blind_cases_v1/outcome_review.json"),
    ("Пример настройки произвольного стопа","custom_stop_february_v1/by_day.csv","custom_stop_february_v1/receipt.json"),
    ("Карта зрелых исходов по точной цене входа","address_cash_map_v1/absolute_prices.csv","address_cash_map_v1/receipt.json"),
]
SEARCHES={
    "address_search_v1":(184,"completion_v1.json"),
    "corridor_search_v1":(120,"completion_v1.json"),
    "place_search_v1":(156,"completion_v1.json"),
    "inposition_search_v1":(48,"completion_v1.json"),
    "profit_search_v1":(192,"finalization_receipt.json"),
    "rule_search_v1":(72,"receipt.json"),
    "zone_models_v1":(90,"report/receipt.json"),
}
DOMAINS=["GC native tape/MBO, Oct 2025–Apr 2026; March–April reused for several independent research questions",
         "cTrader XAUUSD M1, 2012–2025; yearly walk-forward and 2023–2025 frozen actions",
         "cTrader XAUUSD depth, 13 admissible Jan–Mar 2026 training dates and five Aug 2026 packet dates",
         "cTrader XAUUSD, simultaneous direct spot and depth on Oct 26–27 2026; quote-source verification only"]


def verify_links(paths):
    checked={}
    project = Path(__file__).resolve().parents[2]
    for p in paths:
        links=re.findall(r"\[[^\]]+\]\(([^)]+)\)",p.read_text(encoding="utf8"))
        for item in links:
            if item.startswith(("http://","https://","#")):continue
            loc=(p.parent/unquote(item.strip("<>").split("#",1)[0])).resolve()
            if not loc.exists():raise FileNotFoundError(f"Broken local link in {p.name}: {item}")
        document = p.resolve()
        key = document.relative_to(project) if document.is_relative_to(project) else document
        checked[key.as_posix()] = len(links)
    return checked


def table_rows(path):
    if path.suffix==".csv":return len(pd.read_csv(path))
    return None


def run(root,design,extra,partial):
    rows=[]
    for label,name,proof in [*SERIES,*extra]:
        table,receipt=root/name,root/proof
        if not table.exists() or not receipt.is_file():
            if partial:continue
            raise FileNotFoundError((table,receipt))
        rows.append(dict(study=label,table=name,table_sha=sha256(table) if table.is_file() else None,
                         table_rows=table_rows(table),receipt=proof,receipt_sha=sha256(receipt)))
    budgets={}
    for name,(maximum,proof) in SEARCHES.items():
        study=root/name;f=study/proof;signed=study/"final_candidates_v1"/"snapshot.json"
        if signed.is_file():done=json.loads(signed.read_text())["trial_count"]
        elif name=="profit_search_v1" and f.is_file():done=len(list((study/"cutoff_snapshot_v1").glob("trial_*.csv")))
        else:done=len(list(study.glob("trial_*.csv" if name=="profit_search_v1" else "trial_*.parquet")))
        if (not f.is_file() or not 0<done<=maximum) and not partial:raise ValueError(f"Incomplete candidate set: {name}, {done}")
        budgets[name]=dict(planned=maximum,completed_at_selection=done,closed=f.is_file(),proof=sha256(f) if f.is_file() else None)
    check=verify_links([*sorted(root.rglob("*.md")), *sorted(design.glob("*.md"))])
    tests={}
    for xml in sorted(root.glob("verification*.xml")):
        doc=ElementTree.parse(xml)
        tests[xml.name]=[s.attrib for s in doc.iter("testsuite")]
    source={p.name:sha256(p) for p in sorted(design.iterdir()) if p.suffix in [".py",".json",".md",".csv",".html",".cjs"]}
    dest=root/("research_index_preview.json" if partial else "research_index.json")
    finished = datetime.now(timezone.utc)
    started = datetime.fromisoformat("2026-11-18T05:05:23+00:00")
    write_json(dest,dict(utc=finished.isoformat(),started_utc=started.isoformat(),
               elapsed_minutes=(finished-started).total_seconds()/60,
               domains=DOMAINS,units="USD per troy ounce, separate phase accounts, normally one GC contract or small displayed spot unit",
               series=rows,candidate_budgets=budgets,checked_report_links=check,tests=tests,source_hashes=source))
    print(len(rows),"research series;",sum(check.values()),"report links;",dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("--partial",action="store_true")
    p.add_argument("--extra",type=Path,help="JSON list of [label, table path, receipt path] for completed run-specific endpoints")
    a=p.parse_args();more=json.loads(a.extra.read_text(encoding="utf8")) if a.extra else []
    run(a.root,Path(__file__).parent,more,a.partial)
