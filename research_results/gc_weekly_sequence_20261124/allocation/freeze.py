"""Record the tested historical rule and controls before independent future comparison."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
paths=["race/train.py","race/grid.py","data/build.py","anchor/release.py","allocation/session_rule.py",
       "allocation/session_controls.py","race/predictions.parquet","data/folds.json",
       "allocation/session_history.csv","anchor/released_fill_receipt.parquet"]
receipts={}
for key in paths:
    with (RUN/key).open("rb") as stream:
        receipts[key]=hashlib.file_digest(stream,"sha256").hexdigest()
spec=dict(source_calendar=["2025-10-01","2026-09-01"],stage="historical candidate; independent validation pending",
    market="native GC front selection and audited quote support",mechanics=["Re500/3","Re500/2","Re200/3","Re200/2"],
    gate="p_follow>=0.55 follow, <=0.45 invert; otherwise wait",direction_score="race_tree; first 4 USD vs actual opposite brick",
    execution="100 ms each, observed bid/ask, zero extra commission, one synthetic oz",
    capital="one open position, a rejected proposal immediately frees the clock",
    adaptive="group successively by FX phase, mechanic, follow/invert proposed action, and sign of mechanical side * (signal midpoint - current daily VWAP); missing VWAP has a separate group. Shrink each group with 40 pseudorows; at least 12 observations in the finest group. Start on the fifth test week; use up to 8 prior weeks of matured shadow outcomes, including proposals skipped or blocked by capital",
    adjustment="raise minimum confidence distance from .05 to .075 only for mature negative mean in context",
    controls=["unchanged 0.55","one global threshold matched to the trailing 8-week fraction of contextual admissions",
       "phase-matched random admissions with real capital reuse","always invert at exactly the same accepted moments"],
    outputs=["absolute net, known/unknown, units traded, turnover, worst day and max drawdown, per-week net",
       "difference vs global matched-activity control, block confidence interval, 50/100/200/500 ms"],
    reproduction_sha256=receipts)
(HERE/"frozen_candidate.json").write_text(json.dumps(spec,indent=2),encoding="utf-8")
