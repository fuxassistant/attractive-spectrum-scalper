"""Verify the final independent calendars, input provenance, prefix receipts and reported accounts."""
import hashlib
import json
import os
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .features import BASE_OUT,OUT
from .event_models import TIERS


def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def run():
    assert OUT!=BASE_OUT
    clock=json.loads((OUT/"calendar.json").read_text());dates=clock["dates"]
    assert len(dates)==len(set(dates))==242
    sources=[];rowcounts={}
    for group in ("events","micro","legs","risk_paths","poc","delayed","shape","lines","session_edges","rescue","active_break","rescue_close","edge_first","first_waves","native_first/levels","native_first/waves","effort/inputs","quarter_check/days"):
        suffix="npz" if group=="legs" else "parquet"
        paths=sorted((OUT/group).glob("*."+suffix));assert [p.stem for p in paths]==dates
        n=0
        for p in paths:
            if suffix=="parquet":n+=pq.ParquetFile(p).metadata.num_rows
            if group=="events":
                source=(BASE_OUT/"july03"/"events.parquet") if p.stem=="2026-07-03" else BASE_OUT/"events"/p.name
                assert os.path.samefile(p,source)
                sources.append(dict(date=p.stem,bytes=p.stat().st_size,sha256=digest(p),source=str(source)))
        rowcounts[group]=n if suffix=="parquet" else len(paths)
    assert rowcounts["events"]==rowcounts["micro"]==rowcounts["risk_paths"]==60628
    assert rowcounts["active_break"]==4*60628 and rowcounts["rescue"]==2*60628
    assert rowcounts['effort/inputs']==60628
    ard=pd.read_csv(OUT/"calendar_accounts.csv");r=ard[(ard.model=="full_day")&(ard.arm=="fixed")&(ard.support=="strategy_execution")&(ard.window=="observed")].set_index("split")
    assert r.loc["test","all_attempts"]==736 and r.loc["sep","all_attempts"]==216
    assert np.isclose(r.loc["test","median"],-4.35) and np.isclose(r.loc["sep","median"],-49.95)
    assert np.allclose(r.wait_net,0.) and np.allclose(r.wait_median,0.)
    assert not {col for cols in TIERS.values() for col in cols if col.startswith("y_") or col in ("maturity","deadline","cash","end")}
    visual=OUT/"edge_visual";blind_hash=digest(visual/"blind_review.json")
    assert json.loads((visual/"outcome_review.json").read_text(encoding="utf8"))["blind_sha256"]==blind_hash
    prefix=json.loads((OUT/"reactive_prefix_audit.json").read_text());assert len(prefix)==16 and all(row["identical"] for row in prefix)
    native=json.loads((visual/"native_receipts.json").read_text());assert len(native)==4
    waves=OUT/'wave_visual';assert json.loads((waves/'outcome_review.json').read_text(encoding='utf8'))['blind_sha256']==digest(waves/'blind_review.json')
    first_receipts=json.loads((waves/'native_receipts.json').read_text());assert len(first_receipts)==4 and all(r['prefix_wave_features']==22 for r in first_receipts)
    raw_prefix=json.loads((OUT/'raw_brick_prefix.json').read_text());assert len(raw_prefix)==4 and all(v['matched']['bricks']>0 and v['matched']['zones']>0 for v in raw_prefix)
    assert sorted(p.stem for p in (OUT/'first_scaled').glob('*.parquet'))==[d for d in dates if d>='2026-04-01']
    quarter=OUT/'quarter_check';qmap=pd.read_csv(quarter/'frozen_phase_map.csv');rule=qmap[(qmap.origin=='sampled')&(qmap.cutoff=='2026-04-01')].set_index('phase')
    assert rule.action.to_dict()=={'London':-1,'Overlap':0,'NY':1} and (rule.n==20).all()
    settle=pd.read_csv(quarter/'managed_accounts.csv');core=settle.query("source=='sampled' and management=='fixed' and coverage=='own' and sizing=='oz'").set_index('split')
    assert core.loc['test','orders']==94 and core.loc['sep','orders']==19
    assert np.isclose(core.loc['test','net'],164.2) and np.isclose(core.loc['test','median_week'],15.55) and np.isclose(core.loc['sep','five_median'],-8.30)
    marks=pd.read_parquet(quarter/'frozen_marks.parquet');initial=marks.query("source=='sampled' and origin=='sampled' and split=='test'")
    assert len(initial)==94 and np.isclose(initial.net.sum(),164.2) and np.isclose(initial.mae.max(),26.6)
    files=("calendar_accounts.csv","calendar_weeks.csv","event_accounts.csv","leg_accounts.csv","meta_accounts.csv","micro_scores.csv",
           "risk_quantiles.csv","risk_width_paired.csv","edge_first_coverage.csv","edge_controls.csv","poc_physical.csv","line_meetings.csv",
           "rescue_accounts.csv","rescue_mark_risk.csv","recovery_probability_value.csv","high_probability_entries.csv","hold_recheck_accounts.csv",
           "active_accounts.csv","active_forecasts.csv","active_events.csv","reactive_prefix_audit.json","sign_hurdle.csv","large_room_by_clock.csv",
           "inserting_a_future_date.csv","first_wave_counts.csv","first_wave_contrasts.csv","first_wave_forecasts.csv","first_wave_accounts.csv",
           "native_first/range_summary.csv","native_first/first_wave_counts.csv","native_first/first_wave_forecasts.csv","native_first/first_wave_accounts.csv",
           "first_scaled_accounts.csv","first_scaled_physical.csv","wave_visual/native_receipts.json","wave_visual/blind_review.json","wave_visual/outcome_review.json",
           "quarter_check/accounts.csv","quarter_check/phase_side.csv","quarter_check/sign_controls.csv","effort/scores.csv","effort/paired_weeks.csv","effort/accounts.csv","effort/feature_ranges.csv",
           "effort/regimes.csv","effort/regime_pairs.csv","effort/verification.json","raw_brick_prefix.json",
           "quarter_check/frozen_phase_map.csv","quarter_check/frozen_stress.csv","quarter_check/frozen_sign_controls.csv","quarter_check/refit_null.csv",
           "quarter_check/frozen_risk.csv","quarter_check/managed_accounts.csv","quarter_check/managed_paths.csv","quarter_check/phase_example_receipts.json")
    scores={p:digest(OUT/p) for p in files}
    manifest=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,dates=len(dates),rows=rowcounts,
                  event_sources_sha256=sources,score_sha256=scores,blind_sha256=blind_hash,reactive_prefix_rows=len(prefix),
                  four_native_visual_receipts=True,zero_additional_commission=True,active_calendar="242 GC dates with source July 3 and in-flight label revisions")
    (OUT/"verification.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":run()
