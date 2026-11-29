"""Rebuild seven subsequent GCZ6 days with the previous-complete-minute parent calendar."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.renko_passage_atlas import map_build as maps
from experiments.renko_passage_atlas import paths as targets
sys.path.insert(0,str(ROOT/"experiments/entry_retest_study/forward"))
from experiments.entry_retest_study.forward import study as port


def main():
    dest=maps.OUT/"forward"
    dest.mkdir(exist_ok=True)
    original=port.build(checkpoints={})
    port.score_inputs(original)
    assert len(original)==943
    dates=[port.KNOWN,*port.DATES]
    catalog=maps.archive.replay.source_catalog()
    for d in port.DATES:
        catalog[d]=({"market":str(port.MAP/d),"entry":{"selection":{"symbol":"GCZ6"}}},None)
    day_features=[];turns=[];labels=[];count=0;cuts=0
    for day in dates:
        batch=original[original.date.eq(day)]
        lo,hi=maps.archive.session_hours.session_bounds_ns(day)
        zero={}
        # The portable parent starts its daily grid on its first published quote in
        # the session. Its transport stores price changes, hence a raw unchanged
        # quote just after the session edge can precede that archived anchor.
        for stamp in pd.date_range(pd.Timestamp(lo,tz="UTC").normalize(),pd.Timestamp(hi-1,tz="UTC").normalize()):
            utc=str(stamp.date())
            if utc not in ["2026-08-31",*dates]:
                continue
            q,*_,selector=port.capture_data(utc)
            selected=q[q.available_ns.ge(lo) & q.available_ns.lt(hi)]
            if len(selected):
                first=selected.iloc[0]
                zero.setdefault(selector["symbol"],(int(first.bid_nano)+int(first.ask_nano))//2)
        f,e,n=maps.day_data(day,batch,catalog,zero)
        day_features.extend(f);turns.extend(e);cuts+=n
        rows,independent=targets.day_rows((day,batch),catalog)
        labels+=rows;count+=independent
    frame=pd.concat(day_features,ignore_index=True)
    events=pd.concat(turns,ignore_index=True)
    previous=pd.read_parquet(maps.OUT/"map_events.parquet",filters=[("date","==","2026-08-31")])
    bank=pd.concat([previous,events],ignore_index=True)
    nearest=[]
    for (date,symbol),g in frame.groupby(["date","symbol"]):
        prev=str((pd.Timestamp(date)-pd.offsets.BDay(1)).date())
        local=bank[bank.symbol.eq(symbol)&bank.date.isin([prev,date])]
        nearest.append(maps.freeze_map(g,local))
    mapped=pd.concat([frame,pd.concat(nearest).sort_index()],axis=1)
    fields=["origin_id","entry_ns","support_end_ns","entry_known","entry_bid","entry_ask",
            *targets.side_fields("long"),*targets.side_fields("short")]
    outcome=targets.categories(pd.DataFrame(labels,columns=fields))
    keys=["date","signal_ns","scale","family"]
    raw=pd.read_parquet(maps.BASE/"opportunities.parquet").query("fixed_slot and date==@port.KNOWN")
    old_map=pd.read_parquet(maps.OUT/"map_features.parquet").set_index("origin_id")
    old_cash=pd.read_parquet(maps.OUT/"paths.parquet").set_index("origin_id")
    align=original[original.date.eq(port.KNOWN)].merge(raw[keys+["origin_id"]],on=keys,
                                                      validate="one_to_one",suffixes=("","_old"))
    assert len(align)==156
    numeric=[v for v in mapped if v not in ["date","signal_ns","symbol","origin_id"]]
    got=mapped.set_index("origin_id").loc[align.origin_id,numeric]
    np.testing.assert_allclose(got,old_map.loc[align.origin_id_old,numeric],equal_nan=True,rtol=0,atol=1e-10)
    got=outcome.set_index("origin_id").loc[align.origin_id].reset_index(drop=True)
    expected=old_cash.loc[align.origin_id_old].reset_index(drop=True)
    pd.testing.assert_frame_equal(got,expected,check_categorical=False)
    forward=original[~original.date.eq(port.KNOWN)].copy()
    assert len(forward)==787
    clean=mapped[mapped.origin_id.isin(forward.origin_id)]
    t=outcome[outcome.origin_id.isin(forward.origin_id)]
    forward.to_parquet(dest/"parent.parquet",index=False)
    clean.to_parquet(dest/"map_features.parquet",index=False)
    t.to_parquet(dest/"paths.parquet",index=False)
    events[events.date.ne(port.KNOWN)].to_parquet(dest/"map_events.parquet",index=False)
    print("Map and cash bundles published",len(forward),flush=True)
    info=dict(rows=len(forward),cuts=cuts,control_map_and_paths_rows=len(align),control_numeric_map_fields=len(numeric),
              independent_label_sides=count,dates=port.DATES,known_8_15=int(t.race8_15.ne("UNKNOWN").sum()))
    (dest/"map_receipt.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    main()
