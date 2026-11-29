"""Cross-check the contact path and its published inputs."""
import json

import numpy as np
import pandas as pd

from experiments.adaptive_poi_route.build import catalog, read_births
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.build import OUT as GRID
from .events import OUT, NS, one_day


def grid_verification(events):
    reports = []
    stage = {1:"TOUCH",0:"MISS",-2:"JUMP",-1:"GAP"}
    for day,frame in events.groupby("day"):
        available = pd.read_parquet(GRID/"grid"/(day+".parquet"))
        if available.empty:
            continue
        cols = ["now","bin","deadline","touch","touch_ns","reject","reaction_ns"]
        g = available[cols].rename(columns={"now":"origin_ns","deadline":"deadline_ns","touch_ns":"grid_touch_ns"})
        merged = frame.assign(bin=(frame.center*2).astype(int)).merge(g,on=["origin_ns","bin","deadline_ns"],validate="many_to_one")
        common = merged[merged.touch.ge(-2)]
        check_depart = common[common.reject.ge(0)]
        assert (common.approach_status == common.touch.map(stage)).all(),day
        assert (common.touch_ns == common.grid_touch_ns).all(),day
        assert (np.where(check_depart.reject==1,"BOUNCE","PASS")==check_depart.depart_status).all(),day
        assert (check_depart.reaction_ns == check_depart.depart_ns).all(),day
        reports.append(dict(day=day, grid_approaches=len(common),grid_departures=len(check_depart)))
    return pd.DataFrame(reports)


def prefix_verification(events):
    # Four independent weeks. Cut physically at return, including its publication.
    candidates = events[(events.bank=="clock") & (events.return_ns>=0)].copy()
    candidates["week"] = pd.to_datetime(candidates.day).dt.to_period("W").astype(str)
    sampled = candidates.week.drop_duplicates().sample(4,random_state=260611)
    sources=catalog()
    births=read_births(sources)
    rows=[]
    for week in sampled:
        full=candidates[candidates.week==week].sample(1,random_state=9811).iloc[0]
        day=full.day
        cutoff=int(full.return_ns)
        raw,t,b,a,seg=tape(day)
        r=raw.searchsorted(cutoff,"right")
        j=t.searchsorted(cutoff,"right")
        assert raw[r-1]==cutoff
        prefix=(raw[:r],t[:j],b[:j],a[:j],seg[:j])
        subset=births[births.published<=cutoff]
        row=next(x for x in one_day(day,sources[day],subset,prefix)[0] if x["event_id"]==full.event_id)
        body=[c for c in row if c not in ("hold_status","resolution_ns")]
        for col in body:
            original=full[col]; recovered=row[col]
            if isinstance(original, (float, np.floating)):
                assert np.isclose(original,recovered,rtol=0,atol=0,equal_nan=True),col
            else:
                assert original==recovered,(day,col,original,recovered)
        assert row["resolution_ns"] == -1
        assert row["hold_status"]=="GAP"
        rows.append(dict(day=day,event_id=full.event_id,cutoff_ns=cutoff,compared_fields=len(body)))
    return rows


def run():
    events=pd.read_parquet(OUT/"events.parquet")
    receipt=grid_verification(events)
    receipt.to_csv(OUT/"grid_verification.csv",index=False)
    prefixes=prefix_verification(events)
    for stage1,stage2 in zip(("origin_ns","touch_ns","depart_ns","return_ns"),("touch_ns","depart_ns","return_ns","resolution_ns")):
        valid=events[stage2]>=0
        assert (events.loc[valid,stage1]>=0).all() and (events.loc[valid,stage2] >= events.loc[valid,stage1]).all()
    assert (events.published_ns<=events.origin_ns).all()
    assert not events.duplicated(["day","bank","origin_ns","side"]).any()
    extra=pd.read_parquet(OUT/"paths_sensitivity.parquet").merge(events[["event_id","bank","split"]],on="event_id",validate="many_to_one")
    base=events.assign(excursion_usd=2.)
    all_paths=pd.concat([base,extra],ignore_index=True)
    def frequency(frame):
        s=frame.return_status
        r=frame.hold_status
        return pd.Series(dict(origins=len(frame),touch=frame.approach_status.eq("TOUCH").sum(),
            departures=frame.depart_ns.ge(0).sum(),returns=s.eq("RETURN").sum(),no_return=s.eq("NO_RETURN").sum(),
            return_jumps=s.eq("JUMP").sum(),return_gap=s.eq("GAP").sum(),
            hold=r.eq("HOLD").sum(),fail=r.eq("FAIL").sum(),unresolved=r.eq("UNRESOLVED").sum(),hold_gap=r.eq("GAP").sum()))
    all_paths.groupby(["split","bank","excursion_usd"]).apply(frequency,include_groups=False).reset_index().to_csv(
        OUT/"geometry_sensitivity.csv",index=False)
    result=dict(rows=len(events),dates=int(events.day.nunique()),grid_rows=int(receipt.grid_approaches.sum()),
                grid_departures=int(receipt.grid_departures.sum()),prefix_checks=prefixes)
    (OUT/"events_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    run()
