"""Learn daily/weekly preferences from observed spot accounts and transfer the same choice to GC."""
import json
from types import SimpleNamespace
import numpy as np
import pandas as pd

from .legacy import RESULT,SCRATCH
from .legacy_gc import DEST,upstream
from .legacy_turnover import replay
from .legacy_strategy_allocation import PLAYERS,account,select_day
from .coverage import bounds


FOLDER=DEST/"strategy_allocation"


def source_actions(key):
    path=FOLDER/(key+"_spot_trace.parquet")
    if path.exists():
        return pd.read_parquet(path)
    import torch
    data=upstream(key)
    from poi_strategy.learner import ActionValue,embeddings,head_arrays
    root=SCRATCH/key
    norm=json.loads((root/"normalizer.json").read_text())
    names=data.manifest["feature_names"]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device="cuda" if torch.cuda.is_available() else "cpu"
    model=ActionValue(names,range(len(names)),data.manifest["ordered_visit_features"],
                      np.array(norm["mean"],np.float32),np.array(norm["std"],np.float32)).to(device).eval()
    earlier=None if key.startswith("delayedfeed_") else pd.read_parquet(RESULT/"external_release_delay.parquet")
    records=[]
    for week in sorted((root/"weeks").iterdir()):
        t=pd.read_parquet(week/"enriched_adaptive_decisions.parquet",columns=["available_ms"]).available_ms.to_numpy()
        i=data.time.searchsorted(t)
        assert np.array_equal(data.time[i],t)
        x=np.array(data.X[i],copy=True)
        if earlier is not None:
            j=earlier.available_ms.searchsorted(t)
            assert np.array_equal(earlier.available_ms.to_numpy()[j],t)
            x[:,179:215]=earlier.iloc[j,1:].to_numpy(np.float32)
        model.load_state_dict(torch.load(week/"adaptive.pt",map_location=device,weights_only=True))
        e=embeddings(model,SimpleNamespace(X=x),np.arange(len(x)))
        head=head_arrays(model)
        dates=pd.to_datetime(t,unit="ms").normalize()
        for day in dates.unique():
            ids=np.flatnonzero(dates==day)
            raw=i[ids]
            inputs=tuple(z[raw] for z in (data.close,data.fill,data.next_close,data.fill_contiguous,data.eligible,data.phase))
            eq,pos,cash,opens,qty,actions=replay(e[ids],*inputs,*head,10000.,0,10000.,.225,100.,2.,10000.,1.,False,None,True)
            fills=data.fill[raw]
            change=np.diff(np.r_[0,actions])
            cash_paid=float(-np.sum(change*fills+np.abs(change)*.225))
            known=pos==0 and np.all(pd.to_datetime(data.fill_time[raw][change!=0],unit="ms").normalize()==day)
            if known:
                assert abs(cash_paid-(eq-10000.))<1e-5
            mature=max(np.max(data.label_known[raw]),np.max(data.fill_time[raw][change!=0],initial=0))
            records.append(pd.DataFrame(dict(day=day,available_ms=t[ids],fill_ms=data.fill_time[raw],
                bid=fills-.225,ask=fills+.225,position=actions,parent_day_cash=cash_paid if known else np.nan,
                maturity=mature)))
    out=pd.concat(records,ignore_index=True)
    out.to_parquet(path,index=False)
    return out


def run():
    FOLDER.mkdir(exist_ok=True)
    spot=[source_actions(k) for k in PLAYERS]
    src=pd.concat([x.groupby("day").parent_day_cash.first().rename(k) for x,k in zip(spot,PLAYERS)],axis=1)
    src["WAIT"]=0.
    maturity=pd.concat([x.groupby("day").maturity.max() for x in spot],axis=1).max(1)
    choices=[]
    daily=[]
    keys=[*PLAYERS,"WAIT"]
    for venue in ("spot","gc"):
        if venue=="gc":
            f=[pd.read_parquet(DEST/k/"strict_publication_management_trace.parquet") for k in PLAYERS]
            q=f[0]
            bid,ask=q.fill_bid.to_numpy(),q.fill_ask.to_numpy()
        else:
            f=spot
            q=f[0]
            bid,ask=q.bid.to_numpy(),q.ask.to_numpy()
        for x in f[1:]:
            assert np.array_equal(x.available_ms,q.available_ms)
        days=pd.DatetimeIndex(pd.to_datetime(q.day.unique())).sort_values()
        ids=days.searchsorted(pd.to_datetime(q.day))
        gap=src.index.searchsorted(days)
        assert src.index[gap].equals(days)
        first=np.r_[True,np.diff(gap)>1]
        last=np.r_[first[1:],True]
        traces=np.stack([x.position.to_numpy(np.int8) for x in f]+[np.zeros(len(q),np.int8)])
        maps={k:[k]*len(days) for k in keys}
        for tag in ("daily_40","weekly_8","initial_only"):
            selected=[]
            for dt in days:
                cut=dt if tag=="daily_40" else dt.to_period("W").start_time
                if tag=="initial_only":
                    cut=min(cut,pd.Timestamp("2026-04-01"))
                width=84 if tag=="initial_only" else 56
                candidate=src[(src.index<cut)&(src.index>=cut-pd.Timedelta(days=width))].copy()
                candidate.loc[maturity.loc[candidate.index]>=cut.value//1000000]=np.nan
                pick=select_day(candidate,"daily" if tag=="daily_40" else "weekly")
                selected.append(pick)
                choices.append(dict(venue=venue,day=dt,policy=tag,source_choice=pick,cut=cut,
                    recent_complete=len(candidate.dropna()),latest_mature=maturity.loc[candidate.dropna().index].max()))
            maps[tag]=selected
        for label,values in maps.items():
            arm=np.array([keys.index(x) for x in values])
            actions=traces[arm[ids],np.arange(len(ids))]
            net,opens,turn,held=account(actions,bid,ask,ids,first,last)
            p=pd.DataFrame(dict(venue=venue,day=days,policy=label,choice=values,net=net,opens=opens,turn=turn,held=held))
            if venue=="spot":
                # Inter-date execution has an exactly observed fill but cannot be attributed to the earlier
                # date's mark with this cash convention; censor both adjoining daily marks for that event.
                changes=np.diff(np.r_[0,actions])!=0
                after=pd.to_datetime(q.fill_ms,unit="ms").dt.normalize()
                delay=(after!=pd.to_datetime(q.day)).to_numpy()&changes
                bad=np.unique(np.r_[pd.to_datetime(q.day[delay]).to_numpy(),after[delay].to_numpy()])
                p.loc[p.day.isin(bad),"net"]=np.nan
            daily.append(p)
    outcomes=pd.concat(daily,ignore_index=True)
    outcomes.to_parquet(FOLDER/"source_feedback_days.parquet",index=False)
    audit=pd.DataFrame(choices)
    assert (audit.latest_mature.dropna()<pd.DatetimeIndex(audit.loc[audit.latest_mature.notna(),"cut"]).as_unit("ms").asi8).all()
    audit.to_csv(FOLDER/"source_feedback_choices.csv",index=False)
    stats=[]
    for venue,df in outcomes.groupby("venue"):
        calendar=src.index if venue=="spot" else src.loc["2025-10-01":"2026-09-10"].index
        for part,a,b in (("all",str(calendar[0]),str(calendar[-1])),("cal","2026-04-01","2026-05-31"),
                         ("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-10")):
            window=calendar[(calendar>=a)&(calendar<=b)]
            grid=df.pivot(index="day",columns="policy",values="net").reindex(window)
            paired=grid.notna().all(1)
            for col in grid:
                val=grid[col].where(paired)
                weeks=val.groupby(val.index.to_period("W"));w=weeks.sum().where(weeks.size()==weeks.count())
                lo,hi=bounds(w.to_numpy())
                orders=df[df.policy==col].set_index("day").opens.reindex(window).where(paired)
                stats.append(dict(venue=venue,period=part,policy=col,calendar=len(window),paired=val.count(),
                    cash=val.sum(min_count=1),orders=orders.sum(),days2=(orders>=2).sum(),green_days=(val>0).sum(),
                    weeks=len(w),known_weeks=w.count(),week_median=w.dropna().median() if w.notna().any() else np.nan,
                    green_weeks=(w>0).sum(),lower=lo,upper=hi))
    pd.DataFrame(stats).to_csv(FOLDER/"source_feedback_scores.csv",index=False)
    print("source feedback checked",len(src),flush=True)


if __name__=="__main__":
    run()
