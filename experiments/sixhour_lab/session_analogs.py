"""A day-specific playbook selected from historically similar completed sessions."""
import json
import numpy as np
import pandas as pd
from .weekly import OUT,scores
from .day_budget import universe
from .profiles import scan
from experiments.brick_risk_player.build import tape
from experiments.session_poi_profile.build import PHASES,boundaries,segment_shape
from experiments.poi_reversal_cost.build import OUT as OLD
from experiments.poi_reversal_cost.report import account
from experiments.landmark_level_routes.paths import NS,LAT


def inputs():
    hist=pd.read_parquet(OUT/"profile_routes.parquet")
    src=OUT.parent/"sixhour_forward"
    later=json.loads((src/"inputs/contract_census.json").read_text())
    sep=OUT/"session_sep_profiles.parquet"
    phases=OUT/"session_sep_shapes.csv"
    if not (sep.exists() and phases.exists()):
        blocks=[];rows=[]
        for r in later:
            day=r["date"]
            blocks.extend(scan(day,r["symbol"],int(r["selection_available_ns"]),src/"inputs/prints"/(day+".parquet")))
            data=tape(day)
            mid=(data[2]+data[3])/20.
            refs=boundaries(day)
            state=dict(day=day,symbol=r["symbol"],split="sep")
            for phase,a,b in zip(PHASES,refs[:-1],refs[1:]):
                for name,val in zip(("move","range","eff"),segment_shape(data,mid,a,b-1)):
                    state[phase+"_"+name]=val
            rows.append(state)
        pd.DataFrame(blocks).to_parquet(sep,index=False)
        pd.DataFrame(rows).to_csv(phases,index=False)
    # The Dwell/volume comparison and all its controls use the common print-supported organiser.
    profiles=pd.concat([hist,pd.read_parquet(sep)],ignore_index=True)
    shapes=pd.concat([pd.read_csv(OUT.parent/"session_poi_profile/sessions.csv"),pd.read_csv(phases)],ignore_index=True).sort_values("day")
    pts,dates=universe()
    c=pd.read_parquet(OLD/"contact_orders.parquet").query("radius==4")
    # A positive gap selects a trailing exit. Zero identifies the literal contact.
    later=pd.read_parquet(src/"outcomes/orders.parquet").query("bank=='clock' and gap==0")
    allorders=pd.concat([c[["id","cap","pnl","end"]],later[["id","cap","pnl","end"]]])
    offers={}
    for cap,tag in ((4.,"return_cap4"),(np.inf,"return_clock")):
        cash=allorders[allorders.cap.eq(cap)][["id","pnl","end"]]
        g=pts.merge(cash,on="id",validate="one_to_one")
        if len(g)!=len(pts):raise ValueError(f"missing contact rows for {tag}: {len(g)} vs {len(pts)}")
        offers[tag]=g.rename(columns={"deadline_ns":"deadline"})[["day","id","signal","deadline","pnl","end"]]
    for bank in ("dwell","volume"):
        s=profiles[profiles.bank==bank]
        for arm in ("back4","away4"):
            offers[bank+"_"+arm]=s[["day","id","signal","deadline",arm,arm+"_end"]].rename(columns={arm:"pnl",arm+"_end":"end"})
    return offers,shapes,dates


def phases_table(offers,shapes,dates):
    money=[]; current=shapes.set_index("day")
    grouped={mode:dict(tuple(f.groupby("day"))) for mode,f in offers.items()}
    for i,day in enumerate(dates):
        refs=boundaries(day)
        for phase in (1,2,3):
            start=int(refs[phase])+NS;end=int(refs[phase+1])+NS
            row=dict(day=day,phase=PHASES[phase],signal=start,deadline=end,WAIT=0.,WAIT_n=0)
            for mode,pieces in grouped.items():
                g=pieces.get(day)
                if g is None:
                    row[mode]=0.;row[mode+"_n"]=0;continue
                # Include only signals whose published terminal boundary matures before
                # the next phase decision, preventing overlap or premature feedback.
                s=g[(g.signal>=start)&(g.signal<end)&(g.deadline+LAT<end)]
                led=account(s)
                row[mode]=led.pnl.sum(min_count=len(led)) if len(led) else 0.
                row[mode+"_n"]=len(led)
            for j,p in enumerate(PHASES):
                for v in ("move","range","eff"):
                    name=p+"_"+v
                    row[name]=current.loc[day,name] if j<phase else np.nan
            prev=dates[i-1] if i else None
            fresh=prev and pd.Timestamp(day)-pd.Timestamp(prev)<=pd.Timedelta(days=4)
            for p in ("Asia","London","Overlap","NY"):
                row["prev_"+p+"_eff"]=current.loc[prev,p+"_eff"] if fresh else np.nan
            row["future_range"]=current.loc[day,PHASES[phase]+"_range"]
            row["future_move"]=current.loc[day,PHASES[phase]+"_move"]
            money.append(row)
    frame=pd.DataFrame(money)
    for mode in offers:
        by=frame.groupby("day")[mode]
        count=by.cumcount()
        prev=by.transform(lambda x:x.shift().expanding().mean())
        frame["today_"+mode]=prev.where(count>0)
    return frame


def play(frame,modes):
    dates=pd.to_datetime(frame.day)
    outcome=frame[modes].to_numpy(float)
    norders=frame[[m+"_n" for m in modes]].to_numpy(int)
    fields=[v for v in frame if v.endswith(("_eff","_range")) and not v.startswith("future")]
    fields+=["today_"+m for m in modes if m!="WAIT"]
    x=frame[fields].to_numpy(float)
    for j,key in enumerate(fields):
        if key.endswith("_range"):x[:,j]=np.log1p(x[:,j])
    snapshots=[]
    # No current or same-day future outcome participates in selecting an analogue.
    for clock in ("frozen","weekly","daily"):
        for kind in ("global","analog","analog_cash"):
            for obj in ("mean","median"):
                rows=[]
                for ii in range(len(frame)):
                    d=dates.iloc[ii]
                    if d<pd.Timestamp("2026-04-01"):continue
                    cutoff=(pd.Timestamp("2026-04-01") if clock=="frozen" else
                        d.to_period("W-SUN").start_time if clock=="weekly" else d)
                    eligible=(dates<cutoff)&frame.phase.eq(frame.phase.iloc[ii])
                    if clock!="frozen": eligible&=dates>=cutoff-pd.Timedelta(days=84)
                    avail=np.flatnonzero(eligible)
                    if len(avail)<10:continue
                    use=avail
                    if kind!="global":
                        chosen=np.array([not k.startswith("today_") or kind=="analog_cash" for k in fields])
                        good=chosen&np.isfinite(x[ii])&(np.isfinite(x[avail]).sum(axis=0)>=8)
                        if good.any():
                            a=x[avail][:,good]
                            scale=np.maximum(.15,np.nanquantile(a,.75,axis=0)-np.nanquantile(a,.25,axis=0))
                            diff=np.abs(a-x[ii,good])/scale
                            dist=np.where(np.isfinite(diff),np.minimum(diff,4),1.5).mean(axis=1)
                            use=avail[np.argsort(dist,kind="stable")[:15]]
                    yy=outcome[use]
                    score=np.nanmean(yy,axis=0) if obj=="mean" else np.nanmedian(yy,axis=0)
                    score[np.isfinite(yy).sum(axis=0)<8]=-np.inf
                    # WAIT is first and wins an exact tie, including all-zero historical payouts.
                    ix=int(np.argmax(score))
                    rows.append(dict(i=ii,day=frame.day.iloc[ii],phase=frame.phase.iloc[ii],
                        mode=modes[ix],net=outcome[ii,ix],orders=norders[ii,ix],support=len(use),
                        newest=frame.day.iloc[use].max(),cutoff=str(cutoff.date()),
                        range_prediction=frame.future_range.iloc[use].median(),
                        move_prediction=frame.future_move.iloc[use].median()))
                snapshots.append(pd.DataFrame(rows).assign(clock=clock,kind=kind,objective=obj))
    return pd.concat(snapshots,ignore_index=True)


def run():
    offers,shapes,dates=inputs()
    frame=phases_table(offers,shapes,dates)
    frame.to_parquet(OUT/"phase_playbooks.parquet",index=False)
    modes=["WAIT",*offers]
    pred=play(frame,modes)
    pred.to_parquet(OUT/"phase_analog_choices.parquet",index=False)
    assert (pred.newest<pred.cutoff).all()
    results=[];levels=[];series=[]
    evaluated=[(clock,kind,obj,g) for (clock,kind,obj),g in pred.groupby(["clock","kind","objective"])]
    for m in modes:
        g=frame[frame.day>="2026-04-01"].assign(net=lambda x:x[m],orders=lambda x:x[m+"_n"],mode=m)
        evaluated.append(("constant",m,"none",g))
    for clock,kind,obj,g in evaluated:
        g=g.copy()
        # The shadow experiments are independent by phase. The live account stays
        # blocked for the rest of the day once a selected exit is unobserved.
        locked=g.net.isna().groupby(g.day).transform(lambda v:v.shift(fill_value=False).cummax())
        g.loc[locked,["orders","net"]]=0
        for label,a,b in (("cal","2026-04-01","2026-05-31"),("test","2026-06-01","2026-09-01"),("sep","2026-09-02","2026-09-25")):
            part=g[g.day.between(a,b)]
            sums=part.groupby("day").net
            net=sums.sum().where(sums.count()==sums.size());orders=part.groupby("day").orders.sum()
            net.index=pd.to_datetime(net.index);orders.index=pd.to_datetime(orders.index)
            base=dict(clock=clock,kind=kind,objective=obj,split=label)
            results.append(dict(**base,**scores(net,orders)))
            series.append(pd.DataFrame(dict(net=net,orders=orders)).rename_axis("day").reset_index().assign(**base))
            if "range_prediction" in part:
                for phase,h in part.groupby("phase"):
                    y=frame.loc[h.i]
                    for field in ("range","move"):
                        obs=y["future_"+field].to_numpy();est=h[field+"_prediction"].to_numpy()
                        ok=np.isfinite(obs)&np.isfinite(est)
                        levels.append(dict(**base,phase=phase,target=field,n=ok.sum(),
                            mae=np.mean(abs(obs[ok]-est[ok])) if ok.any() else np.nan,
                            side_accuracy=np.mean(np.sign(obs[ok])==np.sign(est[ok])) if ok.any() and field=="move" else np.nan))
    pd.DataFrame(results).to_csv(OUT/"phase_analog_scores.csv",index=False)
    pd.DataFrame(levels).to_csv(OUT/"phase_analog_forecast.csv",index=False)
    pd.concat(series).to_parquet(OUT/"phase_analog_days.parquet",index=False)


if __name__=="__main__":run()
