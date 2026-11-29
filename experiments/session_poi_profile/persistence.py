"""How long earlier session feedback transfers and what happens on repeated attacks."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .study import OUT,PHASES,MIN,book,design,ridge,week_interval,boundaries,CUT


def carry(f):
    rows=[]
    for (stage,day),g in f.groupby(["stage","day"]):
        clock=boundaries(day)
        for k,phase in enumerate(PHASES[1:],1):
            start=clock[k]
            complete=g[(g.fade_end>=0)&(g.push_end>=0)&(g.fade_end<start)&(g.push_end<start)]
            now=g[g.phase==phase]
            if len(now)==0: continue
            for memory,hist in [("previous_phase",complete[complete.ns>=clock[k-1]]),("day_so_far",complete)]:
                for window in (15,60,0):
                    group=now if not window else now[now.ns<start+window*MIN]
                    resolved=group[["fade","push"]].dropna()
                    if not len(resolved) or len(hist)<2: continue
                    advantage=(hist.fade-hist.push).mean()
                    rows.append(dict(day=day,stage=stage,phase=phase,split=g.split.iloc[0],memory=memory,
                        window=window,prior_n=len(hist),future_n=len(resolved),prior_edge=advantage,
                        later_edge=(resolved.fade-resolved.push).mean(),prior_fade=hist.fade.mean(),
                        later_fade=resolved.fade.mean(),later_push=resolved.push.mean()))
            # Yesterday through close is known before today's phases.
            if np.isfinite(now.yday_fade.iloc[0]) and np.isfinite(now.yday_push.iloc[0]):
                resolved=now[["fade","push"]].dropna()
                if len(resolved):
                    rows.append(dict(day=day,stage=stage,phase=phase,split=g.split.iloc[0],memory="previous_day",
                        window=0,prior_n=np.nan,future_n=len(resolved),prior_edge=now.yday_fade.iloc[0]-now.yday_push.iloc[0],
                        later_edge=(resolved.fade-resolved.push).mean(),prior_fade=now.yday_fade.iloc[0],
                        later_fade=resolved.fade.mean(),later_push=resolved.push.mean()))
    x=pd.DataFrame(rows)
    x.to_csv(OUT/"carry_observations.csv",index=False)
    out=[]
    for key,g in x.groupby(["stage","phase","memory","window","split"]):
        tr=x[(x.stage==key[0])&(x.phase==key[1])&(x.memory==key[2])&(x.window==key[3])&(x.split=="train")]
        if len(tr)<5: continue
        ref=tr.later_edge.mean()>0
        assign=(g.prior_edge>0)
        realized=g.later_edge>0
        ok=(assign==realized).astype(float); base=(realized==ref).astype(float)
        lo,hi,_=week_interval(pd.Series((ok-base).to_numpy(),index=g.day))
        out.append(dict(stage=key[0],phase=key[1],memory=key[2],window=key[3],split=key[4],n=len(g),
            corr=g.prior_edge.corr(g.later_edge,method="spearman"),accuracy=ok.mean(),base=base.mean(),
            diff_lo=lo,diff_hi=hi,after_bad_fade=g[g.prior_fade<0].later_fade.mean(),
            after_bad_push=g[g.prior_fade<0].later_push.mean()))
    pd.DataFrame(out).to_csv(OUT/"carry_scores.csv",index=False)


def own_loss(g,minutes,shift):
    """Feedback comes only from settled actual return trades in this account."""
    records=[]
    for day,part in g.groupby("day"):
        busy=-1; memory=[]
        for r in part.sort_values(["ns","id"]).itertuples():
            if r.ns<busy: continue
            recent=len(memory)>=2 and memory[-2][0]>=r.ns-minutes*MIN and memory[-1][0]<r.ns
            bad=recent and max(memory[-1][1],memory[-2][1])<0
            arm=shift if bad else "fade"
            if arm=="wait": continue
            cash=getattr(r,arm)
            end=getattr(r,arm+"_end")
            busy=end if np.isfinite(cash) else np.iinfo(np.int64).max
            if arm=="fade" and np.isfinite(cash):
                memory.append((end,cash))
            records.append(dict(day=day,pnl=cash,arm=arm))
    return pd.DataFrame(records)


def account_deltas(f,days):
    table=pd.read_csv(OUT/"daily.csv")
    comp=[]
    for (split,scope,stage),g in table.groupby(["split","scope","stage"]):
        cash=g.pivot(index="day",columns="policy",values="cash")
        for policy in ["push","loss2_wait","loss2_push","loss2_half","sessions","full"]+(
                    ["loss2_delay","loss2_add","loss2_wide","local"] if stage=="leave" else []):
            base="local" if policy in ("sessions","full") else ("loss2_wide" if policy=="loss2_add" else "fade")
            pair=cash[[base,policy]].dropna()
            delta=pair[policy]-pair[base]
            lo,hi,_=week_interval(delta)
            comp.append(dict(split=split,scope=scope,stage=stage,policy=policy,baseline=base,days=len(pair),
                policy_cash=pair[policy].sum(),base_cash=pair[base].sum(),delta=delta.sum(),delta_lo=lo,delta_hi=hi))
    pd.DataFrame(comp).to_csv(OUT/"paired_accounts.csv",index=False)
    rows=[]
    for (split,stage),g in f.groupby(["split","stage"]):
        dates=days.loc[days.split==split,"day"]
        bas=table[(table.split==split)&(table.stage==stage)&(table.scope=="all")&(table.policy=="fade")].set_index("day").cash
        for shift in ("wait","push"):
            led=own_loss(g,60,shift)
            daily=led.groupby("day").pnl.agg(["size","count","sum"]).reindex(dates,fill_value=0)
            net=daily["sum"].where(daily["size"]==daily["count"])
            delta=(net-bas).dropna()
            lo,hi,_=week_interval(delta)
            rows.append(dict(split=split,stage=stage,after_loss=shift,opens=len(led),pushes=led.arm.eq("push").sum(),
                complete_days=net.count(),known_day_sum=net.sum(),paired_days=len(delta),delta=delta.sum(),lo=lo,hi=hi))
    pd.DataFrame(rows).to_csv(OUT/"own_feedback.csv",index=False)


def paths(f):
    mag=pd.read_parquet(OUT/"magnitudes.parquet")
    f=f.merge(mag,on="id",validate="one_to_one")
    # A touch has a known mid outcome when the next confirmed departure of that visit exists.
    turns=f[f.stage=="leave"][["origin","n","side"]].rename(columns={"side":"next_side"})
    touch=f[f.stage=="touch"].merge(turns,on=["origin","n"],how="left",validate="one_to_one")
    touch["cross"]=touch.next_side.eq(touch.side).where(touch.next_side.notna()).astype(float)
    stats=[]
    for split,g in touch.groupby("split"):
        contraction=g.same_face&(g.previous_peak<g.older_peak-.25)
        expansion=g.same_face&(g.previous_peak>g.older_peak+.25)
        for category,mask in {"first":g.n==1,"second":g.n==2,"3-5":g.n.between(3,5),"6plus":g.n>=6,
             "contraction":contraction,"expansion":expansion}.items():
            part=g[mask]
            stats.append(dict(split=split,group=category,rows=len(part),known=part.cross.count(),
                pass_rate=part.cross.mean(),fade=part.fade.mean(),push=part.push.mean()))
    pd.DataFrame(stats).to_csv(OUT/"touch_geometry.csv",index=False)
    scores=[]; shape=[]
    for stage,g in f.groupby("stage"):
        g=g.reset_index(drop=True)
        for split,grp in g.groupby("split"):
            for key,part in grp.groupby(np.select([grp.loss2,grp.gain2],["two_losses","two_wins"],"other")):
                shape.append(dict(stage=stage,split=split,state=key,n=len(part),depth4=part.depth4.mean(),
                    mfe5=part.fade_room5.median(),mfe15=part.fade_room15.median(),fade_room_clock=part.fade_room0.median(),
                    push_room_clock=part.push_room0.median(),room_p90=part.room0.quantile(.9)))
        for col in ["room5","room15","room30","room60","room0","edge5","edge15","edge30","edge60","edge0"]+(
                   ["depth4"] if stage=="leave" else []):
            train=g.split.eq("train")&(g.deadline+100_000_000<CUT)
            models={name:ridge(design(g,name),g[col],train) for name in ("local","sessions","full")}
            prior=g.loc[train,col].mean()
            for split in ("cal","test"):
                valid=g.split.eq(split)&g[col].notna(); y=g.loc[valid,col].to_numpy()
                if len(y)<5: continue
                for name,p in models.items():
                    # Brier for binary depth; MAE for size, including follow-vs-fade room advantage.
                    pred=p[valid]
                    loss=lambda v:(y-v.clip(0,1))**2 if col=="depth4" else np.abs(y-v)
                    point=loss(pred)
                    local=loss(models["local"][valid])
                    line=local-point
                    daily=pd.Series(line,index=g.loc[valid,"day"]).groupby(level=0).mean()
                    lo,hi,_=week_interval(daily)
                    scores.append(dict(stage=stage,split=split,target=col,model=name,n=len(y),days=len(daily),
                        loss=point.mean(),constant=loss(np.repeat(prior,len(y))).mean(),corr=pd.Series(pred).corr(pd.Series(y),method="spearman"),
                        day_gain=daily.mean(),day_lo=lo,day_hi=hi))
    pd.DataFrame(scores).to_csv(OUT/"room_scores.csv",index=False)
    pd.DataFrame(shape).to_csv(OUT/"depth_feedback.csv",index=False)


if __name__=="__main__":
    with threadpool_limits(limits=2):
        frame=pd.read_parquet(OUT/"known_states.parquet")
        carry(frame)
        account_deltas(frame,pd.read_csv(OUT/"sessions.csv"))
        paths(frame)
