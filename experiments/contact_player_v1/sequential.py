"""Three decision clocks at a wall, with fitted continuation values and daily forward cross-fitting."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from . import tape,learn
from experiments.landmark_rules_v1 import context,engine

OUT=tape.OUT
DELAYS=(0,3,9)
READ=["width","inward_location","entry_room","room_net_ref","exit_quote_stop_distance","spread","side",
      "inward_flow","support_balance","inward_book_imbalance","inward_displacement_15s",
      "vwap_exact_60s_z","vwap_exact_300s_z","vwap_exact_900s_center_change_5s_ticks",
      "vwap_exact_60s_volume_rate","fft_mid_change_32s_entropy"]
COLS=["s_"+k for k in READ]+["move","peak","adverse","room_change","flow_change","support_change","delay"]
ARMS=("center","far")


def grid(data):
    rows=[]
    for path in tape.day_paths():
        part=data[data.date==path.name]
        if part.empty:continue
        d=context.load_day(path.resolve())
        for r in part.itertuples():
            i=d["t_ns"].searchsorted(r.anchor_ns-engine.SECOND)
            q=tape.quote_window(d,i)
            mid,good=q[2:]
            lo,hi=r.B,r.C
            j=r.touch_offset
            side=r.side
            status="live"
            for k in range(10):
                t=j+k
                if status=="live":
                    if not good[t]:
                        status="gap"
                    elif k:
                        pos=(mid[t]-lo)/(hi-lo) if side==1 else (hi-mid[t])/(hi-lo)
                        if pos<=-.12 or pos>=.46:
                            status="ended"
                if k not in DELAYS:continue
                row=dict(anchor_ns=r.anchor_ns,date=path.name,delay=k,status=status)
                if status=="live":
                    snap=tape.snapshot("s",d,i+t,q,t,lo,hi,side,r.b_id,r.c_id)
                    row.update({n:snap[n] for n in COLS if n.startswith("s_")})
                    trajectory=side*(mid[j:t+1]-mid[j])/(hi-lo)
                    row.update(move=trajectory[-1],peak=trajectory.max(),adverse=-trajectory.min(),
                               room_change=snap["s_room_net_ref"]-r.touch_room_net_ref,
                               flow_change=snap["s_inward_flow"]-r.touch_inward_flow,
                               support_change=snap["s_support_balance"]-r.touch_support_balance)
                    for name,target in zip(ARMS,(.50,.78)):
                        legs,unresolved=engine.simulate(*q,lo,hi,.22,False,target,.12,120,False,False,t,side)
                        row[name]=np.nan if unresolved else legs[0,8]
                    if k==0:
                        assert np.isclose(row["center"],r.now_net,equal_nan=True)
                rows.append(row)
    return pd.DataFrame(rows)


def choose(frame,models):
    # Fixed precedence END (0), entry to centre (1), farther target (2), then WAIT (3).
    scores=np.zeros((len(frame),len(models)+1))
    for j,m in enumerate(models,1):
        scores[:,j]=learn.predict(m,frame)
    return scores.argmax(1)


def value(frame,actions,cont,bonus):
    y=np.column_stack([np.zeros(len(frame)),frame.center+bonus,frame.far+bonus,cont])
    result=y[np.arange(len(frame)),actions]
    result[frame.status=="gap"]=np.nan
    result[frame.status=="ended"]=0
    return result


def fit_one(tables,dates,bonus):
    # Predicted actions generate out-of-fold realized labels for the preceding stage.
    n=len(tables[0])
    nxt=np.zeros(n)
    all_models={}
    fit=dates.between("2026-08-01","2026-08-25").to_numpy()
    folds=[np.array(days) for days in np.array_split(np.unique(dates[fit]),5)]
    counts=[]
    for stage in reversed(range(len(DELAYS))):
        f=tables[stage]
        live=f.status.eq("live").to_numpy()
        targets=[f[k].to_numpy()+bonus for k in ARMS]
        if stage<2:targets.append(nxt)
        def heads(mask):
            return [learn.fit_head(f[mask],COLS,y[mask],953+stage*7+k) for k,y in enumerate(targets)]
        all_models[stage]=heads(fit & live)
        estimates=np.full(n,np.nan)
        for blocknum,block in enumerate(folds):
            if blocknum==0:continue
            prev=fit & live & (dates<block[0]).to_numpy()
            if any(np.isfinite(y[prev]).sum()<12 for y in targets):continue
            test=dates.isin(block).to_numpy()
            picks=choose(f[test],heads(prev))
            estimates[test]=value(f[test],picks,nxt[test],bonus)
        # Observed cancellations need no future policy model; missing remains unknown.
        estimates[f.status.eq("ended")]=0.
        counts.append(dict(stage=stage,heads=[h["n"] for h in all_models[stage]]))
        nxt=estimates
    return all_models,counts


def score(tables,models):
    n=len(tables[0])
    active=np.ones(n,bool)
    cash=np.zeros(n)
    action=np.full(n,"end",dtype=object)
    delay=np.zeros(n,int)
    for stage,f in enumerate(tables):
        gap=active & f.status.eq("gap").to_numpy()
        cash[gap]=np.nan
        action[gap]="wait_gap"
        active &= f.status.eq("live").to_numpy()
        a=choose(f,models[stage])
        for j,name in enumerate(ARMS,1):
            take=active & (a==j)
            cash[take]=f[name].to_numpy()[take]
            action[take]=name
            delay[take]=DELAYS[stage]
        active &= a==3
    assert not active.any()
    return cash,action,delay


def run():
    contact=pd.read_parquet(OUT/"opportunities.parquet")
    panel=grid(contact)
    tables=[panel[panel.delay.eq(s)].sort_values("anchor_ns").reset_index(drop=True) for s in DELAYS]
    assert all(np.array_equal(tables[0].anchor_ns,f.anchor_ns) for f in tables[1:])
    dates=tables[0].date
    rows=[]
    books=[]
    for name,bonus in [("strict",0.),("explore",.60)]:
        models,counts=fit_one(tables,dates,bonus)
        joblib.dump(dict(models=models,counts=counts,columns=COLS,bonus=bonus),OUT/f"sequential_{name}.joblib")
        cash,action,delay=score(tables,models)
        book=tables[0][["anchor_ns","date"]].assign(action=action,delay=delay,cash=cash,policy=name)
        books.append(book)
        for period,mask in [("cal",dates=="2026-08-26"),("aug",dates.isin(learn.TEST)),("later",dates>"2026-08-28"),("feb",dates<"2026-03")]:
            part=book[mask]
            sent=part.action.isin(ARMS)
            known=sent & part.cash.notna()
            coincident=known & tables[0].loc[part.index,"center"].notna()
            rows.append(dict(period=period,mode=name,n=len(part),submitted=sent.sum(),unknown=part.cash.isna().sum(),
                             known_net=part.cash.sum(),center=(part.action=="center").sum(),far=(part.action=="far").sum(),
                             entered_later=(sent & (part.delay>0)).sum(),
                             paired_vs_now_on_orders=(part[coincident].cash-tables[0].loc[part[coincident].index,"center"]).sum()))
    pd.concat(books).to_parquet(OUT/"sequential_book.parquet",index=False)
    pd.DataFrame(rows).to_csv(OUT/"sequential.csv",index=False)
if __name__=="__main__":run()
