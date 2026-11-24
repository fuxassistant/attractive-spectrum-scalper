"""Report conditional exit-control performance by predeclared visible state and calendar support."""
import numpy as np
import pandas as pd


EXTRA=["risk","width","iterations","live_age","width_change","center_shift","outside","live_adverse_r","live_net_r","target_left_r"]


def state_bands(meta):
    g=meta.reset_index(drop=True)
    def cut(col,bins,labels):
        return pd.cut(g[col],bins=bins,labels=labels,right=False).astype("string").fillna("unknown")
    hour=(g.gate_ns//10**9%86400)//3600
    return {
        "side":g.side.map({1:"long",-1:"short"}),"scale":g.scale_s.astype(str),"target":g.target_frac.astype(str),
        "gate_age_s":cut("live_age",[-np.inf,5,15,45,120,np.inf],["<5","5..15","15..45","45..120","120+"]),
        "iterations":cut("iterations",[-np.inf,1,2,3,np.inf],["0","1","2","3+"]),
        "frozen_r_usd":cut("risk",[-np.inf,1,2,4,np.inf],["<1","1..2","2..4","4+"]),
        "range_width_change":cut("width_change",[-np.inf,-.20,.20,np.inf],["contracted","stable","expanded"]),
        "side_signed_center_shift":cut("center_shift",[-np.inf,-.20,.20,np.inf],["against","stable","toward"]),
        "prior_adverse_r":cut("live_adverse_r",[-np.inf,.25,.75,1.5,np.inf],["<.25",".25...75",".75..1.5","1.5+"]),
        "left_to_target_r":cut("target_left_r",[-np.inf,.25,.75,1.5,np.inf],["<.25",".25...75",".75..1.5","1.5+"]),
        "utc_2h":((hour//2)*2).astype(str),
    }


def summarize(meta,raw,dec,roles):
    ids=np.arange(len(meta))
    baseline=raw[:,0]
    rows=[]
    states=state_bands(meta)
    for role in roles:
        arm=dec["arm_"+role].to_numpy()
        chosen=raw[ids,arm]
        paired=np.isfinite(chosen).all(1)&np.isfinite(baseline).all(1)
        d=chosen-baseline
        g=pd.DataFrame(dict(date=meta.date.to_numpy(),pair=paired,active=arm!=0,delta=d[:,0],mae=d[:,1],giveback=d[:,2],hold=d[:,3],
            helps=(d[:,0]>1e-5)&paired,hurts=(d[:,0]<-1e-5)&paired))
        for field,band in states.items():
            g["band"]=band.to_numpy()
            z=g.groupby("band",dropna=False).agg(n=("date","size"),sessions=("date","nunique"),known_pairs=("pair","sum"),
                protected=("active","sum"),helps=("helps","sum"),hurts=("hurts","sum"),delta_sum=("delta","sum"),
                mean_delta=("delta","mean"),mean_mae_delta=("mae","mean"),mean_giveback_delta=("giveback","mean"),mean_hold_delta=("hold","mean"))
            for band,item in z.iterrows():
                rows.append(dict(role=role,feature=field,band=band,**item.to_dict()))
    return pd.DataFrame(rows)
