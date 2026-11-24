"""Diagnostic ordering of a physical first material passage, mechanical break, and fill."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent.parent
MIN=60_000_000_000


def main():
    m=pd.read_parquet(HERE/"meta.parquet")
    paths=pd.read_parquet(ARCHIVE/"gc_break_risk_20261124/data/paths.parquet",
        columns=["origin_id","flip_ns","first_15","maturity_15_ns","complete_15","first_up4_15_ns","first_dn4_15_ns"])
    d=m.merge(paths,on=["origin_id","maturity_15_ns"],validate="one_to_one")
    pack=np.load(HERE/"arrays.npz")
    assert np.array_equal(d.origin_id,pack["origin_id"])
    d["y_break"]=pack["y_break"];d["p_break"]=pack["p_break"];d["dir"]=pack["y_dir"][:,1]
    d=d[d.fold_id.ge(0)].copy()
    hit=d.first_15.isin(["up","down"])
    br=d.y_break.eq(1)
    watch=d.entry_ns+15*MIN
    assert ((d.loc[br,"flip_ns"]<=watch[br])&(d.loc[br,"flip_ns"]>0)).all()
    assert (~hit|d.maturity_15_ns.gt(0)).all()
    d["outcome"]=np.select([
        d.y_break.isna()|d.first_15.eq("unknown"),hit & br & d.maturity_15_ns.lt(d.flip_ns),
        hit & br & d.maturity_15_ns.eq(d.flip_ns),hit & br & d.maturity_15_ns.gt(d.flip_ns),
        hit & ~br,~hit & br],
        ["unknown","barrier_before_flip","same_publication","flip_before_barrier",
         "barrier_but_timer","flip_but_no_barrier"],default="timer_no_barrier")
    d["prefill_flip"]=br & d.flip_ns.le(d.entry_ns)
    d["dt_to_flip_s"]=(d.flip_ns-d.entry_ns).where(br)/1e9
    d["dt_to_barrier_s"]=(d.maturity_15_ns-d.entry_ns).where(hit)/1e9
    d["lead_s"]=(d.flip_ns-d.maturity_15_ns).where(hit & br)/1e9
    d["positive_cash"]=d.follow.gt(0).where(d.follow.notna()).astype(float)
    rows=[]
    for scope,s in [("all",d),*[(str(k),g) for k,g in d.groupby("scale")],*[(str(k),g) for k,g in d.groupby(["scale","family"])]]:
        for reason,g in [("all",s),*s.groupby("outcome")]:
            matched=g.dropna(subset=["dir","y_break"])
            rows.append(dict(scope=scope,order=reason,n=len(g),known_first_side=len(g.dir.dropna()),
                follow_first=g.dir.mean(),known_cash=g.follow.notna().sum(),mean_cash=g.follow.mean(),
                win=g.positive_cash.mean(),p=g.p_break.mean(),rate_break=g.y_break.mean(),prefill=g.prefill_flip.sum(),
                median_first_barrier_s=g.dt_to_barrier_s.median(skipna=True) if g.dt_to_barrier_s.notna().any() else np.nan,
                median_flip_s=g.dt_to_flip_s.median(skipna=True) if g.dt_to_flip_s.notna().any() else np.nan,
                median_flip_minus_hit_s=g.lead_s.median(skipna=True) if g.lead_s.notna().any() else np.nan,
                oracle_low_break_auc=roc_auc_score(matched.dir,1-matched.y_break) if matched.dir.nunique()==2 else np.nan))
    out=pd.DataFrame(rows)
    out.to_csv(HERE/"event_order.csv",index=False)
    print(out[out.scope.isin(["2.0","5.0","all"])][["scope","order","n","follow_first","mean_cash","prefill","median_flip_minus_hit_s","oracle_low_break_auc"]].round(3).to_string(index=False))


if __name__=="__main__": main()
