"""Separate changed exits on matched orders from newly freed or occupied entry slots."""
import numpy as np
import pandas as pd
from .dataset import OUT,RES
from .evaluate import select_account


def components(v,choice,dates):
    def ledger(caps):
        copy=v.copy()
        for cap in (2,4,8):
            ok=caps==cap
            copy.loc[ok,"pnlX"]=copy.loc[ok,"pnl"+str(cap)]
            if "endX" not in copy:copy["endX"]=-1
            copy.loc[ok,"endX"]=copy.loc[ok,"end"+str(cap)]
        return select_account(copy,dates,"X")
    selected,ds=ledger(choice);fixed,df=ledger(np.full(len(v),8))
    paired=ds.cash.notna()&df.cash.notna()
    supported=ds.index[paired]
    a=selected[selected.day.isin(supported)].set_index("id").cash
    b=fixed[fixed.day.isin(supported)].set_index("id").cash
    both=a.index.intersection(b.index)
    changed=(a.loc[both]-b.loc[both])
    new=a.loc[a.index.difference(b.index)]
    omitted=b.loc[b.index.difference(a.index)]
    delta=a.sum()-b.sum()
    np.testing.assert_allclose(delta,changed.sum()+new.sum()-omitted.sum(),atol=1e-8)
    return dict(paired_days=paired.sum(),shared_orders=len(both),changed_shared=(changed.abs()>1e-8).sum(),
                changed_exit_net=changed.sum(),new_orders=len(new),new_net=new.sum(),foregone_orders=len(omitted),
                foregone_net=omitted.sum(),delta=delta)


def run():
    raw=pd.read_parquet(OUT/"paths.parquet")
    cal=pd.read_csv(RES/"session_poi_profile/sessions.csv")[["day","split"]]
    extra=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    calendar=pd.concat([cal,extra],ignore_index=True);rows=[]
    for mode in ["gru","geometry","balanced_gru","balanced_geometry"]:
        pred=pd.read_parquet(OUT/(mode+"_path_predictions.parquet"))
        f=pred.merge(raw,on=["id","n","day","signal","split"],validate="many_to_one")
        for (strategy,split),g in f.groupby(["strategy","split"]):
            for scope,v in [("first",g[g.n.eq(1)]),("all",g)]:
                cap=np.array([2,4,8])
                q=v[["q2","q4","q8"]].to_numpy()
                ok=q.max(1)>0
                for method,dec in [("cash",q),("per_risk",q/cap)]:
                    stats=components(v[ok],cap[dec[ok].argmax(1)],calendar[calendar.split.eq(split)].day)
                    rows.append(dict(mode=mode,strategy=strategy,scope=scope,split=split,method=method,**stats))
    pd.DataFrame(rows).to_csv(OUT/"path_exit_decomposition.csv",index=False)


if __name__=="__main__":run()
