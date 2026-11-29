"""Measure the first-side hit rate required by observed profitable and losing fills."""
import numpy as np
import pandas as pd

from .dataset import OUT
from .direct_week import source


def decomposition(g,cash,correct,wrong):
    payout=g[cash]
    good=payout[correct].dropna();loss=payout[wrong].dropna();expired=payout[g.status.eq(0)].dropna()
    n=len(good)+len(loss);obs=n+len(expired)
    gain=good.mean();damage=loss.mean()
    required=-damage/(gain-damage) if gain>damage else np.nan
    timeout_adjusted=-(damage+expired.sum()/n)/(gain-damage) if n and gain>damage else np.nan
    if n:
        net=good.sum()+loss.sum()+expired.sum()
        np.testing.assert_allclose(net,payout.sum(),atol=1e-6)
    return dict(known=obs,good=len(good),wrong=len(loss),expired=len(expired),
                mean_if_correct=gain,mean_if_wrong=damage,mean_if_expired=expired.mean(),
                true_resolved_rate=len(good)/n if n else np.nan,break_even_on_resolved=required,
                break_even_with_observed_timeout=timeout_adjusted,net_per_trade=payout.mean())


def run():
    f,_=source()
    p=pd.read_parquet(OUT/"touch_races.parquet").merge(f[["id","split"]],on="id",validate="many_to_one")
    r=[]
    for (split,anchor,rad),g in p.groupby(["split","anchor","radius"]):
        for kind,pos,wrong in [("continuation",1,2),("recoil",2,1)]:
            r.append(dict(split=split,anchor=anchor,radius=rad,action=kind,
                          **decomposition(g,kind,g.status.eq(pos),g.status.eq(wrong))))
    pd.DataFrame(r).to_csv(OUT/"touch_break_even.csv",index=False)


if __name__=="__main__":run()
