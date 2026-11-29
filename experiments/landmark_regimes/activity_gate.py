"""Hold direction and trade management fixed; rank proposals only by movement probability."""
import numpy as np
import pandas as pd
from experiments.brick_risk_player.evaluate import walk,summary
from experiments.small_take_player.context import main_hours
from .native import OUT
from .policy import KEY,joined


def main():
    f=pd.read_parquet(OUT/"forecasts.parquet").merge(joined()[KEY+["cash","end_ns","low","high","dd","activity8"]],
                                                     on=KEY,validate="one_to_one")
    f=f[f.eligible]
    left=f[f.relative==1];known=left[left.part=="july"]
    models=["time_only","market_only","state","clock","combo_memory","shift25"]
    cuts={n:float(known["a_"+n].quantile(.75)) for n in models}
    days=[];trades=[]
    for day,g in f[~f.part.isin(["fit","july"])].groupby("day",sort=False):
        sides=[g[g.relative.eq(j)].reset_index(drop=True) for j in (1,-1)]
        p=sides[0];end=np.column_stack([x.end_ns for x in sides]);cash=np.column_stack([x.cash for x in sides])
        for name in models:
            allow=p["a_"+name].gt(cuts[name])
            request=np.where(allow,p.best_state.eq(-1).astype(int),-1)
            picked,net,unknown=walk(p.signal_ns.to_numpy(),request,end,cash,main_hours(day)[1])
            days.append(dict(day=day,part=p.part.iat[0],model=name,cut=cuts[name],requests=allow.sum(),
                        resolved_activity=p.loc[allow,"activity8"].count(),hit=p.loc[allow,"activity8"].sum(),
                        n=picked.sum(),unknown=unknown,net=net))
            for j in np.flatnonzero(picked):
                r=sides[request[j]].iloc[j]
                trades.append(dict(day=day,part=r.part,model=name,cash=r.cash,low=r.low,high=r.high,dd=r.dd))
    d=pd.DataFrame(days);t=pd.DataFrame(trades)
    out=[]
    for part,v in [*d.groupby("part"),("test",d)]:
        for name,g in v.groupby("model"):
            fills=t[t.model.eq(name)&t.day.isin(g.day)]
            full=g[g.unknown.eq(0)]
            out.append(dict(part=part,model=name,cut=cuts[name],requests=g.requests.sum(),big8=g.hit.sum()/g.resolved_activity.sum(),
                            days=len(g),full_days=len(full),full_net=full.net.sum(),**summary(fills)))
    d.to_csv(OUT/"activity_gate_daily.csv",index=False)
    pd.DataFrame(out).to_csv(OUT/"activity_gate.csv",index=False)


if __name__=="__main__":main()
