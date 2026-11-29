"""On exactly the same proposed entries, compare risk choice to fixed-stop assignments."""
import numpy as np
import pandas as pd

from .dataset import OUT,RES
from .evaluate import summarize
from .paths_dataset import CAPS


def run():
    raw=pd.read_parquet(OUT/"paths.parquet")
    calendar=pd.read_csv(RES/"session_poi_profile/sessions.csv")[["day","split"]]
    extra=pd.read_parquet(RES/"sixhour_forward/inputs/origin_slots.parquet",columns=["day"]).drop_duplicates().assign(split="forward")
    calendar=pd.concat([calendar,extra],ignore_index=True)
    results=[];weekly=[];decomposition=[]
    for mode in ["geometry","balanced_geometry","gru","balanced_gru"]:
        pred=pd.read_parquet(OUT/(mode+"_path_predictions.parquet"))
        merged=pred.merge(raw,on=["id","day","signal","split","n"],validate="many_to_one")
        for (split,strategy),p in merged.groupby(["split","strategy"]):
            for scope,g in [("first",p[p.n.eq(1)]),("all",p)]:
                q=g[["q2","q4","q8"]].to_numpy()
                eligible=q.max(1)>0
                pack=g[eligible].copy()
                values=q[eligible];caps=np.array(CAPS)
                rules=dict(choice_cash=caps[values.argmax(1)],choice_per_risk=caps[(values/caps).argmax(1)])
                for cap in CAPS: rules["fixed_"+str(cap)]=np.full(len(pack),cap)
                for name,choice in rules.items():
                    v=pack.copy();v["pnlX"]=np.nan;v["endX"]=-1
                    for cap in CAPS:
                        use=choice==cap
                        v.loc[use,"pnlX"]=v.loc[use,"pnl"+str(cap)]
                        v.loc[use,"endX"]=v.loc[use,"end"+str(cap)]
                    stat,_,w=summarize(v,calendar.loc[calendar.split.eq(split),"day"],"X")
                    keys=dict(mode=mode,strategy=strategy,split=split,scope=scope,risk=name)
                    results.append(dict(**keys,**stat,chose2=(choice==2).sum(),chose4=(choice==4).sum(),chose8=(choice==8).sum()))
                    weekly.append(w.rename_axis("week").reset_index().assign(**keys))
                    if scope=="first":
                        for ret,c in v.groupby("path_class"):
                            decomposition.append(dict(**keys,path_class=ret,proposals=len(c),known_cash=c.pnlX.count(),
                                                      avg_cash=c.pnlX.mean(),per_candidate_sum=c.pnlX.sum(min_count=1)))
    pd.DataFrame(results).to_csv(OUT/"path_matched_risk.csv",index=False)
    pd.concat(weekly,ignore_index=True).to_csv(OUT/"path_matched_weekly.csv",index=False)
    pd.DataFrame(decomposition).to_csv(OUT/"path_matched_components.csv",index=False)


if __name__=="__main__":run()
