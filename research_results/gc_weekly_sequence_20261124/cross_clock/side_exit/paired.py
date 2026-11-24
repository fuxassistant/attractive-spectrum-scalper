"""Same-observation and same-turnover contrasts when inversion uses its own exit."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from evaluate_actions import get_data, assess


def main():
    d=get_data()
    t=d.signal_ns.to_numpy()
    end=np.maximum(np.where(d.exit_5.ge(0),d.exit_5,t+901_000_000_000),
                   np.where(d.exit_inv.ge(0),d.exit_inv,t+901_000_000_000))
    common=assess.admit(t,end,np.ones(len(d),dtype=np.int8))
    z=d.loc[common & d.follow_5.notna() & d.inverse.notna()].copy()
    assert len(z)==10427
    wscore=pd.read_csv(HERE/"ranking_weeks.csv")
    pairs=[];denoms=[]
    for arch in ["lstm","ssd"]:
        w=wscore[(wscore.arch==arch)&(wscore.target=="held_side_exit")&
                  (wscore.population=="both_teachers_opportunity")].pivot(index="week",columns="trained",values="auc")
        diff=w.own-w.original
        lo,hi=assess.evaluate.ci(diff)
        pairs.append(dict(arch=arch,metric="side_auc_own_minus_original",n=len(diff),delta=diff.mean(),lo=lo/len(diff),hi=hi/len(diff)))
        outputs=[]
        for mode,path in [("original",HERE.parent/"models"/f"{arch}_5"/"predictions.parquet"),("own",HERE/"models"/arch/"predictions.parquet")]:
            p=pd.read_parquet(path,columns=["origin_id","p_follow","ev_follow","ev_invert"]).set_index("origin_id").loc[z.origin_id]
            for rule,act in [("side50",np.where(p.p_follow>=.5,1,-1)),("side55",np.select([p.p_follow>=.55,p.p_follow<=.45],[1,-1],0)),
                             ("cash",np.where(np.maximum(p.ev_follow,p.ev_invert)>0,np.where(p.ev_follow>=p.ev_invert,1,-1),0))]:
                sub=z.assign(is_f=(act==1).astype(float),is_i=(act==-1).astype(float),
                             cash=np.select([act==1,act==-1],[z.follow_5,z.inverse]))
                groups=sub.groupby(["fold_id","scale","confirmation","side","session_bucket"])
                null=groups.is_f.transform("mean")*sub.follow_5+groups.is_i.transform("mean")*sub.inverse
                gross_diff=(sub.cash-null).groupby(sub.fold_id).sum().reindex(range(44),fill_value=0.)
                lo,hi=assess.evaluate.ci(gross_diff)
                denoms.append(dict(arch=arch,trained=mode,rule=rule,n_common_known=len(z),active=np.count_nonzero(act),
                            observed=sub.cash.sum(),same_week_actions=null.sum(),delta=gross_diff.sum(),lo=lo,hi=hi))
                outputs.append(sub.groupby("fold_id").cash.sum().rename((mode,rule)))
        full=pd.concat(outputs,axis=1).reindex(range(44),fill_value=0.)
        for rule in ["side50","side55","cash"]:
            diff=full["own",rule]-full["original",rule]
            lo,hi=assess.evaluate.ci(diff)
            pairs.append(dict(arch=arch,metric=rule+"_same_known_dollars",n=len(diff),delta=diff.sum(),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(HERE/"paired.csv",index=False)
    pd.DataFrame(denoms).to_csv(HERE/"activity_control.csv",index=False)
    print(pd.DataFrame(pairs).round(4).to_string(index=False))


if __name__=="__main__":
    main()
