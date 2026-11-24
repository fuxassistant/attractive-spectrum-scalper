"""Keep the same 30-second confirmation rule and change only the historical risk source."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE.parent


def main():
    z=pd.read_parquet(HERE/"weekly.parquet")
    for family,name in [("mamba","mamba_core"),("lstm","base")]:
        p=pd.read_parquet(RUN/family/"predictions.parquet",columns=["variant","origin_id","p_break"])
        p=p[p.variant==name][["origin_id","p_break"]].rename(columns={"p_break":family})
        z=z.merge(p,on="origin_id",validate="one_to_one")
    assert len(z)==44200
    rows=[]
    for key in ["p_aux","mamba","lstm"]:
        parts=[]
        for j in range(1,44):
            cut=z[z.fold_id.between(max(0,j-4),j-1)].groupby("base")[key].median()
            g=z[(z.fold_id==j)&z.common].copy()
            g["wait"]=g[key].gt(g.base.map(cut))
            g["cash"]=np.where(g.wait,g.follow30,g.follow0)
            g["active"]=np.where(g.wait,g.entered30,g.entered0)
            k=g[g.follow30.notna()&g.follow0.notna()].copy()
            w=k.groupby(["date","base","session_bucket","side"]).wait.transform("mean")
            k["random"]=w*k.follow30+(1-w)*k.follow0
            parts.append(k)
        cohort=pd.concat(parts)
        for fold,g in [("all",cohort),*cohort.groupby("fold_id")]:
            rows.append(dict(source=key,fold=fold,known=len(g),wait=g.wait.sum(),traded=g.active.sum(),
                cash=g.cash.sum(),baseline=g.follow0.sum(),always_wait=g.follow30.sum(),
                matched_random=g.random.sum(),excess=(g.cash-g.random).sum()))
    pd.DataFrame(rows).to_csv(HERE/"neural_sources.csv",index=False)


if __name__=="__main__":main()
