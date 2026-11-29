"""Check outcome-publication event streams and quantify support of the feedback layer."""
import json
import numpy as np
import pandas as pd
from .dataset import OUT
from .feedback_dataset import AGG,COUNTS,REWARDS,TIERS,TOKEN_GEOM,augment_centers,encode,prepare_publications


def run():
    f=augment_centers(pd.read_parquet(OUT/"paths.parquet"))
    h=prepare_publications(f)
    obj=np.load(OUT/"feedback_stream.npz")
    tokens=obj["tokens"];summary=obj["summary"];count=obj["count"];last=obj["published"]
    prior=None;checked=0;connected=0
    for day,g in f.groupby("day",sort=False):
        symbol=g.symbol.iat[0]
        days=[day]
        if prior and prior[1]==symbol and (pd.Timestamp(day)-pd.Timestamp(prior[0])).days<=4:
            days.append(prior[0]);connected+=1
        eligible=h[h.day.isin(days)].sort_values(["published","id"],kind="stable")
        pubs=eligible.published.to_numpy()
        signals=np.sort(eligible[eligible.day.eq(day)].signal.to_numpy())
        releases_today=np.sort(eligible[eligible.day.eq(day)].published.to_numpy())
        rng=np.random.default_rng(int(day.replace("-","")))
        sample=set(rng.choice(g.index,min(2,len(g)),replace=False))
        for r in g.itertuples():
            end=int(pubs.searchsorted(r.signal,"left"))
            n=min(12,end)
            assert n==count[r.Index]
            assert last[r.Index]==(int(pubs[end-1]) if end else -1)
            pending=signals.searchsorted(r.signal,"left")-releases_today.searchsorted(r.signal,"left")
            np.testing.assert_allclose(np.expm1(summary[r.Index,0]),pending,atol=1e-5)
            if n:
                delivered=eligible.iloc[end-n:end]
                np.testing.assert_allclose(tokens[r.Index,-n:,len(TOKEN_GEOM):],delivered[REWARDS].to_numpy(),equal_nan=True,atol=1e-5)
            if r.Index in sample:
                poisoned=eligible.copy()
                for c in REWARDS:poisoned.loc[poisoned.published>=r.signal,c]=9e8
                a,b,n_,_=encode(poisoned,r)
                np.testing.assert_allclose(a,summary[r.Index],equal_nan=True)
                np.testing.assert_allclose(b,tokens[r.Index],equal_nan=True)
                assert n_==n;checked+=1
        prior=(day,symbol)
    rows=[]
    for i,scope in enumerate(TIERS):
        j=len(COUNTS)+i*(len(AGG)+1)
        n=np.rint(np.expm1(summary[:,j]))
        avg=summary[:,j+1+AGG.index("pnl4")]
        group=np.select([n<2,avg>0,avg<0],["fewer_than_two","positive","negative"],"flat_or_unknown")
        temp=f.assign(memory_cell=group)
        for (split,first,cell),g in temp.groupby(["split",temp.n.eq(1),"memory_cell"]):
            rows.append(dict(tier=scope,split=split,first=first,state=cell,n=len(g),known_ret=g.ret.count(),return_rate=g.ret.mean(),
                             mean_pnl4=g.pnl4.mean(),mean_pnl8=g.pnl8.mean(),mean_uncapped=g.pnl_inf.mean()))
    pd.DataFrame(rows).to_csv(OUT/"feedback_nearest_history.csv",index=False)
    result=dict(rows=len(f),exact_event_stream_rows=len(f),poisoned_unreleased_inputs=checked,joined_prior_days=connected,
                max_tokens=int(count.max()),none=int((count==0).sum()),median=float(np.median(count)),
                timing="Strictly earlier release, with unresolved arrivals counted separately")
    (OUT/"feedback_verification.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result,flush=True)


if __name__=="__main__":run()
