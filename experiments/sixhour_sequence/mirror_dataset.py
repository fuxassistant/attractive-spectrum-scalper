"""Equal-distance targets on the same signal and released shadow ledgers for both sides."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import pandas as pd
from .dataset import OUT,NS
from .feedback_dataset import augment_centers
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import LAT,index_at
from experiments.poi_reversal_cost.contact import exit_contact


def run_day(group):
    day,g=group;data=tape(day);raw,t,b,a,seg=data;rows=[]
    for r in g.itertuples():
        j=index_at(raw,t,seg,r.signal)
        mid=(a[j]+b[j])/20.
        mirrored=2*mid-r.center
        assert abs(r.side*(r.center-mid)-.5-r.remain)<1e-7
        rec=dict(id=r.id,mirror_center=mirrored,mid=mid)
        for cap,key in [(4.,"4"),(8.,"8"),(np.inf,"_inf")]:
            p,e,kind=exit_contact(data,r.signal,r.deadline,-r.side,mirrored,cap)
            rec.update({f"away_pnl{key}":p,f"away_end{key}":e,f"away_kind{key}":kind})
        rows.append(rec)
    return rows


def memory_for(r,p):
    seen=p[p.signal<r.signal]
    # Trade-level cash is known immediately on liquidation, before eventual return may mature.
    fade=seen[seen.pnl4.notna()&seen.end4.lt(r.signal)]
    pairs=seen[seen.pair_pub.gt(0)&seen.pair_pub.lt(r.signal)]
    out={}
    for label,today in [("today",True),("prev",False)]:
        a=fade[fade.day.eq(r.day)==today]
        b=pairs[pairs.day.eq(r.day)==today]
        out.update({label+"_fade_n":len(a),label+"_fade_mean":a.pnl4.mean(),
                    label+"_paired_n":len(b),label+"_adv_mean":(b.away_pnl4-b.pnl4).mean(),
                    label+"_last_fade":(a.sort_values("end4").pnl4.iat[-1] if len(a) else np.nan)})
    out["prior_earliest_pair"]=int(pairs.pair_pub.max()) if len(pairs) else -1
    return out


def run():
    f=augment_centers(pd.read_parquet(OUT/"paths.parquet")).query("n==1").copy()
    with ThreadPoolExecutor(2) as executor:
        outside=[r for block in executor.map(run_day,f.groupby("day")) for r in block]
    f=f.merge(pd.DataFrame(outside),on="id",validate="one_to_one")
    f["pair_pub"]=np.where(f.pnl4.notna()&f.away_pnl4.notna(),np.maximum(f.end4,f.away_end4),-1)
    both=f.kind_inf.ge(0)&f.away_kind_inf.ge(0)
    hit=f.kind_inf.eq(1);away=f.away_kind_inf.eq(1)
    f["first_touch"]=np.select([~both,hit&(~away|f.end_inf.lt(f.away_end_inf)),
                  away&(~hit|f.away_end_inf.lt(f.end_inf)),~hit&~away],["unknown","toward","away","neither"],default="tie")
    contexts=[];prev=None
    for day,g in f.groupby("day",sort=False):
        use=[day]
        if prev and (pd.Timestamp(day)-pd.Timestamp(prev[0])).days<=4 and g.symbol.iat[0]==prev[1]:use.append(prev[0])
        historical=f[f.day.isin(use)]
        for r in g.itertuples(): contexts.append(dict(id=r.id,**memory_for(r,historical)))
        prev=day,g.symbol.iat[0]
    f=f.merge(pd.DataFrame(contexts),on="id",validate="one_to_one")
    assert f.prior_earliest_pair.lt(f.signal).all()
    f.to_parquet(OUT/"mirror_paths.parquet",index=False)
    receipt=dict(rows=len(f),two_sides_at_identical_decision=True,additional_commission=0,latency_ns=LAT,
                 source_symbol_count=f.symbol.nunique(),days=f.day.nunique(),first_touch=f.first_touch.value_counts().to_dict())
    (OUT/"mirror_dataset.json").write_text(json.dumps(receipt,indent=2),encoding="utf8")
    print(receipt,flush=True)


if __name__=="__main__":run()
