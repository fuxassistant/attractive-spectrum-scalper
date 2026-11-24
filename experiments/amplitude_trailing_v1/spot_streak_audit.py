"""Test endogenous daily turnover in the fixed two-loss/two-skip same-side example."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .build import sha256,write_json
from .spot_streak import replay


def prior_rates(root,year,name):
    frames=[]
    for y in range(year-5,year):
        p=pd.read_parquet(root/f"benchmark_{y}.parquet",columns=["minute","phase","window","band","side","gate"])
        c=pd.read_parquet(root/f"selections_{y}.parquet",columns=[name])
        p["a"]=c[name];frames.append(p[p.gate>0])
    tr=pd.concat(frames,ignore_index=True)
    g=tr.groupby(["phase","side","window","band"]).a.agg(["count","sum"])
    global_rate=tr.a.mean()
    return ((g["sum"]+20*global_rate)/(g["count"]+20)).rename("rate"),float(global_rate)


def run(root,year,name):
    rates,overall=prior_rates(root,year,name)
    f=pd.read_parquet(root/f"benchmark_{year}.parquet")
    choices=pd.read_parquet(root/f"selections_{year}.parquet",columns=[name])[name].to_numpy()
    f=f.join(rates,on=["phase","side","window","band"]);p=f.rate.fillna(overall).to_numpy()
    m=f.minute.to_numpy();ph=f.phase.to_numpy();gate=f.gate.to_numpy();side=f.side.to_numpy();mature=f.mature.to_numpy()
    true=f.net.to_numpy();gross=f.gross.to_numpy();valid=f.ok.to_numpy();mean=f.matched.to_numpy()
    ids=np.flatnonzero(valid)
    key=pd.MultiIndex.from_frame(f.loc[valid,["day","phase","side","window","band"]]).factorize()[0]
    group_order=np.argsort(key,kind="stable")
    res=[];causal=[]
    for phase_ in (0,1):
        active=valid&(ph==phase_);real=active&choices
        erate=p[active].sum()
        cf=np.average(gross[active],weights=p[active])
        causal.append(dict(year=year,phase=phase_,known_population=int(active.sum()),real_count=int(real.sum()),
            forecast_count=float(erate),real_net=float(true[real].sum()),real_gross=float(gross[real].sum()),
            causal_weighted_gross_per_fill=float(cf),matched_to_total_count_net=float((cf-.5)*real.sum()),
            surplus_same_total_count=float(gross[real].sum()-cf*real.sum())))
    rng=np.random.default_rng(5901+year)
    for i in range(192):
        random_order=np.lexsort((rng.random(len(ids)),key))
        shuffled=true.copy();shuffled[ids[group_order]]=true[ids[random_order]]
        # Assignment is fixed before each replay. Each cooldown still sees only already mature shuffled feedback.
        selected,_,_=replay(m,ph,gate,side,mature,shuffled,False,True,2)
        bernoulli=(rng.random(len(f))<p)&(gate>0)
        for phase_ in (0,1):
            active=valid&(ph==phase_);real=active&choices;sim=active&selected;ber=active&bernoulli
            raw=float((true[real]-mean[real]).sum(dtype=float))
            nul=float((shuffled[sim]-mean[sim]).sum(dtype=float))
            res.append(dict(year=year,phase=phase_,draw=i,observed_same_day_surplus=raw,
                shuffled_feedback_surplus=nul,real_count=int(real.sum()),shuffled_count=int(sim.sum()),
                causal_random_count=int(ber.sum()),causal_random_gross_per_fill=float(gross[ber].mean()),
                real_gross_per_fill=float(gross[real].mean())))
    return res,causal


def main():
    ap=argparse.ArgumentParser();ap.add_argument("root",type=Path);a=ap.parse_args()
    out=a.root/"endogenous_turnover";out.mkdir(exist_ok=False)
    records=[];causal=[]
    for year in range(2018,2023):
        s,c=run(a.root,year,"own/side/net/2");records.extend(s);causal.extend(c)
    z=pd.DataFrame(records);c=pd.DataFrame(causal);z.to_csv(out/"placebos.csv",index=False);c.to_csv(out/"past_rate.csv",index=False)
    q=z.groupby("draw")[["observed_same_day_surplus","shuffled_feedback_surplus"]].sum()
    obs=float(q.observed_same_day_surplus.iat[0]);expected=q.shuffled_feedback_surplus
    write_json(out/"report.json",dict(status="PRE_2023_MATCHING_AUDIT",raw_matched_surplus=obs,
           median_with_scrambled_outcomes=float(expected.median()),
           interval_with_scrambled_outcomes=expected.quantile([.025,.975]).tolist(),
           observed_minus_null_median=float(obs-expected.median()),fraction_scrambled_at_or_below_observed=float((expected<=obs).mean()),
           prior_propensity_turnover_normalized_surplus=float(c.surplus_same_total_count.sum()),
           real_count=int(c.real_count.sum()),forecast_count=float(c.forecast_count.sum()),
           source_sha256=sha256(a.root/"complete.json"),code_sha256=sha256(Path(__file__)),
           description="Daily realized accepted counts are themselves affected by day returns. Permute completed outcome values within date/phase/side/time/risk, rerun the actual causal controller on that null, then recompute the same-day equal-count statistic. Separately forecast inclusion probabilities from only the previous five years and normalize its mean gross per fill to the observed total count."))


if __name__=="__main__":main()
