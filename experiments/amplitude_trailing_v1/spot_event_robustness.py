"""Paired event/control diagnostics accounting for pre-range mismatch and nearby placebo clocks."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256


def cluster(a,months):
    use=np.isfinite(a)
    vals=pd.DataFrame(dict(month=months[use],v=np.asarray(a)[use])).groupby("month").v.agg(["sum","count"])
    if not len(vals):return np.nan,np.nan,np.nan,0
    rng=np.random.default_rng(66231)
    j=rng.integers(0,len(vals),(8000,len(vals)))
    pick=vals["sum"].to_numpy()[j].sum(1)/vals["count"].to_numpy()[j].sum(1)
    return vals["sum"].sum()/vals["count"].sum(),*np.quantile(pick,[.025,.975]),int(vals["count"].sum())


def run(study):
    matches=pd.read_csv(study/"release_matches.csv")
    clocks=pd.read_parquet(study/"clock_observations.parquet")
    g=clocks[clocks.clock.eq("ny_0830")].set_index(["date","shift"])
    res=[]
    for name,group in matches.groupby("release"):
        # Calendar window data came from the original receipt and cannot introduce new chosen matches.
        event=group.date.to_numpy()
        prior=group.pre_control.to_numpy();following=group.post_control.to_numpy();months=np.array([d[:7] for d in event])
        def get(ds,shift,metric):
            return g.reindex(pd.MultiIndex.from_arrays([ds,np.full(len(ds),shift)]) )[metric].to_numpy()
        pre=get(event,0,"pre_range_bps")+.10
        ratios=np.maximum(abs(np.log((get(prior,0,"pre_range_bps")+.10)/pre)),
                          abs(np.log((get(following,0,"pre_range_bps")+.10)/pre)))
        for filter_name,mask in [("all",np.ones(len(event),bool)),("both_pre_ranges_within_1.5x",ratios<np.log(1.5))]:
            for metric in ["post_range_bps","net_move_bps","cross_both_sides","cash"]:
                def diff(shift):
                    return get(event,shift,metric)-.5*(get(prior,shift,metric)+get(following,shift,metric))
                effects={"at_release":diff(0),"previous_halfhour":diff(-30),"following_halfhour":diff(30),
                         "release_minus_surrounding":diff(0)-.5*(diff(-30)+diff(30))}
                for typ,values in effects.items():
                    mean,lo,hi,n=cluster(values[mask],months[mask])
                    res.append(dict(release=name,market_measure=metric,cohort=filter_name,contrast=typ,n=n,mean=mean,lo=lo,hi=hi))
    out=study/"month_cluster_sensitivity.csv"
    pd.DataFrame(res).to_csv(out,index=False)
    write_json(study/"sensitivity_receipt.json",dict(study=sha256(study/"receipt.json"),result=sha256(out),
                scope="Retrospective diagnostic. Calendar month is uncertainty block; same-day placebo pair may overlap another release."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("study",type=Path);run(p.parse_args().study)
