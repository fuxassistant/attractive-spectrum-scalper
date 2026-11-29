"""Economic interpretation of the previously sealed first-profit choices, one account per phase."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .build import write_json
from experiments.amplitude_oracle_v1.run import sha256


def write(study,evaluation,out):
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True)
    scored=json.loads((evaluation/"score_receipt.json").read_text())
    if sha256(evaluation/"evaluation_ledger.parquet")!=scored["hashes"]["evaluation_ledger.parquet"]:
        raise ValueError("Score is inconsistent")
    f=pd.read_parquet(evaluation/"evaluation_ledger.parquet");g=f[f.organizer].copy()
    rows=pd.read_csv(evaluation/"account_days_by_phase.csv")
    roles=[n for n in ["hard","fixed","best_development","selected"] if n in g]
    controls=[];byrole=[];allrisk=[]
    for role in roles:
        pnl=g["net_"+role];delta=pnl-g.net_hard
        d=rows[rows.role.eq(role)]
        account=d.groupby("phase").agg(known_net=("known_pnl","sum"),slots=("slots","sum"),
            unknown=("unknown","sum"),reached=("reached","sum"),paired_delta=("paired_delta","sum"))
        account.assign(role=role).reset_index().to_csv(out/(role+"_accounts.csv"),index=False)
        days=d.groupby("date").agg(net=("known_pnl","sum"),excess=("paired_delta","sum"))/6
        rng=np.random.default_rng(891);ind=rng.integers(0,len(days),(20000,len(days)))
        ci=np.quantile(days.excess.to_numpy()[ind].sum(1),[.025,.975])
        inc=np.quantile(days.net.to_numpy()[ind].sum(1),[.025,.975])
        byrole.append(dict(role=role,slots=int(account.slots.sum()),gates=len(g),known_pairs=int(delta.notna().sum()),
            differing=int(g[role].ne(0).sum()),unknown=int(account.unknown.sum()),changed_cash=int(delta.abs().gt(1e-5).sum()),
            winners=int(delta.gt(1e-5).sum()),losers=int(delta.lt(-1e-5).sum()),
            account_equivalent_pnl=float(days.net.sum()),net_low=float(inc[0]),net_high=float(inc[1]),
            paired_gain=float(days.excess.sum()),gain_low=float(ci[0]),gain_high=float(ci[1]),
            dd_saved=float((g.dd_hard-g["dd_"+role]).mean()),mae_saved=float((g.mae_hard-g["mae_"+role]).mean()),
            best_two_days_share=float(days.excess.nlargest(2).sum()),gain_without_best_two=float(days.excess.nsmallest(len(days)-2).sum())))
        for phase,z in d.groupby("phase"):
            money=z.sort_values("date").known_pnl.to_numpy()
            eq=np.r_[0,np.cumsum(money)]
            allrisk.append(dict(role=role,phase=phase,known_sum=money.sum(),max_close_to_close_drawdown=float((np.maximum.accumulate(eq)-eq).max()),
                      q10_day=np.quantile(money,.10),worst_10pct_days=np.sort(money)[:max(1,int(np.ceil(.1*len(money))))].mean(),
                      unknown=int(z.unknown.sum())))
    pd.DataFrame(byrole).to_csv(out/"primary.csv",index=False)
    pd.DataFrame(allrisk).to_csv(out/"account_risk.csv",index=False)
    # Additional sensitivity only. Common solved gates for all arms; shuffle within same causal context.
    from . import profit_search as ps
    keys=["date","origin_ns","gate_ns","scale_s","target_frac","side"]
    cols=keys+["risk"]+[m+"_"+a for m in ["net","dd","mae"] for a in ps.ARMS]
    labels=[]
    for date in g.date.unique():
        d=pd.read_parquet(study/"days"/(date+".parquet"),columns=cols)
        labels.append(d[d.gate_ns.ge(0)])
    l=g[keys+["phase","selected"]].merge(pd.concat(labels),on=keys,validate="one_to_one")
    net=l[["net_"+a for a in ps.ARMS]].to_numpy()
    mask=np.isfinite(net).all(1);l=l[mask].reset_index(drop=True);net=net[mask]
    band=l.origin_ns//3_600_000_000_000%24//3
    groups=l.groupby(["date","side","phase",band]).indices
    a=l.selected.to_numpy();row=np.arange(len(a))
    rng=np.random.default_rng(707)
    for seed in range(1000):
        alt=a.copy()
        if seed:
            for ids in groups.values():
                if len(ids)>1:alt[ids]=rng.permutation(a[ids])
        diff=net[row,alt]-net[:,0]
        controls.append(dict(iteration=seed,mean_account_delta=diff.sum()/6,changed_outcomes=int((np.abs(diff)>1e-5).sum())))
    pd.DataFrame(controls).to_csv(out/"same_frequency_controls.csv",index=False)
    write_json(out/"receipt.json",dict(evaluation=sha256(evaluation/"score_receipt.json"),primary=sha256(out/"primary.csv"),
             common_complete_gates=len(l),equal_weight_accounts=6,
             cost="USD/oz round-trip, stored absolute totals are known components; no missing mark imputed."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ["study","evaluation","out"]:p.add_argument(n,type=Path)
    a=p.parse_args();write(a.study,a.evaluation,a.out)
