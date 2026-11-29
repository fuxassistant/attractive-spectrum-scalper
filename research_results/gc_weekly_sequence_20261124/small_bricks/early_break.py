"""First physical reversal on time scales suitable for sub-dollar native Renko."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent
NS=10**9
HORIZONS=[3,10,30,60,180,900]
ORDER={-1:"unknown",0:"material_follow_first",1:"material_opp_first",2:"flip_first",
       3:"material_follow_and_flip_same_publication",4:"material_opp_and_flip_same_publication",5:"observed_neither"}


def main():
    m=pd.read_parquet(HERE/"meta.parquet",columns=["origin_id","scale","family","signal_ns","entry_ns","exit_ns",
                  "flip_ns","support_end_ns","maturity_15_ns","fold_id"])
    z=np.load(HERE/"arrays.npz");y=z["y_dir"]
    t=m.flip_ns.to_numpy();end=m.support_end_ns.to_numpy();entry=m.entry_ns.to_numpy()
    out=m[["origin_id","fold_id"]].copy()
    for h in HORIZONS:
        limit=entry+h*NS
        flip=(t>=0)&(t<limit)
        out[f"flip{h}"]=np.where(flip,1,np.where(end>=limit,0,np.nan)).astype(np.float32)
        out[f"mature{h}_ns"]=np.where(flip,t,np.where(end>=limit,limit,-1))
    signal=m.signal_ns.to_numpy()
    scale_limit=np.select([m.scale.eq(.5),m.scale.eq(1.),m.scale.eq(1.5)],[10,30,60],default=-1)
    assert np.min(scale_limit)>0
    deadline=signal+scale_limit*NS
    physical=(t>signal)&(t<=deadline)
    out["fast_signal"]=np.where(physical,1,np.where(end>=deadline,0,np.nan)).astype(np.float32)
    out["fast_signal_mature_ns"]=np.where(physical,t,np.where(end>=deadline,deadline,-1))
    oracle=out["flip900"].to_numpy();original=z["y_break"]
    keep=np.isfinite(original)
    np.testing.assert_array_equal(oracle[keep],original[keep])
    # Here an observed reversal can be known even if liquidity disappears before exit +100 ms.
    barrier=m.maturity_15_ns.to_numpy()
    event_price=np.isfinite(y)
    flip=(t>=0)&(t<entry+900*NS)
    both=event_price&flip
    price_first=event_price&(~flip|(barrier<t))
    fx=flip&(~event_price|(t<barrier))
    tie=both&(barrier==t)
    race=np.full(len(m),-1,np.int8)
    race[(~event_price)&(~flip)&(end>=entry+900*NS)]=5
    race[price_first]=np.where(y[price_first]==1,0,1)
    race[fx]=2
    race[tie]=np.where(y[tie]==1,3,4)
    mature=np.where(price_first|tie,barrier,np.where(fx,t,np.where(race==5,entry+900*NS,-1)))
    assert np.all((mature>=0)==(race>=0))
    out["race"]=race;out["race_maturity_ns"]=mature
    target=HERE/"early_break.part"
    out.to_parquet(target,index=False);target.replace(HERE/"early_break.parquet")
    obs=m[["origin_id","scale","family","fold_id"]].merge(out.drop(columns=["fold_id"]),on="origin_id",validate="one_to_one")
    ledger=pd.read_parquet(HERE/"accounts.parquet");test=obs.merge(ledger[["origin_id","common"]],on="origin_id",validate="one_to_one")
    groups=[("one_position",test[test.common]),*[(f"Re{round(100*s)}/{fam[-1]}",g) for (s,fam),g in test.groupby(["scale","family"])]]
    summary=[]
    for name,p in groups:
        for h in HORIZONS:
            v=p[f"flip{h}"]
            summary.append(dict(account=name,seconds=h,offers=len(p),known=v.count(),positives=int(v.sum()),probability=v.mean()))
    s=pd.DataFrame(summary)
    s.to_csv(HERE/"early_break_support.csv",index=False)
    pd.crosstab(test.loc[test.common,"race"],test.loc[test.common,"scale"]).to_csv(HERE/"race_support.csv")
    (HERE/"early_break_schema.json").write_text(json.dumps(dict(seconds=HORIZONS,classes=ORDER,rows=len(out),
        clock="horizon measured from signal+100ms, first reversal after signal, strict < deadline, no end-of-feed imputation",
        fast_signal="first flip after signal and at or before signal+10s / 30s / 60s at Re50 / Re100 / Re150",
        original_900_exact_on_known=int(keep.sum()),extra_observed_when_cash_censored=int((~keep&np.isfinite(oracle)).sum()),
        prefill_reversal=int(((t>=0)&(t<=entry)).sum()),folds=44),indent=2),encoding="utf-8")
    print(s[s.account.eq("one_position")].round(4).to_string(index=False))


if __name__=="__main__":main()
