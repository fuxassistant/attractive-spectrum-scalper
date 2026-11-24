"""Independent vectorized clock-weighting oracle and target agreement diagnostics."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from teacher import HERE,LAB,HORIZONS,archive,NS


def diagnose(frame):
    rows=[]
    for window,z in [("initial_month",frame[frame.fold_id.lt(0)]),("future_weeks",frame[frame.fold_id.ge(0)])]:
        for h in HORIZONS:
            q=z.dropna(subset=["follow_gain_"+h]).copy()
            f1=q["follow_gain_"+h]-1.5*q["follow_loss_"+h]
            i1=q["invert_gain_"+h]-1.5*q["invert_loss_"+h]
            f2=q["follow_gain_"+h]-2*q["follow_loss_"+h]
            i2=q["invert_gain_"+h]-2*q["invert_loss_"+h]
            s1=np.where(f1>=i1,1,-1)
            s2=np.where(f2>=i2,1,-1)
            first_valid=q.first_15.isin(["up","down"])
            hit=np.where(q.first_15.eq("up"),1,-1)*q.side
            total=q["mark_follow_"+h]-q["mark_invert_"+h]
            cash=total.ne(0)
            rows.append(dict(period=window,horizon=h,known=len(q),
                preferred_side_disagrees_cash=np.mean(s1[cash]!=np.sign(total[cash])),
                preferred_side_disagrees_first15=np.mean(s1[first_valid]!=hit[first_valid]),
                positive_area15=np.mean(np.maximum(f1,i1)>0),positive_area20=np.mean(np.maximum(f2,i2)>0),
                penalty_changes_best_side=np.mean(s1!=s2),
                penalty_changes_hindsight_participation=np.mean((np.maximum(f1,i1)>0)!=(np.maximum(f2,i2)>0))))
    pd.DataFrame(rows).to_csv(HERE/"target_agreement.csv",index=False)


def main():
    z=pd.read_parquet(HERE/"areas.parquet").merge(pd.read_parquet(HERE.parent/"data/meta.parquet"),on="origin_id")
    path=pd.read_parquet(LAB/"gc_break_risk_20261124/data/paths.parquet",columns=["origin_id","first_15"])
    z=z.merge(path,on="origin_id",validate="one_to_one")
    diagnose(z)
    check=pd.concat([z[z.date.eq(day)].sample(n=4,random_state=125)
        for day in ["2025-10-20","2025-11-03","2026-03-03","2026-06-24","2026-09-01"]])
    catalog=archive.replay.source_catalog()
    n=0
    for utc,g in check.groupby("utc_date"):
        cols=["available_ns","bid_nano","ask_nano","epoch"]
        table=pq.read_table(Path(catalog[utc][0]["market"])/"quotes.parquet",columns=cols).to_pandas()
        for row in g.itertuples():
            q=table[(table.epoch==row.epoch)&(table.available_ns>=row.segment_start)]
            q=q.drop_duplicates("available_ns",keep="last").set_index("available_ns")
            t=q.index.to_numpy()
            k=t.searchsorted(row.entry_ns,"right")-1
            if k<0 or row.entry_ns>t[-1]:continue
            start=q.iloc[k]
            for h in HORIZONS:
                first=getattr(row,"follow_gain_"+h)
                if not np.isfinite(first):continue
                end=row.exit_ns if h=="base" else row.entry_ns+int(h)*60*NS
                changes=q[(q.index>row.entry_ns)&(q.index<end)]
                ticks=np.r_[row.entry_ns,changes.index.to_numpy(),end]
                dt=np.diff(ticks)/(end-row.entry_ns)
                long=(np.r_[start.bid_nano,changes.bid_nano]-start.ask_nano)/NS
                short=(start.bid_nano-np.r_[start.ask_nano,changes.ask_nano])/NS
                sides=[long,short] if row.side==1 else [short,long]
                for name,path in zip(["follow","invert"],sides):
                    for label,values in [("gain",path),("loss",-path)]:
                        px=np.maximum(values,0)
                        actual=np.dot(dt,np.where(px<1,px**2,np.minimum(px,6)))
                        np.testing.assert_allclose(actual,getattr(row,f"{name}_{label}_{h}"),atol=1e-9)
                        n+=1
    receipt=json.loads((HERE/"teacher_verification.json").read_text())
    receipt.update(independent_physical_area_checks=n,checked_origins=len(check),method="vectorized elapsed physical intervals")
    (HERE/"teacher_verification.json").write_text(json.dumps(receipt,indent=2))
    print(receipt,flush=True)


if __name__=="__main__":main()
