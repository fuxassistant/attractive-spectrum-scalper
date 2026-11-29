"""Size a fixed released signal by its predicted occupancy, keeping every admission and side."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/"evaluation"))
import evaluate
import risk_speed


def main():
    decisions=pd.read_parquet(RUN/"anchor/released_fill_receipt.parquet").sort_values("signal_ns")
    assert decisions.origin_id.is_unique and len(decisions)==1979
    forecasts=risk_speed.run(decisions.origin_id.tolist())
    duration=forecasts.pivot(index="origin_id",columns="risk_source",values="pred_seconds")
    d=decisions.merge(duration,on="origin_id",validate="one_to_one")
    d["week"]=pd.to_datetime(d.date).dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")
    d["flat"]=1.
    results=[];weeks=[]
    calendar=[f["test_start"] for f in json.loads((RUN/"data/folds.json").read_text())]
    for name in ["flat","speed","speed_plus_mamba"]:
        d["size"]=1. if name=="flat" else np.sqrt(180/d[name].clip(1,901)).clip(.5,1.5)
        d["sized"]=d["size"]*d.net
        k=d[d.net.notna()].copy()
        k["gain"]=k.sized-k.net
        k["null"]=k.groupby(["date","session_bucket","base","absolute_side"])["size"].transform("mean")*k.net
        w=k.groupby("week")[["sized","net","gain","null"]].sum().reindex(calendar,fill_value=0.)
        lo,hi=evaluate.ci(w.sized)
        lo_r,hi_r=evaluate.ci(w.sized-w.null)
        mae=np.nan if name=="flat" else np.abs(k[name]-k.seconds).mean()
        results.append(dict(rule=name,trades=len(d),known=len(k),known_units=k["size"].sum(),
            duration_mae=mae,net=k.sized.sum(),per_unit=k.sized.sum()/k["size"].sum(),
            change=k.gain.sum(),null_expected=k.null.sum(),minus_null=(k.sized-k.null).sum(),
            random_lo=lo_r,random_hi=hi_r,net_lo=lo,net_hi=hi,dd=evaluate.max_dd(k.sized),
            q05=k.sized.quantile(.05),worst_day=k.groupby("date").sized.sum().min(),
            ounce_hours=(k.seconds*k["size"]).sum()/3600,positive_weeks=w.sized.gt(0).sum(),
            ex_best=w.sized.sum()-w.sized.max()))
        weeks.append(w.reset_index().assign(rule=name))
    pd.DataFrame(results).to_csv(HERE/"sizing.csv",index=False)
    pd.concat(weeks).to_csv(HERE/"weekly.csv",index=False)
    d[["origin_id","week","net","seconds","speed","speed_plus_mamba"]].to_parquet(HERE/"archive.parquet",index=False)


if __name__=="__main__":main()
