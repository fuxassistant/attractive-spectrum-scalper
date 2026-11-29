"""Sensitivity of equal four-dollar thresholds to the signal-to-fill displacement."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent


def main():
    keys=pd.read_parquet(HERE.parent/"data/meta.parquet",columns=["origin_id","fold_id"])
    signal=pd.read_parquet(ROOT/"gc_session_trend_20261124/data/opportunities.parquet",
                           columns=["origin_id","mid","x_stretch","scale","side"])
    path=pd.read_parquet(ROOT/"gc_break_risk_20261124/data/paths.parquet",columns=["origin_id","entry_mid"])
    race=pd.read_parquet(HERE.parent/"data/race_labels.parquet",columns=["origin_id","race_class","prefill_flip"])
    d=keys.merge(signal,on="origin_id",validate="one_to_one").merge(path,on="origin_id",validate="one_to_one").merge(race,on="origin_id",validate="one_to_one")
    d=d[d.fold_id.ge(0)].copy()
    d["advance_signal"] = (d.x_stretch * d.scale).round(8)
    d["advance_fill"] = (d.advance_signal + d.side*(d.entry_mid-d.mid)).round(8)
    d["grid_signal"]=np.sign(d.advance_signal)
    d["grid_fill"]=np.sign(d.advance_fill)
    d["cash_displacement"]=d.side*(d.entry_mid-d.mid)
    rows=[]
    for scale,g in d.groupby("scale"):
        for label,mask in [("all",pd.Series(True,index=g.index)),("signal_exact",g.grid_signal.eq(0)),
               ("signal_above",g.grid_signal.gt(0)),("fill_below",g.grid_fill.lt(0)),
               ("fill_exact",g.grid_fill.eq(0)),("fill_above",g.grid_fill.gt(0))]:
            a=g[mask]
            classes=a.race_class.to_numpy();valid=classes>=0
            rows.append(dict(scale=scale,group=label,n=len(a),race_known=valid.sum(),fill_known=a.entry_mid.notna().sum(),
                 changed_grid_sign=(a.grid_fill.ne(a.grid_signal)&a.entry_mid.notna()).sum(),
                 fill_moved=(a.cash_displacement.abs().gt(1e-8)).sum(),prefill_flip=a.prefill_flip.sum(),
                 abs_displacement_median=a.cash_displacement.abs().median(),
                 abs_displacement_p90=a.cash_displacement.abs().quantile(.9),
                 abs_displacement_p99=a.cash_displacement.abs().quantile(.99),
                 favourable=int(np.sum(classes==0)),adverse=int(np.sum(classes==1)),
                 flip_first=int(np.sum(classes==2)),adverse_tie=int(np.sum(classes==4)),neither=int(np.sum(classes==5))))
    result=pd.DataFrame(rows)
    result.to_csv(HERE/"signal_fill_geometry.csv",index=False)
    print(result.round(3).to_string(index=False))


if __name__=="__main__":main()
