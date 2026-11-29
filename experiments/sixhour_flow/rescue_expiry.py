"""Migrate development rechecks coincident with the already-published expiry packet."""
import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from .rescue import RESCUE,track
from .features import OUT


def run():
    rows=[]
    for path in sorted(RESCUE.glob("*.parquet")):
        f=pd.read_parquet(path);stfile=RESCUE/"states"/path.name
        bad=f.dip_signal.ge(f.horizon)|f.bounce_signal.ge(f.horizon)
        if not bad.any():continue
        x=pd.read_parquet(stfile);data=tape(path.stem)
        for j,r in f[bad].iterrows():
            paid,cash,end,closed,why,signals,lows=track(*data,r.decision_ns,r.side,r.horizon,r.unit)
            assert why==r.reason and np.isclose(cash,r.base,equal_nan=True) and end==r.terminal
            for k,stage in enumerate(("dip","bounce")):
                if r[stage+"_signal"]<r.horizon:continue
                assert signals[k]==-1 and why>=0
                rows.append(dict(date=path.stem,uid=r.uid,tag=r.tag,stage=stage,stamp=int(r[stage+"_signal"])))
                f.loc[j,stage+"_signal"]=-1
                for arm in ("same","flip"):
                    f.loc[j,stage+"_"+arm]=0.;f.loc[j,stage+"_"+arm+"_end"]=end
                remove=x.uid.eq(r.uid)&x.tag.eq(r.tag)&x.stage.eq(stage);assert sum(remove)==1
                x=x[~remove]
        f.to_parquet(path,index=False,compression="zstd");x.to_parquet(stfile,index=False,compression="zstd")
    dest=OUT/"rescue_expiry_receipt.json"
    if rows or not dest.exists():dest.write_text(json.dumps(rows,indent=2),encoding="utf8")


if __name__=="__main__":run()
