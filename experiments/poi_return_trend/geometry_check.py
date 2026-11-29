"""Endpoint-distance reference for a driftless continuous process with no deadline."""
import numpy as np
import pandas as pd

from .events import OUT
from .model import block_ci


def run():
    x = pd.read_parquet(OUT/"enriched.parquet")
    results = []
    for stage, column, yes, no in [("touch","depart_status","PASS","BOUNCE"),
                                    ("return","hold_status","FAIL","HOLD")]:
        f=x[x[column].isin([yes,no])].copy()
        forward = f.side if stage=="touch" else -f.depart_side
        offset = (f[stage+"_mid"]-f.center)*forward
        if (offset.abs() > .50001).any():
            raise ValueError("decision outside the actual contact band")
        f["reference"] = .5+offset/4.
        f["outcome"] = (f[column]==yes).astype(float)
        for (part,bank),g in f.groupby(["split","bank"]):
            for kind,group in [("all",g),*g.groupby("kind")]:
                delta = group.outcome-group.reference
                lo,hi = block_ci(group.day,delta)
                results.append(dict(stage=stage,split=part,bank=bank,kind=kind,n=len(group),
                    measured=group.outcome.mean(),geometric=group.reference.mean(),residual=delta.mean(),
                    low=lo,high=hi,brier=np.mean(delta**2)))
    pd.DataFrame(results).to_csv(OUT/"geometry_reference.csv",index=False)


if __name__=="__main__":
    run()
