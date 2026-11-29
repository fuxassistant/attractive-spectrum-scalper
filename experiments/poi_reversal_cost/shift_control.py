"""Apply the frozen real-POI probability filter to the shifted timing map."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from experiments.session_poi_profile.study import ridge
from .build import OUT,PARENT
from .contact import one_day
from .report import summarize


def run():
    g=pd.read_parquet(OUT/"signals.parquet").query("radius==4 and mode=='turn2'").reset_index(drop=True)
    fit=g.bank.eq("clock")&g.split.eq("train")
    cols=["remain","minutes","side","kind","clock"]
    pred=ridge(g[cols],g.returns,fit).clip(0,1)
    frozen=pd.read_parquet(OUT/"predictions.parquet").query("model=='geometry'").set_index("id").prob
    np.testing.assert_allclose(pred[g.bank=="clock"],frozen.loc[g.loc[g.bank=="clock","id"]],atol=1e-8)
    chosen=g[(pred>=np.quantile(pred[fit],.75))&g.bank.eq("shift")&g.split.ne("train")]
    events=pd.read_parquet(PARENT/"events.parquet",columns=["event_id","deadline_ns","center","return_status"])
    chosen=chosen.merge(events,left_on="id",right_on="event_id",validate="one_to_one")
    with ThreadPoolExecutor(2) as pool:
        data=[r for block in pool.map(one_day,(h for _,h in chosen.groupby("day"))) for r in block]
    deals=pd.DataFrame(data)
    calendar=pd.read_csv(PARENT.parent/"session_poi_profile/sessions.csv")
    scores=[]
    for split,p in chosen.groupby("split"):
        days=calendar.loc[calendar.split==split,"day"]
        for arm in ("mid","mid_stop4","lip","trail"):
            if arm in ("mid","mid_stop4"):
                c=np.inf if arm=="mid" else 4.
                opens=deals[deals.split.eq(split)&deals.cap.eq(c)]
            else:
                opens=p.assign(pnl=p[arm],end=p[arm+"_end"])
            stat,_,_=summarize(opens,days)
            scores.append(dict(split=split,arm=arm,returned=p.returns.sum(),known_revisits=p.returns.count(),**stat))
    pd.DataFrame(scores).to_csv(OUT/"shifted_selection.csv",index=False)


if __name__=="__main__":
    run()
