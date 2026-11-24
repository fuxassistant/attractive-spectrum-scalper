"""Rebuild sampled known february VWAP centers and bands from individual T prints by physical bucket."""
import json
import numpy as np
import pandas as pd
from . import context
from .february import DEST,DATES,NS,TRADES

def run():
    checked=[]
    for date in DATES:
        tr=pd.read_parquet(TRADES/f"{date}_trades.parquet")
        f=pd.read_parquet(DEST/date/"features.parquet")
        ready=f.admissible & f[context.WALL_COLUMNS[-1]+"__known"]
        n=np.flatnonzero(ready)
        for i in n[np.linspace(0,len(n)-1,4).astype(int)]:
            t=f.t_ns.iat[i]
            for seconds in (60,300,900):
                field=f"vwap_exact_{seconds}s_sigma_ticks"
                if not f[field+"__known"].iat[i]:
                    continue
                recent=tr[tr.recv_ns.between(t-seconds*NS,t,inclusive="left")]
                assert len(recent)>0 and recent.valid.all() and recent.epoch.eq(f.epoch.iat[i]).all()
                assert recent.available_ns.max()<=f.available_ns.iat[i]<t+NS
                price=recent.price_nano.to_numpy()/NS
                mean=np.average(price,weights=recent.quantity)
                sigma=np.sqrt(np.average((price-mean)**2,weights=recent.quantity))
                np.testing.assert_allclose(f[field].iat[i],sigma/context.TICK,rtol=1e-6,atol=1e-5)
                if seconds in (300,900):
                    np.testing.assert_allclose(f[f"vwap_exact_{seconds}s_center"].iat[i],mean,rtol=0.,atol=5e-7)
                checked.append(dict(date=date,t_ns=int(t),window_s=seconds,prints=len(recent)))
    (DEST/"exact_audit.json").write_text(json.dumps(checked,indent=2))
    print("known direct-print window checks",len(checked))
if __name__=="__main__":
    run()
