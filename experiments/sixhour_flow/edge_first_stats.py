"""Session-specific coverage and native-slot cash for first contacts of the preceding phase."""
import numpy as np
import pandas as pd
from experiments.session_poi_profile.build import PHASES
from .edge_first import FIRST
from .features import OUT,NS
from .organizer import DEST
from .models import partition,TRAIN_END
from .evaluate import ledger
from .event_eval import expand


def run():
    f=pd.concat([pd.read_parquet(p) for p in sorted(FIRST.glob("*.parquet"))],ignore_index=True)
    assert f.signal.dtype=="int64" and f.deadline.dtype=="int64"
    d=f[f.tradable==1].copy();d["decision_ns"]=d.signal
    d["uid"]=d.date+"/"+d.phase+"/"+d.kind+"/"+d.outward.astype(str)
    d["race"]=d["first"].eq(1).astype(float).where(d["first"].isin([1,-1]));d["geometry"]=(d.offset+2)/4
    evidence=[]
    for (split,kind),g in d.groupby(["split","kind"]):
        for phase in ("all",*PHASES[1:]):
            q=g if phase=="all" else g[g.phase==phase];z=q.dropna(subset=["race"])
            evidence.append(dict(split=split,kind=kind,phase=phase,origins=len(q),resolved=len(z),
                                 average_offset=z.offset.mean(),dist_to_outer=(2-z.offset).mean(),dist_to_inner=(2+z.offset).mean(),
                                 outside_first=z.race.mean(),simple_barrier_fraction=z.geometry.mean(),push=q.push.mean(),fade=q.fade.mean()))
    pd.DataFrame(evidence).to_csv(OUT/"edge_first_phases.csv",index=False)
    d["release"]=np.maximum(d.deadline,d.decision_ns+NS//10)+NS//10
    days=[p.stem for p in sorted(DEST.glob("*.parquet")) if p.stem>=TRAIN_END];acc=[];blocks=[]
    for kind,g in d.groupby("kind"):
        for phase in ("all",*PHASES[1:]):
            q=g if phase=="all" else g[g.phase==phase]
            # Both signs reserve the same published brick or administrative horizon.
            valid=q.push.notna()&q.fade.notna()
            for side in ("push","fade"):
                panel=q.copy();panel["net"]=q[side].where(valid)
                dd,tr=ledger(panel,np.ones(len(panel)),"net","release",days)
                dd["split"]=dd.date.map(partition);tr["split"]=tr.date.map(partition)
                rr,ww=expand(dd,tr,dict(model=side,fit=phase,arm=kind,lat=100,control="same_first_contact"));acc.extend(rr);blocks.extend(ww)
    pd.DataFrame(acc).to_csv(OUT/"edge_first_accounts.csv",index=False)
    pd.concat(blocks).to_csv(OUT/"edge_first_weeks.csv",index=False)


if __name__=="__main__":run()
