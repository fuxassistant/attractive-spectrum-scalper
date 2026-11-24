"""Read physical BBO again for independent first-hit ties, no-event, gap, and pre-fill cases."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from labels import HERE,RUN,DATA,NS
sys.path.insert(0,str(RUN.parent/"gc_renko100_20261123/data"))
import build as raw


def main():
    fields=["origin_id","utc_date","epoch","segment_start","support_end_ns","signal_ns","entry_ns",
            "exit_ns","maturity_15_ns","entry_mid","scale","side","fold_id"]
    m=pd.read_parquet(DATA/"meta.parquet",columns=fields).merge(pd.read_parquet(HERE/"labels.parquet"),
                                                              on="origin_id",validate="one_to_one")
    m=m[m.fold_id>=0].copy()
    m["case"]=np.select([m.before_or_at_entry,m.hit_at_trigger,m.live_reach.isna(),m.live_dir.eq(1),
                         m.live_dir.eq(0)],["prefill","tie","unknown","follow","invert"],default="no_hit")
    group=m.groupby(["scale","case"],sort=True,observed=True)
    sample=group.sample(n=1,random_state=11483)
    cat=raw.replay.source_catalog();rows=[]
    for r in sample.itertuples():
        fill=r.entry_ns;bound=r.trigger_ns;terminal=r.support_end_ns
        outcome=np.nan;direction=np.nan;first=-1;tie=False
        if fill<=terminal:
            stop=min(bound,terminal)
            cols=["available_ns","bid_nano","ask_nano","valid","epoch"]
            filt=[("available_ns",">=",int(max(r.segment_start,fill-5*NS))),
                  ("available_ns","<=",int(stop))]
            q=pq.read_table(Path(cat[r.utc_date][0]["market"])/"quotes.parquet",columns=cols,filters=filt).to_pandas()
            q=q.drop_duplicates("available_ns",keep="last")
            assert q.valid.all() and q.epoch.eq(r.epoch).all()
            t=q.available_ns.to_numpy()
            mid=(q.bid_nano.to_numpy()+q.ask_nano.to_numpy())//2
            i=np.searchsorted(t,fill,side="right")-1
            assert i>=0 and abs(mid[i]/NS-r.entry_mid)<1e-6
            moved=np.flatnonzero((t>fill)&(np.abs(mid-mid[i])>=round(2*r.scale*NS)))
            if len(moved):
                j=moved[0];first=int(t[j]);tie=(first==bound)
                if first<bound:
                    outcome=1.;direction=float(np.sign(mid[j]-mid[i])==r.side)
                else:outcome=0.
            elif terminal>=bound:outcome=0.
        np.testing.assert_equal(outcome,r.live_reach)
        np.testing.assert_equal(direction,r.live_dir)
        assert tie==r.hit_at_trigger
        if outcome==1:assert first==r.maturity_15_ns
        rows.append(dict(origin_id=r.origin_id,scale=r.scale,case=r.case,declared_hit=r.live_reach,
                         native_hit=outcome,native_follow=direction,native_tie=tie,native_first_publication=first))
    pd.DataFrame(rows).to_csv(HERE/"native_label_checks.csv",index=False)
    counts=m.groupby("case").size().astype(int)
    (HERE/"verification.json").write_text(json.dumps(dict(raw_cases=len(rows),
           external_rows=len(m),classes={k:int(x) for k,x in counts.items()},all_equal=True),indent=2))
    print("native first-passage checks",len(rows))


if __name__=="__main__":main()
