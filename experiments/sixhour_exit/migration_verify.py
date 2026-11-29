"""Re-derive published acceptance and confirmed direction from original BBO prefixes."""
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .migration import DEST,NS,LAT


def run():
    f=pd.read_parquet(DEST/'paths.parquet').query("scenario=='native100' and split=='test'")
    f['week']=pd.to_datetime(f.day).dt.to_period('W-SUN').astype(str)
    weeks=np.random.default_rng(11302026).choice(np.sort(f[f.published.ge(0)].week.unique()),4,replace=False)
    subset=f[f.week.isin(weeks)&f.published.ge(0)]
    nconf=0;nprice=0
    for day,g in subset.groupby('day'):
        q=book(day);q['mid']=(q.bid_nano+q.ask_nano)/2e9
        stamps=q.available_ns.to_numpy();bid=q.bid_nano.to_numpy()/1e9;ask=q.ask_nano.to_numpy()/1e9
        for r in g.itertuples():
            upto=stamps.searchsorted(r.published,'right');past=stamps[:upto];idx=past.searchsorted(r.published-np.arange(29,-1,-1)*NS,'right')-1
            sample=q.mid.to_numpy()[:upto][idx];bins=np.floor(sample*2+.5).astype(int)
            vals,n=np.unique(bins,return_counts=True);center=vals[n.argmax()]*.5
            assert center==r.new_center and n.max()==r.modal_seconds and np.sum(abs(sample-center)<=.5+1e-8)==r.near_seconds
            assert r.published>=r.signal+LAT+30*NS and abs(center-r.old_center)>=2-1e-8
            mark=bid[idx[-1]] if r.side==1 else ask[idx[-1]];assert r.side*(mark-r.old_px)<0
            if r.confirmation>=0:
                entry=stamps.searchsorted(r.confirmation,'right');grid=np.arange(r.published+NS,r.confirmation+1,NS);i=stamps[:entry].searchsorted(grid,'right')-1
                up=bid[:entry][i]>=center+1-1e-8;down=ask[:entry][i]<=center-1+1e-8
                hits=np.flatnonzero((up[1:]&up[:-1])|(down[1:]&down[:-1]))+1
                assert len(hits) and grid[hits[0]]==r.confirmation and (1 if up[-1] else -1)==r.direction;nconf+=1
            k=stamps.searchsorted(r.published+LAT,'right')-1
            mark=bid[k] if r.side==1 else ask[k];assert abs(r.side*(mark-r.old_px)-r.close)<1e-7;nprice+=1
    obj=dict(random_weeks=sorted(weeks),births=len(subset),dates=subset.day.nunique(),confirmed_directions=nconf,checked_liquidations=nprice,
             native_prefix_match=True,simultaneous_unknowns=int(subset.loss_of_book.sum()))
    (DEST/'prefix_check.json').write_text(json.dumps(obj,indent=2),encoding='utf8')


if __name__=='__main__':run()
