"""State and executable scratch value just after a real FIFO fill, or one second later."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from experiments.sixhour_flow.features import trades_source
from .passive import DEST,DAYS,NS,LAT,tape,index_at

ROOT=DEST/'postfill'


def one(day):
    rows=pd.read_parquet(DAYS/(day+'.parquet'));rows=rows[rows.status.eq('filled')].drop_duplicates(['id','depth','fill'])
    if rows.empty:return []
    raw,t,b,a,seg=tape(day);src=trades_source(day);tr=pd.read_parquet(src) if src.exists() else None
    if tr is not None:
        tt=tr.ts_recv.to_numpy();qty=tr['size'].to_numpy();px=tr.price.to_numpy();ag=tr.side.to_numpy()
    recs=[]
    for r in rows.itertuples():
        i=index_at(raw,t,seg,r.fill)
        for delay in (0,1):
            when=r.fill+delay*NS;rec=dict(id=r.id,depth=r.depth,fill=r.fill,side=r.side,now=when,delay=delay,day=day,split=r.split,
                eligible=False,scratch=r.pnl,scratch_end=r.end,hold=r.pnl,hold_end=r.end,
                proof=r.proof,initial_ahead=r.ahead,wait_s=(r.fill-r.arrival)/NS,prob=r.prob,kind=r.kind,clock=r.clock)
            recs.append(rec)
            if (0<=r.first_contact<=r.fill) or when>=r.deadline:continue
            j=index_at(raw,t,seg,when);k=index_at(raw,t,seg,when+LAT)
            if min(i,j)<0 or seg[i]!=seg[j]:continue
            s=slice(i,j+1);marks=r.side*((b[s] if r.side==1 else a[s])/10.-r.limit)
            targets=np.abs((a[s]+b[s])/20.-r.center)<=.5+1e-8
            if (marks<=-4+1e-8).any() or targets.any():continue
            if r.end>=0:assert r.end-LAT>when
            mark=marks[-1];sp=(a[j]-b[j])/10.;mid=(a[j]+b[j])/20.;cash=np.nan;end=-1
            if k>=j and seg[k]==seg[j]:cash=r.side*((b[k] if r.side==1 else a[k])/10.-r.limit);end=when+LAT
            rec.update(eligible=True,scratch=cash,scratch_end=end,mark=mark,spread=sp,room=r.side*(r.center-mid)-.5,
                minutes=(r.deadline-when)/60e9,weak=bool(r.proof=='through' and mark<=-sp+1e-8))
            for look in (5,30):
                st=when-look*NS;l=index_at(raw,t,seg,st)
                if l<0 or seg[l]!=seg[j]:continue
                cuts=when-np.arange(look,-1,-1)*NS;loc=np.searchsorted(t,cuts,'right')-1
                path=(b[loc]+a[loc])/20.;d=np.diff(path);signed=r.side*(path[-1]-path[0])
                rec['move'+str(look)]=signed;rec['eff'+str(look)]=signed/max(.05,np.abs(d).sum())
                rec['range'+str(look)]=np.ptp(path);rec['spread_mean'+str(look)]=np.mean((a[loc]-b[loc])/10.)
                if tr is None:continue
                lo,hi=tt.searchsorted([st,when],'right');weight=qty[lo:hi];directions=ag[lo:hi];v=weight.sum()
                demand=int(weight[directions==66].sum())-int(weight[directions==65].sum());near=np.abs(px[lo:hi]-r.limit)<=.11
                rec['volume'+str(look)]=np.log1p(v);rec['flow'+str(look)]=r.side*demand/max(1,v)
                rec['at_share'+str(look)]=weight[near].sum()/max(1,v)
    return recs


def run():
    dates=json.loads((DEST/'protocol.json').read_text())['all_dates'];ROOT.mkdir(exist_ok=True)
    with ThreadPoolExecutor(2) as pool:out=[r for group in pool.map(one,dates) for r in group]
    f=pd.DataFrame(out);assert not f.duplicated(['id','depth','fill','delay']).any()
    assert (f.loc[f.eligible&f.scratch.notna(),'scratch_end']==f.loc[f.eligible&f.scratch.notna(),'now']+LAT).all()
    f.to_parquet(ROOT/'states.parquet',index=False)


if __name__=='__main__':run()
