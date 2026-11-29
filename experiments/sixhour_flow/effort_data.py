"""Reconstruct causal print quantity, emitted Renko groups and indivisible-dollar brick counts."""
import numpy as np
import pandas as pd
from .features import OUT,NS,market_folder,trades_source
from .organizer import DEST

EFFORT=OUT/'effort';DATA=EFFORT/'inputs';WINDOWS=(15,60,300)


def windows(st,qty,bt,batch,now,w):
    left,right=np.searchsorted(st,now-w*NS,'right'),np.searchsorted(st,now,'right')
    first,last=np.searchsorted(bt,now-w*NS,'right'),np.searchsorted(bt,now,'right')
    return qty[right]-qty[left],right-left,last-first,batch[last]-batch[first]


def day(p):
    dest=DATA/p.name
    if dest.exists():return
    cols=['uid','decision_ns','side','mid']+[f'w{w}_{k}' for w in WINDOWS for k in ('net','efficiency','impact','activity','contracts','prints','pace')]
    f=pd.read_parquet(p,columns=cols);now=f.decision_ns.to_numpy();d=p.stem;source=market_folder(d)
    trades=pd.read_parquet(trades_source(d),columns=['ts_recv','size']);st=trades.ts_recv.to_numpy();qty=np.r_[0,trades['size'].to_numpy(dtype='int64').cumsum()]
    br=pd.read_parquet(source/'bricks.parquet',columns=['t','batch'],filters=[('sc','=',100)])
    bt=br.t.to_numpy();batch=np.r_[0,br.batch.to_numpy(dtype='int64').cumsum()]
    sec=pd.read_parquet(source/'seconds.parquet',columns=['t','bid','ask']);t=sec.t.to_numpy();px=(sec.bid+sec.ask).to_numpy()/2
    j=np.searchsorted(t,now,'right')-1;prefix=np.r_[0.,np.cumsum(np.where(np.isfinite(np.diff(px)),np.abs(np.diff(px)),0.))]
    assert np.all(np.diff(st)>=0) and np.all(np.diff(bt)>0)
    out=pd.DataFrame({'uid':f.uid});rd={}
    for w in WINDOWS:
        vol,prints,groups,count=windows(st,qty,bt,batch,now,w);wr=f'w{w}_';name=f'e{w}_';net=f[wr+'net'].to_numpy()
        begin=j-w+1;travel=prefix[j]-prefix[begin]+np.abs(f.mid.to_numpy()-px[j]);assert np.all(groups>=1) and np.all(count>=groups)
        np.testing.assert_array_equal(np.rint(np.expm1(f[wr+'contracts'])).astype('int64'),vol)
        np.testing.assert_array_equal(np.rint(np.expm1(f[wr+'prints'])).astype('int64'),prints)
        np.testing.assert_allclose(f[wr+'impact'],net/np.sqrt(np.maximum(1,vol)),atol=1e-8)
        np.testing.assert_allclose(f[wr+'activity'],np.log1p(vol/groups),atol=1e-8)
        np.testing.assert_allclose(f[wr+'efficiency'],net/np.maximum(.1,travel),atol=1e-8)
        np.testing.assert_array_equal(f[wr+'pace'],groups)
        vp=vol.astype(float);dv=np.where(vp>0,vp,np.nan)
        for key,arr in dict(volume=vol,prints=prints,groups=groups,bricks=count,log_bricks=np.log1p(count),
                  abs_net=np.abs(net),travel=travel,abs_eff=np.abs(f[wr+'efficiency']),abs_impact=np.abs(f[wr+'impact']),
                  per_contract=net/dv,abs_per_contract=np.abs(net)/dv,travel_per_contract=travel/dv,
                  contracts_per_brick=vp/count,log_per_brick=np.log1p(vp/count),contracts_per_group=vp/groups).items():out[name+key]=arr
        rd[w]=(vp,count)
    for w,big in ((15,60),(60,300)):
        vs,bs=rd[w];vl,bl=rd[big];diff=bl-bs;older=np.divide(vl-vs,diff,out=np.full(len(diff),np.nan),where=diff>0)
        out[f'e{w}_relative_brick_cost']=np.log1p(vs/bs)-np.log1p(older)
    out.to_parquet(dest,index=False,compression='zstd')


def run():
    DATA.mkdir(exist_ok=True,parents=True)
    for i,p in enumerate(sorted(DEST.glob('*.parquet'))):
        day(p)
        if (i+1)%40==0:print(i+1,p.stem,flush=True)


if __name__=='__main__':run()
