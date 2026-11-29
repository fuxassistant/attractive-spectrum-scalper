"""Refresh calendar, SMA/VWAP, brick effort and both sides of the POI map at the stop event."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.small_take_player.inputs import folder
from experiments.landmark_level_routes.calendar import market_clocks
from experiments.sixhour_flow.features import trades_source
from .gru_stop_state import BASE,PRIMARY,BASIC,CONTEXT,TAPE,NS
from .gru_management import eligible_births,read_births,select_poi
from .gru_stop_fit import forecasts
from .passive import DEST

ROOT=PRIMARY/'runtime';CANON=PRIMARY/'canonical';MIN=60*NS
CLOCK=['cur_london','cur_ny','changed_phase','to_regular','after_regular','since_london','since_ny','next_london','next_us','next_asia']
TREND=['sma20','sma20_slope','vwap20','vwap20_slope','vwap_sma','volume_5','price_volume_5']
BRICKS=[f'{k}{sc}' for sc in (50,100,200) for k in ('count','eff','turn','effort')]
LEVEL=['near_goal','near_rear','goal_age','rear_age','goal_days','rear_days','local_zones','front_new','clearance_ratio']


def runtime_day(pair,births,trunc_ns=None):
    day,f=pair;market=folder(day);src=trades_source(day)
    if day=='2026-07-03':
        market=BASE.parent.parent/'sixhour_flow/july03/map'/day;src=BASE.parent.parent/'sixhour_forward/inputs/prints'/(day+'.parquet')
    times=market_clocks(day);scheduled=np.array([k for k,name in times],dtype='int64');names=[name for k,name in times]
    london=pd.Timestamp(day+' 08:00',tz='Europe/London').value;ny=pd.Timestamp(day+' 08:00',tz='America/New_York').value
    bday=eligible_births(day,f.symbol.iat[0],births);out=[];sec=pd.read_parquet(market/'seconds.parquet',columns=['t','seg','bid','ask'])
    tr=pd.read_parquet(src,columns=['ts_recv','price','size']);br=pd.read_parquet(market/'bricks.parquet',columns=['t','sc','seg','di','batch'])
    if trunc_ns is not None:
        sec=sec[sec.t.le(trunc_ns)];tr=tr[tr.ts_recv.le(trunc_ns)];br=br[br.t.le(trunc_ns)];bday=bday[bday.published.le(trunc_ns)]
    t=sec.t.to_numpy();seg=sec.seg.to_numpy();mid=(sec.bid.to_numpy()+sec.ask.to_numpy())/2.;tt=tr.ts_recv.to_numpy();price=tr.price.to_numpy();qty=tr['size'].to_numpy()
    bins={}
    for sc in (50,100,200):
        q=br[br.sc.eq(sc)];bins[sc]=(q.t.to_numpy(),q.seg.to_numpy(),q.di.to_numpy(),q.batch.to_numpy())
    for r in f.itertuples():
        now=r.now;stamp=pd.Timestamp(now,unit='ns',tz='UTC');in_l=8<=stamp.tz_convert('Europe/London').hour<17;in_n=8<=stamp.tz_convert('America/New_York').hour<17
        phase=2 if in_l and in_n else 1 if in_l else 3 if in_n else 0;lo=scheduled.searchsorted(now,'right');prev=scheduled[lo-1] if lo else -1
        next_name=names[lo] if lo<len(names) else '';left=(now-prev)/MIN if prev>=0 else np.nan;until=(scheduled[lo]-now)/MIN if lo<len(scheduled) else np.nan
        rec=dict(entry=r.entry,cur_london=float(in_l),cur_ny=float(in_n),changed_phase=float(phase!=r.phase),current_phase=phase,
                  to_regular=np.log1p(until),after_regular=np.log1p(left),since_london=(now-london)/(60*MIN),since_ny=(now-ny)/(60*MIN),
                  next_london=float(any(x in next_name for x in ['London','LBMA'])),next_us=float(any(x in next_name for x in ['NYSE','COMEX','GC_'])),next_asia=float(any(x in next_name for x in ['Tokyo','SGE'])))
        # The executable quote is reconstructed from the exact stop mark, known cash side and current spread.
        executable=r.entry_px+r.side*r.mark_g*r.scale;current=executable+r.side*.5*np.exp(r.log_spread)
        for bank,tag in [('clock','real'),('shift','shift')]:
            past=bday[(bday.bank==bank)&bday.published.le(now)];guard=max(.5,np.exp(r.log_spread));front,dist,pub,source,support=select_poi(past,bank,now,executable,r.side,guard)
            rear,rd,rpub,rsource,rs=select_poi(past,bank,now,executable,-r.side,guard);assert pub<=now and rpub<=now
            local=past[(past.bin*.5-current).abs().le(r.scale)];
            vals=[dist/r.scale,rd/r.scale,np.log1p((now-pub)/MIN) if pub>=0 else np.nan,np.log1p((now-rpub)/MIN) if rpub>=0 else np.nan,
                  support,rs,np.log1p(local.bin.nunique()),float(pub>r.entry) if pub>=0 else np.nan,dist/(rd+dist) if np.isfinite(rd+dist) else np.nan]
            rec.update({tag+'_'+k:v for k,v in zip(LEVEL,vals)})
        i=t.searchsorted(now,'right')-1;endmin=now//MIN*MIN
        def healthy(st):
            j=t.searchsorted(st,'right')-1
            return i>=0 and j>=0 and i>=j and seg[i]>=0 and seg[j]==seg[i] and 0<=now-t[i]<NS
        def vwap(start,end):
            l,u=tt.searchsorted([start,end],'right');vol=qty[l:u].sum()
            return np.average(price[l:u],weights=qty[l:u]) if vol else np.nan
        if healthy(endmin-25*MIN):
            ix=t.searchsorted(endmin-np.arange(24,-1,-1,dtype='int64')*MIN,'right')-1;rolling=mid[ix];sma=rolling[-20:].mean();previous=rolling[:20].mean()
            vw=vwap(now-20*MIN,now);old=vwap(now-25*MIN,now-5*MIN)
            rec.update(sma20=r.side*(current-sma)/r.scale,sma20_slope=r.side*(sma-previous)/r.scale,vwap20=r.side*(current-vw)/r.scale,
                       vwap20_slope=r.side*(vw-old)/r.scale,vwap_sma=r.side*(vw-sma)/r.scale)
        if healthy(now-5*MIN):
            left=t.searchsorted(now-5*MIN,'right')-1;l,u=tt.searchsorted([now-5*MIN,now],'right');vol=int(qty[l:u].sum());rec['volume_5']=np.log1p(vol)
            rec['price_volume_5']=r.side*(current-mid[left])/(r.scale*np.sqrt(max(1,vol)))
            for sc,(bc,epoch,direction,multiple) in bins.items():
                l,u=bc.searchsorted([now-5*MIN,now],'right');good=epoch[l:u]==seg[i];di=direction[l:u][good];mult=multiple[l:u][good].astype(float);n=mult.sum()
                rec.update({f'count{sc}':np.log1p(n),f'eff{sc}':r.side*(di*mult).sum()/max(1,n),f'turn{sc}':np.log1p((di[1:]!=di[:-1]).sum()),f'effort{sc}':np.log1p(vol/(1+n))})
        out.append(rec)
    return out


def run():
    ROOT.mkdir(exist_ok=True);s=pd.read_parquet(CANON/'states.parquet');paths=pd.read_parquet(BASE/'paths.parquet',columns=['entry','entry_px','symbol']);f=s.merge(paths,on='entry',validate='one_to_one');calendar=pd.read_csv(BASE/'calendar.csv').day.tolist()
    if (ROOT/'features.parquet').exists(): x=pd.read_parquet(ROOT/'features.parquet')
    else:
        archive=json.loads((DEST/'protocol.json').read_text())['all_dates'];births=read_births(archive)
        with ThreadPoolExecutor(2) as pool:x=pd.DataFrame([r for group in pool.map(lambda p:runtime_day(p,births),f.groupby('day')) for r in group])
        sampled=f.sample(n=8,random_state=29114);verified=0
        for r in sampled.itertuples():
            check=runtime_day((r.day,f[f.entry.eq(r.entry)]),births,trunc_ns=r.now)[0];existing=x[x.entry.eq(r.entry)].iloc[0]
            for key in check:
                assert np.isclose(check[key],existing[key],rtol=0,atol=1e-10,equal_nan=True),(r.day,key);verified+=1
        (ROOT/'prefix_audit.json').write_text(json.dumps(dict(sampled=sampled.entry.tolist(),fields_checked=verified,mismatches=0),indent=2))
        x.to_parquet(ROOT/'features.parquet',index=False)
    inputs=f.merge(x,on='entry',validate='one_to_one');rich=BASIC+CONTEXT+TAPE
    views=[('clock',rich+CLOCK),('trend_bricks',rich+CLOCK+TREND+BRICKS),('real_map',rich+CLOCK+TREND+BRICKS+['real_'+k for k in LEVEL]),
           ('shift_map',rich+CLOCK+TREND+BRICKS+['shift_'+k for k in LEVEL])]
    p=forecasts(inputs,calendar,views=views);p.to_parquet(ROOT/'forecasts.parquet',index=False)
    (ROOT/'coverage.json').write_text(json.dumps(dict(states=len(x),changed_phase=int(x.changed_phase.sum()),complete_SMA_VWAP=int(x.sma20.notna().sum()),
               with_bricks_5min=int(x.count100.notna().sum()),real_goal=int(x.real_near_goal.notna().sum()),real_rear=int(x.real_near_rear.notna().sum()),
               front_published_after_entry=int(x.real_front_new.eq(1).sum()),source_before_or_at_command=True),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
