"""Independent review of the 20 native spot days used in the cross-venue phase transfer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.session_poi_profile.build import boundaries
from experiments.sixhour_forward.gru_spot.market import WEEKS
from experiments.sixhour_forward.spot_native import materialize, DEST as NATIVE
from experiments.sixhour_lab.phase_range_minutes import SAVE, PHASE


DEST=Path(__file__).resolve().parents[2]/'research_results/sixhour_flow/canonical/peer_phase'
NS=10**9


def state(t,seg,at):
    i=t.searchsorted(at,'right')-1
    return i if 0<=i<len(t) and t[i]<=at<=min(t[-1],t[i]+15*NS) and seg[i]>=0 else -1


def old_range(t,seg,mid,start,end,grid):
    if grid:
        ticks=np.arange(start,end,NS);ix=t.searchsorted(ticks,'right')-1
        eligible=(ix>=0)&(ticks<=t[-1])&(ticks-t[ix]<=15*NS)&(seg[ix]>=0)
        if not np.any(eligible):return None
        valid=mid[ix[eligible]]
        return valid.min(),valid.max(),eligible.mean()
    i=max(0,t.searchsorted(start,'right')-1);j=t.searchsorted(end,'left')
    if i>=j:return None
    stamps=t[i:j];finish=np.minimum(np.r_[stamps[1:],end],stamps+15*NS)
    hold=np.maximum(0,finish-np.maximum(stamps,start));valid=(hold>0)&(seg[i:j]>=0)
    if not valid.any():return None
    return mid[i:j][valid].min(),mid[i:j][valid].max(),hold[valid].sum()/(end-start)


def proposals(t,seg,mid,start,end,last_entry,centers):
    first=state(t,seg,start)
    if first<0:return 'missing_phase_start',None
    cutoff=min(end,last_entry);right=t.searchsorted(cutoff,'left');n=right-first
    breaks=np.flatnonzero(seg[first:right]!=seg[first]);limit=int(breaks[0]) if len(breaks) else n
    saw_loss=len(breaks)>0 or state(t,seg,cutoff-1)<0
    bucket=[];no_witness=False
    for outward,anchor in centers:
        hits=np.flatnonzero(np.abs(mid[first:first+limit]-anchor)<=.75000001)
        if not len(hits):
            no_witness|=saw_loss
            continue
        i=first+hits[0];when=max(start,t[i]);old=state(t,seg,when-960*NS)
        if old<0 or seg[old]!=seg[i] or when+200_000_000>=end:continue
        left=t.searchsorted(when-1800*NS,'left');right=t.searchsorted(when,'left')
        av=mid[left:right];others=np.flatnonzero((np.abs(av-anchor)>.75000001)&(seg[left:right]==seg[i]))
        if len(others):bucket.append((int(when),1 if av[others[-1]]<anchor else -1,anchor,outward))
    if bucket:return 'offered',min(bucket,key=lambda row:(row[0],row[3]))
    return ('lost_before_touch' if no_witness else 'no_admitted_first'),None


def replay(t,seg,bid,ask,walk,at,side,deadline,c,w,lag):
    start=state(t,seg,at);buy=state(t,seg,at+lag)
    if min(start,buy)<0 or seg[buy]!=seg[start]:return np.nan,-1,-1
    trigger=deadline;why=0;arrival=at+lag
    if arrival<deadline:
        j=t.searchsorted(deadline,'right');marks=(bid if side>0 else ask)[buy:j]
        relative=(marks-c)*side
        touched=np.flatnonzero((np.abs(relative)>=w-1e-8)|(seg[buy:j]!=seg[buy])|~np.isfinite(marks))
        if len(touched):
            k=int(touched[0]);i=buy+k
            if seg[i]!=seg[buy] or not np.isfinite(marks[k]):return np.nan,-1,-1
            trigger=max(arrival,t[i]);why=1 if relative[k]>0 else 2
    else:trigger=arrival
    final=trigger+lag;sell=state(t,seg,final)
    if sell<buy or seg[sell]!=seg[buy]:return np.nan,-1,-1
    paid=walk[buy,int(side>0)];closed=walk[sell,int(side<0)]
    return side*(closed-paid),int(final),why


def process(day,week,quarantine):
    (original,t,b,a,seg),depth,_=materialize(NATIVE/week,day,quarantine)
    assert np.array_equal(original,t)
    bid=b/10.;ask=a/10.;mid=(a+b)/20.;clocks=boundaries(day)
    upper=pd.Timestamp(day+' 15:30',tz='America/New_York').value
    rows=[]
    for ph in (1,2,3):
        prev,start,end=clocks[ph-1:ph+2];base=old_range(t,seg,mid,prev,start,True)
        full=old_range(t,seg,mid,prev,start,False)
        for source,geometry in [('second_grid',base),('exact_state',full)]:
            for kind,inset in [('edge',0),('interior',1)]:
                row=dict(date=day,phase=PHASE[ph],kind=kind,source=source,quarantine=quarantine,week=week,status='prior_coverage',previous_observed=0. if base is None else base[2])
                if geometry is not None and base is not None and base[2]>=.985 and base[1]-base[0]>=4.:
                    lo,hi,_=geometry;width=(hi-lo)/4
                    row['width']=width
                    status,offer=proposals(t,seg,mid,start,end,upper,[(1,hi-inset*width),(-1,lo+inset*width)])
                    row['status']=status
                    if offer:
                        ts,dr,c,outward=offer;row.update(signal_ns=ts,toward=dr,center=c,outward=outward,width=width)
                        for tag,side in [('pass',dr),('reflect',-dr)]:
                            for ms in (0,100,350):
                                net,ex,why=replay(t,seg,bid,ask,depth,ts,side,end,c,width,ms*10**6)
                                row[f'{tag}_{ms}']=net
                                if ms==100:
                                    row.update({f'{tag}_closed_ns':ex,f'{tag}_reason':why})
                                    walked,walk_ex,walk_why=replay(t,seg,depth[:,0],depth[:,1],depth,ts,side,end,c,width,ms*10**6)
                                    row.update({f'{tag}_depth_trigger':walked,f'{tag}_depth_closed_ns':walk_ex,f'{tag}_depth_reason':walk_why})
                rows.append(row)
    return rows


def run():
    DEST.mkdir(parents=True,exist_ok=True);rows=[]
    for week in WEEKS:
        for day in pd.date_range(week,periods=5).strftime('%Y-%m-%d'):
            for q in (False,True):rows.extend(process(day,week,q))
        print(week,len(rows),flush=True)
    f=pd.DataFrame(rows);f.to_parquet(DEST/'spot_native_review.parquet',index=False)
    ids=['date','phase','source','kind'];target=pd.read_parquet(SAVE/'native_spot.parquet').set_index(ids).sort_index()
    actual=f[~f.quarantine].set_index(ids).sort_index();assert actual.index.equals(target.index)
    wrong=(actual.status!=target.status);required=['signal_ns','center','toward','width','outward']
    required += [f'{arm}_{suffix}' for arm in ('pass','reflect') for suffix in (0,100,350,'closed_ns','reason')]
    report=dict(rows=len(actual),offers=int(target.status.eq('offered').sum()),status_discrepancy=int(wrong.sum()))
    report['field_discrepancies']={k:int(np.sum(~np.isclose(actual[k],target[k],rtol=0,atol=1e-8,equal_nan=True))) for k in required}
    isolates=[]
    for label,v in f[(f.kind=='edge')&(f.source=='second_grid')&(f.phase!='Overlap')].groupby('quarantine'):
        v=v.copy();v['cash']=np.where(v.phase=='NY',v['pass_100'],v.reflect_100)
        for scope in ('operational','skip_after_feed_loss','full_coverage'):
            if scope=='skip_after_feed_loss':knownzero=v.status!='offered'
            elif scope=='full_coverage':knownzero=v.status.eq('no_admitted_first')|(v.status.eq('prior_coverage')&v.previous_observed.ge(.985))
            else:knownzero=v.status.isin(['no_admitted_first','prior_coverage'])
            s=v.cash.mask(knownzero,0.)
            day=s.groupby(v.date).agg(['size','count','sum']);day['cash']=day['sum'].where(day['size']==day['count']);wk=day.cash.groupby(v.groupby('date').week.first()).agg(['size','count','sum']);known=wk['sum'].where(wk['size']==wk['count'])
            isolates.append(dict(quarantine=bool(label),coverage=scope,orders=int((v.status=='offered').sum()),known_order_cash=int((v.cash.notna()&v.status.eq('offered')).sum()),known_days=int(day.cash.count()),known_net=round(float(day.cash.sum()),4),known_weeks=int(known.count()),median=float(known.median()) if known.notna().any() else None,weekly=known.dropna().to_dict(),status=v.status.value_counts().to_dict()))
    report['fixed_quarantine']=isolates
    depth_compare=[]
    for (src,kind),g in actual.reset_index().query("status=='offered'").groupby(['source','kind']):
        for tag in ('pass','reflect'):
            p=g[tag+'_100'];v=g[tag+'_depth_trigger'];both=p.notna()&v.notna();changed=(p-v).abs()>1e-8
            depth_compare.append(dict(source=src,kind=kind,choice=tag,known_bbo=int(p.count()),known_depth=int(v.count()),both=int(both.sum()),changed=int(changed.sum()),difference=float((v-p).sum()),changed_end=int((both&(g[tag+'_depth_closed_ns']!=g[tag+'_closed_ns'])).sum())))
    report['one_ounce_mark']=depth_compare
    assert report['status_discrepancy']==0 and all(n==0 for n in report['field_discrepancies'].values())
    (DEST/'spot_native_receipt.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(report,flush=True)


if __name__=='__main__':run()
