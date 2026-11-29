"""Independently rebuild both corridor shapes, admissions and first-trigger OCO treatments."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from spectrum.market.calendar import MarketCalendar

from .verify import Checks, Order, Stop, ROOT, NS, STATUS, EXIT_REASONS, _admission, _native, _sources, _sha, replay


def reference_shape(mid,spread,tilt):
    mid=np.asarray(mid,dtype=float)
    h=(len(mid)-1)//2
    form=mid[:h]
    time=np.arange(len(mid))
    bins=[np.arange(h*j//4,h*(j+1)//4) for j in range(4)]
    slopes=[(np.median(form[b])-np.median(form[a]))/(b.mean()-a.mean()) for a,b in combinations(bins,2)]
    slope=float(np.clip(np.median(slopes),-1.5*np.ptp(form)/h,1.5*np.ptp(form)/h)) if tilt else 0.
    low,high=np.percentile(form-time[:h]*slope,[10,90])
    width=high-low
    boundary=np.array([low,high])+slope*(2*h)
    x=np.full(24,np.nan)
    if width<.5-1e-8:
        return boundary,x
    z=(mid[h:]-slope*time[h:]-low)/width
    events=[]
    ready={-1:False,1:False}
    low_contact=(z>=-.15)&(z<=.15); high_contact=(z>=.85)&(z<=1.15)
    for i,v in enumerate(z):
        ready[-1] |= (v>=.35); ready[1] |= (v<=.65)
        for side,at in [(-1,low_contact[i]),(1,high_contact[i])]:
            if at and ready[side]:
                events.append((i,side));ready[side]=False
                break
    alternating=[b[0]-a[0] for a,b in zip(events,events[1:]) if b[1]!=a[1]]
    c=np.select([z<=.4,z>=.6],[-1,1])
    cross=int(np.count_nonzero(np.diff(c[c!=0])))
    low_i=[t for t,d in events if d==-1]; high_i=[t for t,d in events if d==1]
    outside=(z<0)|(z>1)
    runs=np.flatnonzero(np.diff(np.r_[False,outside,False]))
    longest=int(max(runs[1::2]-runs[::2],default=0))
    bottom,top=np.percentile(z,[10,90]);top-=1
    step=np.abs(np.diff(mid[h:])); prior=np.abs(np.diff(form)).mean()
    values=[width,slope*h/width,z[-1],len(low_i),len(high_i),len(alternating)//2,cross,
       (h-low_i[-1])/h if low_i else -1,(h-high_i[-1])/h if high_i else -1,
       low_contact.mean(),high_contact.mean(),outside.mean(),longest/len(z),bottom,top,bottom-top,abs(bottom+top),
       step.mean()/max(.01,prior),abs(mid[-1]-mid[h])/max(.01,step.sum()),abs(z[-1]-.5),
       z[low_i[-1]:].max()-z[low_i[-1]] if low_i else -1,z[high_i[-1]]-z[high_i[-1]:].min() if high_i else -1,
       np.mean(alternating)/h if alternating else -1,spread/width]
    return boundary,np.asarray(values)


def choose_oco(a,b):
    ta,tb=a.get('entry_offset_ns'),b.get('entry_offset_ns')
    if ta is not None and tb is not None:
        if ta==tb:
            return dict(status='NO_ENTRY',net=0.,reason='TIE')
        return a if ta<tb else b
    if ta is not None or tb is not None:
        return a if ta is not None else b
    return dict(status='UNKNOWN') if 'UNKNOWN' in (a['status'],b['status']) else dict(status='NO_ENTRY',net=0.)


def build_order(side,walls,tactic):
    zone,reclaim,target,guard,hold,activation,trail,grace,adverse=tactic
    edge=walls[0 if side==1 else 1]
    width=walls[1]-walls[0]
    # np.rint(v/.1), rather than decimal rounding, matches the stated order lattice.
    snap=lambda v: round(float(np.rint(v/.1))*.1,8)
    stop=snap(edge-side*guard*width)
    protected=round(snap(edge)-side*.1,8)
    stop=min(stop,protected) if side==1 else max(stop,protected)
    return (Order(side,snap(edge+side*zone*width),max(.1,snap(reclaim*width)) if reclaim else 0.,
                  snap(edge+side*target*width),stop,max(.5,.25*width),hold),
            Stop(grace,adverse,activation,trail,np.nan,0))


def verify(folder,out):
    cfg=json.loads((folder/'protocol.json').read_text()); manifest=json.loads((folder/'complete.json').read_text())
    if max(manifest)>='2026-03-01' or sorted(manifest)!=cfg['dates']:
        raise ValueError('Expected only corridor development dates')
    src=_sources({'start_date':'2025-10-01','end_exclusive':'2026-03-01'})
    c=Checks(); counts={'proposal_cells':0,'unknown':0,'known_no_fill':0,'complete':0,'unavailable':0,'oco_ties':0}
    sample=[]; cal=MarketCalendar(); rng=np.random.default_rng(25419)
    for d,hsh in manifest.items():
        path=folder/(d+'.npz'); c('day_digest',_sha(path)==hsh)
        with np.load(path) as f:
            t,x,ed,y=(f[k] for k in ['time','x','edges','y'])
        c('3min_grid',np.diff(t)==180*NS)
        c('proposal_dimensions',y.shape==(len(t),3,2,8,3,8))
        viable=np.isfinite(x[...,0]); status=y[...,0]; net=y[...,1]; fill=y[...,7];hold=y[...,4]
        c('known_proposal',np.isfinite(ed).all(-1)==viable)
        c('unavailable_flat',np.all((status[~viable]==4)&(net[~viable]==0)))
        c('no_trade_zero',np.all(net[np.isin(status,[0,3,4])]==0))
        c('censored_unknown',np.all(np.isnan(net[status==2])))
        c('complete_horizon',np.all((hold[status==1]>=0)&(hold[status==1]<=540)))
        counts['proposal_cells']+=int(status.size); counts['unknown']+=int((status==2).sum());
        counts['known_no_fill']+=int(np.isin(status,[0,3]).sum()); counts['complete']+=int((status==1).sum())
        counts['unavailable']+=int((status==4).sum());counts['oco_ties']+=int((y[...,2,6]==20).sum())
        # Earliest admitted order fixes OCO before exits. Stored offsets in ms are float32;
        # differences below a float32 ULP cannot identify a true tie from the stored parents.
        ff=fill[...,:2]; one=np.isfinite(ff).sum(-1)==1
        two=np.isfinite(ff).all(-1) & (ff[...,0]!=ff[...,1]); use=one|two
        ix=np.argmin(np.where(np.isfinite(ff),ff,np.inf),axis=-1)
        winner=np.take_along_axis(y[...,:2,:],ix[...,None,None],axis=-2)[...,0,:]
        c('oco_earliest_known_leg',np.all(np.isclose(winner[use],y[...,2,:][use],equal_nan=True,rtol=0,atol=0)))
        if d not in ['2025-10-01','2025-12-19','2026-02-02']:
            continue
        src_d=src[d]; native=ROOT/src_d['market']/'quotes.parquet'; fs=ROOT/src_d['features']/'features.parquet'
        selected=[]
        for scale in range(3):
            for tilt in range(2):
                allowed=np.flatnonzero(viable[:,scale,tilt]); bad=np.flatnonzero(~viable[:,scale,tilt]);
                witness=rng.choice(allowed,min(5,len(allowed)),replace=False).tolist()+rng.choice(bad,min(2,len(bad)),replace=False).tolist()
                for j in witness:
                    selected.append((int(j),scale,tilt))
        for j,si,tilt in selected:
            scale=cfg['scales'][si];stamp=int(t[j]);raw=_native(native,stamp,cal,scale,640)
            initial=stamp>=int(src_d['entry']['selection']['selection_available_ns'])
            allowed=False
            if raw is not None and initial and raw[0][-1]>=stamp:
                sec=stamp+np.arange(-scale,1)*NS; ix=raw[0].searchsorted(sec,side='right')-1
                if np.all(ix>=0) and np.all((sec-raw[0][ix])<=5*NS) and _admission(fs,stamp,raw[3]):
                    mid=(raw[1][ix]+raw[2][ix])*.5
                    walls,features=reference_shape(mid,raw[2][ix[-1]]-raw[1][ix[-1]],bool(tilt))
                    allowed=np.ptp(mid[:scale//2])>0 and np.isfinite(features[0])
            ctx=dict(date=d,stamp=stamp,scale=scale,tilt=tilt)
            c('admissibility',allowed==viable[j,si,tilt],ctx)
            if not allowed:
                continue
            c('edges',np.isclose(walls,ed[j,si,tilt],atol=1e-8,rtol=0),ctx)
            c('all_geometry_features',np.isclose(features,x[j,si,tilt],atol=3e-6,rtol=2e-6),ctx)
            nearest=0 if mid[-1]<=walls.mean() else 1
            for k,tactic in enumerate(cfg['tactics']):
                yy=[]
                for side in (1,-1):
                    order,guard=build_order(side,walls,tactic)
                    yref=replay(raw[:3],stamp,order,guard,ttl_s=90)
                    if yref['status']!='UNKNOWN':
                        yref.setdefault('net',0.)
                    yref['side']=side
                    yy.append(yref)
                for which,outcome in enumerate([yy[nearest],yy[1-nearest],choose_oco(*yy)]):
                    actual=y[j,si,tilt,k,which]
                    c('native_status',STATUS[int(actual[0])]==outcome['status'],{**ctx,'k':k,'which':which})
                    for i,col in [(1,'net'),(2,'mae'),(3,'giveback'),(4,'hold_s'),(5,'side')]:
                        if col in outcome:
                            c('native_'+col,np.isclose(actual[i],outcome[col],atol=4e-5,rtol=1e-6),ctx)
                    if outcome['status']=='COMPLETE':
                        c('native_exit_reason',EXIT_REASONS[int(actual[6])]==outcome['reason'],ctx)
                    if 'entry_offset_ns' in outcome:
                        c('native_fill_offset_ms',np.isclose(actual[7],outcome['entry_offset_ns']/1e6,rtol=0,atol=.008),ctx)
            sample.append(ctx)
    report={**c.record(),'counts':counts,'sample_witnesses':sample}
    out.mkdir(parents=True,exist_ok=False)
    (out/'corridor_independent.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();result=verify(a.study,a.out)
    print(json.dumps({k:v for k,v in result.items() if k!='sample_witnesses'},indent=2));raise SystemExit(result['status']!='PASS')
