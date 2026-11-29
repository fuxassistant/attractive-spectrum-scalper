"""Did a visible warning about adverse selection arrive early enough to cancel a GC bid/offer?"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .passive import DEST,DAYS,NS,LAT
from .passive_scores import ledger_stats
from .paths import BASE
from .diagnostics import conf

ROOT=DEST/'cancel'
RULES=('brick','spread','thin','any')


def first_streak(t,valid,end,hold):
    if len(t)==0 or not np.any(valid):return -1
    begin=np.flatnonzero(valid&np.r_[True,~valid[:-1]])
    finish=np.flatnonzero(valid&np.r_[~valid[1:],True])+1
    right=np.r_[t,end][finish]
    # At the exact removal tick the preexisting, continuously watched timer can already fire.
    ok=right-t[begin]>=hold
    return int(t[begin[np.flatnonzero(ok)[0]]]+hold) if ok.any() else -1


def one(day):
    f=pd.read_parquet(DAYS/(day+'.parquet'));q=book(day);t=q.available_ns.to_numpy();bs=q.bid_size.to_numpy();az=q.ask_size.to_numpy()
    b=q.bid_nano.to_numpy()//100_000_000;a=q.ask_nano.to_numpy()//100_000_000;e=q.epoch.to_numpy()
    good=q.valid.to_numpy()&(bs>0)&(az>0)&(a>b)&(b>0);edge=np.r_[True,(np.diff(e)!=0)|(np.diff(t)>15*NS)|(good[1:]!=good[:-1])]
    seg=np.where(good,edge.cumsum(),-1);rows=[]
    for r in f.itertuples():
        seen={k:-1 for k in RULES};anchor=r.arrival;finish=r.cancel_request
        i=t.searchsorted(anchor,'right')-1;j=t.searchsorted(finish,'right')-1;k=t.searchsorted(r.signal,'right')-1
        if r.status!='post_reject' and 0<=k<=i<=j and seg[k]>=0 and seg[i]==seg[k] and anchor-t[i]<=15*NS:
            change=np.flatnonzero(seg[i:j+1]!=seg[i]);boundary=t[i+change[0]] if len(change) else finish
            if len(change):j=i+change[0]-1
            end=min(finish,boundary,t[j]+15*NS,t[-1]);ix=slice(i,j+1);times=t[ix].copy();times[0]=anchor
            sides=(bs[ix],az[ix],b[ix]) if r.side==1 else (az[ix],bs[ix],a[ix])
            mark=r.side*((a[ix]+b[ix])-(a[k]+b[k]));spread=a[ix]-b[ix];old=a[k]-b[k]
            warn=(2*spread>=3*old)&(spread>=old+2);thin=(sides[0].astype('int64')*3<=sides[1])&(sides[2]==round(r.limit*10))
            seen['brick']=first_streak(times,mark<=-10,end,0)
            seen['spread']=first_streak(times,warn,end,250_000_000)
            seen['thin']=first_streak(times,thin,end,250_000_000)
            fired=[v for v in seen.values() if v>=0];seen['any']=min(fired) if fired else -1
        for name,at in seen.items():
            row=dict(id=r.id,day=day,split=r.split,signal=r.signal,depth=r.depth,ttl=r.ttl,side=r.side,prob=r.prob,
                rule=name,warning=at,race=False,prevented=False,too_late=False,changed=False,old_pnl=r.pnl,old_end=r.end,old_status=r.status,
                pnl=r.pnl,end=r.end,status=r.status,fill=r.fill,proof=r.proof)
            if at>=0 and at<finish:
                ack=at+LAT
                row['too_late']=0<=r.fill<=at;row['race']=at<r.fill<=ack;row['prevented']=r.fill>ack
                if (r.fill<0 or r.fill>ack) and r.status in ('filled','cancelled'):
                    row.update(changed=True,pnl=0.,end=ack,status='cancelled')
                # Raw-censored cases remain unknown unless loss of queue state can be timestamped.
            rows.append(row)
    return rows


def run(repair=False):
    ROOT.mkdir(exist_ok=True);dates=json.loads((DEST/'protocol.json').read_text())['all_dates'];out=[]
    old=None
    if repair:
        old=pd.read_parquet(ROOT/'proposals.parquet')
        dates=json.loads((DEST/'sparse_audit'/'verification.json').read_text())['full']['changed']
    with ThreadPoolExecutor(2) as pool:
        for part in pool.map(one,dates):out.extend(part)
    f=pd.DataFrame(out)
    if repair:f=pd.concat([old[~old.day.isin(dates)],f],ignore_index=True).sort_values(['day','signal','depth','ttl','rule'])
    f.to_parquet(ROOT/'proposals.parquet',index=False)
    train=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob
    stats=[];matched=[]
    for quantile in (.25,.75):
        selected=f[f.prob.ge(train.quantile(quantile))]
        for (split,depth,ttl,rule),z in selected.groupby(['split','depth','ttl','rule']):
            days=sorted(f.loc[f.split.eq(split),'day'].unique());old=z.assign(pnl=z.old_pnl,end=z.old_end,status=z.old_status)
            os,ol,_,ow=ledger_stats(old,days);ns,nl,_,nw=ledger_stats(z,days)
            pair=pd.concat([ow.net,nw.net],axis=1,keys=['old','new']).dropna();pair=pair[ow.days.reindex(pair.index)>=3]
            d=pair.new-pair.old;lo,hi=conf(d);keys=dict(quantile=quantile,split=split,depth=depth,ttl=ttl,rule=rule)
            stats.append(dict(**keys,**ns,base_fills=os['fills'],base_median=os['median_week'],paired_weeks=len(d),increase_sum=d.sum(),increase_median=d.median(),lo=lo,hi=hi))
            g=z.set_index('id').loc[ol.id];avoid=g[g.prevented&g.old_pnl.notna()];wins=avoid[avoid.old_pnl>1e-8];loss=avoid[avoid.old_pnl< -1e-8]
            matched.append(dict(**keys,original_orders=len(g),original_fills=int(g.old_status.eq('filled').sum()),
                warnings=int(g.warning.ge(0).sum()),already_filled=int(g.too_late.sum()),during_cancel=int(g.race.sum()),avoided=int(g.prevented.sum()),
                avoided_wins=len(wins),avoided_losses=len(loss),removed_wins=wins.old_pnl.sum(),removed_losses=loss.old_pnl.sum(),gain=-avoid.old_pnl.sum(),
                median_warning_lead_ms=((avoid.fill-avoid.warning)/1e6).median()))
    pd.DataFrame(stats).to_csv(ROOT/'accounts.csv',index=False);pd.DataFrame(matched).to_csv(ROOT/'matched.csv',index=False)
    v=dict(rows=len(f),dates=int(f.day.nunique()),avoided=int(f.prevented.sum()),race=int(f.race.sum()),changed=int(f.changed.sum()))
    assert f.loc[f.prevented,'fill'].gt(f.loc[f.prevented,'warning']+LAT).all()
    assert f.loc[f.race,'status'].eq('filled').all()
    assert np.allclose(f.loc[~f.changed,'pnl'],f.loc[~f.changed,'old_pnl'],equal_nan=True)
    (ROOT/'verification.json').write_text(json.dumps(v,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repair',action='store_true');run(p.parse_args().repair)
