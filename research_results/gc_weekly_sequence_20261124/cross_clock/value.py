"""Does the economic-side ranking on the longer Re500 exit pay after historical calibration?"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;RUN=HERE.parent
sys.path.insert(0,str(RUN/'small_models'))
import assess


def local_auc(d,keys):
    # Concordance pooled across matched positive-negative pairs within physical strata.
    g=d.groupby(keys,sort=False,dropna=False)
    d=d.copy();d['rank']=g.p_follow.rank(method='average');d['rank_win']=d['rank']*d.y
    raw=d.groupby(keys,sort=False,dropna=False).agg(n=('y','size'),a=('y','sum'),r=('rank_win','sum'))
    pairs=raw.a*(raw.n-raw.a)
    return (raw.r-raw.a*(raw.a+1)/2).sum()/pairs.sum(),pairs.sum()


def estimates(past,now,keys,prior):
    supported=past.groupby(keys,dropna=False,observed=True)[['follow','opp']].agg(['sum','count'])
    ident=pd.MultiIndex.from_frame(now[keys]) if len(keys)>1 else pd.Index(now[keys[0]])
    hist=supported.reindex(ident).fillna(0)
    count=hist.xs('count',axis=1,level=1).to_numpy();sums=hist.xs('sum',axis=1,level=1).to_numpy()
    return (sums+80*prior)/(count+80)


def main():
    meta=pd.read_parquet(RUN/'small_bricks/meta.parquet',columns=['origin_id','date','signal_ns','family','scale','side','fold_id','session_bucket','priority'])
    labels=pd.read_parquet(HERE/'labels.parquet',columns=['origin_id','follow_5','opp_5','exit_5','alignment_5'])
    g=meta[meta.fold_id.ge(0)].merge(labels,on='origin_id',validate='one_to_one').sort_values(['signal_ns','priority','origin_id']).reset_index(drop=True)
    g=g.rename(columns={'follow_5':'follow','opp_5':'opp','exit_5':'exit_ns','alignment_5':'alignment'})
    g['base']='Re'+(100*g.scale).astype(int).astype(str)+'/'+g.family.str[-1]
    g['common']=assess.admit(g.signal_ns.to_numpy(),g.exit_ns.to_numpy(),np.ones(len(g),np.int8))
    rows=[];weekly=[];stats=[];exposures=[]
    for name in ['lstm','ssd']:
        src=pd.read_parquet(HERE/'models'/f'{name}_5'/'predictions.parquet',columns=['origin_id','p_follow','p_reach'])
        d=g.merge(src,on='origin_id',validate='one_to_one')
        d['week']=d.fold_id
        use=d[d.common&np.maximum(d.follow,d.opp).ge(1)].copy();use['y']=use.follow.gt(use.opp).astype(float)
        for keys in [[],['week','base'],['week','base','alignment','session_bucket'],['date','base','alignment','session_bucket']]:
            if keys:a,n=local_auc(use,keys)
            else:a=assess.evaluate.auc(use.y.to_numpy(),use.p_follow.to_numpy());n=use.y.sum()*(len(use)-use.y.sum())
            stats.append(dict(arch=name,strata='all' if not keys else '+'.join(keys),auc=a,pairs=int(n)))
        decisions={k:np.zeros(len(d),np.int8) for k in ['recent_context','context_side_score','context_both_scores']}
        for j in range(4,44):
            now=d[d.fold_id==j].copy()
            past=d[d.common&d.fold_id.between(max(0,j-8),j-1)&d.follow.notna()&d.exit_ns.lt(now.signal_ns.min())].copy()
            assert len(past)>0 and past.fold_id.max()<j
            for p in ['p_follow','p_reach']:
                cuts=np.quantile(past[p],[.25,.5,.75])
                past[p+'_bin']=np.searchsorted(cuts,past[p]);now[p+'_bin']=np.searchsorted(cuts,now[p])
            value=np.tile(past[['follow','opp']].mean().to_numpy(),(len(now),1))
            keys=[]
            for key in ['base','alignment','session_bucket','p_follow_bin','p_reach_bin']:
                keys.append(key);value=estimates(past,now,keys,value)
                mode={'session_bucket':'recent_context','p_follow_bin':'context_side_score','p_reach_bin':'context_both_scores'}.get(key)
                if mode:
                    decisions[mode][now.index]=np.where(value.max(1)>0,np.where(value[:,0]>=value[:,1],1,-1),0)
            exposures.append(dict(arch=name,fold=j,past_known=len(past),last_exit_ns=past.exit_ns.max(),first_signal_ns=now.signal_ns.min()))
        for mode,act in decisions.items():
            for cl,mask in [('reserved',d.common.to_numpy()),('released',np.ones(len(d),bool))]:
                w=assess.evaluate_account(d[mask],act[mask],name,mode,cl,'Re500',rows)
                weekly.append(w)
    s=pd.concat(weekly,ignore_index=True);comp=[]
    for (name,clock),part in s.groupby(['model','clock']):
        wide=part.pivot(index='fold_id',columns='rule',values='net')
        for wanted in ['context_side_score','context_both_scores']:
            dw=wide[wanted]-wide.recent_context;lo,hi=assess.evaluate.ci(dw)
            comp.append(dict(arch=name,clock=clock,mode=wanted,difference=dw.sum(),lo=lo,hi=hi,better=(dw>0).sum(),worse=(dw<0).sum()))
    for target,obj in [('value_accounts',rows),('value_strata',stats),('value_pairs',comp),('value_history',exposures)]:
        pd.DataFrame(obj).to_csv(HERE/(target+'.csv'),index=False)
    s.to_parquet(HERE/'value_weeks.parquet',index=False)
    print(pd.DataFrame(rows).query("clock=='released'")[['model','rule','known','net']].to_string(index=False))


if __name__=='__main__':main()
