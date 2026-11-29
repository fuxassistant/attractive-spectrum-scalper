"""Frozen and released four-action account, saved loss/gain attribution and matched activity."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
SIDE=HERE.parent
sys.path.insert(0,str(SIDE))
from evaluate_actions import get_data,assess

ACTIONS=['follow','inverse_original','inverse_own','wait']
WEIGHTS={'equal':(1.,1.),'loss15':(1.5,1.),'gain15':(1.,1.5)}


class Account:
    def __init__(self):
        d=get_data()
        days=pd.read_parquet(SIDE.parents[1]/'small_bricks/meta.parquet',columns=['origin_id','date'])
        d=d.merge(days,on='origin_id',validate='one_to_one')
        self.d=d;self.t=d.signal_ns.to_numpy();self.fold=d.fold_id.to_numpy();self.i=np.arange(len(d))
        self.old=d.exit_5.to_numpy();self.own=d.exit_inv.to_numpy();self.zero=np.zeros(len(d))
        ef=np.where(self.old>=0,self.old,self.t+901_000_000_000);ei=np.where(self.own>=0,self.own,self.t+901_000_000_000)
        self.reserve=assess.admit(self.t,np.maximum(ef,ei),np.ones(len(d),np.bool_))
        self.cash=np.column_stack([d.follow_5,d.opp_5,d.inverse,self.zero]);self.known=np.isfinite(self.cash[:,:3]).all(1)
        mf=(d.follow_5-d.opp_5).to_numpy()/2;mi=(d.inverse-d.opposite_at_inv).to_numpy()/2
        self.gross=np.column_stack([mf,-mf,mi,self.zero]);self.cost=self.gross-self.cash
        np.testing.assert_array_less(-1e-8,self.cost[np.isfinite(self.cost)])
        assert self.reserve.sum()==12220 and (self.reserve&self.known).sum()==10427
        self.groups=d.groupby(['date','session_bucket','scale','confirmation','side'],sort=False).ngroup().to_numpy()
        self.rows=[];self.weekly=[];self.byact=[];self.thresholds=[];self.head=[];self.fixed_records=[]
        self.released={};self.issued={'origin_id':d.origin_id.to_numpy(),'fold_id':self.fold}

    def week(self,vals,indicator):
        return np.bincount(self.fold[indicator],weights=vals[indicator],minlength=44)

    def matched(self,actions,exposed):
        ids=self.i[exposed];code=self.groups[ids];unique,idx=np.unique(code,return_inverse=True)
        counts=np.bincount(idx)
        expected=np.zeros(len(ids))
        for k in range(4):
            prevalence=np.bincount(idx,weights=actions[ids]==k,minlength=len(unique))/counts
            expected+=prevalence[idx]*self.cash[ids,k]
        return np.bincount(self.fold[ids],weights=expected,minlength=44)

    def run(self,arch,weights,rule,actions,record=False):
        key=f'{arch}_{weights}_{rule}'
        if record:self.issued[key]=actions.astype(np.int8)
        chosen_cash=self.cash[self.i,actions];chosen_gross=self.gross[self.i,actions];chosen_cost=self.cost[self.i,actions]
        active=actions!=3;end=np.where(actions==2,self.own,self.old)
        taken=assess.admit(self.t,end,active)
        if record and weights=='equal':
            self.released[key]=pd.DataFrame(dict(origin_id=self.d.origin_id[taken],action=actions[taken],
                exit=end[taken],net=chosen_cash[taken],gross=chosen_gross[taken],spread=chosen_cost[taken]))
        for release,take in [('reserved',self.reserve&active),('actual',taken)]:
            free=np.ones(len(take),bool) if release=='actual' else self.reserve
            if release=='actual':
                ti=self.i[take];eff=np.where(end[ti]>=0,end[ti],self.t[ti]+901_000_000_000)
                assert np.all(self.t[ti[1:]]>=eff[:-1]);assert (actions[ti]!=3).all()
                free=take | (~active & (self.t>=np.r_[-1,np.maximum.accumulate(np.where(take,np.where(end>=0,end,self.t+901_000_000_000),-1))[:-1]]))
            known_active=take&np.isfinite(chosen_cash)
            # WAIT contributes zero on each common supported opportunity. For the
            # released count only decisions admitted while the controller was free.
            paired=free&self.known
            known_total=self.week(chosen_cash,known_active);known_gross=self.week(chosen_gross,known_active)
            paired_total=self.week(chosen_cash,paired);base=self.cash[:,0]
            loss=np.maximum(-base,0)-np.maximum(-chosen_cash,0)
            gain=np.maximum(chosen_cash,0)-np.maximum(base,0)
            saved=self.week(loss,paired);won=self.week(gain,paired);baseline_here=self.week(base,paired)
            np.testing.assert_allclose(paired_total-baseline_here,saved+won,atol=1e-8)
            if release=='reserved':null=self.matched(actions,paired)
            else:null=np.full(44,np.nan)
            part=dict(model=arch,weights=weights,rule=rule,account=release)
            for k in range(4):
                h=paired&(actions==k)
                self.byact.append(dict(**part,action=ACTIONS[k],paired=int(h.sum()),baseline=base[h].sum(),
                    known_net=chosen_cash[h].sum(),saved_loss=loss[h].sum(),gain_change=gain[h].sum()))
            low,hi=assess.evaluate.ci(known_total);del_low,del_hi=assess.evaluate.ci(paired_total-baseline_here)
            nl,nh=assess.evaluate.ci(paired_total-null) if release=='reserved' else (np.nan,np.nan)
            diff=paired_total-baseline_here
            row=dict(**part,initial_requests=int(active.sum()),free_decisions=int(free.sum()),active=int(take.sum()),
                known_active=int(known_active.sum()),unknown_active=int((take&~np.isfinite(chosen_cash)).sum()),
                total_losses=float(np.maximum(-chosen_cash[known_active],0).sum()),total_gains=float(np.maximum(chosen_cash[known_active],0).sum()),
                waiting_when_free=int((free&~active).sum()),active_fraction=take.sum()/free.sum(),
                follow=int((take&(actions==0)).sum()),inverse_original=int((take&(actions==1)).sum()),
                inverse_own=int((take&(actions==2)).sum()),net=known_total.sum(),mid_gross=known_gross.sum(),
                spread=chosen_cost[known_active].sum(),mean=chosen_cash[known_active].mean() if known_active.any() else np.nan,
                net_lo=low,net_hi=hi,positive_weeks=int((known_total>0).sum()),paired_free=int(paired.sum()),
                paired_net=paired_total.sum(),baseline_same_free=baseline_here.sum(),saved_loss=saved.sum(),gain_change=won.sum(),
                delta_follow_same_free=diff.sum(),delta_same_free_lo=del_low,delta_same_free_hi=del_hi,
                matched_random=null.sum(),delta_random=(paired_total-null).sum(),random_lo=nl,random_hi=nh)
            assert abs(row['net']-(row['mid_gross']-row['spread']))<1e-6
            self.rows.append(row)
            for j in range(44):self.weekly.append(dict(**part,fold=j,net=known_total[j],gross=known_gross[j],
                paired_net=paired_total[j],baseline=baseline_here[j],saved_loss=saved[j],gain_change=won[j],matched_random=null[j]))
            self.loss_weeks[key,release]=self.week(np.maximum(-chosen_cash,0),known_active)
            self.win_weeks[key,release]=self.week(np.maximum(chosen_cash,0),known_active)

    def control(self):
        self.loss_weeks={};self.win_weeks={}
        for k,name in enumerate(ACTIONS):self.run('control','constant',name,np.full(len(self.d),k,int))

    def model(self,arch):
        pred=pd.read_parquet(HERE/arch/'predictions.parquet').set_index('origin_id',verify_integrity=True).loc[self.d.origin_id]
        np.testing.assert_array_equal(pred.fold,self.fold)
        saved=np.column_stack([self.zero,*[pred[k+'_saved'] for k in ACTIONS[1:]]]);gained=np.column_stack([self.zero,*[pred[k+'_gain'] for k in ACTIONS[1:]]])
        assert np.isfinite(saved).all() and np.isfinite(gained).all()
        # Head diagnostic on exactly the same known queued slots. Report units in USD/oz.
        valid=self.reserve&self.known;base=self.cash[valid,0]
        for k,action in enumerate(ACTIONS[1:],1):
            val=self.cash[valid,k]
            for name,forecast,actual in [('saved',saved[valid,k],np.maximum(-base,0)-np.maximum(-val,0)),
                ('gain',gained[valid,k],np.maximum(val,0)-np.maximum(base,0))]:
                self.head.append(dict(model=arch,action=action,component=name,known=len(actual),actual=actual.mean(),
                    predicted=forecast.mean(),spearman=spearmanr(forecast,actual).statistic,mae=np.abs(forecast-actual).mean()))
        for w,(a,b) in WEIGHTS.items():
            score=a*saved+b*gained;best=score[:,:3].argmax(1);margin=score[self.i,best]-score[:,3]
            self.run(arch,w,'voluntary',np.where(margin>=0,best,3),True)
            for coverage in [.25,.50]:
                decisions=np.zeros(len(self.i),int);name='past'+str(round(100*coverage))
                for j in range(44):
                    now=self.fold==j;look=self.reserve&(self.fold>=max(0,j-8))&(self.fold<j)
                    threshold=np.quantile(margin[look],1-coverage) if look.any() else 0.
                    if look.any():assert self.t[look].max()<self.t[now].min()
                    decisions[now]=np.where(margin[now]>=threshold,best[now],3)
                    self.thresholds.append(dict(model=arch,weights=w,rule=name,fold=j,threshold=threshold,
                        past_examples=int(look.sum()),last_prior_signal=int(self.t[look].max()) if look.any() else -1,
                        first_test=int(self.t[now].min()),fraction_now=np.mean(decisions[now&self.reserve]!=3)))
                self.run(arch,w,name,decisions,True)

    def save(self):
        accounts=pd.DataFrame(self.rows);weeks=pd.DataFrame(self.weekly)
        # End-to-end calendar comparison includes extra and displaced opportunities on the free clock.
        for typ in ['actual','reserved']:
            base=weeks[(weeks.model=='control')&(weeks.rule=='follow')&(weeks.account==typ)].set_index('fold').net
            base_loss=self.loss_weeks['control_constant_follow',typ];base_gain=self.win_weeks['control_constant_follow',typ]
            for rid,r in accounts[accounts.account.eq(typ)].iterrows():
                w=weeks[(weeks.model==r.model)&(weeks.weights==r.weights)&(weeks.rule==r.rule)&(weeks.account==typ)].set_index('fold')
                delta=w.net-base;lo,hi=assess.evaluate.ci(delta)
                accounts.loc[rid,['account_delta_follow','account_delta_lo','account_delta_hi']]=[delta.sum(),lo,hi]
                key=f'{r.model}_{r.weights}_{r.rule}'
                loss=base_loss-self.loss_weeks[key,typ];gain=self.win_weeks[key,typ]-base_gain
                np.testing.assert_allclose(loss+gain,delta,atol=1e-7)
                accounts.loc[rid,['account_saved_loss','account_gain_change']]=[loss.sum(),gain.sum()]
        accounts.to_csv(HERE/'accounts.csv',index=False);weeks.to_csv(HERE/'weeks.csv',index=False)
        pd.DataFrame(self.thresholds).to_csv(HERE/'thresholds.csv',index=False)
        pd.DataFrame(self.byact).to_csv(HERE/'decomposition.csv',index=False)
        pd.DataFrame(self.head).to_csv(HERE/'head_diagnostics.csv',index=False)
        pd.DataFrame(self.issued).to_parquet(HERE/'issued_actions.parquet',index=False)
        pd.concat([x.assign(policy=k) for k,x in self.released.items()],ignore_index=True).to_parquet(HERE/'released_equal.parquet',index=False)
        print(accounts.query("weights=='equal' or model=='control'")[['model','rule','account','active','known_active','net','paired_net','saved_loss','gain_change','delta_random']].to_string(index=False))


if __name__=='__main__':
    bank=Account();bank.control()
    for net in ['lstm','ssd']:bank.model(net)
    bank.save()
