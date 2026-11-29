"""Uncapped, matched USD outcomes of the soft-target action contrasts."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE.parent
sys.path.insert(0,str(RUN/'action_gradient'))
from assess import order_book,free_queue,ci


def main():
    d=order_book()
    t=d.signal_ns.to_numpy();e=d.exit_ns.to_numpy()
    f=d.follow.to_numpy();i=d.opp.to_numpy();common=d.common.to_numpy()
    weeks=[];results=[];curves=[]
    for seed,old in [(2411,'direct50'),(6112,'direct50_seed2')]:
        for share in [0,25,100]:
            dest=HERE/'models'/f'tail{share}_{seed}' if share else RUN/'action_gradient/models'/old
            p=pd.read_parquet(dest/'predictions.parquet').set_index('origin_id').loc[d.origin_id]
            assert p.fold.tolist()==d.week.tolist() and p.fold_id.nunique()==44
            learning=pd.read_csv(dest/'learning.csv')
            curves.append(dict(seed=seed,share=share,epochs=len(learning),epoch_mean_gradnorm_median=learning.gradient_norm.median(),
                 epoch_mean_gradnorm_max=learning.gradient_norm.max(),epoch_mean_gradnorm_over2=(learning.gradient_norm>2).sum()))
            for budget in [25,50,75]:
                action=p['action'+str(budget)].to_numpy()
                applied=np.where(action>0,f,i)
                for clock,mask in [('common',common&(action!=0)),('released',free_queue(t,e,action))]:
                    known=mask&np.isfinite(applied)
                    net=np.where(known,applied,0)
                    base_slots=common&np.isfinite(f) if clock=='common' else known
                    diff=np.where(base_slots,net-f,0.)
                    weekly=pd.Series(net).groupby(d.week).sum()
                    daily=pd.Series(net).groupby(d.date).sum()
                    lo,hi=ci(weekly)
                    body=net[np.abs(net)<=4].sum();tail=net[np.abs(net)>4].sum()
                    assert np.isclose(body+tail,net.sum())
                    results.append(dict(seed=seed,tail_share=share,budget=budget,clock=clock,asked=(action!=0).sum(),
                        filled=mask.sum(),known=known.sum(),net=net.sum(),cash_within4=body,cash_over4=tail,
                        cum_losers=diff[f<0].sum(),cum_winners=diff[f>0].sum(),lo=lo,hi=hi,
                        gross_profits=net[net>0].sum(),gross_losses=net[net<0].sum(),exbest=net.sum()-weekly.max(),
                        without_best_day=net.sum()-daily.max(),without_worst_day=net.sum()-daily.min()))
                    weeks.extend(dict(week=w,net=v,seed=seed,tail_share=share,budget=budget,clock=clock) for w,v in weekly.items())
    w=pd.DataFrame(weeks)
    pairs=[]
    for (seed,clock,budget),g in w.groupby(['seed','clock','budget']):
        wide=g.pivot(index='week',columns='tail_share',values='net')
        for share in [25,100]:
            diff=wide[share]-wide[0]
            lo,hi=ci(diff)
            pairs.append(dict(seed=seed,clock=clock,budget=budget,share=share,delta=diff.sum(),lo=lo,hi=hi,
                             wins=(diff>1e-8).sum(),losses=(diff<-1e-8).sum()))
    pd.DataFrame(results).to_csv(HERE/'outcomes.csv',index=False)
    pd.DataFrame(pairs).to_csv(HERE/'paired.csv',index=False)
    pd.DataFrame(curves).to_csv(HERE/'gradients.csv',index=False)
    w.to_csv(HERE/'weeks.csv',index=False)
    print(pd.DataFrame(results).query("clock=='common' and budget==50")[['seed','tail_share','known','net','cash_within4','cash_over4']].round(1).to_string(index=False))


if __name__=='__main__':main()
