"""Assess reach, direction, and one-position executable economics separately."""
import json
import numpy as np
import pandas as pd
from numba import njit
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata

from train import BANK, BASE, HEADS, OUT


def load():
    meta = pd.read_parquet(BANK/"meta.parquet")
    paths = pd.read_parquet(BASE/"paths.parquet")
    frame = meta[meta.fold_id>=0].merge(paths.drop(columns=[c for c in paths if c in meta and c!="origin_id"]),
                                        on="origin_id",validate="one_to_one")
    priority = pd.read_parquet(BANK.parent/"evaluation/ledger.parquet",columns=["origin_id","priority"])
    frame=frame.merge(priority,on="origin_id",validate="one_to_one")
    frame=frame.sort_values(["signal_ns","priority","origin_id"]).reset_index(drop=True)
    pred=pd.read_parquet(OUT/"predictions.parquet")
    assert len(frame)==44200 and len(pred)==len(frame)*6
    return frame, {name:g.set_index("origin_id",verify_integrity=True).loc[frame.origin_id].reset_index()
                   for name,g in pred.groupby("model")}


def target(d,head,level=8,horizon=15):
    if head=="first":
        return d[f"race{level}_{horizon}"].map({"LONG":1., "SHORT":0.}).to_numpy()
    return d[f"{head}_state{level}_{horizon}"].map({"HIT":1., "MISS":0.}).to_numpy()


def block_indices():
    rng=np.random.default_rng(2715)
    return ((rng.integers(0,44,size=(3000,11))[:,:,None]+np.arange(4))%44).reshape(3000,44)


def within_auc(y,p,strata):
    positive_sum,pairs,coverage=0.,0,0
    for ids in strata:
        ids=ids[np.isfinite(y[ids])]
        yy=y[ids].astype(bool)
        n1,n0=int(yy.sum()),int((~yy).sum())
        if n0 and n1:
            positive_sum+=rankdata(p[ids])[yy].sum()-n1*(n1+1)/2
            pairs+=n1*n0
            coverage+=n1+n0
    return positive_sum/pairs,pairs,coverage


def skill(d,models):
    rows, comparisons, blocks = [], [], []
    idx = block_indices()
    w=d.fold_id.to_numpy()
    strata = list(d.groupby(["fold_id","scale","family","session_bucket"]).indices.values())
    for head in HEADS:
        y=target(d,head)
        mask=np.isfinite(y)
        den=np.bincount(w[mask],minlength=44)
        sums={}
        for name, pred in models.items():
            p=pred[f"p_{head}"].to_numpy()
            cond,n_pairs,cov=within_auc(y,p,strata)
            losses=(p[mask]-y[mask])**2
            sums[name]=np.bincount(w[mask],weights=losses,minlength=44)
            rows.append(dict(model=name,head=head,known=int(mask.sum()),positives=int(y[mask].sum()),rate=y[mask].mean(),
                             p_mean=p[mask].mean(),auc=roc_auc_score(y[mask],p[mask]),brier=losses.mean(),
                             within_auc=cond,within_pairs=n_pairs,within_coverage=cov))
            for i in range(4):
                cell=mask & (w//11==i)
                blocks.append(dict(block=i+1,model=name,head=head,n=int(cell.sum()),
                                   auc=roc_auc_score(y[cell],p[cell]),brier=np.mean((y[cell]-p[cell])**2)))
        comparisons_list=[("context_prior","prior"),("base","context_prior"),("reversal","base"),
                          ("timing","reversal"),("map","timing"),("map","base"),("map","prior")]
        for name,control in comparisons_list:
            diff=sums[control]-sums[name]
            low,high=np.quantile(diff[idx].sum(1)/den[idx].sum(1),[.025,.975])
            comparisons.append(dict(head=head,model=name,control=control,delta_brier_positive_good=diff.sum()/den.sum(),
                                    lo=low,hi=high))
    pd.DataFrame(rows).to_csv(OUT/"skill.csv",index=False)
    pd.DataFrame(comparisons).to_csv(OUT/"skill_pairs.csv",index=False)
    pd.DataFrame(blocks).to_csv(OUT/"periods.csv",index=False)


def profiles(d,models):
    # Calibrate transfer of the eight-dollar score to an entire monotone time/magnitude surface.
    # Conservative 30-minute complete paths for calibration. Evaluation uses every known label.
    levels,horizons=[4,8,12],[5,15,30]
    grid=[(level,h) for level in levels for h in horizons]
    week=d.fold_id.to_numpy()
    maturity=d.entry_ns.to_numpy()+1800_100_000_000
    complete=d.support_end_ns.ge(d.entry_ns+1800_000_000_000).to_numpy() & d.entry_ns.ge(0).to_numpy()
    rows,profiles_out=[],[]
    for head in ["long","short"]:
        obs=np.column_stack([target(d,head,*cell) for cell in grid])
        for name in ["base","map"]:
            score=models[name][f"p_{head}"].to_numpy()
            fit_pred=np.full_like(obs,np.nan)
            fit_prior=np.full_like(obs,np.nan)
            bins=np.full(len(obs),-1)
            for fold in range(4,44):
                now=week==fold
                past=(week<fold) & complete & (maturity<d.loc[now,"signal_ns"].min()) & np.isfinite(obs).all(axis=1)
                edges=np.quantile(score[past],[.25,.5,.75])
                groups=np.searchsorted(edges,score,side="left")
                bins[now]=groups[now]
                prior=obs[past].mean(axis=0)
                fit_prior[now]=prior
                for group in range(4):
                    train=past & (groups==group)
                    fit_pred[now & (groups==group)]=(obs[train].sum(axis=0)+40*prior)/(train.sum()+40)
            trained=bins>=0
            cube=fit_pred[trained].reshape((-1,3,3))
            assert (np.diff(cube,axis=1)<=1e-9).all() and (np.diff(cube,axis=2)>=-1e-9).all()
            for j,(level,h) in enumerate(grid):
                known=trained & np.isfinite(obs[:,j])
                y=obs[known,j]
                p=fit_pred[known,j]
                baseline=fit_prior[known,j]
                rows.append(dict(model=name,head=head,level=level,horizon=h,n=int(known.sum()),rate=y.mean(),
                                 p_mean=p.mean(),auc=roc_auc_score(y,p),brier=((y-p)**2).mean(),
                                 prior_brier=((y-baseline)**2).mean()))
                for group in range(4):
                    cell=known & (bins==group)
                    profiles_out.append(dict(model=name,head=head,level=level,horizon=h,quartile=group+1,n=int(cell.sum()),
                                    actual=obs[cell,j].mean(),predicted=fit_pred[cell,j].mean()))
    pd.DataFrame(rows).to_csv(OUT/"time_transfer.csv",index=False)
    pd.DataFrame(profiles_out).to_csv(OUT/"time_profiles.csv",index=False)


@njit
def account(signal,entry,long_end,short_end,action):
    chosen=np.zeros(len(signal),np.bool_)
    free=-1
    for i in range(len(chosen)):
        if action[i]!=0 and signal[i]>=free:
            chosen[i]=True
            end=long_end[i] if action[i]==1 else short_end[i]
            free=end if end>=0 else max(entry[i]+900_100_000_000,signal[i]+900_200_000_000)
    return chosen


def metaplayer(d, forecasts, folds=range(8,44), destination=OUT/"meta_predictions.parquet"):
    keys=["scale","family","side"]
    scale=d[keys].copy()
    week=d.fold_id.to_numpy()
    expiry=d.entry_ns.to_numpy()+900_100_000_000
    known=d.long_cash.notna().to_numpy() & d.short_cash.notna().to_numpy()
    actions={}
    predictions=[]
    for kind in ["meta_mechanic","meta_map"]:
        choices=np.zeros(len(d),int)
        for fold in folds:
            now=week==fold
            past=(week>=fold-8)&(week<fold)&known&(expiry<d.loc[now,"signal_ns"].min())
            values=[]
            for side in ["long","short"]:
                score=forecasts[f"p_{side}"].to_numpy()
                share=(forecasts.p_first if side=="long" else 1-forecasts.p_first).to_numpy()
                x=scale.assign(reach=score>np.median(score[past]), first=share>.5,
                               value=d[f"{side}_cash"].to_numpy())
                mu=x.loc[past,"value"].mean()
                train=x[past]
                primary=train.groupby(keys).value.agg(["sum","size"]).reset_index()
                primary["mean"]=(primary["sum"]+40*mu)/(primary["size"]+40)
                expected=x.loc[now,keys].merge(primary,on=keys,how="left",sort=False)["mean"].fillna(mu).to_numpy()
                if kind=="meta_map":
                    context=keys+["reach","first"]
                    hist=train.groupby(context).value.agg(["sum","size"]).reset_index()
                    here=x.loc[now,context].merge(hist,on=context,how="left",sort=False)
                    expected=(here["sum"].fillna(0).to_numpy()+40*expected)/(here["size"].fillna(0).to_numpy()+40)
                values.append(expected)
            left,right=values
            choices[now]=np.where(np.maximum(left,right)>0,np.where(left>right,1,-1),0)
            predictions.append(pd.DataFrame(dict(model=kind,origin_id=d.loc[now,"origin_id"],fold_id=fold,
                                                  expected_long=left,expected_short=right,action=choices[now],
                                                  train_n=int(past.sum()),last_label_ns=int(expiry[past].max()))))
        actions[kind]=choices
    pd.concat(predictions,ignore_index=True).to_parquet(destination,index=False)
    return actions


def economics(d,models):
    signal,entry=d.signal_ns.to_numpy(),d.entry_ns.to_numpy()
    end_l,end_s=d.long_exit_ns.to_numpy(),d.short_exit_ns.to_numpy()
    l,s=d.long_cash.to_numpy(),d.short_cash.to_numpy()
    w=d.fold_id.to_numpy()
    fixed=~d.date.isin(d.loc[~np.isfinite(l) | ~np.isfinite(s),"date"]).to_numpy()
    actions={"wait":np.zeros(len(d),dtype=int),"mechanic":d.side.to_numpy(),"long":np.ones(len(d),int),
             "short":-np.ones(len(d),int)}
    for name,p in models.items():
        score=p.p_first.to_numpy()
        actions[name]=np.select([score>.55,score<.45],[1,-1],default=0)
    actions.update(metaplayer(d,models["map"]))
    def simulate(a):
        chosen=account(signal,entry,end_l,end_s,a)
        cash=np.where(a==1,l,s)
        known=chosen & np.isfinite(cash)
        def sums(select):
            return np.bincount(w[select],weights=cash[select],minlength=44)
        return chosen,cash,known,sums(known),sums(known & fixed)
    numbers,ledgers,weekly,full={},{},{},{}
    for name,a in actions.items():
        slots,cash,known,weekly[name],full[name]=simulate(a)
        eq=np.r_[0.,cash[known].cumsum()]
        numbers[name]=dict(policy=name,requests=int((a!=0).sum()),admitted=int(slots.sum()),
                    long=int(((a==1)&slots).sum()),known=int(known.sum()),unknown=int((slots&~known).sum()),
                    cash=weekly[name].sum(),dd_known=(np.maximum.accumulate(eq)-eq).max(),full_cash=full[name].sum(),
                    complete_dates=d.loc[fixed,"date"].nunique(),full_known=int((slots&fixed).sum()))
        ledgers[name]=d.loc[slots,["origin_id","date","fold_id","signal_ns"]].assign(action=a[slots],
                              policy=name,cash=cash[slots],exit_ns=np.where(a[slots]==1,end_l[slots],end_s[slots]))
    rng=np.random.default_rng(2716)
    strata=list(d.groupby(["fold_id","family","scale","session_bucket"]).indices.values())
    rows=[]
    for policy,controls in [("map",["base","timing","mechanic","wait"]),
                            ("meta_map",["meta_mechanic","wait"])]:
        a=actions[policy]
        draws,full_draws=[],[]
        for _ in range(400):
            null=a.copy()
            for ids in strata:
                null[ids]=rng.permutation(a[ids])
            _,_,_,weeks,complete=simulate(null)
            draws.append(weeks)
            full_draws.append(complete)
        for scope,table,random in [("known",weekly,np.asarray(draws)),("complete",full,np.asarray(full_draws))]:
            label=policy+"_matched_random"
            table[label]=random.mean(axis=0)
            for ctl in [label,*controls]:
                diff=table[policy]-table[ctl]
                low,hi=np.quantile(diff[block_indices()].sum(axis=1),[.025,.975])
                rows.append(dict(scope=scope,control=ctl,model=policy,cash=table[policy].sum(),control_cash=table[ctl].sum(),
                                 delta=diff.sum(),lo=low,hi=hi,without_best=diff.sum()-diff.max(),
                                 null_p=(1+(random.sum(1)>=table[policy].sum()-1e-7).sum())/(1+len(random))
                                         if ctl==label else np.nan))
    for scope,table in [("known",weekly),("complete",full)]:
        pd.DataFrame(table).rename_axis("fold_id").to_csv(OUT/f"weeks_{scope}.csv")
    pd.DataFrame(rows).to_csv(OUT/"money_pairs.csv",index=False)
    pd.DataFrame(numbers.values()).to_csv(OUT/"accounts.csv",index=False)
    pd.concat(ledgers.values(),ignore_index=True).to_parquet(OUT/"ledger.parquet",index=False)


if __name__=="__main__":
    frame,forecasts=load()
    skill(frame,forecasts)
    profiles(frame,forecasts)
    economics(frame,forecasts)
