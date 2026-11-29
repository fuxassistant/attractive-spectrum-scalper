"""Post-hoc diagnostic: distinguish physical old contact and the cash value of waiting."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from .migration import DEST
from .migration_scores import book
from .scores import account


def run():
    rng=np.random.default_rng(29112026);rows=[];pred=[]
    for bank,file in [('acceptance','paths.parquet'),('elapsed','time_control.parquet')]:
        g=pd.read_parquet(DEST/file).query("scenario=='native100'");cut=g[g.split=='train'].prob.quantile(.25)
        data=account(book(g[g.prob>=cut],'old'));z=data[data.published.ge(0)].copy().reset_index(drop=True)
        z['elapsed']=(z.published-z.signal)/1e9;z['remaining']=(z.deadline-z.published)/60e9
        z['drawdown_proxy']=z.side*(z.old_px-z.new_center)
        z['reached']=z.old_status.eq(1).where(z.old_status.ge(0));z['better']=(z.old>z.close+1e-8).where(z.old.notna()&z.close.notna())
        for target in ['reached','better']:
            valid=z[target].notna();y=z[target].fillna(False).to_numpy(dtype=int);train=valid&z.split.eq('train');constant=y[train].mean();preds={}
            for name,cols in [('constant',[]),('spacing',['separation']),('entry',['prob','elapsed','remaining','side','drawdown_proxy']),
                              ('entry_spacing',['prob','elapsed','remaining','side','drawdown_proxy','separation'])]:
                if not cols:p=np.full(len(z),constant)
                else:
                    x=z[cols].to_numpy();scale=StandardScaler().fit(x[train]);x=scale.transform(x).clip(-6,6)
                    clf=LogisticRegression(C=.5,solver='lbfgs').fit(x[train],y[train]);p=clf.predict_proba(x)[:,1]
                preds[name]=p;ref=preds['entry'] if name=='entry_spacing' else preds['constant']
                for split,f in z[valid].groupby('split'):
                    ii=f.index;yy=y[ii];pp=p[ii];delta=(p[ii]-yy)**2-(ref[ii]-yy)**2
                    week=pd.to_datetime(f.day).dt.to_period('W-SUN');s=pd.DataFrame({'week':week.to_numpy(),'diff':delta}).groupby('week').agg(n=('diff','size'),s=('diff','sum'))
                    n=len(s);start=rng.integers(n,size=(3000,max(1,(n+1)//2)));ind=((start[:,:,None]+np.arange(2))%n).reshape(len(start),-1)[:,:n]
                    ci=np.quantile(s.s.to_numpy()[ind].sum(axis=1)/s.n.to_numpy()[ind].sum(axis=1),[.025,.975]) if n>=4 else [np.nan]*2
                    rows.append(dict(bank=bank,target=target,model=name,split=split,n=len(ii),weeks=n,prevalence=yy.mean(),
                        auc=roc_auc_score(yy,pp) if len(np.unique(yy))>1 else np.nan,brier=np.mean((pp-yy)**2),
                        reference='entry' if name=='entry_spacing' else 'constant',delta=delta.mean(),lo=ci[0],hi=ci[1]))
                    pred.extend(dict(bank=bank,target=target,model=name,id=z.at[i,'id'],split=split,pred=p[i],observed=int(y[i])) for i in ii)
    pd.DataFrame(rows).to_csv(DEST/'reach_metrics.csv',index=False);pd.DataFrame(pred).to_parquet(DEST/'reach_predictions.parquet',index=False)


if __name__=='__main__':run()
