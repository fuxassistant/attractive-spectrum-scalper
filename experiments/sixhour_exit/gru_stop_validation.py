"""Independent target event and ridge prediction checks for the stop decision branch."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.small_take_player.inputs import book
from .gru_stop_state import ROOT,BASE,BASIC,CONTEXT,TAPE,NS


def run():
    f=pd.read_parquet(ROOT/'states.parquet');p=pd.read_parquet(ROOT/'forecasts.parquet');dates=json.loads((ROOT/'prefix_audit.json').read_text())['dates'];tested=[]
    for day in dates:
        q=book(day);t=q.available_ns.to_numpy();b=q.bid_nano.to_numpy()/1e9;a=q.ask_nano.to_numpy()/1e9
        valid=q.valid.to_numpy()&(b>0)&(a>b)&q.bid_size.gt(0).to_numpy()&q.ask_size.gt(0).to_numpy();ep=q.epoch.to_numpy()
        seg=np.where(valid,np.cumsum(np.r_[True,(np.diff(t)>15*NS)|(np.diff(ep)!=0)|(valid[1:]!=valid[:-1])]),-1)
        for r in f[f.day.eq(day)].itertuples():
            i=t.searchsorted(r.now,'right')-1;assert i>=0 and t[i]==r.now
            j=t.searchsorted(r.hold_end,'right')-1;side_px=b if r.side==1 else a;flag=-2
            if j>=i:
                same=seg[i:j+1]==seg[i];bad=np.flatnonzero(~same);end=i+(bad[0] if len(bad) else len(same))
                move=r.side*(side_px[i:end]-side_px[i]);cross=np.flatnonzero(np.abs(move)>=r.scale-1e-8)
                if len(cross):flag=int(np.sign(move[cross[0]]))
                elif seg[j]==seg[i] and t[-1]>=r.hold_end:flag=0
            assert r.future_first_g==flag,(r.day,r.entry,flag,r.future_first_g);tested.append(r.entry)
    calendar=pd.to_datetime(pd.read_csv(BASE/'calendar.csv').day,utc=True).astype('int64').to_numpy();dtime=pd.to_datetime(f.day,utc=True).astype('int64')
    refs=p[p.n_train.ge(80)&p.day.ge('2026-04-01')].groupby(['view','cadence'],group_keys=False).sample(n=4,random_state=29063);max_error=0.
    for r in refs.itertuples():
        # Same fit derived from the augmented normal equation and only rows already mature at the historical cut.
        use=dtime.lt(r.cutoff)&f.mature.lt(r.cutoff)&f.hold.notna()&f.close.notna();past=calendar[calendar<r.cutoff]
        if r.cadence!='frozen' and len(past)>90:use &= dtime.ge(past[-90]);
        assert int(use.sum())==r.n_train and f.mature[use].max()==r.latest
        fields=BASIC if r.view=='protection' else BASIC+CONTEXT+TAPE
        design=f[fields].copy();phase=design.pop('phase');design['phase2']=phase.eq(2).astype(float);design['phase3']=phase.eq(3).astype(float)
        past_x=design[use];center=past_x.median().fillna(0.);width=(past_x.quantile(.75)-past_x.quantile(.25)).replace(0.,1.).fillna(1.)
        def matrix(frame):return np.column_stack([((frame.fillna(center)-center)/width).clip(-5,5).to_numpy(),frame.isna().to_numpy(float)])
        x=matrix(past_x);test=matrix(design[f.entry.eq(r.entry)])[0];origin=x.mean(axis=0);x=x-origin;test=test-origin
        cash=((f.close-f.hold)/f.scale)[use].to_numpy();check=[]
        for y,estimate in [(cash,r.ev),(np.clip(cash,-4,4),r.clipped_ev)]:
            beta=np.linalg.solve(x.T@x+30*np.eye(x.shape[1]),x.T@(y-y.mean()));expected=y.mean()+test@beta;check.append(abs(expected-estimate))
        max_error=max(max_error,max(check));assert max_error<1e-7
    (ROOT/'independent.json').write_text(json.dumps(dict(raw_risk_dates=dates,raw_risk_events=len(tested),raw_risk_errors=0,ridge_rows=len(refs),
           raw_and_clipped_independently_recalculated=2*len(refs),max_abs_ridge_error=max_error),indent=2))


if __name__=='__main__':
    with threadpool_limits(1):run()
