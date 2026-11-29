"""Price every open frozen-phase position and its risk using the native liquidation side."""
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from .phase_stress import panel,plans,CUTS
from .quarter_build import QUARTER
from .first_waves import WAVES
from .native_first import WAVES as EXACT_WAVES
from .features import NS
from .poc import execute


def run():
    panes=panel();rules=plans(panes,False);m=[]
    for source,origin in [('sampled','sampled'),('native','sampled'),('native','native')]:
        p=panes[source,'edge','paired'];p=p[p.date>='2026-04-01'].copy();p['choice']=p.phase.map(rules[origin,CUTS[-1]]);p=p[p.choice!=0].copy();m.append(p.assign(origin=origin))
    events=pd.concat(m,ignore_index=True);rows=[];lags=NS//10
    for day,part in events.groupby('date'):
        data=tape(day);raw,t,b,a,seg=data;dirs={'sampled':WAVES,'native':EXACT_WAVES}
        cs={s:pd.read_parquet(dirs[s]/(day+'.parquet')).set_index('uid') for s in part.source.unique()}
        for r in part.itertuples():
            src=cs[r.source].loc[r.uid];now=r.decision_ns;end=r.release-350_000_000;side=r.toward*r.choice
            cash,closed,why=execute(*data,now,side,end,src.center,r.width,r.width,False,lags)
            saved=r.phase_end_real_pass_100 if r.choice==1 else r.phase_end_real_reflect_100;assert np.isclose(cash,saved,equal_nan=True)
            x=dict(source=r.source,origin=r.origin,date=day,split=r.split,uid=r.uid,phase=r.phase,decision_ns=now,side=side,choose=r.choice,
                  supported=r.supported,net=cash,why=why,width=r.width,stop_room=r.width+r.choice*r.offset+r.spread/2)
            if np.isfinite(cash):
                i=index_at(raw,t,seg,now+lags);k=index_at(raw,t,seg,closed);assert i>=0 and k>=i and (seg[i:k+1]==seg[i]).all()
                opening=(a[i] if side==1 else b[i])/10.;quotes=(b[i:k+1] if side==1 else a[i:k+1])/10.;z=np.r_[0.,side*(quotes-opening)]
                assert np.isclose(z[-1],cash)
                x.update(mae=-np.min(z),mfe=np.max(z),draw=np.max(np.maximum.accumulate(z)-z),duration=(closed-now-lags)/NS,
                         open=opening,close=quotes[-1],initial_spread=(a[i]-b[i])/10.)
            rows.append(x)
    f=pd.DataFrame(rows);f.to_parquet(QUARTER/'frozen_marks.parquet',index=False,compression='zstd');out=[];dd=[]
    for (source,origin,s),g in f.groupby(['source','origin','split']):
        q=g[g.supported&g.net.notna()];v=q.net;day_draw=[]
        for date,p in g.groupby('date'):
            if p.net.isna().any() or not p.supported.all():continue
            equity=peak=draw=0.
            for leg in p.sort_values('decision_ns').itertuples():
                draw=max(draw,leg.draw,peak-(equity-leg.mae));peak=max(peak,equity+leg.mfe);equity+=leg.net
            day_draw.append(draw);dd.append(dict(source=source,origin=origin,split=s,date=date,draw=draw,net=equity))
        out.append(dict(source=source,origin=origin,split=s,attempts=len(g),known=len(q),paid_positive=sum(v>1e-8),
                    mean_win=v[v>1e-8].mean(),mean_loss=v[v<-1e-8].mean(),median_time_s=q.duration.median(),q90_time_s=q.duration.quantile(.9),
                    median_width=q.width.median(),risk_q80=q.mae.quantile(.80),risk_q95=q.mae.quantile(.95),worst_open=-q.mae.max(),worst_closed=v.min(),
                    worst_intraday=max(day_draw) if day_draw else np.nan,targets=sum(q.why==1),stops=sum(q.why==2),expiry=sum(q.why==0),
                    mean_arrival_spread=q.initial_spread.mean(),risk_unit_worst=(v/np.maximum(1,q.stop_room)).min()))
    pd.DataFrame(out).to_csv(QUARTER/'frozen_risk.csv',index=False);pd.DataFrame(dd).to_csv(QUARTER/'frozen_days_draw.csv',index=False)


if __name__=='__main__':run()
