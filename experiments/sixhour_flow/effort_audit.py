"""Cross-check target baselines and truncate four real print/brick tapes at a decision."""
import json
import numpy as np
import pandas as pd
from .features import OUT,market_folder,trades_source
from .effort_data import EFFORT,DATA,WINDOWS,windows
from .organizer import DEST


def run():
    src=pd.read_csv(OUT/'micro_scores.csv');new=pd.read_csv(EFFORT/'scores.csv');checks=[]
    for s in ('test','sep'):
        for orig,key in [('sign30','sign'),('reach30','reach'),('swing30','swing')]:
            for cad in ('day','week','frozen'):
                a=src[(src.split==s)&(src.tag==orig)&(src.fit==cad)&(src.tier=='full')].iloc[0]
                b=new[(new.split==s)&(new.target==key)&(new.cadence==cad)&(new.tier=='previous_full')].iloc[0]
                assert a.obs==b.n and np.isclose(a.score,b.loss,rtol=0.,atol=1e-9)
                checks.append(dict(split=s,target=key,fit=cad,n=int(b.n),difference=float(b.loss-a.score)))
    old=pd.read_csv(OUT/'risk_quantiles.csv')
    for s in ('test','sep'):
        for side in ('with','against'):
            a=old[(old.split==s)&(old.target=='30s_mae')&(old.side==side)&(old.q==.8)&(old.method=='flow')].iloc[0]
            b=new[(new.split==s)&(new.target=='q80_risk_'+side)&(new.tier=='previous_full')].iloc[0]
            assert a.n==b.n and np.isclose(a.pinball,b.loss,rtol=0.,atol=1e-9)
            checks.append(dict(split=s,target='q80_risk_'+side,fit='day',n=int(b.n),difference=float(b.loss-a.pinball)))
    verified=[]
    cases=json.loads((OUT/'wave_visual'/'case_index.json').read_text(encoding='utf8'))
    for example in cases:
        day=example['date'];name=day+'.parquet';ev=pd.read_parquet(DEST/name,columns=['uid','decision_ns']);i=(ev.decision_ns-example['decision_ns']).abs().idxmin();u=ev.uid.iat[i];now=int(ev.decision_ns.iat[i]);g=pd.read_parquet(DATA/name).set_index('uid').loc[u]
        tr=pd.read_parquet(trades_source(day),columns=['ts_recv','size']);br=pd.read_parquet(market_folder(day)/'bricks.parquet',filters=[('sc','=',100)],columns=['t','batch'])
        before=tr[tr.ts_recv<=now];prev=br[br.t<=now]
        for w in WINDOWS:
            vol,nprint,n_group,n_brick=windows(before.ts_recv.to_numpy(),np.r_[0,before['size'].to_numpy(dtype='int64').cumsum()],
                prev.t.to_numpy(),np.r_[0,prev.batch.to_numpy(dtype='int64').cumsum()],np.array([now]),w)
            assert g[f'e{w}_volume']==vol[0] and g[f'e{w}_bricks']==n_brick[0] and g[f'e{w}_groups']==n_group[0] and g[f'e{w}_prints']==nprint[0]
            verified.append(dict(date=day,uid=u,seconds=w,contracts=int(vol[0]),groups=int(n_group[0]),bricks=int(n_brick[0]),
                         removed_prints=len(tr)-len(before),removed_renko_groups=len(br)-len(prev)))
    (EFFORT/'verification.json').write_text(json.dumps(dict(calendar=242,decisions=60628,legacy_targets=checks,truncated_tapes=verified),indent=2),encoding='utf8')


if __name__=='__main__':run()
