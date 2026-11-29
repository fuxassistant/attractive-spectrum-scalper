"""Exploratory overlay using only named scheduled times already present in the workspace."""
import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.levels import DATED,schedule
from .paths import OUT,BASE,NS,LAT,tape,index_at
from .scores import choose,summarize

EVENTS={k for k,_,_ in DATED}


def run():
    folder=OUT/'calendar';folder.mkdir(exist_ok=True)
    f=pd.concat([pd.read_parquet(OUT/'paths.parquet'),pd.read_parquet(OUT/'forward/paths.parquet')],ignore_index=True)
    f=f.query("cap==4 and split!='train'").copy();cut=pd.read_parquet(BASE/'predictions.parquet').query("model=='geometry' and split=='train'").prob.quantile(.25);f=f[f.prob>=cut].copy()
    cal=pd.read_csv(BASE.parent/'session_poi_profile/sessions.csv')[['day','split']];s=pd.DataFrame(json.loads((OUT.parent/'sixhour_forward/inputs/contract_census.json').read_text()))
    cal=pd.concat([cal,s[['date']].rename(columns={'date':'day'}).assign(split='sept')]);daily=[]
    for day,g in f.groupby('day'):
        events=[(int(t),'+'.join(n for n in name.split('+') if n in EVENTS)) for t,name in schedule(day) if any(n in EVENTS for n in name.split('+'))]
        data=tape(day) if events else None
        for r in g.itertuples():
            base=dict(id=r.id,day=day,split=r.split,signal=r.signal,contact=r.contact,arm='close',
                entry_embargo=False,return_embargo=False,next_release=-1,release_name='',release_seconds=np.nan,close_near=False)
            for name in ('close','next','trail'):
                base[name]=getattr(r,name);base[name+'_end']=getattr(r,name+'_end');base[name+'_capped']=base[name];base[name+'_capped_end']=base[name+'_end'];base[name+'_forced']=False
            if not events:daily.append(base);continue
            raw,t,b,a,seg=data
            for stamp,event in events:
                start=stamp-300*NS;stop=stamp+60*NS
                base['entry_embargo']|=start<=r.signal<stop
                if r.contact>=0 and start<=r.contact<stop:
                    base.update(return_embargo=True,release_seconds=(stamp-r.contact)/NS,release_name=event)
                sunset=stamp-5*NS
                if r.signal+LAT>=sunset or r.deadline<=sunset:continue
                ei=index_at(raw,t,seg,r.signal+LAT);di=index_at(raw,t,seg,sunset);xi=index_at(raw,t,seg,sunset+LAT)
                if min(ei,di,xi)<0 or seg[ei]!=seg[di] or seg[di]!=seg[xi]:continue
                entry=(a[ei] if r.side==1 else b[ei])/10.;out=(b[xi] if r.side==1 else a[xi])/10.;cash=r.side*(out-entry)
                for name in ('close','next','trail'):
                    # A triggered order is left to settle. A supported flat action may predate a later feed break.
                    end=base[name+'_capped_end'];trigger=end-LAT if end>=0 else r.deadline
                    if trigger<=sunset:continue
                    base[name+'_capped'],base[name+'_capped_end'],base[name+'_forced']=cash,sunset+LAT,True
            daily.append(base)
    f=pd.DataFrame(daily);f.to_parquet(folder/'decisions.parquet',index=False);results=[];release_rows=[]
    for split,g in f.groupby('split'):
        days=cal.loc[cal.split==split,'day']
        for name in ['close','next','trail']:
            for rule in ['plain','avoid_hold_near','flatten_5s','entry_and_flatten']:
                z=g.copy();z['arm']=name;z['pnl']=z[name];z['end']=z[name+'_end']
                if rule=='avoid_hold_near':
                    current=z.return_embargo;z.loc[current,'pnl']=z.loc[current,'close'];z.loc[current,'end']=z.loc[current,'close_end']
                if rule in ('flatten_5s','entry_and_flatten'):
                    z['pnl']=z[name+'_capped'];z['end']=z[name+'_capped_end']
                if rule=='entry_and_flatten':z=z[~z.entry_embargo]
                stat,led,w=summarize(z,days)
                results.append(dict(split=split,arm=name,rule=rule,**stat,embargoed_entries=g.entry_embargo.sum(),
                    decisions_in_window=int(led.return_embargo.sum()),forced_open=int(led[name+'_forced'].sum())))
                if name in ('next','trail') and rule=='plain':
                    for r in led[led.return_embargo].itertuples():
                        release_rows.append(dict(id=r.id,day=r.day,split=split,arm=name,event=r.release_name,seconds_before=r.release_seconds,
                            near_immediate=r.close,held=r.pnl,delta_close=r.close-r.pnl))
    pd.DataFrame(results).to_csv(folder/'scores.csv',index=False);pd.DataFrame(release_rows).to_csv(folder/'affected_contacts.csv',index=False)


if __name__=='__main__':run()
