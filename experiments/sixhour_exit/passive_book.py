"""What the participant could actually see on its BBO *before* submitting the order."""
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .passive import DEST,NS,signals

BOOK=['own_lots','opposite_lots','display_imbalance','fixed_best_age30','price_changes1','price_changes5',
      'own_change1','own_change5','own_churn1','own_churn5']


def one_day(pair):
    day,g=pair;q=book(day);t=q.available_ns.to_numpy();bs=q.bid_size.to_numpy();az=q.ask_size.to_numpy()
    bp=q.bid_nano.to_numpy();ap=q.ask_nano.to_numpy();ep=q.epoch.to_numpy();good=q.valid.to_numpy()&(bs>0)&(az>0)&(ap>bp)&(bp>0)
    edge=np.r_[True,(np.diff(ep)!=0)|(np.diff(t)>15*NS)|(good[1:]!=good[:-1])];seg=np.where(good,np.cumsum(edge),-1)
    out=[]
    for r in g.itertuples():
        i=t.searchsorted(r.signal,'right')-1;rec=dict(id=r.id,signal=r.signal,side=r.side,date=day)
        if i<0 or seg[i]<0 or r.signal-t[i]>15*NS:out.append(rec);continue
        amt,other,px=(bs,az,bp) if r.side==1 else (az,bs,ap)
        rec.update(own_lots=int(amt[i]),opposite_lots=int(other[i]),display_imbalance=(float(amt[i])-float(other[i]))/(amt[i]+other[i]))
        for sec in (1,5,30):
            k=t.searchsorted(r.signal-sec*NS,'right')-1
            if k<0 or seg[k]!=seg[i] or r.signal-sec*NS-t[k]>15*NS:continue
            vals=px[k:i+1];changes=np.flatnonzero(vals[1:]!=vals[:-1])+1
            if sec==30:
                rec['fixed_best_age30']=(r.signal-t[k+changes[-1]])/NS if len(changes) else 30.;continue
            rec['price_changes'+str(sec)]=len(changes)
            if not len(changes):
                qs=amt[k:i+1].astype(float);rec['own_change'+str(sec)]=qs[-1]-qs[0];rec['own_churn'+str(sec)]=np.abs(np.diff(qs)).sum()
        out.append(rec)
    return out


def run():
    f=signals();out=[]
    with ThreadPoolExecutor(2) as pool:
        for part in pool.map(one_day,f.groupby('day')):out.extend(part)
    z=pd.DataFrame(out);assert not z.id.duplicated().any() and len(z)==len(f)
    z.to_parquet(DEST/'visible_best.parquet',index=False)
    receipt=dict(signals=len(z),nonmissing={col:int(z[col].notna().sum()) for col in BOOK},
          scope='Available at decision_ns, same price lifespan and size changes require continuous valid order-book coverage.')
    (DEST/'visible_best_coverage.json').write_text(json.dumps(receipt,indent=2))


if __name__=='__main__':run()
