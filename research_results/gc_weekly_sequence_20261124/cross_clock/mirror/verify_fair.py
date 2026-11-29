"""Independent whole-segment generation with NumPy's MT19937 and the canonical clock."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import labels as original


def main():
    source=original.archive.replay.source_catalog()
    sessions=pd.read_csv(original.OLD/'data/sessions.csv').set_index(['date','symbol'])
    data=pd.read_parquet(HERE/'paths.parquet');data=data[data.real_timer_f.notna()].copy()
    fair=pd.read_parquet(HERE/'fair_paths.parquet').set_index(['origin_id','draw','orientation'])
    ownfile=HERE/'fair_own_paths.parquet'
    own=pd.read_parquet(ownfile).set_index(['origin_id','draw','orientation']) if ownfile.exists() else None
    pick=data[data.fold_id.isin([0,4,8,12,16,20,24,28,32,36,40,43])].groupby('fold_id',group_keys=False).sample(n=1,random_state=713)
    out=[];opposite=[]
    for idx,row in pick.iterrows():
        t0=int(row.signal_ns);stop=int(row.entry_ns)+900_100_000_000
        _,end=original.archive.session_hours.session_bounds_ns(row.date)
        q=pq.read_table(Path(source[row.utc_date][0]['market'])/'quotes.parquet',columns=original.archive.QCOL,
            filters=[('available_ns','>=',int(row.segment_start)),('available_ns','<',end)],use_threads=False)
        d={c:q[c].to_numpy() for c in q.column_names};keep=np.r_[np.diff(d['available_ns'])!=0,True];d={c:x[keep] for c,x in d.items()}
        i,j=next((i,j) for i,j in original.archive.runs(d) if d['available_ns'][i]==row.segment_start)
        t=d['available_ns'][i:j];bid=d['bid_nano'][i:j];ask=d['ask_nano'][i:j]
        j=min(len(t),t.searchsorted(stop,'right')+1);t=t[:j];bid=bid[:j];ask=ask[:j]
        mid=(bid+ask)//2;spr=ask-bid;start=t.searchsorted(t0,'right')-1
        zero=int(sessions.loc[(row.date,row.symbol),'zero'])
        change=np.flatnonzero(np.diff(mid[start:])!=0)+start+1
        increments=np.abs(mid[change]-mid[change-1])
        for draw in [0,5]:
            rng=np.random.RandomState(((int(row.origin_id)+11)*104729+(draw+1)*1301081+6262)%4294967295)
            path=np.cumsum(np.where(rng.randint(0,2,len(increments))>0,increments,-increments))
            shift=np.zeros(len(t),dtype=np.int64)
            # Carry the new synthetic midpoint through original fixed-midpoint BBO updates.
            held=change.searchsorted(np.arange(start,len(t)),side='right')-1
            if len(path):shift[start:]=np.where(held<0,0,path[held.clip(min=0)])
            for orientation in [1,-1]:
                gen=mid.copy();gen[start:]=mid[start]+orientation*shift[start:]
                bb=gen-spr//2;aa=gen+spr//2
                np.testing.assert_array_equal(aa-bb,spr);assert np.all((bb-bid)%100_000_000==0)
                ev,dr=original.clock(t,gen,zero,5.)
                zz=original.make(pick.loc[[idx],['signal_ns','entry_ns','side']],t,bb,aa,ev,dr)
                target=fair.loc[(row.origin_id,draw,orientation)]
                np.testing.assert_allclose([zz['follow'][0],zz['opp'][0],(zz['exit'][0]-row.entry_ns)/1e9],
                    [target.f,target.i,target.duration],atol=1e-11,rtol=0)
                np.testing.assert_equal(zz['trigger'][0],target.trigger)
                out.append(dict(origin_id=row.origin_id,date=row.date,fold=row.fold_id,draw=draw,orientation=orientation,
                                time=zz['exit'][0],follow=target.f,opp=target.i,tick_parity=True))
                if own is not None:
                    opposite_entry=pick.loc[[idx],['signal_ns','entry_ns','side']].copy()
                    opposite_entry['side']=-opposite_entry.side
                    zz2=original.make(opposite_entry,t,bb,aa,ev,dr)
                    ownrow=own.loc[(row.origin_id,draw,orientation)]
                    np.testing.assert_allclose([zz2['follow'][0],zz2['opp'][0],(zz2['exit'][0]-row.entry_ns)/1e9],
                        [ownrow.own_inverse_f,ownrow.own_inverse_i,ownrow.own_inverse_duration],rtol=0,atol=1e-11)
                    np.testing.assert_equal(zz2['trigger'][0],ownrow.own_inverse_trigger)
                    opposite.append(dict(origin_id=row.origin_id,draw=draw,orientation=orientation,
                        orig_exit_ns=zz['exit'][0],inverse_exit_ns=zz2['exit'][0],
                        mechanical_net=target.f,inverse_own_net=ownrow.own_inverse_f))
    pd.DataFrame(out).to_csv(HERE/'fair_independent_replay.csv',index=False)
    if opposite:pd.DataFrame(opposite).to_csv(HERE/'fair_independent_own.csv',index=False)
    print(len(out),'fair scenarios reconstructed independently')


if __name__=='__main__':main()
