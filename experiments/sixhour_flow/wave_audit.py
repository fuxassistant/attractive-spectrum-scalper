"""Read only actually available prices up to the first touch and independently reconstruct both market orders."""
import json
import numpy as np
import pandas as pd
from experiments.brick_risk_player.build import tape
from experiments.landmark_level_routes.paths import index_at
from experiments.session_poi_profile.build import boundaries,PHASES
from .features import NS,market_folder
from .wave_visual import VIS
from .first_waves import WAVES,wave,SCALES,KEYS


def run():
    assert (VIS/'blind_review.json').exists()
    cases=pd.read_json(VIS/'case_index.json',convert_dates=False);result=[]
    for ex in cases.itertuples():
        q=pd.read_parquet(WAVES/(ex.date+'.parquet'));r=q.loc[q.uid.eq(ex.uid)].iloc[0];now=int(r.decision_ns);deadline=int(r.deadline)
        clocks=boundaries(ex.date);idx=PHASES.index(ex.phase);folder=market_folder(ex.date)
        seconds=pd.read_parquet(folder/'seconds.parquet',columns=['t','bid','ask','seg']);prefix=seconds[seconds.t<=now]
        prev=prefix[(prefix.t>=clocks[idx-1])&(prefix.t<clocks[idx])];m=(prev.bid+prev.ask)/2
        c=m.max() if ex.outward==1 else m.min();assert np.isclose(c,ex.center)
        raw,t,b,a,sg=tape(ex.date);upto=t.searchsorted(now,'right');clock_i=index_at(raw,t,sg,clocks[idx]);i=index_at(raw,t,sg,now)
        seen=(a[clock_i:upto]+b[clock_i:upto])/20.;found=np.flatnonzero(abs(seen-c)<=.75+1e-8)
        assert len(found) and max(clocks[idx],t[clock_i+found[0]])==now
        assert (sg[clock_i:upto]==sg[i]).all()
        hist=t.searchsorted(now-1800*NS,'left');k=t.searchsorted(now,'left');previous=(a[hist:k]+b[hist:k])/20.
        pre=np.flatnonzero((abs(previous-c)>.75+1e-8)&(sg[hist:k]==sg[i]));dr=1 if previous[pre[-1]]<c else -1
        assert dr==r.toward
        br=pd.read_parquet(folder/'bricks.parquet',columns=['sc','t','px','di','seg']);bars=br[br.t<now];group=prefix.seg.iat[-1]
        for sc in SCALES:
            sub=bars[bars.sc==sc];args=tuple(sub[col].to_numpy() for col in ['t','px','di','seg'])
            w=wave(args,now,sc/100,group,dr,c)
            np.testing.assert_allclose([w[k] for k in KEYS],[r[f'r{sc}_{k}'] for k in KEYS],equal_nan=True)
        ans=dict(case=ex.case_id,date=ex.date,side=dr,center=c,physical=None,physical_seconds=None,class_midpoint=None,
                 signal=now,prefix_wave_features=2*len(KEYS),removed_quote_rows=len(t)-upto,removed_brick_rows=len(br)-len(bars))
        k=t.searchsorted(deadline,'right');path=(b[i:k]+a[i:k])/20.;continuous=np.cumprod(sg[i:k]==sg[i]).astype(bool);path=path[continuous]
        hit=np.flatnonzero(abs(path-c)>=2.-1e-7)
        known_end=index_at(raw,t,sg,deadline);physical=np.nan
        if len(hit):
            h=hit[0];physical=np.sign(dr*(path[h]-c));ans['class_midpoint']=path[h];ans['physical_seconds']=(max(t[i+h],now)-now)/NS
        elif known_end>=i and sg[known_end]==sg[i]:physical=0.
        assert np.isclose(physical,r.real_class,equal_nan=True);ans['physical']=None if np.isnan(physical) else int(physical)
        lag=NS//10;entry=now+lag;j=index_at(raw,t,sg,entry)
        for tag,side in [('pass',dr),('reflect',-dr)]:
            actual=r['real_'+tag]
            if not np.isfinite(actual):ans[tag]={'unknown':True};continue
            assert j>=i and sg[j]==sg[i]
            op=(a[j] if side==1 else b[j])/10.;pp=(b[j:k] if side==1 else a[j:k])/10.;hit=np.flatnonzero(abs(pp-c)>=2.-1e-7)
            if entry>=deadline:trigger=entry;why=0
            elif len(hit):trigger=max(entry,t[j+hit[0]]);why=1 if side*(pp[hit[0]]-c)>0 else 2
            else:trigger=deadline;why=0
            closed=trigger+lag;kk=index_at(raw,t,sg,closed);assert kk>=j and np.all(sg[j:kk+1]==sg[j]);xp=(b[kk] if side==1 else a[kk])/10.
            gain=round(side*(xp-op),9);assert np.isclose(gain,actual) and closed==r['real_'+tag+'_end'] and why==r['real_'+tag+'_why']
            ans[tag]=dict(side=side,open=op,close=xp,net=gain,why=why,close_after_s=(closed-now)/NS)
        result.append(ans)
    (VIS/'native_receipts.json').write_text(json.dumps(result,indent=2,default=lambda x:x.item()),encoding='utf8')


if __name__=='__main__':run()
