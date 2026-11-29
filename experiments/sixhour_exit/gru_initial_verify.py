"""Check the latest fills and calendar outcomes against the raw native schedule."""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.small_take_player.inputs import book
from .gru_initial import BASE,ROOT,NS,LAT


def run():
    f=pd.read_parquet(BASE/'paths.parquet');s=pd.read_parquet(ROOT/'scratch_fills.parquet');u=pd.read_parquet(ROOT/'contact_take.parquet')
    z=f.merge(s,on=['day','entry'],validate='one_to_one').merge(u,on='entry',validate='one_to_one');seen=0;activated=0
    for day in json.loads((ROOT/'raw_checks.json').read_text())['dates']:
        q=book(day);t=q.available_ns.to_numpy();bid=q.bid_nano.to_numpy()/1e9;ask=q.ask_nano.to_numpy()/1e9
        good=q.valid.to_numpy()&(bid>0)&(ask>bid)&(q.bid_size.to_numpy()>0)&(q.ask_size.to_numpy()>0);ep=q.epoch.to_numpy()
        segments=np.where(good,np.cumsum(np.r_[True,(np.diff(t)>15*NS)|(np.diff(ep)!=0)|(good[1:]!=good[:-1])]),-1)
        for r in z[z.day.eq(day)].itertuples():
            for start,cash in [(r.entry,r.scratch),(r.vol_active,r.take)]:
                if start<0:continue
                i=t.searchsorted(start,'right')-1;j=t.searchsorted(start+LAT,'right')-1
                expected=r.side*((bid[j] if r.side==1 else ask[j])-r.entry_px) if i>=0 and j>=i and segments[i]>=0 and segments[j]==segments[i] and t[-1]>=start+LAT and start+LAT-t[j]<=15*NS else np.nan
                assert np.isclose(expected,cash,equal_nan=True,atol=1e-8)
                seen+=1;activated+=int(start!=r.entry)
    docs=Path(__file__).parent;links=0
    for p in docs.glob('*_RU.md'):
        for path in re.findall(r'\[[^\]]*\]\(([^)]+)\)',p.read_text(encoding='utf8')):
            if path.startswith(('http','mailto')):continue
            assert (p.parent/path).exists(),(p.name,path);links+=1
    (ROOT/'latest_verification.json').write_text(json.dumps(dict(native_independent_checks=seen,triggered_contacts_checked=activated,
        local_report_links_checked=links,native_positions=len(z),risk_rules=7,commission=0,market_latency_ms=100),indent=2))


if __name__=='__main__':run()
