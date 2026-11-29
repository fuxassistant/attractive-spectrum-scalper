"""Distinguish a new publication at an old price from an actually newly available center."""
import json
import numpy as np
import pandas as pd
from .gru_stop_runtime import ROOT,CANON,BASE
from .gru_management import eligible_births,read_births,select_poi
from .passive import DEST


def run():
    state=pd.read_parquet(CANON/'states.parquet').merge(pd.read_parquet(BASE/'paths.parquet',columns=['entry','entry_px','poi','symbol']),on='entry',validate='one_to_one')
    features=pd.read_parquet(ROOT/'features.parquet');f=state.merge(features[['entry','real_near_goal','real_front_new']],on='entry',validate='one_to_one')
    source=json.loads((DEST/'protocol.json').read_text())['all_dates'];births=read_births(source);out=[]
    for day,g in f.groupby('day'):
        market=eligible_births(day,g.symbol.iat[0],births);market=market[market.bank.eq('clock')]
        for r in g.itertuples():
            paid=r.entry_px+r.side*r.mark_g*r.scale;goal,distance,pub,src,n=select_poi(market,'clock',r.now,paid,r.side,max(.5,np.exp(r.log_spread)))
            assert np.isclose(distance/r.scale,r.real_near_goal,equal_nan=True)
            if not np.isfinite(goal):continue
            key=round((goal+r.side*.5)*2);known=market[(market.bin==key)&(market.published<=r.now)];first=int(known.published.min());assert first<=pub<=r.now
            out.append(dict(entry=r.entry,day=day,old_goal=r.poi,goal=goal,first=first,chosen_publication=pub,published_after_entry=bool(pub>r.entry),
                   price_absent_at_entry=bool(first>r.entry),different_target=bool(np.isfinite(r.poi) and abs(goal-r.poi)>1e-7),
                   had_entry_target=bool(np.isfinite(r.poi)),first_g=r.future_first_g,close=r.close,hold=r.hold))
    o=pd.DataFrame(out);o.to_parquet(ROOT/'level_identity.parquet',index=False);(ROOT/'level_identity.json').write_text(json.dumps(dict(current_target=len(o),
        latest_record_after_entry=int(o.published_after_entry.sum()),first_available_price_in_history_after_entry=int(o.price_absent_at_entry.sum()),
        target_exists_both=int(o.had_entry_target.sum()),different_selected_price=int(o.different_target.sum())),indent=2))


if __name__=='__main__':run()
