"""Regenerate all four Renko clocks and POIs after truncating the underlying native publication tape."""
import json
import numpy as np
import pandas as pd
from experiments.poi_route_risk.prepare import quotes,build_clocks
from experiments.small_take_player.inputs import HISTORY
from .features import OUT,market_folder
from .wave_visual import VIS


def run():
    cases=json.loads((VIS/'case_index.json').read_text());receipt=[]
    for c in cases:
        day=c['date'];now=c['decision_ns'];t,b,a,seg,_=quotes(HISTORY[day]);cut=np.searchsorted(t,now,'left');assert cut<len(t)
        br,poi=build_clocks(t[:cut],b[:cut],a[:cut],seg[:cut]);folder=market_folder(day)
        count={}
        for name,rebuilt in [('bricks',br),('zones',poi)]:
            original=pd.read_parquet(folder/(name+'.parquet'));prior=original.loc[original.t<now,rebuilt.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(prior,rebuilt.reset_index(drop=True),check_dtype=False,check_exact=True)
            count[name]=len(prior)
        receipt.append(dict(date=day,case=c['case_id'],decision_ns=now,raw_rows_used=int(cut),raw_rows_removed=int(len(t)-cut),matched=count))
    (OUT/'raw_brick_prefix.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')


if __name__=='__main__':run()
