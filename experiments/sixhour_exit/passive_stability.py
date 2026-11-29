"""Describe cross-period consistency without selecting the best route on the test period."""
import json
import numpy as np
import pandas as pd
from .passive import DEST


def run():
    root=DEST/'learning';f=pd.read_csv(root/'accounts.csv');keys=['quantile','variant','cadence','target','gate','allow_wait']
    assert not f.duplicated(keys+['split']).any()
    wide=f.pivot(index=keys,columns='split',values=['median_week','known_sum','median_fills','known_dates','dates','positive_weeks','weeks'])
    z=wide.copy();z.columns=['_'.join(v) for v in z.columns];z=z.reset_index()
    z['positive_weekly_all']=(wide.median_week>1e-8).all(axis=1).to_numpy()
    z['positive_known_cash_all']=(wide.known_sum>1e-8).all(axis=1).to_numpy()
    z['complete_all']=(wide.known_dates==wide.dates).all(axis=1).to_numpy()
    z['two_daily_fills_all']=(wide.median_fills>=2).all(axis=1).to_numpy()
    z.to_csv(root/'across_periods.csv',index=False)
    tally=[]
    for q,g in [('all',z),('wide',z[z['quantile']==.25]),('narrow',z[z['quantile']==.75])]:
        win=g.positive_weekly_all&g.positive_known_cash_all
        tally.append(dict(filter=q,configurations=len(g),positive_medians_three=int(g.positive_weekly_all.sum()),
            positive_medians_and_known_sums_three=int(win.sum()),also_complete=int((win&g.complete_all).sum()),
            also_two_median_fills_daily=int((win&g.two_daily_fills_all).sum()),
            complete_and_active=int((win&g.complete_all&g.two_daily_fills_all).sum())))
    (root/'across_periods.json').write_text(json.dumps(tally,indent=2))


if __name__=='__main__':run()
