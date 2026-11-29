"""Make the frozen September predictions without loading any intervening test observations."""
import argparse
import json
import pandas as pd
from threadpoolctl import threadpool_limits
from .passive import DEST,DAYS
from .passive_learn import build_forecasts,score


def run(corrected=False):
    folder=DEST/'learning';folder.mkdir(exist_ok=True)
    filename='sept_frozen_corrected_after_audit.parquet' if corrected else 'sept_frozen_before_full.parquet'
    if not corrected and (folder/filename).exists():
        print('Original before-full frozen forecasts are already sealed.');return
    manifest=json.loads((DEST/'protocol.json').read_text());dates=[d for d in manifest['all_dates'] if d<'2026-04-01' or d>'2026-09-01']
    f=pd.concat([pd.read_parquet(DAYS/(d+'.parquet')) for d in dates],ignore_index=True)
    f['method']=f.depth.astype(str)+'_'+f.ttl.astype(str);f['minutes_left']=(f.deadline-f.signal)/60e9
    preds=build_forecasts(f,['frozen']);assert preds.split.eq('sept').all()
    preds.to_parquet(folder/filename,index=False)
    score(f,preds,folder/('sept_frozen_corrected' if corrected else 'sept_frozen'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--corrected',action='store_true')
    with threadpool_limits(1):run(p.parse_args().corrected)
