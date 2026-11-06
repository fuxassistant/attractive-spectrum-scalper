"""Fixed semantic controls. Synthetic cases never enter the market summary."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.zone_episode_lab.episodes import build_episodes
from .prepare import admit_contacts,arrays,dump,target_config,digest
from .targets import evaluate_retest,NS


def make_challenge(kind,cfg):
    t0=int(pd.Timestamp('2026-08-24T07:01:00Z').value)
    times=np.arange(-30,301,dtype=np.int64)
    price=np.where(times<-29,99.5,np.where(times<-19,100.4,np.where(times<-4,102.2,np.where(times<0,101.5,100.5))))
    future=times>0
    if kind=='reject':price[future]=np.where(times[future]<3,101.5,102.2)
    elif kind=='pass':price[future]=np.where(times[future]<3,99.5,98.8)
    elif kind=='accept_then_reject':price[times>=20]=102.2
    elif kind=='none':price[future]=np.where(times[future]%2==0,99.8,101.2)
    elif kind not in ('gap_before','gap_after','same_ns'):raise ValueError(kind)
    bids=np.rint(price*NS).astype(np.int64)
    q=pd.DataFrame(dict(available_ns=t0+times*NS,bid_nano=bids,ask_nano=bids+100_000_000,
                        valid=True,epoch=np.int64(1),source_ordinal=np.arange(len(times),dtype=np.int64)))
    if kind.startswith('gap'):q.loc[times==(4 if kind=='gap_before' else 40),'valid']=False
    oi=int(np.flatnonzero(times==0)[0])
    if kind=='same_ns':
        after=q.iloc[[oi]].copy();after['bid_nano']=98_800_000_000;after['ask_nano']=98_900_000_000
        q=pd.concat([q.iloc[:oi+1],after,q.iloc[oi+1:]],ignore_index=True)
        q['source_ordinal']=np.arange(len(q),dtype=np.int64)
    coverage=t0+301*NS
    ev,ep=build_episodes(q,end_ns=coverage,price_basis='bid',symmetric_departure=True,
                         bin_ticks=10,departure_ticks=10,confirmation_seconds=3,max_quote_age_seconds=30)
    _,obs=admit_contacts(q,ev,ep,date='2026-08-24',selection_ns=t0-30*NS,config=cfg)
    chosen=obs.loc[obs.t_ns.eq(t0)&obs.origin_index.eq(oi)&obs.zone_low_nano.eq(100*NS)]
    if len(chosen)!=1:raise AssertionError((kind,'Synthetic origin must pass the real admission function'))
    row=chosen.iloc[0].to_dict()
    target=evaluate_retest(arrays(q),oi,100*NS,101*NS,1,coverage,target_config(cfg))
    packet=dict(past=row,target=target,origin_local_index=oi,coverage_end_ns=coverage,
                selection='FIXED_SYNTHETIC_CONTROL: not market evidence, not a blind prediction test',
                source='constructed supported publications',synthetic=True)
    return packet,q


def main(data):
    out=Path(data);cat=json.loads((out/'catalog.json').read_text(encoding='utf-8'));cfg=cat['protocol']
    cases=[('reject','Контроль A'),('pass','Контроль B'),('accept_then_reject','Контроль C'),
           ('none','Контроль D'),('gap_before','Контроль E'),('gap_after','Контроль F'),('same_ns','Контроль G')]
    cat['scenes']=[x for x in cat['scenes'] if not x.get('synthetic')]
    manifest=json.loads((out/'manifest.json').read_text())
    manifest.setdefault('pre_challenge_catalog_sha256',manifest['artifacts']['catalog.json'])
    for number,(kind,title) in enumerate(cases,1):
        packet,q=make_challenge(kind,cfg);sid=f'control_{number:02d}'
        dump(out/'scenes'/f'{sid}.json',packet);q.to_parquet(out/'scenes'/f'{sid}.parquet',index=False)
        cat['scenes'].append(dict(id=sid,title=title,subtitle='Синтетическая проверка определения',synthetic=True))
    dump(out/'catalog.json',cat)
    dump(out/'synthetic_receipt.json',dict(cases=[x[0] for x in cases],market_rows_added=0,
         note='Constructed controls; origins pass the same BID admission, future types chosen by construction.'))
    manifest['artifacts']['catalog.json']=digest(out/'catalog.json')
    manifest['artifacts']['synthetic_receipt.json']=digest(out/'synthetic_receipt.json')
    for scene in cat['scenes']:
        for ext in ('json','parquet'):
            name=f'scenes/{scene["id"]}.{ext}';manifest['artifacts'][name]=digest(out/name)
    dump(out/'manifest.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);main(p.parse_args().data)
