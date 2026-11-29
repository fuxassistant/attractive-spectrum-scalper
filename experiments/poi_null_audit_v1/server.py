"""Serve prefix-only native/null scenes and separately requested audit summaries."""
from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import math
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import numpy as np
import pandas as pd
from experiments.poi_interaction_v1.game import chart_prefix,encoded
from .study import read,HERE,MEMORY
from .race import LABELS

NS=10**9


class Observer:
    def __init__(self,root):
        self.root=Path(root);self.data=self.root/'study_v2';self.catalog=read(self.data/'catalog.json');self.cache={}

    def load(self,scene):
        if scene not in {s['id'] for s in self.catalog['scenes']}:raise ValueError('Неизвестный пример')
        if scene not in self.cache:
            self.cache[scene]=(read(self.data/'scenes'/(scene+'.json')),pd.read_parquet(self.data/'scenes'/(scene+'.parquet')))
        return self.cache[scene]

    def state(self,scene,seconds):
        if not math.isfinite(seconds) or not 0<=seconds<=120:raise ValueError('Время вне диапазона')
        packet,q=self.load(scene);r=packet['row'];t0=int(r['t_ns']);now=t0+round(seconds*NS)
        ix=int(r['origin_index'])-packet['source_offset'] if seconds==0 else int(np.searchsorted(q.available_ns,now,side='right')-1)
        k=self.catalog['config']['primary_race_ticks'];event_index=int(r[f'y{k}_event_index'])
        seen=(int(r[f'y{k}_event_ns'])<=now and (event_index<0 or event_index-packet['source_offset']<=ix))
        label=int(r[f'y{k}_label']);future=None
        if seen:future=dict(label=LABELS[label],seconds=(int(r[f'y{k}_event_ns'])-t0)/NS)
        horizon=None
        if seconds>=120:
            known=bool(r[f'y{k}_horizon_known']);horizon=dict(known=known,
                delta=r[f'y{k}_close_delta'] if known else None,mfe=r[f'y{k}_mfe'] if known else None,mae=r[f'y{k}_mae'] if known else None)
        probabilities={}
        for model in ('geometry','own','foreign'):
            p=[r.get(f'p_{model}_{i}') for i in range(3)]
            if all(v is not None and math.isfinite(v) for v in p):probabilities[model]=p
        return dict(scene=scene,path=packet['path'],date=r['date'],origin_ns=str(t0),seconds=seconds,
            origin_utc=pd.Timestamp(t0,unit='ns',tz='UTC').isoformat(),
            origin_bid=int(r['origin_bid_nano'])/NS,poi=[int(r['zone_low_nano'])/NS,int(r['zone_high_nano'])/NS],
            approach_side=int(r['approach_side']),barrier=k*.1,
            chart=chart_prefix(q,ix,t0,180),
            own=dict(visits=r['prior_visits'],last_dwell=r['previous_dwell_seconds'],absence=r['absence_seconds']),
            donor=dict(known=r['donor_known'],id=r.get('donor_id'),ns=str(int(r['donor_ns'])),price=int(r['donor_price'])/NS,
                values={c:math.expm1(r['foreign_'+c]) if r['donor_known'] else None for c in MEMORY}),
            probabilities=probabilities,event=future,horizon=horizon)

    def summary(self):
        return dict(study=read(self.data/'summary.json'),audit=read(self.root/'source_audit_v1/receipt.json'),
                    sensitivity=read(self.root/'sensitivity_v1/summary.json'))


def handler(observer):
    class Handler(BaseHTTPRequestHandler):
        def respond(self,value,mime='application/json',status=200):
            body=value if isinstance(value,bytes) else encoded(value).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime+'; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
        def do_GET(self):
            p=urlparse(self.path);args=parse_qs(p.query)
            try:
                if p.path=='/api/catalog':return self.respond(observer.catalog)
                if p.path=='/api/state':return self.respond(observer.state(args.get('scene',[''])[0],float(args.get('seconds',['0'])[0])))
                if p.path=='/api/summary':return self.respond(observer.summary())
                files={'/':('index.html','text/html'),'/app.js':('app.js','application/javascript'),'/app.css':('app.css','text/css')}
                if p.path not in files:return self.respond(dict(error='Не найдено'),status=404)
                name,mime=files[p.path];return self.respond((HERE/'static'/name).read_bytes(),mime)
            except (ValueError,KeyError,TypeError) as e:self.respond(dict(error=str(e)),status=400)
    return Handler


class Server(ThreadingHTTPServer):allow_reuse_address=False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--port',type=int,default=8777);a=p.parse_args()
    print(f'POI null audit: http://127.0.0.1:{a.port}/',flush=True)
    Server(('127.0.0.1',a.port),handler(Observer(a.root))).serve_forever()
