"""Prefix-only observer rounds for POI semantics, not a fitted trading model."""
from __future__ import annotations

import json
import math
from pathlib import Path
import uuid

import numpy as np
import pandas as pd

from .prepare import safe, arrays, target_config
from .targets import evaluate_retest, NS

LABELS=['REJECT','PASS','ACCEPT_IN','NONE']


def encoded(v):
    return json.dumps(safe(v),ensure_ascii=False,allow_nan=False)


def chart_prefix(q, end_index, origin_ns, history_seconds=2700):
    """Select native prefix before any min/max/downsampling; retain final ordinal."""
    q=q.iloc[:end_index+1]
    q=q.loc[q.available_ns>=origin_ns-history_seconds*NS]
    if q.empty:return []
    a=arrays(q);t=a['available_ns'];p=a['bid_nano']
    good=a['valid']&(p>0)&(a['ask_nano']>p)&(a['epoch']>=0)
    breaks=np.r_[False,(np.diff(t)>=30*NS)|(np.diff(a['epoch'])!=0)]
    bucket=(t-origin_ns)//(2*NS);beg=np.r_[0,np.flatnonzero(np.diff(bucket))+1];end=np.r_[beg[1:],len(t)]
    ix=set(np.flatnonzero(~good|breaks).tolist())
    for start,stop in zip(beg,end):
        ix.update((int(start),int(stop-1),int(start+np.argmin(p[start:stop])),int(start+np.argmax(p[start:stop]))))
    points=[]
    for i in sorted(ix):
        sec=(int(t[i])-origin_ns)/NS
        if breaks[i]:points.append([sec,None])
        points.append([sec,float(p[i])/NS if good[i] else None])
    return points


class POIGame:
    def __init__(self,data):
        self.data=Path(data);self.catalog=json.loads((self.data/'catalog.json').read_text(encoding='utf-8'))
        self.config=self.catalog['protocol'];self.tc=target_config(self.config)
        self.sessions={};self.cache={}

    def _load(self,sid):
        if sid not in {x['id'] for x in self.catalog['scenes']}:raise ValueError('Неизвестная сцена')
        if sid not in self.cache:
            packet=json.loads((self.data/'scenes'/f'{sid}.json').read_text(encoding='utf-8'))
            q=pd.read_parquet(self.data/'scenes'/f'{sid}.parquet')
            self.cache[sid]=(packet,q)
        return self.cache[sid]

    def _session(self,session_id):
        if session_id not in self.sessions:raise ValueError('Неизвестный раунд')
        return self.sessions[session_id]

    def start(self,scene_id):
        self._load(scene_id)
        sid=uuid.uuid4().hex
        self.sessions[sid]=dict(scene_id=scene_id,cursor_ns=0,decision=None,log=[])
        return self.state(sid)

    def reset(self,session_id):
        return self.start(self._session(session_id)['scene_id'])

    def action(self,session_id,mode,choice):
        session=self._session(session_id)
        if session['cursor_ns'] or session['decision'] is not None:raise ValueError('Выбор фиксируется один раз до раскрытия')
        valid=LABELS if mode=='semantic' else ['LONG','SHORT','WAIT'] if mode=='direct' else []
        if choice not in valid:raise ValueError('Неизвестный выбор')
        session['decision']=dict(mode=mode,choice=choice)
        session['log'].append(dict(type='choice',**session['decision']))
        return self.state(session_id)

    def advance(self,session_id,seconds):
        s=self._session(session_id)
        if s['decision'] is None:raise ValueError('Сначала выберите исход или WAIT')
        if isinstance(seconds,bool) or not isinstance(seconds,(int,float)) or not math.isfinite(seconds) or seconds<=0:raise ValueError('Нужен положительный шаг')
        s['cursor_ns']=min(self.config['horizon_seconds']*NS,s['cursor_ns']+int(round(seconds*NS)))
        s['log'].append(dict(type='advance',cursor_seconds=s['cursor_ns']/NS))
        return self.state(session_id)

    def _prefix(self,s):
        packet,q=self._load(s['scene_id']);r=packet['past'];t0=int(r['t_ns']);oi=packet['origin_local_index']
        # cursor=0 excludes ALL later same-time ordinals; positive advance reveals them.
        frontier=min(t0+s['cursor_ns'],int(packet['coverage_end_ns']))
        ix=oi if s['cursor_ns']==0 else int(np.searchsorted(q.available_ns.to_numpy(),frontier,'right')-1)
        view=q.iloc[:ix+1]
        until=min(t0+s['cursor_ns'],int(packet['coverage_end_ns']))
        result=evaluate_retest(arrays(view),oi,int(r['zone_low_nano']),int(r['zone_high_nano']),int(r['approach_side']),until,self.tc)
        return packet,q,ix,result

    def state(self,session_id):
        s=self._session(session_id);packet,q,ix,result=self._prefix(s);r=packet['past'];t0=int(r['t_ns'])
        low=r['zone_low_nano']/NS;high=r['zone_high_nano']/NS;side=int(r['approach_side']);pad=self.config['far_ticks']*.1
        def event(x):
            if not x or not x.get('known',True) or x['event']=='UNKNOWN':return None
            onset=x.get('onset_ns')
            if onset is None:onset=x['confirm_ns']
            return dict(event=x['event'],onset_seconds=(int(onset)-t0)/NS,
                        confirm_seconds=(int(x['confirm_ns'])-t0)/NS)
        last=q.iloc[ix];age=(t0+s['cursor_ns']-int(last.available_ns))/NS
        age_limit=self.config['max_quote_age_seconds']
        supported=bool(last.valid and last.ask_nano>last.bid_nano>0 and last.epoch>=0
                       and age<age_limit and t0+s['cursor_ns']<=int(packet['coverage_end_ns']))
        p=int(last.bid_nano)/NS
        current='UNSUPPORTED' if not supported else 'INSIDE' if low<=p<high else 'ABOVE' if p>=high else 'BELOW'
        inside_since=None
        if current=='INSIDE':
            oi=packet['origin_local_index'];portion=q.iloc[oi:ix+1]
            mask=((portion.bid_nano>=r['zone_low_nano'])&(portion.bid_nano<r['zone_high_nano'])
                  &portion.valid&(portion.ask_nano>portion.bid_nano)&(portion.bid_nano>0)&(portion.epoch>=0))
            bad=np.flatnonzero(~mask.to_numpy());begin=oi+(int(bad[-1])+1 if len(bad) else 0)
            breaks=np.flatnonzero((np.diff(portion.available_ns.to_numpy())>=age_limit*NS)
                                 |(np.diff(portion.epoch.to_numpy())!=0))+1
            if len(breaks):begin=max(begin,oi+int(breaks[-1]))
            if begin<=ix:inside_since=(t0+s['cursor_ns']-int(q.iloc[begin].available_ns))/NS
        finished=s['cursor_ns']>=self.config['horizon_seconds']*NS
        residual=event(result['residual']['observed_first'])
        if residual is not None:
            residual.update(up_price=result['residual']['up_nano']/NS,down_price=result['residual']['down_nano']/NS)
            if finished:residual['training_label']=result['residual']['training_label']
        elif finished:
            residual=dict(event='UNKNOWN',confirm_seconds=None,training_label=result['residual']['training_label'],
                          up_price=result['residual']['up_nano']/NS,down_price=result['residual']['down_nano']/NS)
        feedback=dict(first_event=event(result['observed_first']),events=[event(x) for x in result['shadow_transitions']],
            full_horizon=None if not finished else dict(known=result['full_horizon_known'],label=result['first_training_label'],
               censor_seconds=None if result['censor_ns'] is None else (int(result['censor_ns'])-t0)/NS),
            residual=residual,current_state=current,elapsed_inside_seconds=inside_since,
            censor_seconds=None if result['censor_ns'] is None else (int(result['censor_ns'])-t0)/NS)
        return safe(dict(session_id=session_id,scene_id=s['scene_id'],title=next(x['title'] for x in self.catalog['scenes'] if x['id']==s['scene_id']),
            origin_utc=pd.Timestamp(t0,unit='ns',tz='UTC').isoformat(),origin_ns=str(t0),origin_ordinal=str(r['source_ordinal']),
            origin_bid=int(q.iloc[packet['origin_local_index']].bid_nano)/NS,
            cursor_seconds=s['cursor_ns']/NS,horizon_seconds=self.config['horizon_seconds'],decision=s['decision'],finished=finished,
            poi=dict(id=r['poi_id'],low=low,high=high,reject_price=low-pad if side==-1 else high+pad,
                     pass_price=high+pad if side==-1 else low-pad,approach_side=side,known_since_seconds=(r['poi_available_ns']-t0)/NS,
                     known_since_utc=pd.Timestamp(int(r['poi_available_ns']),unit='ns',tz='UTC').isoformat()),
            past=dict(visit_start_seconds=(r['previous_arrival_ns']-t0)/NS,visit_end_seconds=(r['previous_departure_ns']-t0)/NS,
                departure_seconds=(r['previous_departure_ns']-t0)/NS,departure_price=r['previous_departure_price_nano']/NS,
                approach_start_seconds=(r['approach_start_ns']-t0)/NS,prior_visits=r['prior_visits'],absence_seconds=r['absence_seconds'],
                visit_start_utc=pd.Timestamp(int(r['previous_arrival_ns']),unit='ns',tz='UTC').isoformat(),
                departure_utc=pd.Timestamp(int(r['previous_departure_ns']),unit='ns',tz='UTC').isoformat(),
                previous_dwell_seconds=r['previous_dwell_seconds'],source_basis='BID'),
            quotes=chart_prefix(q,ix,t0,self.config['scene_history_seconds']),feedback=feedback,
            selection=packet['selection'],source='Синтетический контроль' if packet.get('synthetic') else 'GCZ6 · ранее изученный архив · native BID',
            synthetic=bool(packet.get('synthetic'))))

    def loss(self,session_id,logits):
        s=self._session(session_id)
        if s['cursor_ns']<self.config['horizon_seconds']*NS:
            return dict(available=False,reason='Полный таргет ещё не созрел')
        _,_,_,result=self._prefix(s);label=result['first_training_label']
        if label not in LABELS:return dict(available=False,reason='UNKNOWN: градиент полного исхода отсутствует',training_label=label)
        z=np.asarray(logits,dtype=float)
        if z.shape!=(4,) or not np.isfinite(z).all() or np.abs(z).max()>30:raise ValueError('Нужны четыре логита от -30 до 30')
        p=np.exp(z-z.max());p/=p.sum();y=LABELS.index(label);g=p.copy();g[y]-=1
        return dict(available=True,training_label=label,labels=LABELS,probabilities=p.tolist(),loss=float(-np.log(p[y])),gradient=g.tolist(),
                    meaning='Ручной учебный NLL; не прогноз обученной модели и не градиент цены/капитала')

    def receipt(self,session_id):
        s=self._session(session_id)
        return dict(state=self.state(session_id),actions=s['log'],stage='SEMANTIC_REPLAY_NO_TRAINING_NO_EXECUTION')
