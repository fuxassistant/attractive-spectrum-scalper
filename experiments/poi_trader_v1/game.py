"""Prefix-only machine observer. Private replay consequences never cross early."""
from __future__ import annotations
import json
import math
from pathlib import Path
import uuid
import numpy as np
import pandas as pd
from experiments.poi_interaction_v1.prepare import arrays, safe
from experiments.poi_interaction_v1.game import chart_prefix
from .policy import evaluate_contact, REASON_RU, TACTIC_RU

NS=10**9
GATE_RU={'prior_visits':'Завершённых визитов, минимум',
 'previous_dwell_seconds':'Пребывание в последнем визите, минимум секунд',
 'recent_three_dwell_seconds':'Пребывание в последних трёх, минимум секунд',
 'previous_departure_age_seconds':'Давность ухода, максимум секунд',
 'completed_history_known':'Прошлая история полностью известна',
 'signal_spread_ticks':'Спред подтверждения, максимум тиков',
 'accepted_before_break':'Пребывание подтверждено до выхода'}
TRACE_RU={'CONTACT':'Повторный контакт','QUALIFY':'Проверка памяти места','WATCH':'Наблюдать реакцию',
 'ACCEPTED_IN':'Непрерывное пребывание внутри подтверждено',
 'REJECTION_PENDING':'Началась реакция на сторону подхода',
 'ACCEPT_BREAK_PENDING':'Началось движение через противоположный край',
 'REACTION_CANCELLED':'Выдержка реакции прервалась',
 'REACTION_CONFIRMED':'Реакция подтверждена свежей котировкой',
 'SIGNAL':'Передать торговое предложение','WAIT':'Пропустить','ABANDON':'Прервать наблюдение'}
PORTFOLIO_RU={'ACCEPTED':'Одна позиция свободна: заявка разрешена',
 'BUSY':'Уже есть позиция или незавершённая заявка',
 'COOLDOWN':'После предыдущего выхода ещё не прошло 30 секунд',
 'HALTED_UNKNOWN':'Прежняя позиция стала ненаблюдаемой: счёт остановлен',
 'NO_SIGNAL':'Предложения открыть позицию пока нет'}


class TraderGame:
    def __init__(self,data):
        self.data=Path(data);self.catalog=json.loads((self.data/'catalog.json').read_text(encoding='utf-8'))
        self.summary=json.loads((self.data/'summary.json').read_text(encoding='utf-8'))
        self.config=self.catalog['protocol'];self.cache={};self.sessions={}

    def _load(self,scene_id):
        if scene_id not in {r['id'] for r in self.catalog['scenes']}:raise ValueError('Неизвестный пример')
        if scene_id not in self.cache:
            packet=json.loads((self.data/'scenes'/f'{scene_id}.json').read_text(encoding='utf-8'))
            q=pd.read_parquet(self.data/'scenes'/f'{scene_id}.parquet')
            self.cache[scene_id]=(packet,q)
        return self.cache[scene_id]

    def _session(self,sid):
        if sid not in self.sessions:raise ValueError('Неизвестный раунд')
        return self.sessions[sid]

    def start(self,scene_id):
        self._load(scene_id);sid=uuid.uuid4().hex
        self.sessions[sid]=dict(scene_id=scene_id,cursor_ns=0,log=[])
        return self.state(sid)

    def reset(self,session_id):return self.start(self._session(session_id)['scene_id'])

    def advance(self,session_id,seconds):
        if isinstance(seconds,bool) or not isinstance(seconds,(float,int)) or not math.isfinite(seconds) or seconds<=0:
            raise ValueError('Требуется положительный шаг')
        s=self._session(session_id);s['cursor_ns']=min(240*NS,s['cursor_ns']+round(seconds*NS))
        s['log'].append(dict(cursor_seconds=s['cursor_ns']/NS))
        return self.state(session_id)

    def _execution(self,packet,q,ix,now,machine,mode):
        t0=int(packet['past']['t_ns']);out=packet['outcomes'][mode]
        result=dict(state='NOT_ORDERED',side=0,reason='NO_SIGNAL')
        if machine['status']!='SIGNAL':return result
        gate=packet['portfolio'][mode]
        if gate!='ACCEPTED':return {**result,'reason':gate,'description':PORTFOLIO_RU[gate]}
        result.update(state='PENDING',side=machine['side'],reason='ENTRY_PENDING')
        if out is None:raise ValueError('Missing accepted trade consequence')
        offset=packet['source_offset']
        def seen(clock,index=None):
            return clock is not None and int(clock)<=now and (index is None or int(index)-offset<=ix)
        if seen(out.get('entry_ns'),out.get('entry_index')):
            result.update(state='OPEN',reason='POSITION_OPEN',entry_seconds=(out['entry_ns']-t0)/NS,
                          entry_price=out['entry_price'],stop_price=out['stop_price'],take_price=out['take_price'])
            if seen(out.get('trigger_ns'),out.get('trigger_index')):
                result.update(reason='EXIT_PENDING_'+out['trigger_reason'],trigger_seconds=(out['trigger_ns']-t0)/NS)
        if out['status']=='CENSORED' and seen(out.get('censor_ns'),out.get('censor_index')):
            result.update(state='CENSORED',reason=out['reason'],net_per_oz=None,
                          censor_seconds=(out['censor_ns']-t0)/NS)
        elif out['status']=='EMPTY' and seen(out.get('settled_ns')):
            result.update(state='EMPTY',reason=out['reason'])
        elif out['status']=='COMPLETE' and seen(out.get('exit_ns'),out.get('exit_index')):
            result.update(state='COMPLETE',reason=out['reason'],exit_seconds=(out['exit_ns']-t0)/NS,
                          exit_price=out['exit_price'],net_per_oz=out['net_per_oz'],gross_per_oz=out['gross_per_oz'],
                          fee_per_oz=out['fee_per_oz'],mae_per_oz=out['mae_per_oz'],mfe_per_oz=out['mfe_per_oz'],
                          holding_seconds=out['holding_seconds'])
        return result

    def state(self,session_id):
        s=self._session(session_id);packet,q=self._load(s['scene_id']);p=packet['past'];t0=int(p['t_ns'])
        now=min(t0+s['cursor_ns'],int(packet['coverage_end_ns']))
        ix=int(p['origin_index']) if s['cursor_ns']==0 else int(np.searchsorted(q.available_ns.to_numpy(),now,'right')-1)
        view=q.iloc[:ix+1]
        machine=evaluate_contact(arrays(view),p,now,config=self.config['policy'])
        decision_known=machine['observed']
        gate=packet['portfolio']['bid'] if machine['status']=='SIGNAL' else 'NO_SIGNAL'
        context=packet.get('account_context',{}).get('bid') if machine['status']=='SIGNAL' else None
        description=PORTFOLIO_RU[gate]
        if context and context.get('active_origin_id'):
            try:
                prior_clock=int(context['active_origin_id'].split(':')[-2])
                description+=' · прежний контакт в '+pd.Timestamp(prior_clock,unit='ns',tz='UTC').strftime('%H:%M:%S UTC')
            except (ValueError,IndexError):
                description+=' · прежний контакт '+context['active_origin_id']
            if context.get('active_entry_price') is not None:
                description+=f' · {"LONG" if context["active_side"]==1 else "SHORT"} от {context["active_entry_price"]:.2f}'
        if context and context.get('cooldown_until_ns') is not None:
            description+=' · до '+pd.Timestamp(context['cooldown_until_ns'],unit='ns',tz='UTC').strftime('%H:%M:%S UTC')
        histories=json.loads(p['prior_visits_json'])
        return safe(dict(session_id=session_id,scene_id=s['scene_id'],
            title=next(x['title'] for x in self.catalog['scenes'] if x['id']==s['scene_id']),
            origin_utc=pd.Timestamp(t0,unit='ns',tz='UTC').isoformat(),origin_ns=str(t0),
            origin_bid=int(q.iloc[p['origin_index']].bid_nano)/NS,
            cursor_seconds=s['cursor_ns']/NS,horizon_seconds=240,finished=s['cursor_ns']>=240*NS,
            quotes=chart_prefix(q,ix,t0,max(300,(t0-int(p['previous_arrival_ns']))/NS+30)),
            poi=dict(low=p['zone_low_nano']/NS,high=p['zone_high_nano']/NS,approach_side=p['approach_side']),
            past=dict(prior_visits=p['prior_visits'],previous_dwell_seconds=p['previous_dwell_seconds'],
                recent_three_dwell_seconds=sum(h['dwell_seconds'] for h in histories),absence_seconds=p['absence_seconds'],
                visit_start_utc=pd.Timestamp(p['previous_arrival_ns'],unit='ns',tz='UTC').isoformat(),
                departure_utc=pd.Timestamp(p['previous_departure_ns'],unit='ns',tz='UTC').isoformat()),
            gates=[{**g,'label':GATE_RU.get(g['id'],g['id'])} for g in machine['gates']],
            machine=dict(status=machine['status'],reason=machine['reason'],description=machine['reason_ru'],
                tactic=machine['tactic'],tactic_label=TACTIC_RU.get(machine['tactic']),side=machine['side'],
                decision_seconds=(machine['decision_ns']-t0)/NS if decision_known else None,
                trace=[dict(seconds=(r['t_ns']-t0)/NS,event=r['event'],reason=REASON_RU.get(r['reason'],TRACE_RU.get(r['event'],r['event']))) for r in machine['trace']],
                portfolio_status=gate,portfolio_description=description),
            execution={mode:self._execution(packet,q,ix,now,machine,mode) for mode in ('bid','bbo')}))

    def receipt(self,session_id):
        return dict(state=self.state(session_id),actions=self._session(session_id)['log'],scope='MECHANICAL_PREFIX_OBSERVER')
