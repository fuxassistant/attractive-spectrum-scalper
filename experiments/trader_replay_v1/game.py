"""Server-owned replay rounds. Future tape and teachers never reach a blind client."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.opening_potential_v1.machine import OpeningPotentialMachine, ACTIONS
from experiments.opening_potential_v1.targets import evaluate_origin, quote_arrays, NS, MAX_GAP_NS

LABELS = ['Цель за ≤60 с', 'Цель за 60–180 с', 'Цель за 180–<300 с',
          'Стоп за ≤60 с', 'Стоп за 60–180 с', 'Стоп за 180–<300 с', 'Время истекло: 300 с']
RETENTION = ['+1R не достигнут', '+1R был; без возврата через 0; в конце <+0.5R',
             '+1R был; без возврата через 0; в конце ≥+0.5R',
             '+1R был; был возврат через 0; в конце <+0.5R',
             '+1R был; был возврат через 0; в конце ≥+0.5R']


def safe(value):
    if isinstance(value, dict): return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)): return [safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)): return bool(value)
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (np.floating, float)): return float(value) if math.isfinite(value) else None
    return value


def encoded(value):
    return json.dumps(safe(value), ensure_ascii=False, allow_nan=False, sort_keys=True)


def write_json(path, value):
    Path(path).write_text(encoded(value), encoding='utf-8', newline='\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def utc(ns):
    return pd.Timestamp(int(ns), unit='ns', tz='UTC').isoformat()


def action_name(action):
    return ('По известному движению' if action.startswith('continuation') else 'Против известного движения') + (' · цель 1R' if action.endswith('1r') else ' · цель 2R')


def prepare(study, out):
    """Use the old X-selected identities, rebuild every displayed path from native bid."""
    study, out = Path(study), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = json.loads((study / 'scenes.json').read_text())['scenes']
    observations = pd.read_parquet(study / 'observations.parquet')
    protocol = json.loads((study / 'protocol.json').read_text())
    source = Path(protocol['input'])
    model = OpeningPotentialMachine(study, 'sequence')
    catalog, receipts = [], []
    for number, scene in enumerate(scenes):
        oid = scene['origin_id']; rows = observations.loc[observations.origin_id.eq(oid)]
        row = rows.iloc[0]; origin = int(row.t_ns)
        receipt = json.loads((source / 'days' / row.date / 'receipt.json').read_text())
        qpath = Path(receipt['source']) / 'quotes.parquet'
        q = pd.read_parquet(qpath, columns=['available_ns', 'bid_nano', 'ask_nano', 'valid', 'epoch'],
                            filters=[('available_ns', '>=', origin - 2701 * NS),
                                     ('available_ns', '<=', origin + 303 * NS)])
        native = evaluate_origin(quote_arrays(q), dict(t_ns=origin, side=int(row.side),
                                 amplitude=float(row.amplitude)), int(receipt['coverage_end_ns']))
        for actual in native:
            old = rows.loc[rows.action_id.eq(actual['action_id'])].iloc[0]
            for field in ('clean_state_index', 'clean_exit_ns', 'economic_release_ns', 'full_horizon_known'):
                if actual[field] != old[field]: raise AssertionError((oid, field, actual[field], old[field]))
            for field in ('clean_reward_R', 'economic_reward_R', 'terminal_R', 'mfe_R', 'mae_R'):
                if not np.isclose(actual[field], old[field], equal_nan=True, atol=1e-12):
                    raise AssertionError((oid, field))
        cards = model.assess(rows.iloc[[0]])[0]['actions']
        features = {c: safe(row[c]) for c in rows.columns if c.startswith('x_')}
        fields = ('origin_id', 'date', 'symbol', 'phase', 'side', 'amplitude', 'known_depth',
                  'anchor_price', 'extreme_price', 'origin_price', 'risk_per_oz', 'place_bin_nano',
                  'clock_time_ny', 'clock_bucket', 'mbo_status', 'mbo_scope')
        past = {c: safe(row[c]) for c in fields}
        for c in ('t_ns', 'anchor_ns', 'extreme_ns', 'recognized_ns'): past[c] = str(int(row[c]))
        packet = dict(past=past, features=features, feature_digest=hashlib.sha256(encoded(features).encode()).hexdigest(),
                      predictions=cards, targets=[safe(r.to_dict()) for _, r in rows.iterrows()],
                      model_columns=model.models[ACTIONS[0]]['transform']['columns'], selection=scene['selection'])
        # Targets are private on disk; no generic static-file route serves this directory.
        sid = f'scene_{number + 1:02d}'
        q.to_parquet(out / f'{sid}.parquet', index=False)
        write_json(out / f'{sid}.json', packet)
        title = f'{row.date} · {utc(origin)[11:19]} UTC · {"вверх" if row.side == 1 else "вниз"} · {row.phase}'
        catalog.append(dict(id=sid, date=row.date, title=title, phase=row.phase, side=int(row.side)))
        receipts.append(dict(id=sid, origin_id=oid, quote_rows=len(q), native_target_equivalence=True,
                             source=str(qpath), source_sha256=sha(qpath),
                             quotes_sha256=sha(out / f'{sid}.parquet'), packet_sha256=sha(out / f'{sid}.json')))
        print(encoded(dict(prepared=sid, quote_rows=len(q))), flush=True)
    write_json(out / 'catalog.json', dict(scenes=catalog, protocol=dict(horizon_seconds=300,
              execution='BID обе стороны, без комиссии; отдельный экономический replay после раскрытия',
              variant='sequence', selection='Existing 12 X/forecast-selected cases; all previously researched, not blind OOS.')))
    write_json(out / 'manifest.json', dict(study=str(study.resolve()), models_sha256=sha(study / 'models.json'),
               observations_sha256=sha(study / 'observations.parquet'), scenes=receipts))


def prefix_chart(q, origin, cursor):
    """Prefix selection precedes aggregation. No future extrema or critical-time sampling."""
    end = origin + int(round(cursor * NS))
    q = q.loc[(q.available_ns >= origin - 2700 * NS) & (q.available_ns <= end)].copy()
    if q.empty: return [], []
    times = q.available_ns.to_numpy(np.int64)
    good = q.valid.to_numpy(bool) & (q.bid_nano.to_numpy() > 0) & (q.ask_nano.to_numpy() > q.bid_nano.to_numpy()) & (q.epoch.to_numpy() >= 0)
    breaks = np.r_[False, (np.diff(times) > MAX_GAP_NS) | (np.diff(q.epoch.to_numpy()) != 0)]
    price = q.bid_nano.to_numpy(float) / NS
    # First/min/max/last in fixed 2-second buckets, computed on already revealed rows.
    bucket = (times - origin) // (2 * NS)
    starts = np.r_[0, np.flatnonzero(np.diff(bucket)) + 1]; ends = np.r_[starts[1:], len(q)]
    indices = set(np.flatnonzero(~good | breaks).tolist())
    for a, b in zip(starts, ends):
        indices.update((int(a), int(b - 1), int(a + np.argmin(price[a:b])), int(a + np.argmax(price[a:b]))))
    points = [dict(seconds=(int(times[i]) - origin) / NS, price=float(price[i]) if good[i] and not breaks[i] else None) for i in sorted(indices)]
    candles = []
    bucket = (times - origin) // (15 * NS)
    starts = np.r_[0, np.flatnonzero(np.diff(bucket)) + 1]; ends = np.r_[starts[1:], len(q)]
    for a, b in zip(starts, ends):
        if not good[a:b].all() or breaks[a:b].any(): continue
        t = int(bucket[a]) * 15
        candles.append(dict(seconds=t, open=float(price[a]), high=float(price[a:b].max()),
                            low=float(price[a:b].min()), close=float(price[b - 1]), closed=t + 15 <= cursor))
    return points, candles


def normalize_action(leg_side, mode, action_id=None, side=None, take_R=None):
    if mode == 'wait': return None
    if mode == 'semantic':
        if action_id not in ACTIONS: raise ValueError('Неизвестная смысловая метка')
        return action_id
    if mode == 'direct':
        if isinstance(side, bool) or side not in (-1, 1) or isinstance(take_R, bool) or take_R not in (1, 2):
            raise ValueError('Нужны LONG/SHORT и цель 1R либо 2R')
        return ('continuation_' if side == leg_side else 'counter_') + f'{int(take_R)}r'
    raise ValueError('Неизвестный способ открытия')


def prefix_support(q, origin, now):
    """A contract cannot regain support after a gap, bad quote, or epoch change."""
    t = q.available_ns.to_numpy(np.int64)
    left = int(np.searchsorted(t, origin, side='right') - 1)
    right = int(np.searchsorted(t, now, side='right'))
    if left < 0 or right <= left: return False, origin
    segment = q.iloc[left:right]
    good = (segment.valid.to_numpy(bool) & (segment.bid_nano.to_numpy() > 0)
            & (segment.ask_nano.to_numpy() > segment.bid_nano.to_numpy())
            & (segment.epoch.to_numpy() >= 0)
            & (segment.epoch.to_numpy() == int(segment.epoch.iloc[0])))
    bad = np.flatnonzero(~good)
    gaps = np.flatnonzero(np.diff(t[left:right]) > MAX_GAP_NS)
    loss = []
    if len(bad): loss.append(int(t[left + bad[0]]))
    if len(gaps): loss.append(int(t[left + gaps[0]]) + MAX_GAP_NS + 1)
    if origin - int(t[left]) > MAX_GAP_NS: loss.append(origin)
    if now - int(t[right - 1]) > MAX_GAP_NS: loss.append(int(t[right - 1]) + MAX_GAP_NS + 1)
    return not loss, min(loss) if loss else None


class ReplayGame:
    def __init__(self, data, journal=None):
        self.data = Path(data)
        self.catalog = json.loads((self.data / 'catalog.json').read_text(encoding='utf-8'))
        self.manifest = json.loads((self.data / 'manifest.json').read_text(encoding='utf-8'))
        self.sessions, self.cache, self.attempts = {}, {}, {}
        self.journal = Path(journal) if journal else self.data / 'attempts.jsonl'
        if self.journal.exists():
            for line in self.journal.read_text(encoding='utf-8').splitlines():
                event = json.loads(line)
                if event['kind'] == 'start': self.attempts[event['scene_id']] = self.attempts.get(event['scene_id'], 0) + 1

    def _log(self, session, kind, **detail):
        item = dict(session_id=session['id'], scene_id=session['scene_id'], kind=kind,
                    cursor_seconds=session['cursor'], **detail)
        session['log'].append(item)
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open('a', encoding='utf-8', newline='\n') as stream: stream.write(encoded(item) + '\n')

    def _load(self, sid):
        if sid not in [s['id'] for s in self.catalog['scenes']]: raise ValueError('Неизвестная сцена')
        if sid not in self.cache:
            receipt = next(s for s in self.manifest['scenes'] if s['id'] == sid)
            for ext, field in (('json', 'packet_sha256'), ('parquet', 'quotes_sha256')):
                if sha(self.data / f'{sid}.{ext}') != receipt[field]: raise ValueError('Изменились данные сцены')
            packet = json.loads((self.data / f'{sid}.json').read_text(encoding='utf-8'))
            self.cache[sid] = packet, pd.read_parquet(self.data / f'{sid}.parquet')
        return self.cache[sid]

    def start(self, scene_id):
        self._load(scene_id)
        self.attempts[scene_id] = self.attempts.get(scene_id, 0) + 1
        sid = uuid.uuid4().hex
        self.sessions[sid] = dict(id=sid, scene_id=scene_id, cursor=0., decision=None,
                                  attempt=self.attempts[scene_id], log=[])
        self._log(self.sessions[sid], 'start', attempt=self.attempts[scene_id])
        return self.state(sid)

    def session(self, session_id):
        if session_id not in self.sessions: raise ValueError('Раунд не найден: начните новую сцену')
        return self.sessions[session_id]

    def action(self, session_id, mode, action_id=None, side=None, take_R=None):
        s = self.session(session_id); p, q = self._load(s['scene_id']); past = p['past']
        if s['decision'] is not None or s['cursor'] != 0: raise ValueError('Решение уже зафиксировано')
        a = normalize_action(past['side'], mode, action_id, side, take_R)
        origin = int(past['t_ns']); row = q.loc[q.available_ns <= origin].iloc[-1]
        if not row.valid or origin - int(row.available_ns) > MAX_GAP_NS or int(row.epoch) < 0 or not 0 < row.bid_nano < row.ask_nano:
            if a is not None: raise ValueError('Нет поддержанной котировки для открытия')
        d = dict(mode=mode, action_id=a or 'WAIT', physical_side=0, take_R=0,
                 entry_price=None, stop_price=None, take_price=None)
        if a:
            card = next(c for c in p['predictions'] if c['action_id'] == a)
            physical = card['physical_side']; entry = int(row.bid_nano) / NS; risk = past['risk_per_oz']
            d.update(physical_side=physical, take_R=card['take_R'], entry_price=entry,
                     stop_price=entry - physical * risk, take_price=entry + physical * risk * card['take_R'])
        s['decision'] = d
        self._log(s, 'decision', decision=d, feature_digest=p['feature_digest'])
        return self.state(session_id)

    def advance(self, session_id, seconds):
        s = self.session(session_id)
        if s['decision'] is None: raise ValueError('Сначала выберите открытие или WAIT')
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or not 0 < seconds <= 303:
            raise ValueError('Шаг записи должен быть от 0 до 303 секунд')
        s['cursor'] = min(303., round(s['cursor'] + seconds, 9))
        self._log(s, 'advance')
        return self.state(session_id)

    def reset(self, session_id): return self.start(self.session(session_id)['scene_id'])

    def _outcome(self, target, cursor):
        t0 = int(target['t_ns']); release = (int(target['economic_release_ns']) - t0) / NS
        econ_known = target['economic_release_ns'] >= 0 and cursor >= release
        index = target['clean_state_index']; ri = target['retention_state_index']
        return dict(action_id=target['action_id'], state_index=index,
                    state_label=LABELS[index] if index >= 0 else 'UNKNOWN: запись не поддержана',
                    retention_state_index=ri, retention_label=RETENTION[ri] if ri >= 0 else 'UNKNOWN',
                    clean_reward_R=target['clean_reward_R'], economic_reward_R=target['economic_reward_R'] if econ_known else None,
                    economic_status=target['economic_status'] if econ_known or (release < 0 and cursor >= 303) else 'PENDING',
                    terminal_R=target['terminal_R'], mfe_R=target['mfe_R'], mae_R=target['mae_R'],
                    time_underwater_fraction=target['time_underwater_fraction'], clean_exit_seconds=target['clean_event_seconds'],
                    economic_release_seconds=release if econ_known else None)

    def state(self, session_id):
        from .loss_lab import inspect_loss, temporal_boundary_audit
        s = self.session(session_id); packet, q = self._load(s['scene_id']); past = packet['past']
        origin = int(past['t_ns']); cursor = s['cursor']; now = origin + int(round(cursor * NS))
        prices, candles = prefix_chart(q, origin, cursor)
        predictions = [dict(action_id=c['action_id'], label=action_name(c['action_id']), physical_side=c['physical_side'],
                            take_R=c['take_R'], q_clean=c['expected_clean_R'], q_economic=c['expected_economic_R'],
                            path_prob=c['first_event_time_probabilities'], retention_prob=c['gain_return_retention_probabilities'])
                       for c in packet['predictions']]
        features = packet['features']; direction = 'вверх' if past['side'] == 1 else 'вниз'
        phase_label = 'Отступление <15% известного движения' if past['phase'] == 'DRIVE' else 'Отступление ≥15% известного движения'
        facts = [dict(label='Известное движение', value=f'{direction}, {past["amplitude"]:.2f} $/oz'),
                 dict(label='Отступление от экстремума', value=f'{100 * past["known_depth"]:.1f}%'),
                 dict(label='Память адреса за 2 дня', value=f'{features["x_place_profile_two_mid_dwell_s"]:.1f} с внутри'),
                 dict(label='Завершённые посещения за 2 дня', value=f'{features["x_place_order_two_completed"]:.0f}'),
                 dict(label='Сессия', value=f'{past["clock_bucket"]}; New York {past["clock_time_ny"]}'),
                 dict(label='MBO', value='Есть в подготовленных X; выбранная sequence-модель не использует MBO-голову')]
        events = [dict(seconds=(int(past[c]) - origin) / NS, price=past[price], label=label)
                  for c, price, label in [('anchor_ns', 'anchor_price', 'B · начало известного движения'),
                                         ('extreme_ns', 'extreme_price', 'E · известный экстремум')]]
        events.append(dict(seconds=(int(past['recognized_ns']) - origin) / NS, price=None, label='Распознано движение'))
        state = dict(session_id=session_id, scene_id=s['scene_id'], attempt=s['attempt'], repeated=s['attempt'] > 1,
                     synthetic=bool(packet.get('synthetic', False)), synthetic_note=packet.get('synthetic_note'),
                     cursor_seconds=cursor, horizon_seconds=300, asof_utc=utc(now), origin_utc=utc(origin),
                     symbol=past['symbol'], date=past['date'], phase=past['phase'], phase_label=phase_label,
                     side=past['side'], risk_per_oz=past['risk_per_oz'], can_open=s['decision'] is None,
                     can_advance=s['decision'] is not None and cursor < 303, finished=cursor >= 303, decision=s['decision'],
                     prices=prices, candles=candles,
                     poi=dict(low=past['place_bin_nano'] / NS, high=past['place_bin_nano'] / NS + 1,
                              anchor_price=past['anchor_price'], extreme_price=past['extreme_price'],
                              anchor_seconds=events[0]['seconds'], extreme_seconds=events[1]['seconds'],
                              recognized_seconds=events[2]['seconds'],
                              note='Адрес памяти шириной $1/oz вокруг E. Не подтверждённая поддержка. B/E измерены по MID; график по BID. Уровни известны к t0, их старые точки не означают ранний сигнал.'),
                     past=dict(title=f'Известное движение {direction} · {past["phase"]}', description=phase_label,
                               facts=facts, events=events, features=[dict(name=k, value=v, used=k in packet.get('model_columns', [])) for k, v in features.items()],
                               feature_digest=packet['feature_digest']), predictions=predictions,
                     path_labels=LABELS, retention_labels=RETENTION, position=None, outcome=None, comparison=[], lab=None, heads=None,
                     temporal_audit=None, feedback=dict(stage='decision' if s['decision'] is None else 'running', first_event=None,
                     note='Прогноз и прошлое заморожены в момент решения. Целевой горизонт — 300 секунд.'),
                     notes=['Исследовательский replay GC. Цена и PnL в $/oz; размер — 1 oz. Это не брокерский депозит.',
                            'График BID агрегирован по уже раскрытому префиксу. Точное касание выбранной сделки добавляется при раскрытии события.',
                            'Ранее исследованные 12 сцен. Первое прохождение здесь не является новым слепым рыночным тестом.',
                            'Только POI и события прошлого; новости и новые индикаторы не добавлены.'])
        if s['decision'] and s['decision']['action_id'] != 'WAIT':
            d = s['decision']; target = next(t for t in packet['targets'] if t['action_id'] == d['action_id'])
            event_known = target['clean_exit_ns'] >= 0 and int(target['clean_exit_ns']) <= now
            supported, loss_ns = prefix_support(q, origin, min(now, origin + 300 * NS))
            loss_s = (loss_ns - origin) / NS if loss_ns is not None else None
            if event_known:
                event_price = d['entry_price'] + d['physical_side'] * past['risk_per_oz'] * target['clean_reward_R']
                prices.append(dict(seconds=target['clean_event_seconds'], price=event_price))
                prices.sort(key=lambda p:p['seconds'])
            # Raw native bid path: exact event timestamps appended, then prefix-only extrema reduction.
            shadow = [dict(seconds=0., value=0.)]
            shadow += [dict(seconds=p['seconds'], value=d['physical_side'] * (p['price'] - d['entry_price']) / past['risk_per_oz'] if p['price'] is not None else None)
                       for p in prices if 0 < p['seconds'] <= 300]
            latest = q.loc[q.available_ns <= min(now, origin + 300 * NS)].iloc[-1]
            mark = d['physical_side'] * (int(latest.bid_nano) / NS - d['entry_price']) / past['risk_per_oz'] if supported else None
            shadow.append(dict(seconds=min(cursor, 300), value=mark))
            if loss_s is not None:
                shadow = [dict(seconds=p['seconds'], value=p['value'] if p['seconds'] < loss_s else None) for p in shadow]
                shadow.append(dict(seconds=loss_s, value=None)); shadow.sort(key=lambda p:p['seconds'])
            stopped = list(shadow)
            if event_known:
                exit_s = target['clean_event_seconds']; reward = target['clean_reward_R']
                stopped = [p for p in shadow if p['seconds'] < exit_s]
                stopped += [dict(seconds=exit_s, value=reward), dict(seconds=min(cursor, 300), value=reward)]
                state['feedback']['first_event'] = dict(event=target['clean_action_event'], seconds=exit_s)
            state['position'] = dict(status='CLOSED' if event_known else ('OPEN' if supported else 'UNKNOWN'),
                                     event=target['clean_action_event'] if event_known else None,
                                     event_seconds=target['clean_event_seconds'] if event_known else None, mark_R=mark,
                                     realized_R=target['clean_reward_R'] if event_known else None, equity_path=stopped, shadow_path=shadow)
            if cursor >= 300:
                state['outcome'] = self._outcome(target, cursor)
                pred = next(c for c in predictions if c['action_id'] == d['action_id'])
                state['lab'] = inspect_loss(pred['path_prob'], target['clean_state_index'])
                state['temporal_audit'] = temporal_boundary_audit(pred['path_prob'])
                ri = target['retention_state_index']; p = np.array(pred['retention_prob'])
                grad = p.copy()
                if ri >= 0: grad[ri] -= 1
                heads = dict(retention=dict(labels=RETENTION, probabilities=p.tolist(), target=ri,
                             loss=-math.log(max(p[ri], 1e-300)) if ri >= 0 else None, gradient=grad.tolist() if ri >= 0 else None))
                for key, reward in [('clean', target['clean_reward_R']), ('economic', state['outcome']['economic_reward_R'])]:
                    expected = pred['q_' + key]; err = expected - reward if reward is not None else None
                    heads[key] = dict(prediction=expected, target=reward, loss=.5 * err ** 2 if err is not None else None,
                                      gradient=err, derivative='d(0.5*(q-y)^2)/dq')
                state['heads'] = heads
        if cursor >= 300:
            state['comparison'] = [self._outcome(t, cursor) for t in packet['targets']]
            state['feedback'].update(stage='mature', note='Горизонт раскрыт. Loss оценивает замороженный прогноз; это не оценка навыка по одному исходу. Экономический replay может дозревать после 300 с.')
        return safe(state)

    def loss(self, session_id, probabilities, learning_rate=.5, focus_index=None):
        from .loss_lab import inspect_loss
        s = self.state(session_id)
        if not s['outcome']: raise ValueError('Loss доступен после открытия и раскрытия 300 секунд')
        lab = inspect_loss(probabilities, s['outcome']['state_index'], learning_rate=learning_rate, focus_index=focus_index)
        self._log(self.session(session_id), 'loss_lab', probabilities=lab['probabilities'],
                  target_state=s['outcome']['state_index'], learning_rate=learning_rate,
                  focus_index=lab['focus_index'], loss=lab['loss'], gradient=lab['gradient'])
        return lab

    def receipt(self, session_id):
        s = self.session(session_id); state = self.state(session_id)
        return dict(protocol='trader_replay_v1', attempt=s['attempt'], repeated=s['attempt'] > 1,
                    feature_digest=state['past']['feature_digest'], log=s['log'],
                    decision=state['decision'], outcome=state['outcome'], model_hash=self.manifest['models_sha256'],
                    frozen_predictions=state['predictions'], baseline_loss=state['lab'], heads=state['heads'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--study', required=True); parser.add_argument('--out', required=True)
    args = parser.parse_args(); prepare(args.study, args.out)
