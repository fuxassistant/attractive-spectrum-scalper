"""Synthetic positive/null controls, then the real shadow run with a real-volatility null.

python -m experiments.scenario_lab_v1.run synthetic --out research_results/scenario_lab_v1/synthetic_v1
python -m experiments.scenario_lab_v1.run real --out research_results/scenario_lab_v1/real_v1 [--limit N]
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from spectrum.market.calendar import MarketCalendar
from .manager import ManagerConfig, run_manager, summarize_account
from .regime import regime_card
from .scenarios import library, simulate
from .synth import synthetic_day
from .tape import SecondTape, available_dates, load_day

HERE = Path(__file__).parent


def read_config():
    return json.loads((HERE / 'config.json').read_text(encoding='utf-8'))


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, default=float) + '\n', encoding='utf-8')


def shadow(tape, cfg, lib):
    rows = []
    for sc in cfg['scales']:
        card = regime_card(tape.mid, tape.ok, m=sc['m'], h_min=sc['h_min'])
        for s in lib:
            if s.name.startswith(sc['name'] + ':'):
                rows.append(simulate(s, tape, card, cfg['fee_roundtrip_per_oz'],
                                     price_basis=cfg.get('execution_price_basis', 'bbo')))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def sign_null(tape, seed):
    """Same seconds, spreads and support; one-second mid changes get random signs.

    Each supported run restarts from its own observed mid. Keeps volatility and its
    clustering, destroys direction and any price-level structure. Spread of the
    decision and fill quotes is kept exactly. The real decision-to-fill midpoint
    increment is also retained; this is an approximation, not a fully randomized
    subsecond execution path.
    """
    rng = np.random.default_rng(seed)
    mid = tape.mid.copy(); ok = tape.ok
    out = np.full_like(mid, np.nan); last = np.nan; prev_real = np.nan
    signs = rng.integers(0, 2, len(mid)) * 2 - 1
    for i in range(len(mid)):
        if not ok[i]:
            last = np.nan; prev_real = np.nan; continue
        if last != last:
            out[i] = mid[i]
        else:
            out[i] = last + signs[i] * (mid[i] - prev_real)
        last = out[i]; prev_real = mid[i]
    half = (tape.ask - tape.bid) / 2; halff = (tape.ask_fill - tape.bid_fill) / 2
    shift = out - tape.mid
    return SecondTape(date=tape.date, t0_ns=tape.t0_ns, mid=out, bid=out - half, ask=out + half, ok=ok,
                      bid_fill=(tape.bid_fill + tape.ask_fill) / 2 + shift - halff,
                      ask_fill=(tape.bid_fill + tape.ask_fill) / 2 + shift + halff,
                      fill_ok=tape.fill_ok & np.isfinite(shift), trade_start=tape.trade_start,
                      trade_end=tape.trade_end, flat_by=tape.flat_by, source='sign_null')


def managers(cfg):
    m = cfg['manager']
    base = dict(half_life_trades=m['half_life_trades'], z=m['z'], n_min=m['n_min'], cusum_k=m['cusum_k'], cusum_h=m['cusum_h'])
    out = {'manager': ManagerConfig(**base), 'manager_no_kill': ManagerConfig(**base, kill=False),
           'gambler': ManagerConfig(**base, gate=False)}
    if 'manager_slow' in cfg:
        out['manager_slow'] = ManagerConfig(**{**base, **cfg['manager_slow']})
    return out


def evaluate(trades, cfg, out, label):
    result = dict(label=label, price_basis=cfg.get('execution_price_basis','bbo'),
        charged_fee_roundtrip_per_oz=cfg['fee_roundtrip_per_oz'],
        reference_costs=cfg.get('reference_costs'), shadow=trades.groupby('scenario').agg(
        n=('net', 'size'), net_sum=('net', 'sum'), net_mean=('net', 'mean'), gross_mean=('gross_mid', 'mean'),
        spread_mean=('entry_spread', 'mean'), win=('net', lambda x: float((x > 0).mean()))).round(4).reset_index().to_dict('records'))
    result['accounts'] = {}
    for name, mc in managers(cfg).items():
        t, kills = run_manager(trades, mc)
        result['accounts'][name] = summarize_account(t)
        result['accounts'][name]['kills'] = int(len(kills))
        if name == 'manager':
            t.to_parquet(out / f'{label}_decisions.parquet', index=False)
            if len(kills):
                kills.to_parquet(out / f'{label}_kills.parquet', index=False)
    trades.to_parquet(out / f'{label}_shadow.parquet', index=False)
    dump(out / f'{label}_summary.json', result)
    return result


def run_synthetic(out, cfg):
    lib = library(cfg['scales']); s = cfg['synthetic']; n = s['days']
    plans = {'regime': [('regime', 1.0)] * n, 'null': [('null', 1.0)] * n,
             'weak_regime': [('regime', 0.5)] * n,
             'switch_regime_to_null': [('regime', 1.0)] * (n // 2) + [('null', 1.0)] * (n // 2)}
    summary = {}
    for label, plan in plans.items():
        rows = []
        for d, (world, strength) in enumerate(plan):
            seed = int.from_bytes(hashlib.sha256(f"{s['seed']}:{label}:{d}".encode()).digest()[:8], 'little')
            tape, _ = synthetic_day(world, seed, cfg, date=f'{label}_{d:03d}', strength=strength, day_index=d)
            rows.append(shadow(tape, cfg, lib))
        trades = pd.concat(rows, ignore_index=True)
        res = evaluate(trades, cfg, out, label)
        if label == 'switch_regime_to_null':
            dec = pd.read_parquet(out / f'{label}_decisions.parquet')
            half = sorted(dec.date.unique())[n // 2:]
            late = dec[dec.taken & dec.date.isin(half)]
            res['null_half_manager'] = dict(trades=int(len(late)), net=float(late.net.sum()))
            dump(out / f'{label}_summary.json', res)
        summary[label] = {k: {kk: v[kk] for kk in ('trades', 'net', 'positive_days', 'negative_days', 'kills')}
                          for k, v in res['accounts'].items()}
        if 'null_half_manager' in res:
            summary[label]['null_half_manager'] = res['null_half_manager']
        print(label, json.dumps(summary[label], default=float), flush=True)
    dump(out / 'summary.json', summary)


def run_real(out, cfg, limit=None):
    lib = library(cfg['scales']); cal = MarketCalendar()
    seeds = cfg.get('null_seeds', [7])
    dates = available_dates()
    if limit:
        dates = dates[:limit]
    real, log = [], []
    null = {s: [] for s in seeds}
    for date in dates:
        t0 = time.perf_counter()
        try:
            tape = load_day(date, cfg, cal)
        except Exception as e:  # recorded, never silently dropped
            log.append(dict(date=date, status='LOAD_FAILED', error=repr(e))); continue
        if tape.ok[tape.trade_start:tape.trade_end].mean() < 0.5:
            log.append(dict(date=date, status='LOW_SUPPORT', support=float(tape.ok[tape.trade_start:tape.trade_end].mean()))); continue
        r = shadow(tape, cfg, lib); real.append(r)
        for ns in seeds:
            seed = int.from_bytes(hashlib.sha256(f'{ns}:{date}'.encode()).digest()[:8], 'little')
            null[ns].append(shadow(sign_null(tape, seed), cfg, lib))
        log.append(dict(date=date, status='OK', support=float(tape.ok[tape.trade_start:tape.trade_end].mean()),
                        trades=int(len(r)), seconds=round(time.perf_counter() - t0, 2)))
        print(date, len(r), round(time.perf_counter() - t0, 1), flush=True)
    dump(out / 'days.json', log)
    summary = dict(real=evaluate(pd.concat(real, ignore_index=True), cfg, out, 'real')['accounts'],
                   days=sum(x['status'] == 'OK' for x in log), excluded=[x for x in log if x['status'] != 'OK'])
    for ns in seeds:
        summary[f'sign_null_{ns}'] = evaluate(pd.concat(null[ns], ignore_index=True), cfg, out, f'sign_null_{ns}')['accounts']
    dump(out / 'summary.json', summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['synthetic', 'real'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int)
    a = ap.parse_args()
    cfg = read_config(); out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))}
    dump(out / 'protocol.json', dict(config=cfg, code_sha256=code, mode=a.mode, limit=a.limit))
    (run_synthetic if a.mode == 'synthetic' else run_real)(out, cfg, *([a.limit] if a.mode == 'real' else []))


if __name__ == '__main__':
    main()
