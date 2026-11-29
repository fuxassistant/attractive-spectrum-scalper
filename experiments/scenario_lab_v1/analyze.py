"""Real shadow vs several sign nulls, per scenario and manager, with an H1 -> H2 selection test.

Selection rule (fixed in config 'split'): on H1 only, keep scenarios with net mean > 0 and
day-clustered gross t > 2; pick the manager variant with the best H1 net. H2 is evaluation.
python -m experiments.scenario_lab_v1.analyze --run research_results/scenario_lab_v1/real_v2
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

H1_END = '2026-04-01'


def clustered(g, col):
    if not len(g):
        return np.nan, np.nan
    d = g.groupby('date')[col].agg(['sum', 'size'])
    m = d['sum'].sum() / d['size'].sum()
    res = d['sum'] - m * d['size']
    se = np.sqrt((res ** 2).sum()) / d['size'].sum()
    return float(m), float(m / se) if se > 0 else np.nan


def day_boot(daily, rng, n=4000):
    v = daily.to_numpy(float)
    if not len(v):
        return [np.nan, np.nan]
    s = v[rng.integers(0, len(v), (n, len(v)))].sum(axis=1)
    return [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--run', required=True); a = ap.parse_args()
    run = Path(a.run); rng = np.random.default_rng(20261110)
    real = pd.read_parquet(run / 'real_shadow.parquet')
    nulls = {p.name.split('_shadow')[0]: pd.read_parquet(p) for p in sorted(run.glob('sign_null_*_shadow.parquet'))}
    rows = []
    for s, g in real.groupby('scenario'):
        h1 = g[g.date < H1_END]; h2 = g[g.date >= H1_END]
        gm, gt = clustered(g, 'gross_mid'); g1, t1 = clustered(h1, 'gross_mid'); g2, t2 = clustered(h2, 'gross_mid')
        ng = [nl[nl.scenario == s].gross_mid.mean() for nl in nulls.values()]
        rows.append(dict(scenario=s, n=len(g), net=g.net.mean(), cost=(g.gross_mid-g.net).mean(), gross=gm, gross_t=gt,
                         null_gross_mean=float(np.mean(ng)), null_gross_sd=float(np.std(ng, ddof=1)) if len(ng) > 1 else np.nan,
                         real_above_all_nulls=bool(gm > max(ng)) if ng else None,
                         net_H1=h1.net.mean(), gross_t_H1=t1, net_H2=h2.net.mean(), gross_t_H2=t2, n_H2=len(h2)))
    table = pd.DataFrame(rows).sort_values('gross_t', ascending=False)
    selected = table[(table.net_H1 > 0) & (table.gross_t_H1 > 2)].scenario.tolist()
    sel_h2 = real[real.scenario.isin(selected) & (real.date >= H1_END)]
    from .manager import run_manager
    from .run import managers
    cfg = json.loads((run/'protocol.json').read_text(encoding='utf-8'))['config']; accounts = {}
    for label, frame in [('real', real), *nulls.items()]:
        accounts[label] = {}
        for name, mc in managers(cfg).items():
            d, _ = run_manager(frame, mc); days = d.date.unique(); acc = d[d.taken]
            daily = acc.groupby('date').net.sum().reindex(days, fill_value=0.0)
            accounts[label][name] = dict(trades=int(len(acc)), net=round(float(acc.net.sum()), 2), ci=[round(x, 1) for x in day_boot(daily, rng)],
                                         net_H1=round(float(acc[acc.date < H1_END].net.sum()), 2),
                                         net_H2=round(float(acc[acc.date >= H1_END].net.sum()), 2), trades_H2=int((acc.date >= H1_END).sum()))
    best = max(accounts['real'], key=lambda k: accounts['real'][k]['net_H1'])
    result = dict(price_basis=cfg.get('execution_price_basis','bbo'),
                  reference_costs=cfg.get('reference_costs'),
                  cost_definition='decision midpoint PnL minus executed PnL; includes signed latency movement, not only transaction charges',
                  scenarios=json.loads(table.to_json(orient='records')), selected_on_H1=selected,
                  selected_H2=dict(trades=int(len(sel_h2)), net_sum=float(sel_h2.net.sum()),
                                   net_mean=float(sel_h2.net.mean()) if len(sel_h2) else None,
                                   ci=day_boot(sel_h2.groupby('date').net.sum(), rng) if len(sel_h2) else None),
                  accounts=accounts, manager_selected_on_H1=dict(name=best, H2=accounts['real'][best]['net_H2']))
    (run / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float) + '\n', encoding='utf-8')
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(table.round(3).to_string(index=False))
    print('\nselected on H1:', selected, '\nH2 of selected:', result['selected_H2'])
    print('\naccounts:')
    for k, v in accounts.items():
        for name, x in v.items():
            print(' ', k, name, x)
    print('manager selected on H1:', result['manager_selected_on_H1'])


if __name__ == '__main__':
    main()
