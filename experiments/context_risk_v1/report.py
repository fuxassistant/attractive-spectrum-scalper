"""Risk/retention report, paired block uncertainty, and outcome-blind examples."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.scenario_lab_v1.tape import load_day
from experiments.scenario_lab_v1.manager import run_manager,ManagerConfig
from spectrum.market.calendar import MarketCalendar
from .run import read,dump,sha,POLICIES,ROOT
from .model import score_entries


def compact_mtm(stats,quantities):
    """Exact for fixed nonnegative size per trade using ordered path extrema."""
    cash=peak=dd=0.
    for r,q in zip(stats.itertuples(index=False),quantities):
        assert q>=0
        dd=max(dd,peak-cash-q*r.future_min_mark,q*r.future_intratrade_drawdown)
        peak=max(peak,cash+q*r.future_max_mark)
        cash+=q*r.net
    return cash,dd


def paired_blocks(d,dates,cfg):
    rng=np.random.default_rng(cfg['random_seed']+1)
    arrays={}
    for name in ['cap2','context20','hot2','previous_session','hot2_flow','hot2_gate']:
        p=d.net*d['size_'+name]
        f=pd.DataFrame(dict(date=d.date,net=p,gain=p.clip(lower=0),loss=-p.clip(upper=0)))
        arrays[name]=f.groupby('date')[['net','gain','loss']].sum().reindex(dates,fill_value=0).to_numpy()
    # Circular five-day blocks; pairs use identical sampled dates. This describes
    # uncertainty of the observed policy path, not a refit on new market data.
    starts=rng.integers(0,len(dates),(2000,int(np.ceil(len(dates)/5))))
    ix=((starts[:,:,None]+np.arange(5))%len(dates)).reshape(2000,-1)[:,:len(dates)]
    ref=arrays['cap2'][ix].sum(axis=1);out={}
    for name,a in arrays.items():
        if name=='cap2':continue
        z=a[ix].sum(axis=1)
        v=dict(delta_net=z[:,0]-ref[:,0],gain_retention=z[:,1]/ref[:,1],loss_retention=z[:,2]/ref[:,2])
        out[name]={k:[float(x) for x in np.quantile(q,[.025,.5,.975])] for k,q in v.items()}
    return out


def report(out):
    out=Path(out);cfg=read(out/'protocol.json')['config'];parent=read(out/'protocol.json')['parent_config']
    d=pd.read_parquet(out/'real_entries.parquet');summary=read(out/'real_summary.json')
    mtm=read(out/'mtm.json');controls=read(out/'random_controls.json');completion=read(out/'completion.json')
    pathstats=pd.read_parquet(out/'future_path_stats.parquet')
    assert np.array_equal(pathstats[['date','scenario','entry_ns']],d[['date','scenario','entry_ns']])
    for period in ['all','H2']:
        mask=np.ones(len(d),bool) if period=='all' else (d.date>=cfg['evaluation_start']).to_numpy()
        for name in POLICIES:
            cash,dd=compact_mtm(pathstats[mask],d.loc[mask,'size_'+name])
            assert abs(cash-mtm['periods'][period][name]['final'])<1e-7
            assert abs(dd-mtm['periods'][period][name]['maximum_drawdown'])<1e-7
    periods={};accept=cfg['acceptance_relative_to_cap']
    for period in ['all','H1','H2']:
        rows=[]
        for name in POLICIES:
            z=summary[period][name];cap=summary[period]['cap2']
            dd=mtm['periods'][period][name]['maximum_drawdown'] if period in mtm['periods'] else z['realized_drawdown']
            capdd=mtm['periods'][period]['cap2']['maximum_drawdown'] if period in mtm['periods'] else cap['realized_drawdown']
            gain=z['gains']/cap['gains'];loss=z['losses']/cap['losses'];net=z['net']/cap['net']
            rows.append(dict(policy=name,trades=z['trades'],net=z['net'],drawdown=dd,drawdown_ratio=dd/capdd,
                worst_day=z['worst_day'],tail_loss=z['expected_shortfall_5pct_days'],
                gain_vs_cap=gain,loss_vs_cap=loss,net_vs_cap=net,
                meets_point_screen=bool(gain>=accept['positive_retention_min'] and loss<=accept['negative_retention_max']
                    and net>=accept['net_retention_min'] and dd/capdd<=accept['drawdown_ratio_max']),
                mean_size=z['mean_size'],
                same_mean_scaled_cap_net=cap['net']*z['mean_size']/cap['mean_size'],
                same_mean_scaled_cap_drawdown=capdd*z['mean_size']/cap['mean_size']))
        periods[period]=rows;pd.DataFrame(rows).to_csv(out/('comparison_'+period+'.csv'),index=False)
    # Live-data prefix/target-blind verification on fixed chronological examples.
    e=pd.read_parquet(out/'real_episodes.parquet')
    keys=['scenario','date','entry_ns','family','scale','session','day','block','geometry','flow','risk','structure','h','side']
    selection=np.linspace(0,len(d)-1,15,dtype=int)
    x=d.iloc[selection][keys]
    actual=score_entries(x,e,cfg)
    cols=['context20','hot2','previous_session','hot2_flow','tail20','hot2_daylag']
    np.testing.assert_allclose(actual[cols],d.iloc[selection][cols],rtol=0,atol=1e-12)
    for i in [0,7,14]:
        one=x.iloc[i:i+1];cut=int(one.entry_ns.iloc[0]);prefix=e[e.available_ns<=cut]
        checked=score_entries(one,prefix,cfg)
        np.testing.assert_allclose(checked[cols],actual.iloc[i:i+1][cols],rtol=0,atol=1e-12)
    # Reproduce legacy selection, then isolate the 100ms availability correction.
    source=ROOT/cfg['source_run'];raw=pd.read_parquet(source/'real_shadow.parquet')
    saved=pd.read_parquet(source/'real_decisions.parquet')
    legacy,_=run_manager(raw,ManagerConfig(**parent['manager']))
    assert np.array_equal(legacy.taken,saved.taken)
    changed=raw.copy();changed['exit_available_ns']=changed.exit_ns+100_000_000
    corrected,_=run_manager(changed,ManagerConfig(**parent['manager']))
    timing=dict(legacy_trades=int(legacy.taken.sum()),legacy_net=float(legacy.loc[legacy.taken,'net'].sum()),
        corrected_trades=int(corrected.taken.sum()),corrected_net=float(corrected.loc[corrected.taken,'net'].sum()),
        changed_choices=int(legacy.taken.ne(corrected.taken).sum()))
    dates=completion['dates'][cfg['warmup_days']:];h2dates=[x for x in dates if x>=cfg['evaluation_start']]
    uncertainty=paired_blocks(d[d.date>=cfg['evaluation_start']],h2dates,cfg)
    plt.rcParams['font.family']='DejaVu Sans'
    f=pd.DataFrame(periods['H2'])
    labels={'unit':'Постоянный размер','cap2':'Бюджет начального стопа 2','tail20':'Хвост потерь, 20 дней',
        'context20':'Контекст, 20 дней','hot2':'2 пред. дня + текущий','previous_session':'Текущая + предыдущая сессия',
        'hot2_flow':'Короткая память + поток MBO','hot2_daylag':'Короткая память с задержкой','hot2_gate':'WAIT при сильном ухудшении'}
    fig,axes=plt.subplots(1,2,figsize=(13,5.7),layout='constrained')
    y=np.arange(len(f))
    axes[0].barh(y,f.net,color=['#aebbc2' if k in ['unit','cap2'] else '#4b7c78' for k in f.policy])
    axes[0].set_yticks(y,[labels[x] for x in f.policy]);axes[0].invert_yaxis()
    axes[0].set(xlabel='Результат MID, условные USD',title='Апрель — сентябрь: результат')
    axes[1].barh(y,f.drawdown,color=['#aebbc2' if k in ['unit','cap2'] else '#ae7468' for k in f.policy])
    axes[1].set_yticks(y,[]);axes[1].invert_yaxis();axes[1].set(xlabel='Просадка по доступным секундным mid',title='Риск внутри сделок')
    for ax,col in zip(axes,['net','drawdown']):
        for i,v in enumerate(f[col]):ax.text(v+2,i,f'{v:.1f}',va='center',fontsize=9)
        ax.margins(x=.15);ax.grid(axis='x',alpha=.15)
    fig.suptitle('Одинаковые места входа и выхода · размер 0…1 · спред и комиссия не списываются',fontsize=12)
    fig.savefig(out/'risk_comparison.png',dpi=160);plt.close(fig)
    curve=pd.read_parquet(out/'equity_daily.parquet');xx=pd.to_datetime(curve.date)
    fig,ax=plt.subplots(figsize=(12,4.8),layout='constrained')
    for name,color in [('cap2','#8a9198'),('hot2','#b38d57'),('hot2_flow','#386f6d')]:
        ax.plot(xx,curve[name],label=labels[name],color=color,lw=1.5)
    ax.axhline(0,color='#777',lw=.7);ax.legend();ax.grid(alpha=.15)
    ax.set(title='Размер адаптируется по прошлым эпизодам; исходные сделки сохраняются',ylabel='Накопленный MID результат, условные USD')
    fig.savefig(out/'risk_equity.png',dpi=160);plt.close(fig)
    # Choose examples by first chronological context/action, never by future PnL.
    evals=d[d.date>=cfg['evaluation_start']].sort_values('entry_ns')
    choices=[]
    for title,mask in [('Первое снижение риска',evals.hot2_flow.lt(1)),
                       ('Первое различие при добавлении потока',evals.hot2_flow.ne(evals.hot2)),
                       ('Первый сохранённый исходный бюджет',evals.hot2_flow.eq(1))]:
        if mask.any():choices.append((title,evals[mask].iloc[0]))
    examples=[]
    for i,(title,r) in enumerate(choices):
        tape=load_day(r.date,parent,MarketCalendar())
        lo=max(0,int(r.entry_s)-900);hi=int(r.exit_s)+1
        xx=(np.arange(lo,hi)-r.entry_s)/60
        fig,ax=plt.subplots(figsize=(12,5.2),layout='constrained')
        before=xx<=0
        ax.plot(xx[before],tape.mid[lo:hi][before],color='#456d83',label='Прошлое при решении')
        ax.plot(xx[~before],tape.mid[lo:hi][~before],color='#ab8961',label='Раскрытый исход')
        ax.axvline(0,color='#555',ls=':');ax.scatter([0],[r.entry_px],color='#222',zorder=5)
        flow='нет данных' if r.flow==-2 else f'{r.flow_value:+.2f}'
        reason='обновление короткой памяти' if r.hot2_flow_updated else 'мало эпизодов: возврат к оценке за 20 дней'
        side='LONG' if r.side==1 else 'SHORT'
        ax.set(title=f'{title} · {r.date} · {side} · {r.scenario}\n'
            f'Стоп {r.risk:.2f}; размер cap {r.size_cap2:.2f} → {r.size_hot2_flow:.2f}; '
            f'20 дней: {r.context_mean_R:+.2f} R; горячий контекст: {r.hot2_flow_mean_R:+.2f} R, n={r.hot2_flow_n}\n'
            f'Поток {flow}; {reason}\n'
            f'Раскрытый исход на 1 oz {r.net:+.2f}, с выбранным размером {r.net*r.size_hot2_flow:+.2f}',
            xlabel='Минуты относительно решения',ylabel='MID GC, USD/oz')
        ax.legend(fontsize=9);ax.grid(alpha=.15);fig.savefig(out/f'example_{i+1}.png',dpi=160);plt.close(fig)
        examples.append(dict(selection_rule=title,record=r.to_dict(),image=f'example_{i+1}.png'))
    checks=dict(status='RESEARCH_COMPLETE_NOT_POLICY_ADMISSION',code_sha256=sha(Path(__file__)),
        inputs={str(p):sha(p) for p in [out/'protocol.json',out/'real_entries.parquet',out/'mtm.json']},
        live_prefix_checks=3,live_scoring_checks=15,timing_correction=timing,
        admitted_days=len(completion['dates']),warmup_days=cfg['warmup_days'],evaluation_days=len(dates),
        active_days=int(d.date.nunique()),holding_seconds_without_quotes=mtm['unknown_holding_seconds'],
        H2_holding_seconds_without_quotes=int(pathstats.loc[pathstats.date>=cfg['evaluation_start'],'future_unknown_seconds'].sum()),
        compact_path_reconciliation_checks=2*len(POLICIES),
        acceptance_screen=accept,comparisons=periods,paired_H2_uncertainty=uncertainty,examples=examples,
        interpretation='Point screen is exploratory. Matched permutations do not establish context-specific superiority. Existing chronology was previously explored; unknown holding seconds prevent claiming complete path maxima.',
        limitations=['No change of exits or replacement of skipped parent slots.',
            'All quantities are normalized research exposures; no executable contract sizing or market impact.',
            'Native MBO flow is absent in sign-null worlds; cannot treat null comparison as proof of flow causality.',
            'Midpoint source remains direct GC MBO, not broker XAUUSD. Costs remain reference-only.',
            'Five-day paired bootstrap does not refit the learner or recreate unseen market regimes.'])
    dump(out/'verification.json',checks)
    completion['status']='COMPLETE_RESEARCH_ONLY';completion['verification_sha256']=sha(out/'verification.json')
    dump(out/'completion.json',completion)
    print(f[['policy','net','drawdown','gain_vs_cap','loss_vs_cap','meets_point_screen']].round(4).to_string(index=False))
    print('Timing',timing);print('H2 paired uncertainty',uncertainty)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();report(a.out)
