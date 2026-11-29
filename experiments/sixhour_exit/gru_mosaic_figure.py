"""Native midpoint with POI visit confirmations already published before a stop command."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.small_take_player.inputs import folder
from .gru_stop_mosaic import ROOT
from .gru_stop_state import PRIMARY,BASE,NS


def run():
    cases=json.loads((PRIMARY/'visual/selection.json').read_text(encoding='utf8'));vis=pd.read_parquet(ROOT/'example_visits.parquet');fig,axs=plt.subplots(2,2,figsize=(11,7.3),layout='constrained')
    for ax,r in zip(axs.ravel(),cases):
        day=r['day'];now=r['now'];market=folder(day) if day!='2026-07-03' else BASE.parent.parent/'sixhour_flow/july03/map'/day
        q=pd.read_parquet(market/'seconds.parquet',columns=['t','bid','ask','seg']);q=q[(q.t<=now)&(q.t>=now-18*60*NS)];last=q.seg.iat[-1];q=q[q.seg.eq(last)]
        t=(q.t-now)/60e9;mid=(q.bid+q.ask)/2.;ax.plot(t,mid,c='#2e5369',lw=.95,label='GC midpoint')
        visits=vis[vis.entry.eq(r['entry'])&vis.bank.eq('clock')&vis.when.ge(now-18*60*NS)].sort_values('when');ts=(visits.when-now)/60e9
        if len(visits):
            ax.plot(ts,visits.center,ls=':',lw=.85,c='#aa7144');ax.scatter(ts,visits.center,s=26,marker='D',c='#bc7a46',edgecolor='white',linewidth=.3,label='5 секундных снимков у POI',zorder=4)
        ax.axvline(0,c='#76588b',lw=1);ax.set_title(f"{r['case_id']} · {day} · {r['side']} · g {r['scale']:.2f}",loc='left',fontsize=10,fontweight='bold');ax.grid(alpha=.17);ax.set_ylabel('GC, USD/oz');ax.set_xlabel('Минуты до команды защиты');ax.legend(fontsize=7,loc='best');ax.set_xlim(-18,.4)
    fig.suptitle('Последовательность посещённых POI до команды защитного выхода',fontsize=15,x=.065,ha='left',fontweight='bold');fig.savefig(ROOT/'four_past_mosaics.png',dpi=130);plt.close(fig)


if __name__=='__main__':run()
