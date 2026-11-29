"""Four independently drawn weeks. Reveal each position only after sealing the prefix reading."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .gru_management import ROOT,NS,tape,index_at

VIS=ROOT/'visual'


def pick():
    f=pd.read_parquet(ROOT/'paths.parquet');f=f[f.poi_be_active.ge(0)].copy();f['week']=pd.to_datetime(f.day).dt.to_period('W-SUN').astype(str)
    rng=np.random.default_rng(2911288);cases=[];used=set()
    for start,end,side in [('0000','2026-03-31',1),('2026-04-01','2026-05-31',-1),('2026-06-01','2026-09-01',-1),('2026-09-02','9999',1)]:
        z=f.loc[f.day.between(start,end)&f.side.eq(side)&~f.week.isin(used)];week=rng.choice(sorted(z.week.unique()));used.add(week)
        options=z[z.week.eq(week)].sort_values('entry');cases.append(options.iloc[rng.integers(len(options))]);
    return [(f'g{i+1:02d}',r) for i,r in enumerate(cases)]


def run(reveal=False):
    folder=VIS/('outcome' if reveal else 'prefix');folder.mkdir(exist_ok=True,parents=True);prefix=[];results=[]
    if reveal:
        assert (VIS/'seal.txt').read_text().strip()==hashlib.sha256((VIS/'blind.json').read_bytes()).hexdigest()
    for cid,r in pick():
        raw,t,b,a,seg=tape(r.day);now=int(r.poi_be_active);i=index_at(raw,t,seg,now);side=int(r.side)
        end=int(r.parent_exit) if reveal and r.parent_exit>=0 else now;end=max(now,end)
        out_i=index_at(raw,t,seg,now+100_000_000) if reveal else -1
        close_now=(b[out_i] if side==1 else a[out_i])/10. if out_i>=0 and seg[out_i]==seg[i] else np.nan
        left=max(t[0],min(r.entry,now-480*NS)-15*NS);start=max(left,now-90*NS)
        fig,(ax,zoom,sp)=plt.subplots(3,1,figsize=(8.4,6.8),gridspec_kw={'height_ratios':[2.8,1.85,1.]})
        def gather(lo,hi):
            tt=np.r_[lo,t[(t>lo)&(t<hi)],hi];idx=t.searchsorted(tt,'right')-1;mask=(seg[idx]==seg[i])&(idx>=0)
            return (tt-now)/NS,np.where(mask,(b[idx] if side==1 else a[idx])/10.,np.nan),np.where(mask,(a[idx]-b[idx])/10.,np.nan)
        x,y,spr=gather(left,end);xx,yy,ss=gather(start,min(end,now+120*NS))
        for panel,p,v in [(ax,x/60,y),(zoom,xx,yy)]:
            panel.plot(p,v,color='#254964',lw=.8);panel.axhspan(min(r.poi,r.poi+side),max(r.poi,r.poi+side),color='#3b9980',alpha=.17)
            panel.axhline(r.entry_px,color='#a6632f',ls='--',lw=.9);panel.axvline(0,c='#654984',lw=1.1);panel.grid(alpha=.2)
        ax.scatter((r.entry-now)/60e9,r.entry_px,s=43,c='#aa6224',marker='^' if side>0 else 'v',zorder=4,label='исполненный вход')
        ax.plot([],[],color='#254964',label='цена исполнимого закрытия');ax.plot([],[],color='#3b9980',lw=5,alpha=.55,label='опубликованный POI')
        if reveal:
            ax.scatter(.1/60,close_now,color='#237b97',marker='s',s=23,zorder=5,label='закрытие +100 мс')
            for arm,mark,color,label in [('parent','x','#15212e','выход GRU'),('poi_be','o','#4d9e87','безубыток'),('poi_trail','D','#a36328','защита с трейлингом'),('vol','+','#924994','волатильностный трейлинг')]:
                if r[arm+'_end']>=0 and np.isfinite(r[arm]):ax.scatter((r[arm+'_end']-now)/60e9,r.entry_px+side*r[arm],color=color,marker=mark,s=39,zorder=5,label=label)
        ax.legend(fontsize=7,ncol=3);ax.set_ylabel('GC, USD/oz');ax.set_xlabel('Минуты от первого достижения POI');zoom.set_ylabel('GC, USD/oz');zoom.set_xlabel('Секунды от достижения')
        sp.plot(xx,ss,color='#8e657d',lw=.85);sp.axvline(0,c='#654984');sp.set_xlabel('Секунды от достижения');sp.set_ylabel('Спред, USD');sp.grid(alpha=.2)
        fig.suptitle(f"{cid}   {r.day}   {'LONG' if side>0 else 'SHORT'}   {pd.to_datetime(now,utc=True):%H:%M:%S} UTC\nВход {r.entry_px:.2f} · граница POI {r.poi:.2f} · g {r.scale:.2f} USD/oz",x=.105,ha='left',fontsize=11)
        fig.tight_layout();path=folder/(cid+'.png');fig.savefig(path,dpi=112);plt.close(fig)
        common=dict(case_id=cid,side='LONG' if side>0 else 'SHORT',decision_second=int(now//NS%86400),artifact=str(path.absolute()))
        prefix.append(common);results.append(dict(**common,day=r.day,entry=int(r.entry),now=now,parent_send=int(r.parent_signal),
            close_now=side*(close_now-r.entry_px),close_now_price=close_now,
            levels={k:r[k] for k in ['entry_px','scale','poi','poi_source']},arms={arm:dict(cash=r[arm],end=int(r[arm+'_end']),
                 after_seconds=(r[arm+'_end']-now)/NS,reason=int(r[arm+'_reason'])) for arm in ('parent','fixed','vol','poi_be','poi_trail','shift_trail')}))
    (VIS/('selection.json' if reveal else 'prefix_cases.json')).write_text(json.dumps(results if reveal else {'cases':prefix},ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    opt=argparse.ArgumentParser();opt.add_argument('--reveal',action='store_true');run(opt.parse_args().reveal)
