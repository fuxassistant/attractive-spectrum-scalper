"""Matched trigger-time charts with independently sealed individual outcomes."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.sixhour_flow.features import trades_source
from .gru_stop_state import ROOT,BASE,tape,index_at,NS

VIS=ROOT/'visual'


def cases():
    s=pd.read_parquet(ROOT/'states.parquet');s=s[s.close.notna()&s.hold.notna()];rng=np.random.default_rng(2901126);out=[]
    for side in [-1,1]:
        z=s[s.side.eq(side)&s.day.ge('2026-04-01')].copy().sort_values('entry');z['difference']=z.close-z.hold;z['profit']=z.difference>0
        z=z[z.difference.abs().gt(1.)];cols=['log_g','mark_g','best_g','age','age_active','log_spread'];features=z[cols].copy();features=features/(features.quantile(.75)-features.quantile(.25)).replace(0,1)
        order=rng.permutation(z.index);seen=False
        for ix in order:
            a=z.loc[ix];b=z[z.profit.ne(a.profit)&z.phase.eq(a.phase)&z.day.ne(a.day)]
            if b.empty:continue
            dist=(features.loc[b.index]-features.loc[ix]).pow(2).sum(axis=1);neighbor=dist.idxmin()
            out.extend([int(a.entry),int(z.loc[neighbor,'entry'])]);seen=True;break
        assert seen
    rng.shuffle(out);return out


def run(reveal=False):
    if reveal:assert hashlib.sha256((VIS/'blind.json').read_bytes()).hexdigest()==(VIS/'seal.txt').read_text().strip()
    folder=VIS/('outcome' if reveal else 'prefix');folder.mkdir(parents=True,exist_ok=True);parent=pd.read_parquet(BASE/'paths.parquet').set_index('entry');prefix=[];record=[]
    for index,entry in enumerate(cases()):
        cid=f's{index+1:02d}';r=parent.loc[entry];now=int(r.vol_trigger);side=int(r.side);raw,t,b,a,seg=tape(r.day);j=index_at(raw,t,seg,now)
        decision=(b[j] if side==1 else a[j])/10.;left=min(entry,now-5*60*NS);right=max(now,r.parent_exit) if reveal else now
        def series(st,en):
            tt=np.r_[st,t[(t>st)&(t<en)],en];ix=t.searchsorted(tt,'right')-1;known=(ix>=0)&(seg[ix]==seg[j]);liq=(b[ix] if side==1 else a[ix])/10.
            return (tt-now)/NS,np.where(known,liq,np.nan),np.where(known,(a[ix]-b[ix])/10.,np.nan)
        x,y,sp=series(left,right);xx,yy,ss=series(max(left,now-90*NS),min(right,now+100*NS));fig,(ax,zoom,flow)=plt.subplots(3,1,figsize=(8.5,6.8),gridspec_kw={'height_ratios':[2.5,1.6,1.05]})
        for pane,ts,vals in [(ax,x/60,y),(zoom,xx,yy)]:
            pane.plot(ts,vals,c='#244963',lw=.8);pane.axvline(0,c='#655184',lw=1);pane.axhline(r.entry_px,ls='--',lw=.7,c='#b16b32');pane.grid(alpha=.18)
            if np.isfinite(r.poi):
                if (min(r.poi,r.poi+side)<np.nanmax(vals)+r.scale) and (max(r.poi,r.poi+side)>np.nanmin(vals)-r.scale):pane.axhspan(min(r.poi,r.poi+side),max(r.poi,r.poi+side),color='#4b9e82',alpha=.15)
        ax.scatter((entry-now)/60e9,r.entry_px,marker='^' if side==1 else 'v',c='#a5662b',zorder=4,label='вход');ax.scatter(0,decision,color='#675080',zorder=5,s=30,label='команда защиты')
        if reveal:
            ax.scatter((r.vol_end-now)/60e9,r.entry_px+side*r.vol,marker='s',color='#a36237',label='закрыть через 100 мс');ax.scatter((r.parent_exit-now)/60e9,r.entry_px+side*r.parent,marker='x',color='#162d3b',label='держать до GRU')
        ax.legend(fontsize=7,ncol=3);ax.set_xlabel('Минуты от команды защитного выхода');ax.set_ylabel('GC, USD/oz');zoom.set_ylabel('GC, USD/oz');zoom.set_xlabel('Секунды от команды')
        path=trades_source(r.day);h=now+int(xx[-1]*NS);st=now+int(xx[0]*NS);bins=np.arange(np.floor(xx[0]),np.ceil(xx[-1])+1)
        if path.exists():
            tr=pd.read_parquet(path,columns=['ts_recv','side','size']);tr=tr[tr.ts_recv.gt(st)&tr.ts_recv.le(h)];xt=(tr.ts_recv-now)/NS
            for sign,code,color,lbl in [(1,66,'#408975','покупки'),(-1,65,'#a6624d','продажи')]:
                mask=tr.side.eq(code);counts=np.histogram(xt[mask],bins,weights=tr.loc[mask,'size'])[0].astype(float);flow.bar(bins[:-1]+.5,sign*counts,width=.84,color=color,label=lbl)
            flow.legend(fontsize=7,ncol=2)
        else:flow.text(.01,.8,'Принты недоступны',transform=flow.transAxes)
        flow.axvline(0,c='#655184');flow.axhline(0,c='#777',lw=.4);flow.set_ylabel('Контракты/с');flow.set_xlabel('Секунды от команды');flow.grid(alpha=.16)
        fig.suptitle(f"{cid}   {r.day}   {'LONG' if side>0 else 'SHORT'}   {pd.to_datetime(now,utc=True):%H:%M:%S} UTC\nВход {r.entry_px:.2f} · защита сработала при {decision:.2f} · g {r.scale:.2f} USD/oz",x=.10,ha='left',fontsize=11)
        fig.tight_layout();file=folder/(cid+'.png');fig.savefig(file,dpi=112);plt.close(fig)
        header=dict(case_id=cid,side='LONG' if side==1 else 'SHORT',decision_second=int(now//NS%86400),artifact=str(file.absolute()));prefix.append(header)
        record.append(dict(**header,day=r.day,now=now,entry=entry,entry_px=r.entry_px,when=decision,scale=r.scale,poi=r.poi,source=r.poi_source,
                    close_px=r.entry_px+side*r.vol,close=r.vol,close_end=int(r.vol_end),hold=r.parent,hold_px=r.entry_px+side*r.parent,
                    hold_end=int(r.parent_exit),hold_seconds=(r.parent_exit-now)/NS))
    (VIS/('selection.json' if reveal else 'prefix_cases.json')).write_text(json.dumps(record if reveal else {'cases':prefix},indent=2,ensure_ascii=False),encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--reveal',action='store_true');run(parser.parse_args().reveal)
