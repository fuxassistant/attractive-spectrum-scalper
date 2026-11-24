"""Independent executable-side reconstruction after the write-once blind reading."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prefix import HERE, CROSS, SMALL, SOURCE, NS, native, archive, cross, build_bricks, stamp


def first(t, mask):
    ix=np.flatnonzero(mask)
    return int(t[ix[0]]) if len(ix) else -1


def replay(p,r,lab,expected,catalog,zero):
    signal=int(r.signal_ns); entry=int(r.entry_ns); lag=100_000_000
    assert entry==signal+lag
    qt=native(r,min(int(r.support_end_ns),signal+910*NS),catalog)
    t=qt.available_ns.to_numpy()
    bid=qt.bid_nano.to_numpy();ask=qt.ask_nano.to_numpy();mid=(bid+ask)//2
    def bbo(i):
        assert int(t[0])<=i<=min(int(r.support_end_ns),signal+910*NS)
        j=t.searchsorted(i,'right')-1
        return float(bid[j]/NS),float(ask[j]/NS)
    def pnl(en,ex):
        long=ex[0]-en[1];short=en[0]-ex[1]
        return tuple(round(v,4) for v in ((long,short) if r.side==1 else (short,long)))
    en=bbo(entry);entries=[];audit={}
    target,fail=(4848.40,4846.95) if p['case_id']=='L' else (np.nan,4840.50)
    for k in (r.scale,2.,5.):
        is_small=k==r.scale
        scale=int(k*100);suffix=str(int(k)); end=int(r.exit_ns if is_small else lab['exit_'+suffix])
        reason=r.exit_reason if is_small else ('reverse' if lab['trigger_'+suffix]==1 else 'timer')
        at,ds=cross.clock(t,mid,zero,k)
        reverse=first(at,(at>signal)&(ds==-r.side))
        trigger=max(entry,reverse) if 0<=reverse<entry+900*NS else entry+900*NS
        assert end==trigger+lag and end<=r.support_end_ns, (p['case_id'],scale,end,trigger+lag,r.support_end_ns)
        ex=bbo(end);f,inv=pnl(en,ex)
        f0,i0=expected if is_small else (lab['follow_'+suffix],lab['opp_'+suffix])
        np.testing.assert_allclose((f,inv),(f0,i0),atol=1e-5)
        seq=(t>=entry)&(t<=end)
        path=(bid[seq]/NS-en[1]) if r.side==1 else (en[0]-ask[seq]/NS)
        path=np.r_[pnl(en,en)[0],path,f]
        row=dict(case_id=p['case_id'],origin_id=p['origin_id'],clock=scale,reason=reason,
                 entry_ns=entry,entry_bid=en[0],entry_ask=en[1],trigger_ns=trigger,exit_ns=end,
                 exit_local=stamp(end,p['zone'],'ms'),exit_bid=ex[0],exit_ask=ex[1],
                 relative_s=round((end-signal)/NS,3),follow=f,invert=inv,mae=float(path.min()),mfe=float(path.max()),
                 late_status='исходный вход',late_signal_ns=-1,late_entry_ns=-1,late_bid=np.nan,late_ask=np.nan,
                 late_follow=np.nan,late_invert=np.nan)
        if not is_small:
            conf=first(at,(at>signal)&(at<trigger)&(ds==r.side))
            row['late_status']='нет подтверждения'
            if conf>=0:
                newen=conf+lag
                # Record the executable alternative even if an exit arrives during submission.
                # Neither of the visual cases requires cancelling an in-flight order.
                paid=bbo(newen);late=pnl(paid,bbo(max(newen,trigger)+lag))
                row.update(late_status='вход' if newen<trigger else 'триггер во время задержки',
                           late_signal_ns=conf,late_entry_ns=newen,late_bid=paid[0],late_ask=paid[1],
                           late_follow=late[0],late_invert=late[1])
        entries.append(row)
    within=(t>=signal)&(t<=signal+60*NS)
    if p['case_id']=='L':
        audit['target_ns']=first(t,within&(bid>=round(target*NS)))
        audit['invalidation_ns']=first(t,within&(bid<=round(fail*NS)))
        if audit['target_ns']>=0:
            level_exit=bbo(audit['target_ns']+lag)
            audit.update(target_exit_bid=level_exit[0],target_exit_ask=level_exit[1],
                         immediate_follow_to_level=pnl(en,level_exit)[0])
    else:
        step=int(r.scale*NS);begin=np.flatnonzero((mid-zero)%step==0)[0];empty=np.empty(0,dtype=np.int64)
        br=build_bricks(t[begin:],mid[begin:],empty,empty,empty,step_nano=step)
        br=br[br.complete & br.end_ns.gt(signal)&br.end_ns.le(signal+60*NS)].copy()
        pair=br.direction.eq(-1)&br.direction.shift(1).eq(-1)&br.close_px.lt(4838.8)
        audit['confirmation_ns']=int(br.loc[pair,'end_ns'].iat[0]) if pair.any() else -1
        audit['two_renko']=br[['end_ns','direction','close_px']].to_dict('records')
        audit['risk_ns']=first(t,within&(ask>round(fail*NS)))
        if audit['confirmation_ns']>=0 and audit['confirmation_ns']+lag<r.flip_ns:
            after=bbo(audit['confirmation_ns']+lag)
            audit.update(confirmation_entry_bid=after[0],confirmation_entry_ask=after[1],
                         confirmed_follow_to_original_small=pnl(after,bbo(int(r.exit_ns)))[0])
    audit.update(case_id=p['case_id'],signal_ns=signal,support_60_s=bool(r.support_end_ns>=signal+60*NS),
                 bid_min_60=float(bid[within].min()/NS),bid_max_60=float(bid[within].max()/NS),
                 ask_min_60=float(ask[within].min()/NS),ask_max_60=float(ask[within].max()/NS))
    plot(p,r,t,bid/NS,ask/NS,entries,audit)
    return entries,audit


def plot(p,r,t,bid,ask,rows,audit):
    signal=int(r.signal_ns);rel=(t-signal)/NS; relentry=(r.entry_ns-signal)/NS
    maximum=max(63.,min(float((r.support_end_ns-signal)/NS),max(x['relative_s'] for x in rows)+6.))
    fig=plt.figure(figsize=(13.3,8.4))
    gs=fig.add_gridspec(3,2,height_ratios=[1.,.83,.64],hspace=.68,wspace=.23,top=.85,bottom=.095,left=.078,right=.98)
    a=fig.add_subplot(gs[0,:]);b=fig.add_subplot(gs[1,0]);c=fig.add_subplot(gs[1,1]);d=fig.add_subplot(gs[2,:])
    colors=['#256c96','#c07937','#865c9d']
    for ax,right in [(a,maximum),(b,60.)]:
        sel=(rel>=-10)&(rel<=right)
        ax.fill_between(rel[sel],bid[sel],ask[sel],color='#a7b7bb',alpha=.40)
        ax.plot(rel[sel],(bid[sel]+ask[sel])*.5,c='#455c65',lw=.72)
        ax.axvline(0,c='#4b686c',lw=.8,ls='--')
        ax.scatter([relentry],[rows[0]['entry_ask'] if r.side>0 else rows[0]['entry_bid']],s=53,c='#227360',zorder=5,marker='D')
        for col,row in zip(colors,rows):
            x=row['relative_s']
            if x<=right:
                ax.axvline(x,c=col,lw=1,ls=':');ax.scatter([x],[row['exit_bid'] if r.side==1 else row['exit_ask']],s=42,c=col,zorder=5)
            if row['late_entry_ns']>=0:
                lx=(row['late_entry_ns']-signal)/NS
                if lx<=right:ax.scatter([lx],[row['late_ask'] if r.side==1 else row['late_bid']],s=62,marker='D',facecolor='none',edgecolor=col,lw=1.7,zorder=5)
        ax.set(xlim=(-10,right),xlabel='Секунды от исходного сигнала',ylabel='Цена GC, USD/oz')
        ax.ticklabel_format(useOffset=False,axis='y')
    a.set_title('Весь наблюдаемый путь до трёх выходов',loc='left',fontsize=10)
    b.set_title('Первые 60 секунд',loc='left',fontsize=10)
    if p['case_id']=='L':
        for y,color in [(4848.40,'#38875b'),(4846.95,'#b6674e')]: b.hlines(y,0,60,ls='--',color=color,lw=.9)
    else:
        for y,color in [(4838.80,'#38875b'),(4840.50,'#b6674e')]: b.hlines(y,0,60,ls='--',color=color,lw=.9)
    sel=(rel>=relentry)&(rel<=maximum)
    follow=bid-rows[0]['entry_ask'] if r.side==1 else rows[0]['entry_bid']-ask
    opp=rows[0]['entry_bid']-ask if r.side==1 else bid-rows[0]['entry_ask']
    c.plot(rel[sel],follow[sel],lw=.8,c='#278675',label='По сигналу')
    c.plot(rel[sel],opp[sel],lw=.8,c='#9c6962',label='Против')
    c.axhline(0,lw=.7,c='#869997')
    for co,row in zip(colors,rows):
        c.scatter([row['relative_s']]*2,[row['follow'],row['invert']],s=24,c=co,zorder=5)
    c.set(xlabel='Секунды от исходного сигнала',ylabel='USD/oz при закрытии')
    c.set_title('Текущая ликвидационная стоимость двух сторон',loc='left',fontsize=10)
    c.legend(fontsize=8,ncol=2,loc='best')
    for ax in [a,b,c]:ax.spines[['top','right']].set_visible(False)
    d.set_axis_off()
    body=[]
    for row in rows:
        late='—' if row['late_entry_ns']<0 else f"{stamp(row['late_entry_ns'],p['zone'],'ms')}   {row['late_bid']:.2f}/{row['late_ask']:.2f}"
        pnl_late=f"{row['late_follow']:+.2f} / {row['late_invert']:+.2f}" if row['late_entry_ns']>=0 else '—'
        label='таймер' if row['reason']=='timer' else 'кирпич'
        body.append([f"Re{row['clock']} · {label}",row['exit_local'],f"{row['exit_bid']:.2f} / {row['exit_ask']:.2f}",
            f"{row['follow']:+.2f} / {row['invert']:+.2f}",late,pnl_late])
    table=d.table(cellText=body,colLabels=['Выход','Местное время','bid / ask выхода','Сразу: по / против','Позже: время и bid/ask входа','Позже: по / против'],
                  colWidths=[.13,.14,.17,.13,.28,.15],cellLoc='center',bbox=[0,.02,1,.98])
    table.auto_set_font_size(False);table.set_fontsize(8.8)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor('#d6dfe1')
        if i==0:cell.set_facecolor('#edf2f3')
        elif j==0:cell.get_text().set_color(colors[i-1]);cell.get_text().set_fontweight('bold')
    name='LONG' if r.side==1 else 'SHORT'
    fig.text(.05,.95,f"{p['case_id']}  •  {stamp(signal,p['zone'],'ms')} {p['zone']}  •  {name} Re{int(100*r.scale)}/2",size=16,weight='bold',color='#213c47')
    fig.text(.05,.905,f"Вход на 100 мс: bid {rows[0]['entry_bid']:.2f} / ask {rows[0]['entry_ask']:.2f}. Спред включён, дополнительная комиссия 0. Стоимость в USD/oz.",size=10)
    fig.text(.05,.041,'Ромб — исполненный вход; пустой ромб — поздний сонаправленный пакет. Точка — выход. Пунктир в увеличении — два заранее записанных ориентира.',size=9,color='#52656c')
    dest=HERE/'outcome';dest.mkdir(exist_ok=True)
    fig.savefig(dest/(p['case_id']+'.png'),dpi=140,facecolor='white');plt.close(fig)


def main():
    assert hashlib.sha256((HERE/'blind_review.json').read_bytes()).hexdigest()=='efaec528858cfadb353834288f971ce09e1ed9b1e1dc207ee9d4bfb1f59bf4ee'
    picks=json.loads((HERE/'prefix_cases.json').read_text(encoding='utf-8'))['cases'];ids=[x['origin_id'] for x in picks]
    r=pd.read_parquet(SMALL/'meta.parquet',filters=[('origin_id','in',ids)]).set_index('origin_id')
    labels=pd.read_parquet(CROSS/'labels.parquet',filters=[('origin_id','in',ids)]).set_index('origin_id')
    cat=archive.replay.source_catalog()
    zeros=pd.read_csv(SOURCE/'data/sessions.csv',usecols=['date','symbol','zero']).set_index(['date','symbol']).zero
    with np.load(SMALL/'arrays.npz') as bank:
        np.testing.assert_array_equal(bank['origin_id'][ids],ids)
        expected=np.column_stack([bank['cash_follow'][ids],bank['cash_invert'][ids]])
    rows=[];audits=[]
    for j,p in enumerate(picks):
        ix=ids[j];s=r.loc[ix]
        clock_row={key:labels.at[ix,key] for key in labels.columns}
        rr,audit=replay(p,s,clock_row,expected[j],cat,int(zeros.loc[(s.date,s.symbol)]))
        rows.extend(rr);audits.append(audit)
    f=pd.DataFrame(rows);f.to_csv(HERE/'native_receipt.csv',index=False)
    (HERE/'blind_expectations_revealed.json').write_text(json.dumps(audits,indent=2),encoding='utf-8')
    models=[]
    for arch in ['lstm','ssd']:
        for scale in [2,5]:
            v=pd.read_parquet(CROSS/'models'/f'{arch}_{scale}'/'predictions.parquet',filters=[('origin_id','in',ids)])
            v['clock']=scale*100;v['arch']=arch;models.append(v)
    pd.concat(models).merge(f[['origin_id','clock','follow','invert']],on=['origin_id','clock']).to_csv(HERE/'forecasts.csv',index=False)
    print(f.to_string(index=False));print(audits)


if __name__=='__main__':main()
