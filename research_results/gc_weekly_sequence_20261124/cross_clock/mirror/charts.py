"""Show a physical conditional path audit and aggregate null comparisons."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent;CROSS=HERE.parent;RUN=CROSS.parent
sys.path.insert(0,str(CROSS/'visual'))
from prefix import native,archive


def examples():
    physical=pd.read_parquet(HERE/'paths.parquet')
    picks=json.loads((CROSS/'visual/prefix_cases.json').read_text())['cases']
    picks=[(x['case_id'],x['origin_id']) for x in picks]
    both_inverse=physical[(physical.real_opp>=1)&(physical.mirror_opp>=1)&physical.real_timer_f.notna()
       &physical.real_follow.lt(physical.real_opp)&physical.mirror_follow.lt(physical.mirror_opp)
       &((physical.real_exit-physical.mirror_exit).abs()>=60e9)].sort_values('signal_ns')
    added=both_inverse.iloc[len(both_inverse)//2]
    picks.append(('K',int(added.origin_id)))
    meta=pd.read_parquet(RUN/'small_bricks/meta.parquet',filters=[('origin_id','in',[j for _,j in picks])]).set_index('origin_id')
    src=archive.replay.source_catalog();data=physical.set_index('origin_id')
    fig,axes=plt.subplots(3,2,figsize=(12,7.5),gridspec_kw={'width_ratios':[3,1.15],'hspace':.55,'wspace':.08})
    rows=[]
    for (case,jj),(ax,info) in zip(picks,axes):
        r=data.loc[jj];m=meta.loc[jj];t0=int(r.signal_ns)
        end=int(r.entry_ns)+900_100_000_000
        qt=native(m,min(int(m.support_end_ns),end+5*10**9),src)
        qt=qt.loc[qt.available_ns.ge(t0-60*10**9)&qt.available_ns.le(end)]
        t=(qt.available_ns.to_numpy()-t0)/6e10
        px=r.side*((qt.bid_nano.to_numpy()+qt.ask_nano.to_numpy())/2-r.center)/1e9
        mask=t<0
        ax.plot(t[mask],px[mask],color='#677176',lw=.85)
        ax.axhline(0,color='#a9b6bb',lw=.5);ax.axvline(0,color='#829196',ls=':',lw=.8)
        notes=[]
        for sign,name,title,color in [(1,'real','Архив','#117d79'),(-1,'mirror','Отражение','#ab6338')]:
            duration=(r[name+'_exit']-t0)/6e10 if r[name+'_exit']>=0 else np.nan
            future=t>=0
            line=sign*px
            if not np.isnan(duration):future&=t<=duration
            ax.plot(t[future],line[future],color=color,lw=.9,alpha=.9)
            if not np.isnan(duration):
                relative=r.side*((r[name+'_exit_ask']+r[name+'_exit_bid'])/2-r.center)/1e9
                ax.scatter([duration],[relative],color=color,s=42,marker='o',edgecolors='white',linewidth=.8,zorder=5)
                info_time=f'{duration:.1f} мин'
                money=f'{r[name+"_follow"]:+.2f} / {r[name+"_opp"]:+.2f}'
            else:info_time='нет исхода';money='неизвестно'
            notes.append((title,color,info_time,money))
        if t[-1]<14.8:ax.axvspan(t[-1],15,color='#e9edef',alpha=.85)
        ax.set_xlim(-1,15.35);ax.set_ylabel('USD/oz',fontsize=9);ax.grid(axis='y',color='#e3e8e8',lw=.5)
        ax.spines[['top','right']].set_visible(False)
        for st in ['bottom','left']:ax.spines[st].set_color('#c4cdcb')
        ax.tick_params(labelsize=8)
        stamp=pd.Timestamp(t0,unit='ns',tz='UTC').strftime('%d.%m.%Y %H:%M:%S UTC')
        ax.set_title(f'{case}    {stamp}      Re{int(r.scale*100)}/{r.family[-1]}  '+('LONG' if r.side==1 else 'SHORT'),
                     loc='left',fontsize=10,fontweight='bold')
        if case=='K':ax.set_xlabel('Минуты от решения',fontsize=9)
        info.axis('off');info.text(.01,.96,'По механике / инверсия',va='top',fontsize=9,fontweight='bold',transform=info.transAxes)
        for idx,(title,color,tm,cash) in enumerate(notes):
            iy=.72-.38*idx
            info.text(.01,iy,title+' · '+tm,color=color,fontsize=9,fontweight='bold',transform=info.transAxes)
            info.text(.01,iy-.17,cash,color='#263537',fontsize=10,transform=info.transAxes)
        rows.append(dict(code=case,origin_id=jj,utc=stamp,side=int(r.side),signal_mid=r.center/1e9,
           geometry=r.geometry,lstm=r.lstm,ssd=r.ssd,actual_f=r.real_follow,actual_i=r.real_opp,
           mirror_f=r.mirror_follow,mirror_i=r.mirror_opp,eligible_counterexample_count=len(both_inverse) if case=='K' else None))
    fig.suptitle('Один сигнал, две траектории и разное время выхода',x=.1,y=.98,ha='left',fontsize=16,weight='bold')
    fig.text(.1,.934,'Выше нуля — движение midpoint в пользу механической стороны. Точки — фактическое или рассчитанное закрытие. '
             'Серый фон — разрыв данных.',fontsize=9,color='#455559')
    fig.text(.1,.035,'L и N выбраны до раскрытия рыночных исходов. K иллюстрирует одинаковую выигрышную сторону при отражённых ходах и выбран по исходам. '
             'Вход и выход по bid/ask.',fontsize=8,color='#455559')
    fig.subplots_adjust(left=.08,right=.98,bottom=.11,top=.865)
    fig.savefig(HERE/'paired_paths.png',dpi=150,bbox_inches='tight',facecolor='white');plt.close(fig)
    pd.DataFrame(rows).to_csv(HERE/'examples.csv',index=False)


def comparison():
    obs=pd.read_csv(HERE/'outcomes.csv');fair=pd.read_csv(HERE/'fair_outcomes.csv')
    frames=[obs,fair]
    choices=[('full_timer_coarse_real','Реальный путь'),('full_timer_coarse_pair','Архив и его отражение'),
             ('fair_coarse','Независимые знаки шагов')]
    if (HERE/'fair_own_clock.csv').exists():
        own=pd.read_csv(HERE/'fair_own_clock.csv').query("clock=='own'").assign(cohort='fair_own')
        frames.append(own);choices.append(('fair_own','Те же шаги, у сторон свой выход'))
    choices.append(('fair_timer','Те же шаги, выход по таймеру'))
    df=pd.concat(frames,ignore_index=True).set_index(['cohort','model'])
    fig,(auc,net)=plt.subplots(1,2,figsize=(11.2,4.7),gridspec_kw={'width_ratios':[1.3,1]})
    colors=['#127a75','#77498e','#c17636']
    for model,label,cl,offset in zip(['lstm','ssd','geometry'],['LSTM','Mamba-2','Расстояния до границ'],colors,[-.17,0,.17]):
        info=[df.loc[(co,model)] for co,_ in choices];y=np.arange(len(choices))+offset
        for ax,val,key in [(auc,'auc','auc'),(net,'net','net')]:
            low=[t[key+'_lo'] for t in info];hi=[t[key+'_hi'] for t in info];mid=[t[val] for t in info]
            ax.hlines(y,low,hi,color=cl,alpha=.48,lw=1.5);ax.scatter(mid,y,color=cl,s=18,label=label,zorder=3)
    auc.set_yticks(range(len(choices)),[title for _,title in choices],fontsize=9);net.set_yticks(range(len(choices)),['']*len(choices))
    auc.axvline(.5,color='#869398',ls='--',lw=.8);net.axvline(0,color='#869398',ls='--',lw=.8)
    auc.set_title('AUC денежной стороны среди исходов ≥$1',fontsize=10.5,loc='left',weight='bold')
    net.set_title('Суммарный результат после спреда, USD/oz',fontsize=10.5,loc='left',weight='bold')
    for ax in [auc,net]:
        ax.invert_yaxis();ax.grid(axis='x',color='#e1e7e5',lw=.65);ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y',length=0);ax.tick_params(axis='x',labelsize=8)
    handles,labels=auc.get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='lower center',bbox_to_anchor=(.52,.055),frameon=False,fontsize=9)
    fig.suptitle('Что сохраняется после удаления будущего направления',x=.08,y=.98,ha='left',fontsize=15,weight='bold')
    fig.text(.08,.035,'Одинаковые входы с полной 15-минутной поддержкой. Отрезки — 95%-е интервалы по четырёхнедельным блокам.',fontsize=8,color='#495959')
    fig.tight_layout(rect=[0,.15,1,.90]);fig.savefig(HERE/'comparison.png',dpi=155,bbox_inches='tight');plt.close(fig)


if __name__=='__main__':
    examples()
    if (HERE/'fair_outcomes.csv').exists():comparison()
