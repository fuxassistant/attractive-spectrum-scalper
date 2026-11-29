"""Audit the frozen range model's packet, POI and geometry inputs on eight consecutive weeks."""
import hashlib
import html
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from numba import njit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from experiments.poi_range_ssl.data import OUT as SOURCE, CHANNELS, CONTEXT, HORIZONS, DISTANCES
from experiments.poi_range_ssl.learn import GEOMETRY, scaling, transform
from experiments.poi_route_risk.prepare import CACHE, NS, TAPE, quotes
from experiments.poi_route_risk.memory import interactions
from experiments.poi_selfcrit_90.build import unique_parents


OUT = Path("research_results/poi_atlas/base")
START, END = "2026-07-06", "2026-08-31"
CON = list(dict.fromkeys(CONTEXT + GEOMETRY))
FIELDS = CHANNELS + CON
KINDS = ["Минимум", "Около медианы", "Максимум", "Случайный"]
TARGETS = {"rotation":"обход двух стенок до локального выхода, 5 мин",
           "compression":"сжатие последней минуты к пятой минуте",
           "touch_up":"касание +1S за 5 минут"}
CLOCK = "S — ширина последней минуты у отсечки, минимум 0,50 USD/oz. Ноль цены — mid на отсечке."

# Display name, units, exact construction and a trader interpretation specific to the feature.
D = {
 "open_rel":("Начало пакета","S","(первый секундный mid пакета − конечный mid эпизода) / S.","Показывает, с какой стороны цена начинала этот 30-секундный отрезок. Референс становится известен на общей отсечке."),
 "high_rel":("Верх пакета","S","(максимальный секундный mid пакета − конечный mid эпизода) / S.","Описывает достигнутый верх внутри пакета. Порядок достижения верха и низа из одной пары экстремумов восстановить нельзя."),
 "low_rel":("Низ пакета","S","(минимальный секундный mid пакета − конечный mid эпизода) / S.","Описывает глубину нижней экскурсии внутри пакета. Межсекундные проходы могут отсутствовать на сетке."),
 "close_rel":("Конец пакета","S","(последний секундный mid пакета − конечный mid эпизода) / S.","Профиль окончания пакетов перед стагнацией. Последний элемент всегда равен нулю по определению."),
 "path":("Длина пути в пакете","S","Сумма 29 модулей приращений секундного mid внутри пакета / S.","Различает пройденный путь у похожих закрытий. Переход между соседними пакетами в эту сумму не входит."),
 "spread":("Спред в масштабе зоны","S","(ask − bid) на последней секунде пакета / S.","Сколько ширины зоны занимает видимый спред. Сделка в книгу может дать дополнительное проскальзывание."),
 "gap_vwap60":("Расстояние до минутного VWAP","S","(mid − VWAP трейдов за 60 с) на конце пакета / S.","Сглаженная быстрая опора. Мгновенный проход котировки без объёма влияет на mid и может почти не сдвинуть VWAP."),
 "gap_vwap300":("Расстояние до пятиминутного VWAP","S","(mid − VWAP трейдов за 300 с) на конце пакета / S.","Смещение относительно недавнего центра проторгованного объёма."),
 "slope_vwap300":("Сдвиг VWAP внутри пакета","S","Разность пятиминутного VWAP в последнюю и первую секунды пакета / S.","Показывает дрейф опоры за 29 секунд. Скорость на секунду здесь не вычисляется."),
 "gap_vwap1800":("Расстояние до получасового VWAP","S","(mid − VWAP трейдов за 1 800 с) на конце пакета / S.","Отделяет отрыв от более медленной опоры. Само смещение не определяет, последует ли продолжение или возврат."),
 "sd300":("Разброс цен сделок вокруг VWAP","S","Корень из взвешенной объёмом дисперсии цен за 300 с на конце пакета / S.","Широкий пятиминутный след относительно последней минуты помогает различать сжатие и общий низкий темп."),
 "log_volume300":("Объём торгов за пять минут","ln(1+контракты)","Натуральный логарифм единицы плюс сумма размеров сделок за последние 300 с.","Отражает интенсивность торгов. Показатель объединяет покупки и продажи."),
 "log_scale":("Масштаб текущей зоны","ln S","Натуральный логарифм S, один и тот же для всех 30 пакетов.","Возвращает сети абсолютный масштаб, который исчез при нормировке цен на S. При ширине до 0,50 различия скрываются."),
 "sin_london_clock":("Часы Лондона, синус","безразмерно","sin(2π × время в часах от 08:00 Лондона / 24), одна координата на весь эпизод.","В паре с косинусом кодирует время отсечки. Динамику внутри пятнадцатиминутной последовательности не кодирует."),
 "cos_london_clock":("Часы Лондона, косинус","безразмерно","cos(2π × время в часах от 08:00 Лондона / 24), одна координата на весь эпизод.","Парная координата для различения одинаковых значений синуса. Идентичное время может попадать в разные рыночные режимы."),
 "x_risk":("Первоначальная дистанция риска","USD/oz","Ориентированное расстояние от исходного ask LONG / bid SHORT до структурного стопа родительской гипотезы у её POI.","Контекст того, при каком размере исходной конструкции возникло посещение B. Стоп относится к более ранней сделке."),
 "side":("Сторона родительской гипотезы","±1","+1 для исходного LONG, −1 для исходного SHORT.","Ориентир знака для VWAP, движения и Renko в контексте. После посещения модель может рассматривать другую сторону."),
 "x_minutes_from_london":("Возраст лондонской сессии","мин","Время решения минус 08:00 Europe/London с учётом местного календаря.","Календарная координата, дублирующая информацию круговых часов в последовательности."),
 "x_spread":("Исполняемый спред на отсечке","USD/oz","Последние известные ask − bid на секундной сетке решения.","Минимальная наблюдаемая дистанция покупки и продажи с двух сторон книги до следующего изменения котировки."),
 "x_range60":("Ширина последней минуты","USD/oz","Максимум минус минимум 60 секундных mid, включая отсечку.","Исходный размах текущей стагнации. Поле ширины width у геометрического контроля идентично."),
 "width":("Ширина геометрического контроля","USD/oz","Верхняя стенка минус нижняя стенка по 60 секундным mid.","Точная копия x_range60 у тех же визитов, передаётся отдельному базовому контролю."),
 "x_range300":("Ширина последних пяти минут","USD/oz","Максимум минус минимум на последних 300 секундных mid.","Ставит локальный минутный диапазон в контекст. Соотношение ширин участвовало в исходном отборе стагнации."),
 "x_move60":("Смещение за минуту","USD/oz","(последний mid − первый mid из 60 отсчётов) × сторона родителя.","Положительный знак означает прогресс первоначальной гипотезы. При SHORT это снижение абсолютной цены."),
 "x_move300":("Смещение за пять минут","USD/oz","(последний mid − первый mid из 300 отсчётов) × сторона родителя.","Описывает подход к B по ходу исходной сделки либо против неё."),
 "x_eff60":("Направленность минутного пути","доля 0…1","Модуль чистого смещения / сумма модулей 59 приращений. На нулевом пути ставится 0.","Через отбор стагнации область ограничена сверху 0,22. Значения описывают степень блуждания среди уже вязких визитов."),
 "x_eff300":("Направленность пятиминутного пути","доля 0…1","Модуль чистого смещения / сумма модулей 299 приращений. На нулевом пути ставится 0.","Позволяет отличить минутную остановку после направленного подхода от более длительного блуждания."),
 "x_near60":("Доля минуты около B","доля 0…1","Доля из последних 60 секунд с |mid − B| ≤ 1 USD/oz.","При отборе требуется минимум 0,5. Измеряет присутствие по времени, объём в зоне может быть иным."),
 "x_volume300":("Оборот к отсечке","контракты","Сумма размеров нативных сделок в (t−300 с, t].","Показывает, сколько контрактов реально прошло в окне независимо от числа изменений котировок."),
 "x_vwap_gap60":("Цена против VWAP 1 мин","USD/oz","(mid − VWAP 60 с) × сторона родителя.","Положительное отклонение выглядит выгодным относительно направления родителя. У SHORT ценовая линия лежит ниже VWAP."),
 "x_vwap_gap300":("Цена против VWAP 5 мин","USD/oz","(mid − VWAP 300 с) × сторона родителя.","Показывает растянутость исходного движения к B относительно пяти минут объёма."),
 "x_vwap_sd300":("Разброс исполнений за пять минут","USD/oz","Популяционное стандартное отклонение цен исполнений с весами по объёму за 300 с.","Разброс цен контрактов в абсолютных деньгах. Направление движения в показателе отсутствует."),
 "x_vwap_slope300":("Минутный дрейф VWAP 5 мин","USD/oz","(VWAP 300 с сейчас − тот же VWAP 60 с назад) × сторона родителя.","Медленная опора двигалась по ходу родителя либо против. Лаг здесь 60 секунд, у пакетного slope_vwap300 — 29 секунд."),
 "x_prior_close_offset":("Отрыв от предыдущего закрытия","USD/oz","(текущий mid − последний mid предыдущего доступного сопоставимого дня) × сторона родителя.","Широкий дневной контекст. Используется закрытие сетки прежнего дня. При пропуске этого дня или отсутствии валидной котировки значение скрыто."),
}
for sc in (50,100,200,500):
    D[f"x_r{sc}_direction"]=(f"Направление Renko {sc}","±1",
        f"Последнее опубликованное направление Renko с кирпичом {sc/100:g} USD/oz в непрерывном сегменте × сторона родителя.",
        "Знак +1 означает согласие с родительской сделкой. Длительность, объём и число кирпичей в самом знаке отсутствуют.")
for tag,kind in (("break","пробоя"),("reject","отбоя")):
    D[f"x_b_{tag}_n"]=(f"Число событий типа «{kind[:-1]}» у B" if tag=="break" else "Количество отбоев у B","события",
        f"Число завершённых эпизодов {kind} у B после первой доступной публикации B в текущем и доступном предыдущем дне.",
        "Каждому событию нужен наблюдённый подход и 30 последовательных секунд подтверждения. Несостоявшиеся эпизоды и разрывы не входят в счёт.")
    D[f"x_b_{tag}_age_min"]=(f"Давность последнего {kind}","календарные мин",
        f"Время от публичного подтверждения последнего {kind} до текущей отсечки, включая перерывы и выходные.",
        "Измеряет, когда возникла доступная память места. При отсутствии такого события значение неизвестно; нулевой давности здесь нет.")
    D[f"x_b_{tag}_penetration"]=(f"Проникновение при последнем событии {kind}","USD/oz",
        f"Наибольшее (mid − B) × направление подхода от входа в полосу B до подтверждения {kind}.",
        "Знак задан подходом к B. Даже отрицательное значение у отбоя возможно, если все отсчёты остались по исходную сторону центра.")
D["x_b_break_n"]=("Количество пробоев B",*D["x_b_break_n"][1:])
assert set(FIELDS)==set(D)


def examples(values, feature, width=1):
    """Finite observations only; random independent of outcome. Different episodes on ties."""
    a=np.asarray(values).reshape(-1)
    good=np.flatnonzero(np.isfinite(a))
    seed=int.from_bytes(hashlib.sha256(feature.encode()).digest()[:4],"little")
    shuffled=np.random.default_rng(seed).permutation(good)
    result=[]
    for v in (np.min(a[good]),np.median(a[good]),np.max(a[good]),None):
        candidates=shuffled if v is None else shuffled[np.abs(a[shuffled]-v)==np.min(np.abs(a[good]-v))]
        fresh=[k for k in candidates if int(k)//width not in {old//width for old in result}]
        result.append(int(fresh[0] if fresh else candidates[0]))
    return [divmod(k,width) for k in result]


def independent_packets(frame,i,angle):
    mid=((frame.ask+frame.bid)/2).to_numpy()
    S=max(.5,np.ptp(mid[i-59:i+1]))
    rows=[]
    for e in range(i-870,i+1,30):
        z=e-29
        c=mid[z:e+1]
        vals=[(v-mid[i])/S for v in (c[0],max(c),min(c),c[-1])]
        vals += [np.abs(np.diff(c)).sum()/S, (frame.ask.iat[e]-frame.bid.iat[e])/S]
        vals += [(c[-1]-frame.vw60.iat[e])/S,(c[-1]-frame.vw300.iat[e])/S,
                 (frame.vw300.iat[e]-frame.vw300.iat[z])/S,(c[-1]-frame.vw1800.iat[e])/S,
                 frame.sd300.iat[e]/S,np.log1p(frame.volume300.iat[e]),np.log(S),np.sin(angle),np.cos(angle)]
        rows.append(vals)
    return np.array(rows,dtype=np.float32)


def direct_tape(date,source,frame,grp):
    """Verify full native bid/ask grid for the used histories & trade-weighted price moments at packet boundaries."""
    t,bid,ask,sg,_=quotes(source)
    sec=frame.t.to_numpy()
    qi=np.unique(np.concatenate([np.arange(sec.searchsorted(r.visit_ns)-899,sec.searchsorted(r.visit_ns)+1) for r in grp.itertuples()]))
    j=t.searchsorted(sec[qi],"right")-1
    assert np.all(j>=0) and np.all(sec[qi]-t[j]<=15*NS) and np.array_equal(sg[j], frame.seg.to_numpy()[qi])
    np.testing.assert_allclose(bid[j]/NS,frame.bid.to_numpy()[qi],atol=1.e-8,rtol=0)
    np.testing.assert_allclose(ask[j]/NS,frame.ask.to_numpy()[qi],atol=1.e-8,rtol=0)
    # Independent direct sums at all packet starts/ends and the minute-lag VWAP used by context.
    selectors=np.r_[np.arange(-899,1,30),np.arange(-870,1,30),-60,0]
    ii=np.unique(np.concatenate([sec.searchsorted(r.visit_ns)+selectors for r in grp.itertuples()]))
    tr=pd.read_parquet(TAPE/(date+".parquet"),columns=["ts_recv","price","size"])
    ts=tr.ts_recv.to_numpy()
    q=tr["size"].to_numpy(); px=tr.price.to_numpy()
    assert np.all(np.diff(ts)>=0) and q.min()>0
    for z in ii:
        end=ts.searchsorted(sec[z],"right")
        for lag,name in ((60,"vw60"),(300,"vw300"),(1800,"vw1800")):
            start=ts.searchsorted(sec[z]-lag*NS,"right")
            weight=q[start:end]
            if not len(weight):
                assert np.isnan(frame[name].iat[z])
                continue
            prices=px[start:end]
            v=np.average(prices,weights=weight)
            assert abs(v-frame[name].iat[z])<1.e-7
            if lag==300:
                assert weight.sum()==frame.volume300.iat[z]
                assert abs(np.sqrt(np.average((prices-v)**2,weights=weight))-frame.sd300.iat[z])<1.e-6
    return len(qi),len(ii)


def audit_and_collect(f,x,pick):
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    parents=unique_parents()[0].set_index("episode_id")
    present=set(k for ss in pick.values() for k,_ in ss)
    scenes={}; check=[]; breakdown=[]
    for date,g in f.groupby("date"):
        src=sources[date]; folder=CACHE/date
        sec=pd.read_parquet(folder/"seconds.parquet")
        # One independently verified cache per date reused by all scenes.
        nquote,ntrade=direct_tape(date,src,sec,g)
        t=sec.t.to_numpy(); m=(sec.ask.to_numpy()+sec.bid.to_numpy())/2
        london=pd.Timestamp(date+" 08:00",tz="Europe/London").value
        prior=src["previous"]; old=None if not prior else pd.read_parquet(CACHE/prior/"seconds.parquet",columns=["t","bid","ask","seg"])
        pc=np.nan if old is None else (old.bid.iat[-1]+old.ask.iat[-1])/2
        old_t=np.empty(0,dtype=np.int64) if old is None else old.t.to_numpy()
        old_m=np.array([]) if old is None else (old.bid.to_numpy()+old.ask.to_numpy())/2
        old_seg=np.empty(0,dtype=np.int64) if old is None else np.where(old.seg>=0,old.seg+100_000_000,-1)
        all_t=np.r_[old_t,t]; all_m=np.r_[old_m,m]; all_seg=np.r_[old_seg,sec.seg.to_numpy()]
        z=pd.read_parquet(folder/"zones.parquet"); bricks=pd.read_parquet(folder/"bricks.parquet")
        if prior: z=pd.concat([pd.read_parquet(CACHE/prior/"zones.parquet"),z])
        publications=z.groupby("center").t.min(); history={}
        bk={sc:bricks[bricks.sc.eq(sc)] for sc in (50,100,200,500)}
        for k,r in g.iterrows():
            i=t.searchsorted(r.visit_ns)
            assert t[i]==r.visit_ns and sec.entry.iat[i] and (sec.seg.iloc[i-899:i+1]==r.seg).all()
            ang=(r.visit_ns-london)/(24*3600*NS)*2*np.pi
            packet=independent_packets(sec,i,ang)
            np.testing.assert_allclose(packet,x[k],atol=2.e-6,rtol=2.e-6)
            side=r.side; parent=parents.loc[r.episode_id]; B=r.b_center
            ref=parent.ask if parent.side==1 else parent.bid
            calculated=dict(x_minutes_from_london=(t[i]-london)/(60*NS),side=parent.side,
                x_risk=(ref-parent.stop)*parent.side,x_spread=sec.ask.iat[i]-sec.bid.iat[i],
                x_prior_close_offset=(m[i]-pc)*side, x_near60=np.mean(np.abs(m[i-59:i+1]-B)<=1),
                x_volume300=sec.volume300.iat[i],x_vwap_sd300=sec.sd300.iat[i],
                x_vwap_slope300=(sec.vw300.iat[i]-sec.vw300.iat[i-60])*side)
            for n in (60,300):
                c=m[i+1-n:i+1]; path=np.abs(np.diff(c)).sum()
                calculated[f"x_move{n}"]=(c[-1]-c[0])*side
                calculated[f"x_range{n}"]=np.ptp(c)
                calculated[f"x_eff{n}"]=abs(c[-1]-c[0])/path if path else 0.
                calculated[f"x_vwap_gap{n}"]=(m[i]-sec[f"vw{n}"].iat[i])*side
            calculated["width"]=np.ptp(m[i-59:i+1])
            display_bricks={}
            for sc,br in bk.items():
                end=br.t.searchsorted(t[i],"right")
                last=br.iloc[end-1] if end else None
                calculated[f"x_r{sc}_direction"]=last.di*side if end and last.seg==r.seg else np.nan
                if k in present:
                    start=max(0,br.t.searchsorted(t[i]-900*NS)-1)
                    sub=br.iloc[start:end].query("seg==@r.seg")
                    display_bricks[sc]=((sub.t.to_numpy()-t[i])/NS,sub.px.to_numpy(),sub.di.to_numpy()*side)
            if B not in history:
                h=interactions(all_m,all_seg,B,all_t.searchsorted(publications.at[B]))
                hist={}
                for typ,tag in ((1,"break"),(-1,"reject")):
                    events=h[h[:,3]==typ]; pn=[]; times=[]; starts=[]
                    for left,right,approach,_ in events:
                        d=(all_m[left:right+1]-B)*approach
                        assert all_seg[left]==all_seg[right] and np.all(typ*d[-30:]>=1) and len(d)<=601
                        pn.append(d.max());times.append(all_t[right]);starts.append(all_t[left])
                    hist[tag]=(np.array(times,dtype="int64"),np.array(pn),np.array(starts,dtype="int64"))
                history[B]=hist
            mh={}
            for tag,(end,pen,start) in history[B].items():
                j=end.searchsorted(t[i],"right"); pref=f"x_b_{tag}_"
                calculated[pref+"n"]=j
                calculated[pref+"age_min"]=(t[i]-end[j-1])/(60*NS) if j else np.nan
                calculated[pref+"penetration"]=pen[j-1] if j else np.nan
                mh[tag]=(end[:j],pen[:j],start[:j])
            assert set(calculated)==set(CON)
            np.testing.assert_allclose([r[c] for c in CON],[calculated[c] for c in CON],rtol=1e-7,atol=2e-7,equal_nan=True)
            if k in present:
                idx=np.arange(max(0,i-1500),i+1)
                sub=sec.iloc[idx].copy()
                sub.loc[sub.seg.ne(r.seg),["bid","ask","vw60","vw300","vw1800","sd300","volume300"]]=np.nan
                scenes[k]=dict(s=sub,pc=pc,hist=mh,br=display_bricks,ref=ref,stop=parent.stop,
                    source=src["symbol"],prev=prior,decision=parent.decision_ns,publication=publications.at[B])
        if np.isnan(pc): breakdown.append(dict(date=date,prior=prior,visits=len(g),reason="нет сопоставимого дня" if not prior else "последняя котировка сетки прошлого дня недоступна"))
        check.append(dict(date=date,visits=len(g),unique_native_grid_seconds=nquote,unique_trade_window_origins=ntrade,symbol=src["symbol"],prior=prior))
    pd.DataFrame(check).to_csv(OUT/"lineage.csv",index=False)
    pd.DataFrame(breakdown).to_csv(OUT/"missing_previous.csv",index=False)
    return scenes


def feature_array(key,x,f):
    if key in CHANNELS: return x[:,:,CHANNELS.index(key)]
    return f[[key]].to_numpy(dtype=float)


def score_features(xall,f_all,train,keep,sets):
    week=(pd.to_datetime(f_all.loc[keep,"date"])-pd.Timestamp(START)).dt.days.to_numpy()//7
    rs=np.random.default_rng(1437)
    sampled=rs.integers(0,8,(1600,8))
    rows=[]
    for key in FIELDS:
        raw=feature_array(key,xall,f_all)
        for mask in (False,True):
            X=(~np.isfinite(raw)).astype(float) if mask else raw
            for target,(truth,known) in sets.items():
                tr=train & known; te=keep & known
                uni=np.unique(np.nan_to_num(X[tr],nan=-1.e20))
                freq=truth[tr].mean()
                if len(uni)<2:
                    pred=np.full(te.sum(),freq)
                else:
                    net=HistGradientBoostingClassifier(max_iter=12,max_leaf_nodes=3,min_samples_leaf=30,
                        l2_regularization=2,early_stopping=False,random_state=511)
                    net.fit(X[tr],truth[tr]); pred=net.predict_proba(X[te])[:,1]
                err=(pred-truth[te])**2
                diff=err-(freq-truth[te])**2
                weeks=week[known[keep]]
                per=np.bincount(weeks,weights=diff,minlength=8); n=np.bincount(weeks,minlength=8)
                rep=per[sampled].sum(axis=1)/n[sampled].sum(axis=1)
                lo,hi=np.quantile(rep,[.025,.975])
                rows.append(dict(feature=key,is_mask=mask,target=target,train_n=int(tr.sum()),
                    n=int(te.sum()),brier=err.mean(),base_brier=((freq-truth[te])**2).mean(),
                    delta_brier=diff.mean(),lo=lo,hi=hi))
    return pd.DataFrame(rows)


def features_and_choices(x,f,scale):
    full=pd.read_parquet(SOURCE/"origins.parquet")
    geom_loc,geom_scale=scaling(full.loc[full.split.eq("train"),GEOMETRY].to_numpy(dtype="float32"))
    out=[];choices={}
    for key in FIELDS:
        vals=feature_array(key,x,f)
        if key in CHANNELS:
            j=CHANNELS.index(key)
            loc,iqr=scale["sequence_center"][j],scale["sequence_scale"][j]
        elif key in CONTEXT:
            j=CONTEXT.index(key)
            loc,iqr=scale["ctx_center"][j],scale["ctx_scale"][j]
        else:
            j=GEOMETRY.index(key);loc,iqr=geom_loc[j],geom_scale[j]
        for mask in (False,True):
            v=(~np.isfinite(vals)).astype(float) if mask else vals
            name=("mask_" if mask else "")+key
            good=v[np.isfinite(v)]
            # For constant-zero availability channels all value examples are also valid mask examples.
            choices[name]=choices[key] if mask and np.ptp(good)==0 else examples(v,name,v.shape[1])
            out.append(dict(feature=key,is_mask=mask,id=name,rows=len(f),packets=v.shape[1],
                 n=v.size,n_finite=len(good),missing=int((~np.isfinite(v)).sum()),mask_ones=int(good.sum()) if mask else np.nan,
                 n_distinct=len(np.unique(good)),min=good.min(),q25=np.quantile(good,.25),median=np.median(good),
                 q75=np.quantile(good,.75),max=good.max(),center=float(loc),normalizer=float(iqr),
                 clipped_low=0 if mask else (good<loc-8*iqr).sum(),clipped_high=0 if mask else (good>loc+8*iqr).sum()))
    return pd.DataFrame(out),choices


def value_track(key, r, scene, x):
    """As-of input history or its reconstructive proxy; exact candidate point marked separately."""
    s=scene["s"]; y=(s.bid+s.ask)*.5; u=(s.t-r.visit_ns)/NS
    if key in CHANNELS:
        return np.arange(-870,1,30)/60.,x[:,CHANNELS.index(key)],"мин до решения"
    if key.startswith("x_b_"):
        tag="reject" if "reject" in key else "break"
        ends,pen,_=scene["hist"][tag]
        when=(ends-r.visit_ns)/(60*NS)
        if key.endswith("_n"):
            publication=(scene["publication"]-r.visit_ns)/(60*NS)
            return np.r_[publication,when,0],np.r_[0,np.arange(1,len(ends)+1),len(ends)],"календарные мин до решения"
        if not len(ends):
            return np.array([-.5,0]),np.array([np.nan,np.nan]),"нет подтверждённого события"
        if key.endswith("age_min"):
            xx=[];yy=[]
            for j,at in enumerate(when):
                after=when[j+1] if j+1<len(when) else 0.
                xx.extend([at,after,after]); yy.extend([0,after-at,np.nan])
            return np.array(xx),np.array(yy),"календарные мин до решения"
        return np.r_[when,0],np.r_[pen,pen[-1]],"календарные мин до решения"
    if key.startswith("x_r") and key.endswith("direction"):
        sc=int(key.split("_")[1][1:]); t,_,di=scene["br"][sc]
        return np.r_[np.maximum(t/60,-15),0],np.r_[di,di[-1] if len(di) else np.nan],"мин до решения"
    name=key.removeprefix("x_")
    if name in ("range60","range300","width"):
        window=300 if name=="range300" else 60
        a=y.rolling(window);v=a.max()-a.min()
    elif name.startswith(("move","eff")):
        n=int("".join(filter(str.isdigit,name))); displacement=y.diff(n-1)
        path=y.diff().abs().rolling(n-1).sum()
        v=displacement*r.side if name.startswith("move") else displacement.abs().div(path).where(path.ne(0),0.)
    elif name=="near60":
        v=(abs(y-r.b_center)<=1.).astype(float).where(y.notna()).rolling(60).mean()
    elif name=="spread": v=s.ask-s.bid
    elif name=="vwap_slope300": v=s.vw300.diff(60)*r.side
    elif name=="vwap_sd300": v=s.sd300
    elif name.startswith("vwap_gap"): v=(y-s["vw"+name.removeprefix("vwap_gap")])*r.side
    elif name=="volume300": v=s.volume300
    elif name=="prior_close_offset": v=(y-scene["pc"])*r.side
    elif name=="minutes_from_london": v=r.x_minutes_from_london+u/60
    else: v=pd.Series(float(r[key]),index=s.index).where(s.t>=scene["decision"])
    recent=u>=-900
    return u[recent].to_numpy()/60,v[recent].to_numpy(),"мин до решения"


def fmt(v):
    if not np.isfinite(v): return "нет"
    if abs(v)>1000: return f"{v:.1f}"
    if np.isclose(v,round(v),atol=1e-9,rtol=0): return str(int(round(v)))
    return f"{v:.4g}"


def image_card(name,key,examples_list,arr,f,scenes):
    mask=name.startswith("mask_")
    fig,axes=plt.subplots(2,4,figsize=(14.2,4.5),height_ratios=(1.55,1),layout="constrained")
    for j,(k,token) in enumerate(examples_list):
        r=f.iloc[k]; scene=scenes[k]; s=scene["s"]; recent=s.t>=r.visit_ns-899*NS
        u=((s.t[recent]-r.visit_ns)/(60*NS)).to_numpy()
        y=((s.ask[recent]+s.bid[recent])/2).to_numpy()-r.mid
        v=arr[k,token,CHANNELS.index(key)] if key in CHANNELS else r[key]
        if mask: v=float(not np.isfinite(v))
        exact_t=(-870+30*token)/60 if key in CHANNELS else 0.
        ax=axes[0,j]; ax.plot(u,y,color="#1e4356",lw=.8)
        ax.axhline(0,color="#8b9aa5",lw=.6)
        if "spread" in key: ax.fill_between(u,s.bid[recent].to_numpy()-r.mid,s.ask[recent].to_numpy()-r.mid,color="#cf983e",alpha=.4)
        elif "vwap" in key or key=="sd300":
            lag="1800" if "1800" in key else ("60" if "60" in key else "300")
            vw=s["vw"+lag][recent].to_numpy()-r.mid;ax.plot(u,vw,color="#cf701d",lw=1.2)
            if "sd" in key:
                sd=s.sd300[recent].to_numpy()
                ax.fill_between(u,vw-sd,vw+sd,color="#eac08b",alpha=.4)
        elif key.startswith("x_r") and key.endswith("direction"):
            ts,px,_=scene["br"][int(key.split("_")[1][1:])]
            if len(ts):
                ax.step(np.r_[np.maximum(ts/60,-15),0],np.r_[px,px[-1]]-r.mid,where="post",color="#b36b1b",lw=1.)
                inside=ts>=-900
                ax.scatter(ts[inside]/60,px[inside]-r.mid,s=3,color="#b36b1b",zorder=3)
        elif key in ("x_near60",) or key.startswith("x_b_"):
            ax.axhline(r.b_center-r.mid,ls="--",lw=.9,color="#a44050")
            if key=="x_near60": ax.fill_between(u,r.b_center-r.mid-1,r.b_center-r.mid+1,color="#bea18b",alpha=.22)
        elif key in ("width","x_range60","x_range300"):
            cut=-5 if key=="x_range300" else -1
            win=y[u>cut];ax.hlines([win.min(),win.max()],cut,0,colors="#c88726",lw=1.3)
        elif key=="x_risk" or key=="side":
            born=max(-15,(scene["decision"]-r.visit_ns)/(60*NS))
            ax.hlines([scene["ref"]-r.mid,scene["stop"]-r.mid],born,0,colors=["#27897a","#b75749"],lw=.9,linestyles="--")
        if key in CHANNELS:
            ax.axvspan(exact_t-29/60,exact_t,color="#deae4e",alpha=.25)
            ax.scatter([exact_t],[y[int(round((exact_t*60+899)))]],s=12,color="#8a4500",zorder=5)
        ax.set_xlim(-15,0); ax.set_xlabel("мин до общей отсечки",fontsize=8)
        if j==0:ax.set_ylabel("mid − mid₀, USD/oz",fontsize=8)
        at=pd.to_datetime(r.visit_ns,utc=True).strftime("%d.%m %H:%M:%S")
        ax.set_title(f"{KINDS[j]}  ·  {fmt(v)}\n{at} UTC  ·  {'LONG' if r.side==1 else 'SHORT'} родителя",fontsize=9.3,loc="left")
        xx,yy,label=value_track(key,r,scene,arr[k]); bx=axes[1,j]
        if mask:
            yy=(~np.isfinite(yy)).astype(float)
            if key.startswith("x_b_"):
                ends=scene["hist"]["reject" if "reject" in key else "break"][0]
                start=(scene["publication"]-r.visit_ns)/(60*NS)
                if len(ends):
                    xx,yy=[start,(ends[0]-r.visit_ns)/(60*NS),0],[1,0,0]
                else:
                    xx,yy=[start,0],[1,1]
                label="календарные мин с публикации B до решения"
        args=dict(color="#12695c",lw=1.1)
        if key.endswith(("_n","penetration","direction")) or mask: bx.step(xx,yy,where="post",**args)
        else: bx.plot(xx,yy,**args)
        bx.scatter([exact_t],[v],s=20,color="#ad5728",zorder=5)
        bx.set_xlabel(label,fontsize=8)
        if j==0: bx.set_ylabel("маска" if mask else D[key][1],fontsize=8)
        for pane in (ax,bx):
            pane.grid(axis="y",alpha=.17);pane.spines[["right","top"]].set_visible(False);pane.tick_params(labelsize=8)
            pane.ticklabel_format(useOffset=False,style="plain",axis="y")
    fig.suptitle(f"{'Маска  ·  ' if mask else ''}{D[key][0]}    |    {name}",x=.015,ha="left",fontsize=14,weight="bold")
    fig.savefig(OUT/"figures"/(name+".png"),dpi=103,facecolor="white");plt.close(fig)


STYLE="""body{margin:0 auto;padding:22px 4vw 60px;max-width:1350px;font:16px/1.55 system-ui,sans-serif;color:#132c39}h1,h2,h3{line-height:1.22}a{color:#09596d}small{color:#47616c}table{border-collapse:collapse;width:100%;font-size:.9em}th,td{text-align:left;padding:7px;border-bottom:1px solid #d9e2e4}th{background:#eef4f3}img{max-width:100%;height:auto}code{font-size:.9em;overflow-wrap:anywhere}.scroll{overflow-x:auto}.facts{background:#f1f6f6;padding:12px 16px}.group{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:6px 18px}summary{cursor:pointer}h1{font-size:1.7rem}@media(max-width:650px){body{padding:14px}.chart{overflow-x:auto}.chart img{min-width:920px}}"""
def page(title,body):
    return f'<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{STYLE}</style><main>{body}</main></html>'


def render_cards(stats,score,case_rows):
    items=[]
    for r in stats.itertuples():
        key=r.feature; name=r.id; pretty,units,formula,sem=D[key]
        m=r.is_mask
        s=score[(score.feature==key)&(score.is_mask==m)]
        pic=key if m and r.n_distinct==1 else name
        href=f'../figures/{pic}.png'
        body=f'<p><a href="../index.html">Все входы базовой модели</a></p><h1>{pretty}{" · маска отсутствия" if m else ""}</h1><p><code>{name}</code></p>'
        if m:
            explain=f'1 означает, что значение отсутствует в исходном массиве. 0 означает доступное значение. Для {key} флаг передаётся отдельно, а нормированное пропущенное значение заполняется нулём.'
            if not r.mask_ones: explain+=' На всех восьми неделях маска равна нулю. Ниже те же четыре реальные сцены доступного числового канала; значение маски в каждой равно 0.'
            elif key.startswith("x_b_"): explain+=' Такое состояние естественно возникает при отсутствии подтверждённого события нужного типа в доступной истории B.'
            elif key=="x_prior_close_offset": explain+=' Флаг показывает отсутствующее сопоставимое закрытие предыдущего рабочего дня по каталогу.'
        else: explain=f'{formula} {sem}'
        route=("GRU, 30 пакетов на решение" if key in CHANNELS else ("Геометрический контроль" if key not in CONTEXT else "Контекст головы рыночных состояний"))
        if key in CONTEXT and key in GEOMETRY:route+=' и геометрический контроль'
        body+=f'<p>{explain}</p><p class="facts">{route}. Единицы: {"0 или 1" if m else units}. Входов {r.n:,}; доступно {r.n_finite:,}. Минимум {fmt(r.min)}, медиана {fmt(r.median)}, максимум {fmt(r.max)}.</p>'
        if not m:
            body+=f'<p>Замороженный центр {fmt(r.center)}, делитель {fmt(r.normalizer)}. За пределы нормировки [−8, +8] попали {r.clipped_low} значений снизу и {r.clipped_high} сверху. <a href="mask_{key}.html">Посмотреть маску</a>.</p>'
            if key in GEOMETRY and key in CONTEXT:body+='<p>Здесь приведена нормировка контекста. Геометрический контроль независимо нормирован по той же обучающей части.</p>'
        else: body+=f'<p><a href="{key}.html">Исходное значение</a>. Доля единиц {r.mask_ones/r.n:.1%}.</p>'
        body+=f'<div class="chart"><a href="{href}"><img alt="Четыре реальных префикса и динамика входного поля" src="{href}"></a></div>'
        if key in CHANNELS:body+=f'<p>{CLOCK} Жёлтая полоса и точка отмечают конкретный пакет, давший выбранный пример. Нижняя линия воспроизводит 30 входных значений при отсечке. Фичи за все пакеты сравниваются в общей нормировке текущей зоны.</p>'
        elif key.startswith("x_b_"):
            body+='<p>Штриховая линия на верхней панели — POI B; внизу история подтверждённых событий для этого B по фактическим календарным минутам. При расчёте счёта данные ограничены текущим и сопоставимым предыдущим днём. Отсутствие более ранних наблюдений ограничивает память места.</p>'
        elif key in ("x_risk","side"):body+='<p>Зелёный и красный пунктир — исходная цена сравнения и защитная граница родительской гипотезы. Показан рыночный фрагмент у поздней отсечки; эти опоры были вычислены раньше.</p>'
        elif "vwap" in key or key=="x_spread" or key.endswith("direction"):body+='<p>Дополнительная линия или заливка сверху показывает соответствующую опору VWAP, полосу котировок либо последние опубликованные Renko. Нижняя панель отображает арифметику поля в его собственных единицах.</p>'
        else:body+='<p>Верхняя линия — секундный mid относительно mid на отсечке. Нижняя показывает движение признака при той же ориентации. Оранжевая точка отмечает значение на отсечке.</p>'
        body+='<h2>Краткая проверка информативности</h2><p>Каждая контрольная модель использует одно исходное поле до клиппинга. Для последовательности доступны 30 координат, для табличного поля — одно значение. Обучение завершено до 1 апреля. Отрицательная ΔBrier означает меньшую ошибку, чем у постоянной обучающей частоты. Интервалы получены пересэмплированием восьми недель. Измеряется доступное содержание исходного поля. Вклад в прогноз обученной GRU оценивает отдельный атлас градиента.</p><div class="scroll"><table><tr><th>Что проверено</th><th>N</th><th>Brier</th><th>ΔBrier</th><th>95% интервал</th></tr>'
        for metric in s.itertuples():
            body+=f'<tr><td>{TARGETS[metric.target]}</td><td>{metric.n}</td><td>{metric.brier:.4f}</td><td>{metric.delta_brier:+.4f}</td><td>{metric.lo:+.4f} … {metric.hi:+.4f}</td></tr>'
        body+='</table></div>'
        helps=[TARGETS[t] for t in s.loc[s.hi < -1e-8,"target"]]
        hurts=[TARGETS[t] for t in s.loc[s.lo > 1e-8,"target"]]
        if r.n_distinct==1: note="На этом отрезке вход постоянен. Распознавать разные состояния рынка по нему одному здесь невозможно."
        elif helps:note="Контроль дал меньшую ошибку по цели «"+"», «".join(helps)+"». Наблюдаемая связь относится к этим визитам POI и может дублироваться другими полями."
        else: note="При отдельном использовании на этих целях устойчивого снижения ошибки не видно. Возможные взаимодействия с остальными входами эта проверка не измеряет."
        if hurts and r.n_distinct!=1: note+=" Для цели «"+"», «".join(hurts)+"» ошибка оказалась выше постоянной частоты."
        body+=f'<p>{note}</p><p><small>Много полей проверено одновременно. Интервалы описательные, без поправок на множественность. По ним нельзя делать вывод о прибыльности заявки.</small></p>'
        body+='<details><summary>Точные отсечки и значения примеров</summary><div class="scroll"><table><tr><th>Пример</th><th>Инструмент и UTC</th><th>Пакет</th><th>Исходное</th><th>На входе модели</th><th>episode_id</th></tr>'
        for row in case_rows[name]:
            body+=f'<tr><td>{row["case"]}</td><td>{row["symbol"]} {row["utc"]}</td><td>{row["packet"] or "—"}</td><td>{fmt(row["value"])}</td><td>{fmt(row["model_value"])}</td><td>{row["episode_id"]}</td></tr>'
        body+='</table></div></details>'
        (OUT/"cards"/(name+".html")).write_text(page(pretty,body),encoding="utf8")
        items.append(dict(feature=key,is_mask=m,id=name,title=pretty,units=("флаг 0/1" if m else units),
            definition=explain,interpretation=sem if not m else explain,assessment=note,model=route,
            card=f"cards/{name}.html",figure=f"figures/{pic}.png"))
    cards=pd.DataFrame(items);cards.to_csv(OUT/"definitions.csv",index=False)
    groups={"Последовательность цены и VWAP":CHANNELS,"Снимок риска, геометрии и торговой сессии":CONTEXT[:16]+["width"],
            "Renko четырёх масштабов":CONTEXT[16:20],"Память об ориентирах и прошлом закрытии":CONTEXT[20:]}
    body='<p><a href="../index.html">К сводному атласу</a></p><h1>Входы базовой модели стагнации</h1><p>GC · 6 июля — 30 августа 2026. Каждая карточка показывает четыре реальные ситуации, причинную формулу, покрытие, клиппинг и проверку трёх будущих исходов. 15 последовательных каналов, 27 полей контекста и ширина геометрического контроля. Для каждого поля приведена отдельная маска доступности.</p>'
    body+='<p>Фон сверху — средняя котировка GC в долларах за унцию относительно цены решения. Ценовой график заканчивается в момент решения. Для непрерывного признака медианный пример выбирается ближайшим к фактической медиане среди конечных значений; случайный пример берётся фиксированным генератором независимо от исхода. Для дискретных полей несколько значений могут совпасть. Метка отсутствия рассматривается отдельно.</p>'
    for title,keys in groups.items():
        body+=f'<h2>{title}</h2><div class="group">'
        for key in keys:body+=f'<p><a href="cards/{key}.html">{D[key][0]}</a><br><small><code>{key}</code> · <a href="cards/mask_{key}.html">маска</a></small></p>'
        body+='</div>'
    body+='<h2>Выгрузки</h2><p><a href="definitions.csv">Определения и оценка каждого входа</a> · <a href="statistics.csv">Распределения и клиппинг</a> · <a href="cases.csv">Все примеры</a> · <a href="scores.csv">Информативность</a> · <a href="lineage.csv">Сверка рынка</a> · <a href="audit.json">Протокол</a></p>'
    body+='<p><a href="review/observations.html">Что видно на реальных примерах</a> · <a href="raw_renko_and_quote_age.csv">Сверка всех Renko с исходным потоком, свежесть котировки</a> · <a href="inputs_8w.npz">Исходные и нормированные входные массивы</a>.</p>'
    body+='<h2>Три исхода на горизонте пяти минут</h2><p>Обход требует касания обоих исходных краёв до подтверждённого выхода. Выход требует 15 последовательных секунд за краем с запасом 0,25 S. Сжатие засчитывается при ширине пятой минуты не более 75% ширины исходной минуты. Для касания измерен максимум будущего mid относительно текущего mid плюс 1 S. Будущие цены ограничены непрерывным сегментом, а неопределённые исходы исключены отдельно для каждой цели. <a href="target_checks.csv">Независимый пересчёт целей по каждой дате</a>.</p>'
    (OUT/"index.html").write_text(page("Входы базовой модели",body),encoding="utf8")


def contact_sheets(names):
    dest=OUT/"review";dest.mkdir(exist_ok=True)
    for i in range(0,len(names),3):
        batch=names[i:i+3]
        images=[Image.open(OUT/"figures"/(n+".png")).convert("RGB") for n in batch]
        width=1200
        images=[im.resize((width,round(width*im.height/im.width)),Image.Resampling.LANCZOS) for im in images]
        contact=Image.new("RGB",(width,sum(im.height for im in images)),"white");y=0
        for im in images:
            contact.paste(im,(0,y));y+=im.height
        contact.save(dest/f"sheet_{i//3+1:02}.jpg",quality=85)
    (dest/"sheets.json").write_text(json.dumps({f"sheet_{i//3+1:02}.jpg":names[i:i+3] for i in range(0,len(names),3)},indent=2),encoding="utf8")


def visual_reading():
    """Observations recorded on inspection of actual gallery figures."""
    rows=[
      ("Геометрия 30-секундных пакетов","01","Наиболее низкий low_rel пришёлся на резкий провал внутри пути. Для трейдера это посещённая цена, а не цена удержания. Координаты всех прошлых пакетов выражены относительно mid на общей отсечке."),
      ("Закрытие, пройденный путь и спред","02","Закрытия закономерно сходятся в ноль на отсечке. 22 июля в 13:10:31 UTC пакет с путём 30,23 S относится к излому внутри истории. Размер пути отражает сумму рывков даже при быстром обратном ходе. Спред показан по обеим сторонам книги."),
      ("Быстрый и средний VWAP","03","На четырёх сценах минутная опора успевает перестроиться на новом ценовом участке. Пятиминутная опора дольше сохраняет прежний уровень. gap отсчитывает расстояние от конца пакета, slope — изменение самого VWAP."),
      ("Длинный VWAP, разброс и объём","04","Одно решение 22 июля дало минимум отрыва от получасовой опоры −19,81 S и максимум пятиминутного разброса 6,59 S. Каналы повторно выделяют одно ценовое событие. Максимум объёма пришёлся на другую дату, 19 августа."),
      ("Масштаб и календарь","05","Все три линии горизонтальны внутри каждой сцены. Это контекст текущего решения, повторённый 30 раз. Нижний предел log_scale соответствует зоне в 0,50 USD/oz. Отдельные минуты уже этой ширины будут иметь одинаковое значение."),
      ("Риск родителя, сторона и часы","06","Риск и сторона принадлежат родительской гипотезе, которая сформировалась до посещения B. Текущий mid может уже находиться далеко от первой котировки. Минуты от открытия задают время решения."),
      ("Спред и границы","07","Для ширины берётся разность истинного максимума и минимума только последней минуты или пяти минут. Видимые протяжённые тренды могут оканчиваться узким минутным диапазоном. Наблюдаемый спред на срезах меняется от 0,10 до 0,60 USD/oz."),
      ("Смещение и эффективность пути","08","Две чёрточки начала и конца не описывают накопленный путь. Знак смещения зависит от исходной стороны сделки. При эффективности 0 конечный mid вернулся к начальному, хотя между ними могли быть заметные колебания."),
      ("Эффективность, пребывание у B и объём","09","На выбранных визитах даже нижний край near60 равен 0,5. В сцене 10 июля в 08:47:11 UTC все 60 секунд последней минуты находились в полосе B ± 1. В этом наборе нет примеров ниже половины минуты из-за условий отбора."),
      ("VWAP относительно направления","10","Верхние картинки идут в биржевой ориентации. У короткой родительской сделки разность mid и VWAP меняет знак в нижней панели. Полоса вокруг VWAP отражает взвешенный разброс цен исполнений."),
      ("Дрейф и мелкие Renko","11","Линии Re50 и Re100 меняют уровень только после прохождения заданного расстояния. Последняя ступень может сохраняться в конце даже при отскоке mid. Выходной вход содержит лишь согласие последнего кирпича с родительской стороной."),
      ("Крупные Renko и память пробоев","12","У Re200 и Re500 встречаются длинные горизонтальные ступени, хотя mid успевает пройти локальную волну. Счёт пробоев возрастает по подтверждённым эпизодам, а не по каждому касанию центральной цены."),
      ("Количество отбоев и возраст пробоя","13","25 августа в 17:12:15 UTC насчитано 68 отбоев. Тот же уровень может много раз возвращаться в счётчик. Возраст пробоя достигает 4604 минут, поскольку счёт ведётся по календарю. Самые давние значения могут совпасть на входе сети после клиппинга."),
      ("Давность отбоя и глубина пробоя","14","Максимальная давность отбоя составила 4141 минуту. 10 июля в 14:38:04 UTC хранился пробой глубиной 20,50 USD/oz, на цене видны резкое падение и отскок. У других сцен нижняя ступень переносит историческую оценку через минуты почти спокойной цены."),
      ("Маска пробоя и проникновение при отбое","15","27 июля в 18:03:37 UTC последнее проникновение при отбое равно −0,50 USD/oz. Подход попал в окрестность B и развернулся до пересечения середины. Маска отличает отсутствие подтверждённого события от такого отрицательного измерения."),
      ("Вчерашнее закрытие и физическая ширина","16","Оба предельных знака отрыва от прежнего закрытия пришлись на 5 августа. Сходная высокая текущая цена получает противоположный знак у разных родительских сторон, вчерашний mid проверен как 4134,50. Ширина от 0,35 до 5,45 USD/oz совпадает с x_range60 во всех 674 сценах."),
    ]
    body='<p><a href="../index.html">Все входы</a></p><h1>Визуальная перепроверка входов</h1><p>Просмотрены четыре примера каждого из 43 содержательных входов и отдельные изображения для пяти меняющихся масок. На 38 постоянных масок ссылаются карточки тех же рыночных сцен. Каждый лист объединяет три графика. Картинки обрезаны в момент решения. Вертикальные оси адаптированы к сцене, поэтому сравнивать размеры движения стоит по числовым шкалам.</p>'
    for title,i,observation in rows:
        body+=f'<h2>{title}</h2><p>{observation} <a href="sheet_{i}.jpg">Рассмотреть лист {i}</a>.</p>'
    (OUT/"review"/"observations.html").write_text(page("Просмотр рыночных сцен",body),encoding="utf8")


@njit(cache=True)
def renko_at_queries(mid,groups,positions,step):
    """Independent direct stream to decision indices; skip all unsupported segments."""
    result=np.zeros(len(positions),dtype=np.int8)
    j=0; anchor=0; direction=0
    for i in range(positions[-1]+1):
        if i==0 or groups[i]!=groups[i-1] or groups[i]<0:
            anchor=mid[i];direction=0
        else:
            delta=mid[i]-anchor
            side=1 if delta>0 else -1
            bricks=abs(delta)//step
            if bricks>=(2 if direction==-side else 1):
                direction=side; anchor+=side*bricks*step
        while j<len(positions) and positions[j]==i:
            result[j]=direction;j+=1
    return result


def source_audit():
    f=pd.read_parquet(SOURCE/"origins.parquet",filters=[("date",">=",START),("date","<",END)])
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    out=[]
    for d,g in f.groupby("date"):
        g=g.sort_values("visit_ns")
        t,b,a,seg,_=quotes(sources[d])
        mid=(a+b)//2
        ids=t.searchsorted(g.visit_ns,"right")-1
        for sc in (50,100,200,500):
            actual=renko_at_queries(mid,seg,ids,sc*10_000_000)
            np.testing.assert_equal(actual*g.side.to_numpy(),g[f"x_r{sc}_direction"].to_numpy())
        times=np.unique((g.visit_ns.to_numpy()[:,None]+np.arange(-899,1)*NS).ravel())
        k=t.searchsorted(times,"right")-1
        age=(times-t[k])/NS
        out.append(dict(date=d,origins=len(g),raw_renko_checks=len(g)*4,native_seconds=len(age),
                        over_1s=int((age>1).sum()),over_5s=int((age>5).sum()),max_age_s=age.max()))
    frame=pd.DataFrame(out)
    frame.to_csv(OUT/"raw_renko_and_quote_age.csv",index=False)
    return {"directions":int(frame.raw_renko_checks.sum()),"grid_ages_over_1s":int(frame.over_1s.sum()),
        "grid_ages_over_5s":int(frame.over_5s.sum()),"max_grid_age_s":float(frame.max_age_s.max())}


def target_audit():
    """Independently recompute the three 5-minute audit labels with explicit censoring."""
    f=pd.read_parquet(SOURCE/"origins.parquet")
    mask=f.date.between(START,END,inclusive="left").to_numpy()
    f=f[mask].reset_index(drop=True)
    with np.load(SOURCE/"visits.npz") as z:
        events=z["events"][mask]; level=z["levels"][mask,HORIZONS.index(5),1]
    counts=[]
    for day,g in f.groupby("date"):
        sec=pd.read_parquet(CACHE/day/"seconds.parquet",columns=["t","bid","ask","seg"])
        mids=(sec.bid.to_numpy()+sec.ask.to_numpy())/2
        t=sec.t.to_numpy();group=sec.seg.to_numpy()
        row={"date":day,"visits":len(g),"rotation_known":0,"compression_known":0,"touch_known":0}
        for k,r in g.iterrows():
            i=t.searchsorted(r.visit_ns)
            future=mids[i+1:min(i+301,len(t)-1)]
            segment=group[i+1:i+1+len(future)]
            bad=np.flatnonzero(segment!=group[i])
            if len(bad):future=future[:bad[0]]
            lo=mids[i-59:i+1].min();hi=mids[i-59:i+1].max();S=max(hi-lo,.5)
            eps=1e-8;release=len(future)
            if len(future)>=15:
                windows=np.lib.stride_tricks.sliding_window_view(future,15)
                established=(windows.min(axis=1)>=hi+.25*S-eps)|(windows.max(axis=1)<=lo-.25*S+eps)
                if established.any(): release=int(np.flatnonzero(established)[0])+14
            before=future[:release]
            both=len(before)>0 and min(before)<=lo+eps and max(before)>=hi-eps
            rotation=int(both) if both or release<len(future) or len(future)==300 else -1
            contraction=int(np.ptp(future[-60:])<=.75*(hi-lo)+eps) if len(future)==300 else -1
            touch=int(future.max()-mids[i]>=S-eps) if len(future)==300 else -1
            assert rotation==events[k,3]
            assert contraction==(-1 if events[k,2]<0 else int(events[k,2]==0))
            assert touch==(-1 if level[k]<0 else int(level[k]>=2))
            for name,v in zip(("rotation_known","compression_known","touch_known"),(rotation,contraction,touch)):
                row[name]+=int(v>=0)
        counts.append(row)
    pd.DataFrame(counts).to_csv(OUT/"target_checks.csv",index=False)


def main():
    for path in (OUT,OUT/"figures",OUT/"cards"):
        path.mkdir(exist_ok=True,parents=True)
    f_all=pd.read_parquet(SOURCE/"origins.parquet")
    with np.load(SOURCE/"visits.npz") as z:
        xall,levels,events=z["X"],z["levels"],z["events"]
        assert np.array_equal(z["day"],f_all.date)
    keep=f_all.date.between(START,END,inclusive="left").to_numpy()
    train=f_all.split.eq("train").to_numpy()
    assert f_all[train].date.max()<START and len(set(f_all[keep].episode_id))==keep.sum()
    f=f_all[keep].reset_index(drop=True);arr=xall[keep]
    sets={"rotation":(events[:,3]==1,events[:,3]>=0),"compression":(events[:,2]==0,events[:,2]>=0),
          "touch_up":(levels[:,HORIZONS.index(5),1]>=2,levels[:,HORIZONS.index(5),1]>=0)}
    with threadpool_limits(2):
        scores=score_features(xall,f_all,train,keep,sets)
    scores.to_csv(OUT/"scores.csv",index=False)
    with np.load(SOURCE/"scaling.npz") as scale:
        stats, choices=features_and_choices(arr,f,scale)
        xa=transform(arr,(scale["sequence_center"],scale["sequence_scale"]))
        ctx=f[CONTEXT].to_numpy(dtype=np.float32)
        ca=transform(ctx,(scale["ctx_center"],scale["ctx_scale"]))
        geom=f[GEOMETRY].to_numpy(dtype="float32")
        ga=transform(geom,scaling(f_all.loc[train,GEOMETRY].to_numpy(dtype="float32")))
        assert np.array_equal(xa[:,:,15:],~np.isfinite(arr)) and np.array_equal(ca[:,27:],~np.isfinite(ctx))
        np.savez_compressed(OUT/"inputs_8w.npz",episode_id=f.episode_id.to_numpy(dtype=str),raw_sequence=arr,
            raw_context=ctx,transformed_sequence=xa,transformed_context=ca,
            geometry_width=f.width.to_numpy(),raw_geometry=geom,transformed_geometry=ga,
            sequence_names=CHANNELS,context_names=CONTEXT,geometry_names=GEOMETRY)
    stats.to_csv(OUT/"statistics.csv",index=False)
    print("Models, frozen scaling and samples verified. Reconstructing sources.",flush=True)
    scenes=audit_and_collect(f,arr,choices)
    case_rows={}; images=[]
    for stat in stats.itertuples():
        name,key=stat.id,stat.feature
        case_rows[name]=[]
        if not stat.is_mask or stat.n_distinct>1:
            image_card(name,key,choices[name],arr,f,scenes);images.append(name)
        for j,(k,token) in enumerate(choices[name]):
            r=f.iloc[k]; q=key in CHANNELS; v=arr[k,token,CHANNELS.index(key)] if q else r[key]
            actual=(xa[k,token,CHANNELS.index(key)+int(stat.is_mask)*len(CHANNELS)] if q
                    else ca[k,CONTEXT.index(key)+int(stat.is_mask)*len(CONTEXT)] if key in CONTEXT
                    else ga[k,GEOMETRY.index(key)+int(stat.is_mask)*len(GEOMETRY)])
            meta=dict(feature=key,id=name,is_mask=stat.is_mask,case=KINDS[j],symbol=scenes[k]["source"],
                episode_id=r.episode_id,cut_ns=r.visit_ns,utc=pd.to_datetime(r.visit_ns,utc=True).isoformat(),
                packet=(token+1 if q else None),packet_end_ns=(r.visit_ns+(-870+token*30)*NS if q else None),
                value=float(not np.isfinite(v)) if stat.is_mask else v,model_value=float(actual),
                side=r.side,B=r.b_center,scale=r.scale)
            case_rows[name].append(meta)
    records=[r for vv in case_rows.values() for r in vv]
    cases=pd.DataFrame(records)
    for name in ("packet","packet_end_ns"):
        cases[name]=pd.array([r[name] for r in records],dtype="Int64")
    cases.to_csv(OUT/"cases.csv",index=False)
    render_cards(stats,scores,case_rows);contact_sheets(images);visual_reading()
    receipt=dict(start_inclusive=START,end_exclusive=END,days=f.date.nunique(),visits=len(f),weeks=8,
        raw_fields=len(FIELDS),mask_fields=len(FIELDS),cards=len(stats),scenes=len(scenes),figures=len(images),
        cases=len(cases),native_seconds=int(pd.read_csv(OUT/"lineage.csv").unique_native_grid_seconds.sum()),
        trade_window_origins=int(pd.read_csv(OUT/"lineage.csv").unique_trade_window_origins.sum()),
        checked=["unique origin identity","exact 1s BBO values and continuous support at every used input grid second",
            "direct native trade sums for 60/300/1800 VWAP and 300s volume/population SD at packet endpoints and starts",
            "all 30 × 15 packet values; 27 context + geometry width recomputed for every origin",
            "stored POI event compiler filtered to confirmed prefixes; direction, 30s holds and counts checked",
            "frozen normalization, clipping and mask representation"],
        score="Single real feature: 12 rounds, 3 leaves, fit on original training POIs through March. Masks compared separately. 1600 eight-week block bootstrap draws. No multiplicity adjustment.")
    receipt["native_replay"]=source_audit()
    target_audit()
    (OUT/"audit.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps(receipt,ensure_ascii=True),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--source-audit",action="store_true")
    parser.add_argument("--target-audit",action="store_true")
    parser.add_argument("--review-text",action="store_true")
    opts=parser.parse_args()
    if opts.source_audit:source_audit()
    if opts.target_audit:target_audit()
    if opts.review_text:visual_reading()
    if not any(vars(opts).values()):main()
