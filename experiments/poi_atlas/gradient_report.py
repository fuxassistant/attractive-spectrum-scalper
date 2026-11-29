"""Render the measured training and probe gradients as a locally browsable Russian atlas."""
import html
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.poi_range_ssl.data import CHANNELS, CONTEXT, OFFSETS, DISTANCES
from experiments.poi_route_risk.prepare import CACHE, NS, quotes
from .gradient import HEADS, OUT, SOURCE


NAMES = ["Цена к сроку","Верхний достигнутый уровень","Нижний достигнутый уровень",
         "Первый локальный выход","Первый крупный ход","Ширина на пятой минуте","Обе стенки до выхода"]
CAPTIONS = [
    "Где оказалась цена ровно на пятой минуте. Промежуточный выброс часто создаёт другую метку у задачи достижения.",
    "Какой самый дальний верхний порог успел посетить секундный mid в первые пять минут. Отскок назад сохраняет посещение.",
    "Какой самый дальний нижний порог успел посетить секундный mid за пять минут. Рынок может посетить обе стороны одного коридора.",
    "Первое удержание 15 секунд за стенкой с буфером 0,25S. Краткий прокол оставляет возможность победы противоположной стороны.",
    "Первое минутное удержание за уровнем mid₀ ± max(5 USD/oz, 2S) до 90 минут. Первый локальный выход может иметь другой знак.",
    "Ширина только последней минуты на отметке +5 минут сравнивается с исходной минутой. Изменения посередине окна возможны в любом из трёх классов.",
    "Цена должна посетить обе исходные стенки до подтверждённого выхода за пределы коридора и не позднее пятой минуты. Быстрый оборот ещё требует отдельной проверки очереди лимита и стопа."
]
STAGES={"pre":"До POI","scratch":"С нуля","ssl":"Перенос GRU","frozen":"GRU заморожен"}
COLORS={"pre":"#75787c","scratch":"#ad6642","ssl":"#197778","frozen":"#79729d"}


def save(fig,name):
    fig.savefig(OUT/name,dpi=135,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def evolution(e,losses):
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for ax,key,title in zip(axes.ravel(),("train_loss","probe_loss","norm","alignment"),
            ("Ошибка на обучающих пакетах","Ошибка на тех же 674 поздних ситуациях",
             "Норма градиента до ограничения","Направление шага AdamW, cos(−g, Δθ)")):
        for stage in ("scratch","ssl","frozen"):
            f=e[e.stage==stage].pivot(index="epoch",columns="seed",values=key)
            ax.plot(f.index,f.mean(axis=1),marker="o",ms=3,color=COLORS[stage],label=STAGES[stage])
            ax.fill_between(f.index,f.min(axis=1),f.max(axis=1),color=COLORS[stage],alpha=.13)
        ax.set(xlabel="Эпоха на POI",title=title)
        ax.spines[["right","top"]].set_visible(False);ax.grid(axis="y",alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=9)
    fig.suptitle("Как менялись ошибка, сила и направление поправки",fontsize=16)
    save(fig,"trajectory.png")
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    for ax,(stage,side,title) in zip(axes,[("pre",HEADS[:3],"Первые шесть эпох · обычные срезы"),
                                            ("ssl",HEADS[3:],"Следующие восемь эпох · POI")]):
        f=losses[losses.stage==stage].groupby(["epoch","head"]).probe_ce.mean().unstack()
        for k in side:
            ax.plot(f.index,f[k],marker="o",ms=3,label=NAMES[HEADS.index(k)])
        ax.legend(frameon=False,fontsize=8); ax.set(title=title,xlabel="Эпоха",ylabel="CE на поздних датах")
        ax.spines[["top","right"]].set_visible(False)
    save(fig,"heads.png")


def forces(conflict,wt):
    ss=conflict.query("stage=='ssl' and epoch==8")
    mat=np.identity(7)
    for (i,j),g in ss.groupby(["left","right"]):
        a,b=HEADS.index(i),HEADS.index(j)
        mat[a,b]=mat[b,a]=g.cosine.mean()
    fig,ax=plt.subplots(figsize=(8,5.4),layout="constrained")
    ax.imshow(mat,vmin=-1,vmax=1,cmap="PuOr")
    labels=["Цена","Верх","Низ","Выход","Ход","Ширина","Оборот"]
    ax.set_xticks(range(7),labels);ax.set_yticks(range(7),labels)
    for row in range(7):
        for col in range(7):
            ax.text(col,row,f"{mat[row,col]:+.2f}",ha="center",va="center",color="white" if col==row else "#292929")
    ax.set_title("Поправки разных задач в общем GRU\nвсе 40 обновлений восьмой эпохи двух сетей")
    save(fig,"conflicts.png")
    comp=pd.read_csv(OUT/"components.csv").query("stage=='ssl'")
    f=comp.groupby(["epoch","task"]).norm.mean().unstack().loc[:,HEADS]
    fig,ax=plt.subplots(figsize=(9,4.5),layout="constrained")
    for k,name in zip(HEADS,NAMES):
        ax.plot(f.index,f[k],marker="o",ms=3,label=name)
    ax.set(xlabel="Эпоха на POI",ylabel="Средняя норма взвешенного градиента по GRU",
           title="Насколько сильно каждая задача меняла общий кодировщик")
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(frameon=False,bbox_to_anchor=(1.01,.98),loc="upper left",fontsize=9)
    save(fig,"force.png")
    groups=[("seq",CHANNELS,"Колонки входной матрицы GRU"),
            ("ctx",CONTEXT,"Колонки контекста в первой матрице головы состояний")]
    for part,names,title in groups:
        f=wt[(wt.stage=="ssl")&(wt.part==part)]
        fig,axs=plt.subplots(1,2,figsize=(10,1.9+.24*len(names)),layout="constrained",sharey=True)
        for j,(ax,layer) in enumerate(zip(axs,["Значение","Маска отсутствия"])):
            fields=names if j==0 else ["mask_"+k for k in names]
            vals=f.pivot_table(index="feature",columns="epoch",values="param_grad_norm_mean").loc[fields].to_numpy()
            vmax=f[f.feature.isin(names)].groupby(["feature","epoch"]).param_grad_norm_mean.mean().max()
            im=ax.imshow(vals,aspect="auto",vmin=0,vmax=vmax,cmap="YlGnBu",interpolation="nearest")
            ax.set_xticks(np.arange(8),np.arange(1,9));ax.set_yticks(range(len(names)),names,fontsize=8)
            ax.set_xlabel("Эпоха");ax.set_title(layer);fig.colorbar(im,ax=ax,shrink=.68)
        fig.suptitle(title+"\nСредняя норма градиента по пакету и двум инициализациям",fontsize=13)
        save(fig,part+"_weights.png")


def class_name(task,c):
    if task<3:
        bounds=OFFSETS if task==0 else DISTANCES
        if c==0: return f"<{bounds[0]:g}S"
        if c==len(bounds): return f"≥{bounds[-1]:g}S"
        return f"[{bounds[c-1]:g}, {bounds[c]:g})S"
    names=[["вниз","без выхода","вверх"],["вниз","без закрепления","вверх"],
           ["сжатие","середина","расширение"],["нет оборота","есть оборот"]]
    return names[task-3][c]


def inspect_label(head,r,frame):
    """Independent rebuild on the displayed one-second mid path using integer nanodollars."""
    path=np.rint((frame.bid.to_numpy()[1:]+frame.ask.to_numpy()[1:])*.5*NS).astype("int64")
    lo,hi,mid,scale=(round(v*NS) for v in (r.low,r.high,r.mid,r.scale))
    def confirmed(a,n):
        streak=0
        for k,value in enumerate(a):
            streak=streak+1 if value else 0
            if streak==n:
                return k
        return len(path)
    if head<3:
        assert len(path)==300
        y=[path[-1]-mid,path.max()-mid,mid-path.min()][head]
        return int(np.sum(y >= (OFFSETS if head==0 else DISTANCES)*scale)), None
    dwell=60 if head==4 else 15
    lower,upper=(mid-max(5*NS,2*scale),mid+max(5*NS,2*scale)) if head==4 else (lo-scale//4,hi+scale//4)
    down,up=confirmed(path<=lower,dwell),confirmed(path>=upper,dwell)
    k=min(down,up)
    if head in (3,4):
        return (1 if k==len(path) else 0 if down==k else 2), (None if k==len(path) else k)
    if head==5:
        assert len(path)==300
        w=np.ptp(path[240:])
        return (0 if 4*w<=3*(hi-lo) else 2 if 2*w>=3*(hi-lo) else 1),None
    before=path[:k]
    a,b=np.flatnonzero(before<=lo),np.flatnonzero(before>=hi)
    if len(a) and len(b):
        return 1,max(a[0],b[0])
    return 0,None


def case_charts(examples,origins):
    samples=examples[(examples.seed==713)&examples.minutes.isin([0,5])].copy()
    samples=samples.merge(origins[["episode_id","date","visit_ns","low","high","scale","mid"]],on="episode_id")
    all_cases=[]
    for j,task in enumerate(HEADS):
        s=samples[samples["head"]==task].sort_values(["unit_deficit","episode_id"])
        ids=[0,len(s)//2,len(s)-1]
        choices=np.setdiff1d(np.arange(len(s)),ids)
        ids.append(int(np.random.default_rng(713+j).choice(choices)))
        fig,axes=plt.subplots(4,2,figsize=(10,9.6),layout="constrained",gridspec_kw={"width_ratios":[1,1.3]})
        for (ax,bx),idx,tag in zip(axes,ids,["Минимум","Медиана","Максимум","Случайный"]):
            r=s.iloc[idx]
            frame=pd.read_parquet(CACHE/r.date/"seconds.parquet",columns=["t","seg","bid","ask","vw60"])
            i=frame.t.searchsorted(r.visit_ns)
            assert frame.t.iat[i]==r.visit_ns
            minutes=90 if task=="large_move" else 5
            left=frame.iloc[i-300:i+1]
            right=frame.iloc[i:min(i+minutes*60+1,len(frame)-1)]
            cuts=np.flatnonzero(right.seg.ne(frame.seg.iat[i]))
            if len(cuts):right=right.iloc[:cuts[0]]
            actual_class,event_ix=inspect_label(j,r,right)
            assert actual_class==r.cls,(r.episode_id,task,r.cls,actual_class)
            passed=(right.t-r.visit_ns)/(60*NS)
            back=(left.t-r.visit_ns)/(60*NS)
            for panel,time,seg in ((ax,back,left),(bx,passed,right)):
                panel.plot(time,(seg.bid+seg.ask)/2,color="#263f54",lw=1)
                panel.axhspan(r.low,r.high,color="#a3c9c6",alpha=.25)
                panel.ticklabel_format(useOffset=False,style="plain",axis="y")
                panel.tick_params(labelsize=8);panel.grid(axis="y",alpha=.17)
                panel.spines[["right","top"]].set_visible(False)
            ax.plot(back,left.vw60,lw=.9,color="#d47631",label="VWAP 60 с")
            bx.axvline(0,color="#2c555c");bx.set_xlim(0,minutes)
            if passed.iloc[-1]<minutes:
                bx.axvspan(passed.iloc[-1],minutes,color="#b1b1b1",alpha=.3,hatch="//")
            if task=="large_move":
                far=max(5,2*r.scale)
                for v in [r.mid-far,r.mid+far]:bx.axhline(v,ls="--",lw=.8,color="#b95451")
            if task=="expansion":
                for v in [r.low-.25*r.scale,r.high+.25*r.scale]:bx.axhline(v,ls="--",lw=.8,color="#b95451")
            if task=="compression":bx.axvspan(4,5,color="#e6a642",alpha=.24)
            if j<3:
                relative=((right.bid+right.ask)/2).iloc[1:]
                actual=(relative.iloc[-1] if j==0 else relative.max() if j==1 else relative.min())
                bx.axhline(actual,color="#a44257",lw=.8,ls="--")
            if event_ix is not None:
                bx.plot(passed.iloc[event_ix+1],(right.ask.iloc[event_ix+1]+right.bid.iloc[event_ix+1])/2,
                        marker="o",color="#b6474f",ms=4)
            clock=pd.to_datetime(r.visit_ns,utc=True).strftime("%d.%m %H:%M:%S UTC")
            ax.set_title(f"{tag}   {clock}",loc="left",fontsize=9.5)
            bx.set_title(f"Метка {class_name(j,r.cls)}   ·   P(метка) {r.p_true:.2f}   ·   1−P {r.unit_deficit:.2f}",loc="left",fontsize=9.5)
            ax.set_ylabel("GC, USD/oz",fontsize=8)
            all_cases.append(dict(head=task,selection=tag,episode_id=r.episode_id,
                clock_utc=clock,cls=int(r.cls),argmax=int(r["argmax"]),p_true=r.p_true,
                deficit=r.unit_deficit,grad=r.correct_logit_grad,low=r.low,high=r.high,scale=r.scale,
                independently_rebuilt_class=actual_class,event_seconds=None if event_ix is None else event_ix+1))
        axes[-1,0].set_xlabel("Минуты до решения");axes[-1,1].set_xlabel("Минуты после решения")
        fig.suptitle(NAMES[j]+" · поправка вероятности наблюдённого класса",fontsize=15)
        save(fig,"cases_"+task+".png")
    cases=pd.DataFrame(all_cases)
    cases.to_csv(OUT/"cases.csv",index=False)
    return cases


def audit_plot_clocks(cases,origins):
    sources={s["date"]:s for s in json.loads((CACHE.parent/"sources.json").read_text())}
    selected=cases.merge(origins[["episode_id","date","visit_ns"]],on="episode_id",validate="many_to_one")
    receipts=[]
    for date,g in selected.groupby("date"):
        source=sources[date]
        times,bid,ask,seg,_=quotes(source)
        seconds=pd.read_parquet(CACHE/date/"seconds.parquet",columns=["t","seg","bid","ask"])
        for r in g.itertuples(index=False):
            i=seconds.t.searchsorted(r.visit_ns)
            horizon=5400 if r.head=="large_move" else 300
            frame=seconds.iloc[i-300:min(i+1+horizon,len(seconds)-1)]
            bad=np.flatnonzero(frame.seg.ne(seconds.seg.iat[i]))
            if len(bad): frame=frame.iloc[:bad[0]]
            tx=frame.t.to_numpy()
            k=times.searchsorted(tx,side="right")-1
            assert len(frame)>=301 and (times[k]<=tx).all() and np.array_equal(seg[k],frame.seg.to_numpy())
            error=max(np.max(np.abs(bid[k]/NS-frame.bid)),np.max(np.abs(ask[k]/NS-frame.ask)))
            assert error<=1.e-8
            receipts.append(dict(head=r.head,selection=r.selection,episode_id=r.episode_id,date=date,
                symbol=source["symbol"],observations=len(k),max_bbo_difference=error))
    rows=pd.DataFrame(receipts)
    rows.to_csv(OUT/"chart_asof.csv",index=False)
    return rows


def html_table(columns,rows):
    return ("<div class='table'><table><thead><tr>"+"".join(f"<th>{html.escape(str(k))}</th>" for k in columns)
            +"</tr></thead><tbody>"+"".join("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in r)+"</tr>" for r in rows)
            +"</tbody></table></div>")


def image_tag(name,caption):
    return f'<figure><a href="{name}"><img loading="lazy" src="{name}" alt="{html.escape(caption)}"></a><figcaption>{caption}</figcaption></figure>'


def write_page():
    e=pd.read_csv(OUT/"epochs.csv");loss=pd.read_csv(OUT/"losses.csv")
    c=pd.read_csv(OUT/"conflicts.csv");wt=pd.read_csv(OUT/"input_weights.csv")
    orig=pd.read_parquet(SOURCE/"origins.parquet");ex=pd.read_parquet(OUT/"examples.parquet")
    evolution(e,loss);forces(c,wt)
    cases=case_charts(ex,orig)
    quote_audit=audit_plot_clocks(cases,orig)
    audit=json.loads((OUT/"audit.json").read_text())
    time=pd.read_csv(OUT/"time.csv").query('stage=="ssl" and epoch==8 and packet>=21').groupby("seed").fraction.sum()
    chosen=ex.query('seed==713 and minutes in [0,5]').merge(orig[["episode_id","date"]],on="episode_id")
    dates=pd.to_datetime(chosen.date)
    chosen["week"]=(dates-pd.to_timedelta(dates.dt.weekday,unit="d")).dt.strftime("%d.%m")
    weekly=chosen.groupby(["week","head"],sort=False).agg(n=("ce","size"),mean_ce=("ce","mean"),
        true_p=("p_true","mean"),wrong=("argmax",lambda rows: np.mean(rows!=chosen.loc[rows.index,"cls"]))).reset_index()
    weekly.to_csv(OUT/"weekly_heads.csv",index=False)
    fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
    weeks=chosen.sort_values("date").week.unique()
    f=weekly.pivot(index="head",columns="week",values="true_p").loc[HEADS,weeks]
    img=ax.imshow(f,aspect="auto",vmin=0,vmax=1,cmap="YlGnBu")
    for i in range(7):
        for k in range(8):
            ax.text(k,i,f"{f.iat[i,k]:.2f}",ha="center",va="center",color="white" if f.iat[i,k]>.6 else "#172b3a")
    ax.set_xticks(range(8),weeks);ax.set_yticks(range(7),NAMES)
    ax.set_xlabel("Понедельник календарной недели");fig.colorbar(img,ax=ax)
    ax.set_title("Средняя вероятность, данная фактически наступившему классу")
    save(fig,"weekly.png")
    stage_rows=[]
    for stage,g in e.groupby("stage"):
        s=g.groupby("epoch").mean(numeric_only=True)
        stage_rows.append([STAGES[stage],len(s),int(g.batches.sum()),f"{s.probe_loss.iat[0]:.3f}",
                           f"{s.probe_loss.iat[-1]:.3f}",int(g.clipped.sum())])
    html_doc = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Градиент обучения GRU у стенок GC</title><style>
    *{box-sizing:border-box}body{font:17px/1.5 system-ui,Arial,sans-serif;max-width:1100px;margin:auto;color:#203543;background:#fafbf9;padding:16px 26px 56px}h1{font-size:clamp(1.9rem,5vw,3rem);line-height:1.08}h2{margin-top:2.3em;line-height:1.2}h3{margin-top:1.9em}a{color:#11646c}nav{display:flex;flex-wrap:wrap;gap:8px 18px}figure{margin:1.2em 0 1.8em}img{max-width:100%;height:auto;background:white}figcaption{color:#445764;font-size:.94rem}.table{overflow:auto}table{border-collapse:collapse;min-width:600px;background:white}td,th{padding:7px 10px;border-bottom:1px solid #dae2e3;text-align:left}details{margin:12px 0}summary{cursor:pointer;color:#11646c}code{overflow-wrap:anywhere}@media(max-width:600px){body{padding:12px;font-size:16px}}</style><main>
    <nav><a href="../learning.html">Атлас обучения</a><a href="../trees/index.html">Поправки деревьев</a><a href="../index.html">Атлас признаков</a></nav><h1>Как GRU училась читать коридор GC</h1>
    <p>Шесть эпох на 33 643 обычных рыночных срезах, восемь эпох на 1 885 решениях около POI. Наблюдение за обучением проведено при повторе исходного запуска. Отложенная диагностика охватывает 674 момента на 39 датах с 6 июля по 30 августа 2026 года. Веса обновлялись только на данных до апреля.</p>
    <nav><a href="#trajectory">Шаги обучения</a><a href="#forces">Согласие задач</a><a href="#channels">Входные веса</a><a href="#cases">Рыночные эпизоды</a><a href="#files">Таблицы и проверки</a></nav>
    <h2 id="trajectory">Какой именно градиент измерен</h2>
    <p>Уровневые головы оценивают конечный ценовой интервал, максимальное посещение сверху и снизу для 1, 5, 15, 30, 60 и 90 минут. Для каждой из трёх голов cross-entropy усредняется по всем доступным меткам пакета и срокам. Отсутствующая метка −1 даёт нулевую поправку. На предобучении вес каждой головы равен ⅓. На POI общая потеря равна 0,4 × средняя ошибка трёх уровневых голов + средняя ошибка четырёх голов состояний. Состояния имеют вес ¼ каждое. При переносе копируется только кодировщик GRU, обе выходные головы и AdamW создаются заново.</p>
    <p>Регистрировались производная потери по параметрам непосредственно после backward и фактическая разность весов после AdamW. Записаны все мини-пакеты, включая последний неполный. Порог нормы градиента 2, шаг обучения 0,0025, weight decay 0,002. Полосы на рисунке соединяют результаты двух инициализаций, 713 и 1457. Графики обучающих потерь усредняют реальные пакеты текущей эпохи, отложенные потери измерены в её конце на одном и том же наборе.</p>"""
    html_doc+=html_table(["Режим","Эпох","Шагов, обе сети","Поздняя ошибка, эпоха 1","Последняя","Ограничений нормы"],stage_rows)
    html_doc+=image_tag("trajectory.png","Косинус показывает согласие направления фактического шага с антиградиентом текущего пакета. AdamW учитывает накопленные моменты и масштаб параметров, поэтому косинус ниже единицы естественен.")
    html_doc+=image_tag("heads.png","Уровневые и событийные ошибки имеют разные классы и шкалы. В поздней проверке предобученная GRU после восьмой эпохи дала CE оборота 0,654 против 0,659 после первой. Для сжатия изменение заметнее — с 0,995 до 0,926.")
    html_doc+="""<p>У модели с перенесённым кодировщиком поздняя суммарная потеря снизилась с 1,580 до 1,528. На шестой эпохе она составляла 1,521, пока потеря обучающих пакетов продолжала убывать. У модели с нуля поздняя ошибка восьмой эпохи 1,522. Перенос помогал быстрее освоиться в первых эпохах, преимущество по суммарной потере к концу этих восьми недель исчезает. Это ретроспективное сравнение на фиксированном наборе. Выбор эпохи по нему потребовал бы новой проверки на других датах.</p>
    <h2 id="forces">Когда разные рыночные вопросы тянут веса в разные стороны</h2>
    <p>У модели с переносом разложена потеря по всем 320 реальным пакетам дообучения (20 пакетов × 8 эпох × 2 сети). Записан отдельный градиент каждого взвешенного задания по общим параметрам GRU. Для дополнительных режимов с нуля и предобучения та же диагностика проводилась на первом пакете каждой эпохи. Косинус +1 означает совпадающие направления, 0 соответствует ортогональным векторам, −1 — противоположным.</p>"""
    comp=pd.read_csv(OUT/"components.csv").query("stage=='ssl' and epoch==8").groupby("task").norm.mean()
    html_doc+=image_tag("force.png",f"В восьмой эпохе средняя норма поправки GRU для ширины {comp['compression']:.3f}, для оборота {comp['rotation']:.3f}, для крупного хода {comp['large_move']:.3f}. Все три задачи имели одинаковый вес ¼. Величина производной также зависит от геометрии головы и от ошибок. Складывать нормы для определения доли в общей потере нельзя.")
    last=c.query("stage=='ssl' and epoch==8").groupby(["left","right"]).cosine
    updn=last.mean().loc["visited_up","visited_down"]
    expansion=last.mean().loc["expansion","large_move"]
    neg=(last.get_group(("visited_up","visited_down"))<0).sum()
    html_doc+=image_tag("conflicts.png",f"На последней эпохе средний косинус поправок по верхнему и нижнему посещениям составил {updn:+.2f}, отрицательный знак встретился в {neg} из 40 пакетов. Для локального выхода и крупного хода средний косинус {expansion:+.2f}. Разные определения рыночного успеха дают разные направления изменения общих весов.")
    html_doc+="""<h2 id="channels">Какие веса получали поправку</h2>
    <p>У каждого числового входа есть колонка весов. В таблице для последовательности показана норма градиента колонки входной матрицы GRU, для контекста — колонки первого линейного слоя событийной головы. Тепловая шкала выражает величину поправки по всем выходам этой колонки до ограничения нормы, усреднённую по пакетам и сетям. Справа те же шкалы для индикаторов отсутствия. Если маска всегда равна нулю, её колонка получает нулевой градиент по данным. Затухание весов AdamW всё же может изменить это число в обучаемом слое.</p>"""
    html_doc+=image_tag("seq_weights.png","Пятнадцать значений и пятнадцать индикаторов пропуска входят в каждый 30-секундный пакет.")
    html_doc+=image_tag("ctx_weights.png","Двадцать семь значений контекста и двадцать семь индикаторов входят напрямую в прогноз событий. Уровневые головы не соединены с этой матрицей.")
    html_doc+="<p>На восьмой эпохе среди последовательных каналов наибольшие средние нормы градиента входных весов получили наклон пятиминутного VWAP и отклонение цены от получасового VWAP. Из 15 колонок масок последовательности 14 имели точно нулевой градиент на всех обучающих пакетах этой эпохи у обеих сетей. Из 27 колонок масок контекста — 22. Присутствие поля в схеме ещё не показывает, что рынок дал системе примеры для настройки его весов.</p>"
    html_doc+=f"""<p>Отдельно посчитана производная той же потери по уже нормированному <em>входному значению</em>. Для восьмой эпохи переноса последние десять из тридцати пакетов (пять минут из пятнадцати) собрали {time.min():.0%}–{time.max():.0%} суммарной абсолютной чувствительности по последовательности. В сумму входят индикаторы пропусков, это локальная чувствительность к непрерывному возмущению координат после масштабирования, клиппинга и добавления масок. Высокая производная по неизменной маске сама по себе не свидетельствует об информации в данных. Контроль информативности каждого наблюдения дан в соседнем атласе признаков.</p>
    <h2 id="cases">Что именно требовал исправить рынок</h2>
    <p>Для правильного класса логит получает производную <code>(p − 1) × вес задачи / число доступных меток</code>. У другого класса производная положительна и пропорциональна его вероятности. Знак показывает, что шаг в сторону меньшей ошибки увеличил бы логит фактического исхода. Нулевой вес получают неизвестные метки. Формула проверена непосредственно через autograd. Метки открываются в будущем, поэтому у агента во время торговли такой поправки ещё нет.</p>
    <p>Для понятной шкалы на графиках приведена сила поправки 1−P(факт) до умножения на вес и деления на число меток. Для каждого вопроса выбраны минимум, верхняя центральная запись упорядоченного ряда, максимум и один случайный оставшийся эпизод по фиксированному seed. Показаны исходные softmax сети 713 до согласования достижимости между горизонтами. При выдаче прогноза сортировка и максимум с вероятностью конечного уровня согласуют кривые достижимости. Эта операция выполняется после обучения, через неё градиент не распространялся. Шесть горизонтов и обе инициализации сохранены в таблице примеров.</p>"""
    html_doc+=image_tag("weekly.png","Срез по неделям для событий и одного срока +5 минут для уровня и достижимости. Набор размеченных эпизодов зависит от полноты будущего пути. Цвет отражает среднюю вероятность правильного класса, число классов между задачами различается.")
    for j,task in enumerate(HEADS):
        html_doc+=f'<h3>{NAMES[j]}</h3><p>{CAPTIONS[j]}</p>'
        html_doc+=image_tag(f"cases_{task}.png","Слева пять минут до решения и VWAP 60 с, справа будущий путь средней котировки на секундной сетке. Голубая полоса — стенки, зафиксированные в момент решения. При наличии красной точки она отмечает завершение подтверждённого события. Пунктир показывает реализованное измерение для уровневых задач или пороги закрепления для выхода. Заштрихованный отрезок означает потерю поддержки. Ценовые деления у двух окон независимы.")
    html_doc+="""<p>8 июля в 11:41:40 UTC цена находилась около 4055, сначала осталась у стенки, затем выросла примерно до 4081 за пять минут. И для верхней достижимости, и для конечной цены реализовался крайний класс ≥8S с вероятностью сети около 1%. Такой хвост даёт почти максимально возможную поправку правильному логиту. 3 августа в 17:54:41 UTC несколько проколов нижнего порога не продержались 15 секунд подряд. Модель отвела около 2% классу «без выхода». 13 июля в 13:11:59 UTC цена успела пройти в обе стороны, но к пятой минуте диапазон последней минуты сузился. В классе сжатия было около 3%. Для трейдера три случая различаются сроком устойчивости и порядком движений. Объединение их в направление одной сделки потеряло бы эти различия.</p>"""
    html_doc+="""<p>Крупная поправка отмечает, что наблюдавшийся ход имел малую вероятность по этой голове. Она может приходиться на редкий выброс, затухший до конца окна, или на быструю смену стороны. Для решения о сделке нужны отдельные вероятность исполнения, порядок касания защиты, размер позиции и чистая цена выхода. В этом обучении доходность и исполнение в функцию потерь не входят.</p>
    <h2 id="files">Таблицы, точность и повтор запуска</h2>"""
    check=audit["checkpoint_comparisons"]
    html_doc+=f"<p>Три входных SHA-256 совпали с архивным манифестом, параметры центрирования и масштаба последовательностей и контекста восстановлены точно. Сопоставлены все восемь наборов сохранённых весов. Максимальная абсолютная разница весов {max(r['param_max_abs'] for r in check):.2g}, вероятностей на выбранных эпизодах {max(r['prob_max_abs'] for r in check):.3g}. Поздние оценки градиента вычислены без шага оптимизатора. Для 28 графических примеров повторно извлечены обе стороны последней опубликованной нативной котировки перед каждым показанным секундным отсчётом. По {quote_audit.observations.sum():,} сравнениям (включая общие отсчёты у пересекающихся графиков) максимальное расхождение в цене {quote_audit.max_bbo_difference.max():.2g} USD/oz. Классы всех 28 исходов повторно построены в целочисленных ценах.</p>"
    resources={"audit.json":"SHA и сравнение checkpoint","epochs.csv":"Эпохи","steps.csv":"Все шаги AdamW","losses.csv":"Ошибки всех голов",
        "input_weights.csv":"Поправка весов по входным каналам","conflicts.csv":"Косинусы градиентов задач","components.csv":"Нормы отдельных задач по GRU",
        "sensitivity.csv":"Чувствительность к входу в обучении","time.csv":"Распределение по 30 пакетам","probe_sensitivity.csv":"Поздняя чувствительность по задаче и входу",
        "weekly_heads.csv":"Недельные метрики и количество","cases.csv":"28 показанных примеров","chart_asof.csv":"Повторная сверка bid/ask на часах графиков",
        "examples.parquet":"Поздние примеры и точная производная правильного логита"}
    html_doc+="<ul>"+"".join(f'<li><a href="{k}">{v}</a></li>' for k,v in resources.items())+"</ul>"
    html_doc+="<p>Воспроизведение из корня проекта через <code>.venv\\Scripts\\python.exe -m experiments.poi_atlas.gradient</code>, затем <code>.venv\\Scripts\\python.exe -m experiments.poi_atlas.gradient_report</code>.</p></main></html>"
    (OUT/"index.html").write_text(html_doc,encoding="utf8")


if __name__=="__main__":
    write_page()
