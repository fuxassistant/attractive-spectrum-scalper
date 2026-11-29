"""Diagnostic GC contact atlas. Prefix panels never include a future observation."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .resistance import DATA, OUT, NS, read


def main():
    d = pd.read_parquet(OUT/"events.parquet").query("period=='late' and kind=='poi' and hot")
    candidates = []
    for phase,side,day in [("contact",-1,"2026-09-22"),("contact",1,"2026-09-24"),
                           ("accepted",1,"2026-09-25"),("accepted",-1,"2026-09-22")]:
        part = d[(d.phase==phase)&(d.side==side)&(d.day==day)&(d.i>=12*3600)]
        if len(part):
            candidates.append(part.iloc[0])
    cases = pd.DataFrame(candidates).sample(frac=1,random_state=430)
    sources = []
    for case in cases.itertuples():
        clock = pd.Timestamp(case.day,tz="UTC").value+case.i*NS
        folder = DATA/case.day
        q = read(folder,"quotes",["available_ns","bid_nano","ask_nano","seg"],[
            ("available_ns",">=",clock-180*NS),("available_ns","<=",clock+60*NS)])
        assert q.seg.min()>=0 and q.seg.nunique()==1 and q.available_ns.diff().max()<=5*NS
        sources.append((case, clock, q))
    meta = []
    for future in (False,True):
        fig,axes = plt.subplots(2,2,figsize=(12,7),layout="constrained")
        for n,(ax,(case,clock,q)) in enumerate(zip(axes.flat,sources)):
            cid = f"c{n+1}"
            quote = q[q.available_ns<=clock].iloc[-1]
            pivot = (quote.bid_nano+quote.ask_nano)/(2*NS)
            shown = q if future else q[q.available_ns<=clock]
            x = (shown.available_ns-clock)/NS
            ax.fill_between(x,shown.bid_nano/NS,shown.ask_nano/NS,color="#557d9e",alpha=.4,lw=0)
            ax.plot(x,(shown.bid_nano+shown.ask_nano)/(2*NS),color="#174064",lw=.65)
            ax.axhline(case.level,color="#8054a1",lw=1)
            for sign,color in [(1,"#238658"),(-1,"#c65a40")]:
                ax.axhline(pivot+sign*case.side,ls=":",color=color)
            ax.axvline(0,color="#252525",lw=.8)
            side = "вверх" if case.side==1 else "вниз"
            moment = "контакт" if case.phase=="contact" else "закрепление"
            ax.set_title(f"{cid} · {case.day} {pd.Timestamp(clock,tz='UTC'):%H:%M:%S} UTC · {side}\n"
                         f"{moment}, POI {case.level:.2f}, всплеск ×{np.exp(case.burst):.1f}"
                         + (" · "+case.label if future else ""))
            ax.ticklabel_format(useOffset=False,axis="y")
            ax.set_xlabel("Секунды от решения")
            ax.set_ylabel("GCZ6, USD/oz")
            if not future:
                meta.append(dict(case_id=cid,day=case.day,second=int(case.i),side=int(case.side),
                                 phase=case.phase,level=case.level,mid=pivot))
        fig.suptitle("Первый ход на 1 USD/oz за 60 секунд · зелёная граница по тренду, красная против\n"
                     "Фиолетовый — ранее опубликованный POI. Лента — лучшие bid и ask.")
        fig.savefig(OUT/("outcomes.png" if future else "prefix.png"),dpi=120)
        plt.close(fig)
    (OUT/"prefix_cases.json").write_text(json.dumps(dict(cases=meta),indent=2))


if __name__=="__main__":
    main()
