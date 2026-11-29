"""Repeat the frozen pilot at 500 ms send/cancel/market latency on each native MBO group."""
import json
from .passive import DEST,LAT,signals,sources,member_job
from .passive_scores import run as score


def run():
    root=DEST/'stress500';days=root/'days';days.mkdir(parents=True,exist_ok=True)
    pilot=json.loads((DEST/'protocol.json').read_text())['pilot'];src=sources();f=signals();groups={}
    for day in pilot:
        if (days/(day+'.parquet')).exists():continue
        r=src[day];groups.setdefault((r['archive'],r['member']),[]).append(r)
    for group in sorted(groups.values(),key=lambda g:(g[0]['day']<'2026-09-02',g[0]['day'])):
        selected=f[f.day.isin([r['day'] for r in group])];member_job((group,selected,5*LAT,days))
    score('pilot',days,root/'pilot')


if __name__=='__main__':run()
