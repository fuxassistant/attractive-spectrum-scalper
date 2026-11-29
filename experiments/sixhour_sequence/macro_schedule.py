"""Historically preannounced regular FOMC and BLS Employment Situation times."""
import pandas as pd

FED="https://www.federalreserve.gov/newsevents/pressreleases/"
BLS="https://www.bls.gov/news.release/archives/"
TZ="America/New_York"
DISCOVERY={"2026-06-05","2026-07-29"}
SCHEDULES={"actual":(0,0),"earlier60":(0,-60),"later60":(0,60),"earlier120":(0,-120),"later120":(0,120),
           "previous7":(-7,0),"next7":(7,0),"previous14":(-14,0),"next14":(14,0)}


def releases():
    rows=[]
    for d in ["2025-10-29","2025-12-10","2026-01-28","2026-03-18","2026-04-29",
              "2026-06-17","2026-07-29","2026-09-16"]:
        rows.append((d,"FOMC","14:00","2024-08-09",FED+"monetary20240809a.htm",
                     FED+"monetary"+d.replace("-","")+"a.htm"))
    # The source for an ordinary release is the official previous report's line
    # announcing the next date/time. Two rescheduled releases require a dated revised calendar.
    bls=["2025-11-20","2025-12-16","2026-01-09","2026-02-11","2026-03-06","2026-04-03",
         "2026-05-08","2026-06-05","2026-07-02","2026-08-07","2026-09-04"]
    before={"2025-11-20":("2025-11-14","https://blsmon1.bls.gov/schedule/2025/11_sched_list.htm"),
            "2026-02-11":("2026-02-04","https://www.bls.gov/schedule/2026/02_sched.htm")}
    for i,d in enumerate(bls):
        prior,source=before[d] if d in before else (bls[i-1],BLS+"empsit_"+pd.Timestamp(bls[i-1]).strftime("%m%d%Y")+".htm")
        rows.append((d,"Employment Situation","08:30",prior,source,BLS+"empsit_"+pd.Timestamp(d).strftime("%m%d%Y")+".htm"))
    frame=pd.DataFrame(rows,columns=["source_day","family","eastern","announced","advance_source","release_source"])
    assert (frame.announced<frame.source_day).all()
    return frame.sort_values("source_day").reset_index(drop=True)


def overlay():
    rows=[]
    for r in releases().itertuples(index=False):
        for name,(days,minutes) in SCHEDULES.items():
            wall=pd.Timestamp(r.source_day+" "+r.eastern)+pd.Timedelta(days=days,minutes=minutes)
            at=wall.tz_localize(TZ)
            rows.append(dict(**r._asdict(),schedule=name,day=at.date().isoformat(),time_ns=at.value,
                             utc=at.tz_convert("UTC").isoformat(),discovered=r.source_day in DISCOVERY,
                             # Placebos are comparisons to realized event days, not a live release calendar.
                             advance_before_placebo=pd.Timestamp(r.announced).date()<at.date()))
    return pd.DataFrame(rows)
