"""Join only published landmarks and matured physical visits to the absolute quote grid."""
from collections import defaultdict
import numpy as np
import pandas as pd

from .build import OUT, read_all, week_of
from experiments.landmark_regimes.calendar import REGULAR_NAMES

COUNTS = ("seen", "hit", "duels", "bounces", "accepted_n", "accept_known")
AGES = ("fresh","today","week","prior")


def history_counts(row):
    return np.asarray([row.touch in (0,1), row.touch == 1, row.reject >= 0, row.reject == 1,
                       row.accepted == 1, row.accepted >= 0], dtype=np.int64)


def snapshots(grid, births):
    features, links = [], []
    history = defaultdict(lambda: np.zeros(len(COUNTS),dtype=np.int64))
    birth_rows = list(births.sort_values("published").itertuples(index=False))
    by_price = defaultdict(list)
    cursor = 0
    sampled_dates = defaultdict(set)
    last_deadline = -1
    previous_monday = {}
    for now, frame in grid.groupby("now",sort=True):
        first = frame.iloc[0]
        sym, day = first.symbol, first.day
        week = week_of(day)
        if week not in previous_monday:
            previous_monday[week] = (pd.Timestamp(week)-pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        old = previous_monday[week]
        assert last_deadline <= now
        last_deadline = first.deadline
        while cursor < len(birth_rows) and birth_rows[cursor].published <= now:
            birth = birth_rows[cursor]
            by_price[(birth.symbol,birth.bin)].append(birth)
            cursor += 1
        for row in frame.itertuples(index=False):
            sources = [v for v in by_price[(sym,row.bin)] if v.day>=old]
            flags = {}
            real_days = set()
            for bank in ("clock","shift"):
                eligible = [v for v in sources if v.bank == bank]
                ages = defaultdict(list)
                for v in eligible:
                    age = "fresh" if v.published == now else "today" if v.day==day else "week" if v.day>=week else "prior"
                    ages[age].append(v)
                flags[bank+"_n"] = len(eligible)
                flags[bank+"_days"] = len({v.day for v in eligible})
                flags[bank+"_sources"] = len({v.source for v in eligible})
                names = {name for v in eligible for name in v.source.split("+")}
                for name in REGULAR_NAMES:
                    flags[bank+"_from_"+name] = int(name in names)
                for age in AGES:
                    flags[bank+"_"+age] = len({v.published for v in ages[age]})
                for kind in ("dwell","high","low"):
                    flags[bank+"_"+kind] = int(any(v.kind==kind for v in eligible))
                if bank == "clock":
                    real_days = {v.day for v in eligible}
                    groups = defaultdict(list)
                    for age, members in ages.items():
                        for v in members:
                            groups[(v.source,v.kind,age)].append(v)
                    for (source,kind,age), group in groups.items():
                        pub = max(v.published for v in group)
                        links.append((row.rid,source,kind,age,pub,len({v.day for v in group})))
            flags.update(previous_covered_days=len(sampled_dates[(sym,old)]),
                         current_prior_days=len(sampled_dates[(sym,week)] - {day}),
                         current_and_prior=int(any(d<week for d in real_days) and any(d>=week for d in real_days)))
            for prefix, key in (("pw",old),("cw",week)):
                values = history[(sym,key,row.bin,row.side)]
                flags.update({prefix+"_"+k:int(x) for k,x in zip(COUNTS,values)})
            features.append(dict(rid=row.rid,**flags))
        # The next decision comes after this interval's deadline. Paths with a
        # censored end may still contribute a contact or a reaction already observed.
        for row in frame.itertuples(index=False):
            history[(sym,week,row.bin,row.side)] += history_counts(row)
        sampled_dates[(sym,week)].add(day)
    return pd.DataFrame(features),pd.DataFrame(links,columns=["rid","source","kind","age","published","birth_days"])


def build():
    grid = read_all("grid").sort_values(["now","bin"]).reset_index(drop=True)
    grid["rid"] = grid.index
    births = read_all("births")
    f, links = snapshots(grid,births)
    context = ["rid","day","symbol","clock","next_clock","now","deadline","mid20","spread","range5","drift5",
               "drift30","minutes","bin","side","distance"]
    x = grid[context].merge(f,on="rid",validate="one_to_one")
    x["week"] = x.day.map(week_of)
    x["period"] = np.select([x.day<"2026-07-01",x.day<"2026-08-01"],["train","july"],default="test")
    x.to_parquet(OUT/"features.parquet",index=False,compression="zstd")
    grid.drop(columns=[c for c in context if c!="rid"]).to_parquet(OUT/"outcomes.parquet",index=False,compression="zstd")
    links.to_parquet(OUT/"links.parquet",index=False,compression="zstd")


if __name__ == "__main__":
    build()
