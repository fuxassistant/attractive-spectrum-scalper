import pandas as pd

from experiments.brick_risk_player.calendar_review import LONDON, NYSE, TOKYO
from experiments.brick_risk_player.levels import schedule
from experiments.landmark_regimes.calendar import REGULAR_NAMES
from experiments.landmark_regimes.earlier_gc import NYSE_CLOSED
from experiments.landmark_regimes.shanghai_holidays import holiday_blocks


SGE_CLOSED = set(holiday_blocks())
SGE_EVES = set(pd.bdate_range("2025-09-30", "2026-09-25"))
SGE_EVES = {day for day in SGE_EVES if day not in SGE_CLOSED and day + pd.offsets.BDay() in SGE_CLOSED}
UK_CLOSED = {"2025-12-25", "2025-12-26", "2026-01-01"} | {"2026-" + d for d in LONDON}
US_CLOSED = NYSE_CLOSED | {"2026-" + d for d in NYSE}
JP_CLOSED = {"2025-10-13", "2025-11-03", "2025-11-24", "2025-12-31", "2026-01-01",
             "2026-01-02", "2026-01-12", "2026-02-11", "2026-02-23", "2026-03-20"} | {
                 "2026-" + d for d in TOKYO}


def market_clocks(day):
    date = pd.Timestamp(day)
    def active(name):
        if name not in REGULAR_NAMES:
            return False
        if name.startswith("SGE"):
            return date not in SGE_CLOSED and not ("night" in name and date in SGE_EVES)
        if name == "Tokyo":
            return day not in JP_CLOSED
        if name.startswith("LBMA"):
            return day not in UK_CLOSED and not (name == "LBMA_PM" and day in {"2025-12-24","2025-12-31"})
        if name in ("NYSE", "GC_settle_open"):
            return day not in US_CLOSED and not (name == "GC_settle_open" and day in {"2025-11-28","2025-12-24"})
        return True

    result = []
    for stamp, bundle in schedule(day):
        names = [name for name in bundle.split("+") if active(name)]
        if names:
            result.append((int(stamp), "+".join(names)))
    return result
