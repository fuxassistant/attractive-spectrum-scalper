"""January-March 2026 calendar, disjoint from the historical 52/111-day comparisons."""
import pandas as pd
from experiments.amplitude_player_v1 import events, execution
from .context import OUT, features, v1


def prepare_q1():
    _, raw, _ = next(events.source_years(events.SOURCE,"xauusd_m1_full.csv",2026,2026))
    bars = events.as_bars(raw)
    end = pd.Timestamp("2026-04-01",tz="UTC").value//60_000_000_000
    bars = bars[bars.minute<end]
    tail = pd.read_parquet(v1.EVENT_ROOT/"2025/bars.parquet").tail(12000)
    days = pd.bdate_range("2026-01-01","2026-03-31")
    _,ep,ev,_ = events.make_year(bars,events.schedule(days),tail)
    batch = execution.simulate_events(bars,ev)
    ctx = features(pd.concat([tail,bars],ignore_index=True),ev)
    folder = OUT/"q1"
    folder.mkdir(exist_ok=True)
    for name,frame in [("events",ev.merge(ctx,on="event_id",validate="1:1")),("episodes",ep),
                       ("gate",batch.decisions),("ledger",batch.ledger)]:
        frame.to_parquet(folder/(name+".parquet"),index=False)


if __name__=="__main__":
    prepare_q1()
