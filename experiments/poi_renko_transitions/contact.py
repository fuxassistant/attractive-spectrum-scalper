"""First observed return to a previously published POI following a departure."""
import numpy as np
import pandas as pd

from .study import NS, LevelBook, renko_stream


CONTACT = ["arrival_age","arrival_stop","arrival_role","arrival_approach",
           "arrival_departure","arrival_dwell","arrival_source_age"]


def arrivals(window, last_decision):
    mid = window.mid.to_numpy()
    book = LevelBook()
    for idx, op, cl, direction, _, _ in renko_stream(mid, 1):
        book.print(idx, op/NS, cl/NS, direction)
    published = {}
    for pub, _, px, _ in book.levels:
        published.setdefault(px, []).append(pub)
    by_time = {}
    for (pub, source, px, kind), impulse in zip(book.levels,book.impulse_side):
        path = mid[pub:min(len(mid),pub+7201)]-px
        far = np.flatnonzero(np.abs(path)>=1.5)
        if not len(far):
            continue
        left = far[0]
        back = np.flatnonzero(np.abs(path[left+1:])<=.5+1e-8)
        if not len(back):
            continue
        offset = left+1+back[0]
        i = pub+offset
        if i<599 or not window.entry.iat[i] or window.available_ns.iat[i]-window.t_ns.iat[i]>=2*NS:
            continue
        # Require an observed arrival from the near edge; skip sampled jumps through the zone.
        incoming = int(np.sign(-path[offset-1]))
        if (px-mid[i-45])*incoming < 1 or (mid[i]-mid[i-1])*incoming <= 0:
            continue
        trend = mid[i-59:i+1].mean()-mid[i-599:i-539].mean()
        if trend*incoming < .05:
            continue
        if i in by_time and (abs(px-mid[i]),-pub) >= by_time[i][0]:
            continue
        by_time[i] = ((abs(px-mid[i]),-pub),dict(
            arrival_px=px, arrival_age=offset, arrival_stop=int(kind=="stop"),
            arrival_repeats=sum(i-7200<=j<=i for j in published[px]),
            arrival_role=impulse*incoming, arrival_approach=(mid[i]-mid[i-45])*incoming,
            arrival_departure=np.abs(path[:offset+1]).max(),
            arrival_dwell=np.mean(np.abs(path[max(0,offset-59):offset+1])<=1),
            arrival_source_age=i-source, arrival_published_ns=window.available_ns.iat[pub]))
    result = {}
    for i in sorted(by_time):
        decision = window.available_ns.iat[i]
        if decision-last_decision < 600*NS:
            continue
        ny = pd.Timestamp(decision,unit="ns",tz="UTC").tz_convert("America/New_York")
        if ny.hour*60+ny.minute >= 16*60+51:
            continue
        last_decision = decision
        result[i] = by_time[i][1]
    return result
