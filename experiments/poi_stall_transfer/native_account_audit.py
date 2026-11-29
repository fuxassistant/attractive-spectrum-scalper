"""Independent one-contract replay from native BBO, including rejected fills and account occupancy."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path("research_results/poi_stall_transfer")
NS = 10**9
LAT = NS // 10


class Native:
    def __init__(self, day, first):
        needed = ["available_ns", "bid_nano", "ask_nano", "bid_size", "ask_size", "seg", "valid"]
        q = pd.read_parquet(OUT/"map"/day/"quotes.parquet", columns=needed,
                            filters=[("available_ns", ">=", first-16*NS)])
        self.t = q.available_ns.to_numpy()
        self.bid, self.ask = q.bid_nano.to_numpy(), q.ask_nano.to_numpy()
        self.bsize, self.asize = q.bid_size.to_numpy(), q.ask_size.to_numpy()
        self.seg = q.seg.to_numpy()
        self.changes = np.flatnonzero(self.seg[1:] != self.seg[:-1])+1
        self.bell = pd.Timestamp(day+" 17:00", tz="America/New_York").value
        assert (np.diff(self.t)>0).all() and np.array_equal(q.valid, self.seg>=0)

    def group_end(self, i):
        after = self.changes[self.changes>i]
        return int(after[0]) if len(after) else len(self.t)

    def fill(self, due, trigger, end, signed_order):
        i = int(self.t.searchsorted(due))
        if i >= end:
            return (-1, np.nan, 0, "support_end")
        age = int(self.t[i]-trigger)
        if age > NS:
            return (-1, np.nan, 0, f"first_next_quote_after_{age}_ns")
        price = self.ask[i] if signed_order>0 else self.bid[i]
        size = self.asize[i] if signed_order>0 else self.bsize[i]
        assert self.seg[i]>=0 and price>0 and size>=1
        return (int(self.t[i]), float(price/NS), int(size), "")

    def protected(self, start, side, stop, target, deadline, end, parent=False):
        # Scan each executable price, preserve the time of its first crossing.
        last = min(end, int(self.t.searchsorted(deadline-LAT)))
        price = (self.bid if side>0 else self.ask)[start:last]
        eps = 10 if parent else 0
        upper = (price-target)*side >= -eps
        lower = (price-stop)*side <= eps
        matches = np.flatnonzero(upper|lower)
        if len(matches):
            j = int(matches[0])
            trigger = int(self.t[start+j])
            kind = "target" if upper[j] else "stop"
            due = trigger+LAT
        else:
            trigger = due = deadline
            kind = "timer"
        filled = self.fill(due,trigger,end,-side)
        return trigger, kind if filled[0]>=0 else "unknown", filled


def verify(values, expected, label):
    if not np.allclose(values, expected, rtol=0, atol=1.e-7, equal_nan=True):
        raise AssertionError(f"{label}: {values} != {expected}")


def verify_ns(a, b):
    assert int(a)==int(b), (a,b)


def market_replay(parents, comparison):
    records, unknowns = [],[]
    for date, group in parents.groupby("date",sort=True):
        book = Native(date, int(group.decision_ns.min()))
        for r in group.itertuples(index=False):
            stored = comparison.loc[r.decision_ns]
            at = book.t.searchsorted(r.decision_ns, side="right")-1
            end = book.group_end(at)
            ent = book.fill(r.decision_ns+LAT,r.decision_ns,end,r.side)
            verify_ns(ent[0],r.entry_ns)
            verify(ent[1], r.entry_px, "parent entry")
            assert ent[0]>=0, "an unknown entry needs a separately frozen accounting case"
            i = int(book.t.searchsorted(ent[0]))
            stop = r.stop if r.width==1 else r.wide_stop
            _,pk,pex = book.protected(i,r.side,round(stop*NS),round(r.take*NS),
                                      ent[0]+3600*NS,end,parent=True)
            verify_ns(pex[0],r.exit_ns)
            verify(pex[1],r.exit_px,"parent exit")
            assert pk==r.exit_kind
            hold=close=pex
            if pk=="target":
                idx = int(book.t.searchsorted(pex[0]))
                cutoff = min(end, int(book.t.searchsorted(book.bell)))
                deadline = pex[0]+5400*NS
                basis, risk = round(pex[1]*NS), round(r.g_risk*NS)
                trigger,hk,hold = book.protected(idx,r.side,basis-r.side*risk,basis+r.side*4*risk,
                                                  deadline,cutoff)
                assert hk==stored.hold_kind, (r.date,hk,stored.hold_kind)
                v = int(stored.first_stall_ns)
                eligible = pex[0]<=v<min(trigger,deadline,book.bell)
                if eligible:
                    q = int(book.t.searchsorted(v,side="right")-1)
                    eligible = q<cutoff and v-book.t[q]<=15*NS
                assert eligible==stored.eligible
                if eligible:
                    verify_ns(stored.visit_ns, v)
                    # A timer earlier than the arriving request has priority.
                    due = min(v+LAT,deadline)
                    close = book.fill(due, v if due<deadline else deadline, cutoff,-r.side)
                else:
                    close = hold
            for name, fill in (("hold",hold),("close",close)):
                verify_ns(fill[0], stored[name+"_exit_ns"])
                verify(fill[1], stored[name+"_exit_px"],name+" price")
                verify(r.side*(fill[1]-ent[1]),stored[name+"_cash"],name+" pnl")
                if fill[0]<0 and (name=="hold" or stored.eligible):
                    unknowns.append(dict(date=date,decision_ns=int(r.decision_ns),arm=name,reason=fill[3]))
            orig = r.side*(pex[1]-ent[1])
            verify(orig,r.parent_cash,"parent cash")
            records.append(dict(date=date, decision_ns=r.decision_ns, eligible=bool(stored.eligible),
                                model=bool(stored.model_close),parent_kind=pk,side=r.side,
                                early=stored.lag_min<=5,wide=stored.spread_r>=.25,
                                parent=(pex[0],orig),hold=(hold[0],r.side*(hold[1]-ent[1])),
                                close=(close[0],r.side*(close[1]-ent[1])),
                                qty_parent_entry=ent[2],qty_parent_exit=pex[2],
                                qty_hold=hold[2],qty_close=close[2]))
    return records, unknowns


def accounts(recs):
    ledger = pd.read_parquet(OUT/"accounts/ledger.parquet").set_index(["policy","decision_ns"])
    summary = pd.read_csv(OUT/"accounts/accounts.csv").set_index("policy")
    rates = pd.read_csv(OUT/"model/calibration_rates.csv")
    random = np.random.default_rng(np.random.SeedSequence([20261126,0])).random(len(recs))
    totals = {}
    for name in ("parent_tp","hold","model","random_causal_seed0"):
        cash, free, date, frozen = 0.,-1,None,False
        unknowns=displaced=locked=realized=closes=0
        for item,u in zip(recs,random):
            stamp = item["decision_ns"]
            if date!=item["date"]:
                date,free,frozen = item["date"],-1,False
            reach=take=False
            expected_end=-1
            amount = 0.
            if frozen:
                status="frozen"
                locked+=1
            elif stamp<=free:
                status="displaced"
                displaced+=1
            else:
                reach = item["eligible"] and name!="parent_tp"
                take = reach and name=="model" and item["model"]
                if reach and name=="random_causal_seed0":
                    subset=rates
                    for fields in (["side","early","wide"],["side","early"],["side"],[]):
                        subset=rates
                        for k in fields:
                            subset=subset[subset[k]==item[k]]
                        if subset.n.sum()>=10 or not fields:
                            break
                    take=u<subset.closes.sum()/subset.n.sum()
                end,amount=item["parent" if name=="parent_tp" else "close" if take else "hold"]
                closes+=int(take)
                if end<0 or np.isnan(amount):
                    status="unknown"
                    unknowns+=1
                    frozen=True
                else:
                    status="known"
                    free=expected_end=end
                    realized+=1
                    cash+=amount
            saved=ledger.loc[(name,stamp)]
            assert saved.status==status and saved.close_request==take and saved.eligible_reached==reach
            verify_ns(expected_end,saved.exit_ns)
            verify(amount,saved.cash,name+" ledger")
        report=summary.loc[name]
        verify(cash,report.known_cash,name+" reported total")
        assert [realized,unknowns,displaced,locked,closes]==report[
            ["known","unknown","displaced","frozen","close_requests"]].tolist()
        totals[name]=dict(known_cash=round(cash,8),known=realized,unknown=unknowns,
                          displaced=displaced,frozen=locked,closes=closes)
    return totals


def main():
    parents=pd.read_parquet(OUT/"parents.parquet").sort_values(["date","decision_ns"])
    comparison=pd.read_parquet(OUT/"paths.parquet").set_index("decision_ns")
    rows, missing=market_replay(parents,comparison)
    np.testing.assert_array_equal(parents.decision_ns,comparison.index)
    totals=accounts(rows)
    receipt=dict(source="native available-time BBO parquet, independent barrier and ledger reconstruction",
                 commission=0., parent_entries=len(rows), parent_exits=len(rows),
                 protected_legs=int(sum(r["parent_kind"]=="target" for r in rows)),
                 eligible_pairs=int(sum(r["eligible"] for r in rows)), unknown_branches=missing,
                 minimum_displayed_quantity_on_known_order=min(n for r in rows for k,n in r.items()
                     if k.startswith("qty_") and n>0), ledger_rows=4*len(rows), accounts=totals)
    (OUT/"native_account_audit.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
