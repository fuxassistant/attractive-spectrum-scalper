"""Recover XAUUSD quote pairs from local merged DOM, preserving per-epoch quality."""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from .source import OUT, ROOT

LEGACY = ROOT.parent/"poi-scalper/scripts"
sys.path.insert(0,str(LEGACY))
from opportunity_xau_quotes_v1 import complete_batches, sha256
from recover_ctrader_l2_week_v1 import states, process_block, table_from

DEST=OUT/"spot/native"


def sources():
    result={}
    for f in sorted((ROOT/"data/raw/ctrader/L2_DOM").glob("*/*.parquet")):
        result[f.name.split("_")[3]]=[f]
    external=Path("D:/Depth/CTS 2/xau-usd parser/dataset")
    result["2026-08-10"]=sorted(external.glob("date=2026-08-1[0-5]/depth_quotes.parquet"))
    return result


def recover(start,files):
    folder=DEST/start
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"receipt.json").exists():
        return
    assert files
    strict,repair=states(),states()
    cursor=np.zeros(5,dtype=np.int64)
    groups=records=bad=crossed=strict_cross=0
    writer=None
    checks=[]; resets=[]
    cols=["event_ns","epoch","bid_scaled","ask_scaled","bid_size_raw","ask_size_raw",
          "bid_vwap_1oz_scaled","ask_vwap_1oz_scaled","quote_known","strict_crossed","recovered_crossed","balance_error"]
    partial=folder/"quotes.partial"
    try:
        for f in files:
            observed=0
            for batch in complete_batches(f,250_000):
                # Per-file terminal timestamp may close a packet only if the next file starts later.
                assert batch[0][0]>cursor[0]
                block=process_block(*batch,records,strict,repair,cursor)
                table=table_from(block,batch[0]).select(cols)
                if writer is None:
                    writer=pq.ParquetWriter(partial,table.schema,compression="zstd")
                writer.write_table(table)
                count=len(batch[0]);observed+=count;records+=count;groups+=len(block)
                bad+=np.count_nonzero(block[:,22]);crossed+=int(block[:,21].sum());strict_cross+=int(block[:,20].sum())
                resets.extend(table["event_ns"].to_numpy()[block[:,4]==1].tolist())
            checks.append(dict(path=str(f),rows=observed,sha256=sha256(f)))
            assert observed==pq.ParquetFile(f).metadata.num_rows
    finally:
        if writer:writer.close()
    assert not bad
    partial.replace(folder/"quotes.parquet")
    info=dict(start=start,files=checks,rows=records,groups=groups,errors=repair[2][2:6].tolist(),
              counts=repair[2].tolist(),crossed=crossed,strict_crossed=strict_cross,balances_failed=int(bad),
              inferred_reset_ns=resets,reset_count=len(resets),dependency=str(LEGACY/"recover_ctrader_l2_week_v1.py"))
    if start=="2026-08-31":
        old=json.loads((LEGACY.parent/"reports/l2_source_repair_20261010/full_week_recovery_receipt.json").read_text())
        assert old["groups"]==groups and old["source_sha256"]==checks[0]["sha256"]
        assert old["recovered_counts"]==info["counts"] and old["strict_crossed_groups"]==strict_cross
        assert [x["event_ns"] for x in old["inferred_resets"]]==resets
        info["previous_recovery_parity"]=True
    (folder/"receipt.json").write_text(json.dumps(info,indent=2))
    print(start,"done",records,groups,len(resets),flush=True)


if __name__=="__main__":
    for date,files in sorted(sources().items()):
        if date=="2026-08-10":
            from .spot_packets import run
            if not (DEST/date/"receipt.json").exists():run()
        else:recover(date,files)
