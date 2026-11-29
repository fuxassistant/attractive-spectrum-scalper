"""Independent prefix truncation of the upstream M1 feature builders."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from .legacy import SCRATCH,RESULT,REPO,HERE


def run():
    SCRATCH.mkdir(exist_ok=True)
    RESULT.mkdir(parents=True,exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"]=str(SCRATCH/"numba_cache")
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(REPO/"src"))
    from market_repr.build import Builder
    from poi_strategy.cache import BASE,line_features
    from poi_strategy.enrichment import build_poi_features
    from poi_strategy.external import SYMBOLS,source_features
    source=HERE/"data/raw/ctrader/OHLC/xauusd_m1_full.csv"
    raw=pd.read_csv(source,usecols=["timestamp_ms","open","high","low","close","tick_volume"])
    t=raw.timestamp_ms.to_numpy()
    seed=452351
    pool=pd.date_range("2025-02-03","2026-08-24",freq="W-MON",tz="UTC")
    idx=np.random.default_rng(seed).choice(range(len(pool)),size=4,replace=False)
    cuts=sorted(pool[idx]+pd.Timedelta(days=2,hours=14,minutes=33))
    result=[]
    for when in cuts:
        case=SCRATCH/"prefix"/when.strftime("%Y-%m-%d")
        case.mkdir(parents=True,exist_ok=True)
        stamp=when.value//1_000_000
        past=t.searchsorted(stamp-31*86400000)
        base=None
        for label,right in (("truncated",stamp),("extended",stamp+2*86400000)):
            path=case/label
            if not (path/"manifest.json").exists():
                csv=case/(label+".csv")
                raw.iloc[past:t.searchsorted(right)].to_csv(csv,index=False)
                Builder(csv,path).run()
            lines=pd.concat([pd.read_parquet(x) for x in sorted((path/"lines").glob("*.parquet"))],ignore_index=True)
            full_x,names=line_features(lines)
            poi,pnames,_=build_poi_features(lines[BASE],path)
            allowed=lines.available_ms.to_numpy()<=stamp
            clk=lines.available_ms.to_numpy()[allowed]
            values=np.column_stack([full_x[allowed],poi[allowed]])
            cols=names+pnames
            if base is None:
                base=(clk,values,cols)
            else:
                assert np.array_equal(base[0],clk) and cols==base[2]
                matches=np.isclose(values,base[1],atol=3e-6,rtol=1e-6,equal_nan=True)
                result.append(dict(cut=when.isoformat(),rows=len(clk),features=len(cols),
                    mismatch_rows=int(np.any(~matches,axis=1).sum()),mismatch_fields={cols[i]:int((~matches[:,i]).sum())
                    for i in np.flatnonzero(~matches.all(axis=0))},last_3m_fields_unchanged=bool(matches[-3:].all())))
    # External families use full rolling series, so perturbation is checked directly on each source.
    ext=[]
    for specs in SYMBOLS.values():
        for filename,_ in specs:
            path=Path("D:/Depth/m5/data/xauusd_corr_m3_full")/filename
            f=pd.read_csv(path,usecols=["timestamp_ms","close"])
            ticks=f.timestamp_ms.to_numpy();p=f.close.to_numpy()
            for cut in cuts:
                stamp=cut.value//1_000_000
                a,b,c=ticks.searchsorted([stamp-9*86400000,stamp-180000+1,stamp+86400000])
                if b-a<2:continue
                prefix=source_features(ticks[a:b],p[a:b])
                full=source_features(ticks[a:c],p[a:c])[:b-a]
                ok=np.isclose(prefix,full,atol=1e-7,rtol=1e-7,equal_nan=True)
                ext.append(dict(file=filename,cut=cut.isoformat(),prefix_rows=int(b-a),fields=full.shape[1],mismatch=int((~ok).sum())))
    (RESULT/"prefix_checks.json").write_text(json.dumps(dict(seed=seed,cases=result,externals=ext,
        last_finish=datetime.now(timezone.utc).isoformat()),indent=2))
    print(result,sum(x["mismatch"] for x in ext),flush=True)


if __name__=="__main__":run()
