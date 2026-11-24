"""Static reader for the local FxPro cTrader chart cache. No .NET objects are activated."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct

import numpy as np
import pandas as pd


MAX_BYTES = 16 * 1024 * 1024
MAX_ITEMS = 100_000
EPOCH = 621355968000000000
ROOT_TYPE = "Common.Domain.ChartSource.TrendBarsSourceData"
CLOCK_TYPE = "Common.Domain.TrendBars.DateTimeKey"
FIELDS = ("_close", "_high", "_low", "_open", "_openTime", "_volume")
CACHE_DIR = Path(os.environ["APPDATA"]) / "Spotware/Cache/FxPro/TrendBars/live_003988d7/XAUUSD"
PRIMARY_SHA = "77fe773593c6bd5e9ce3076b2216ad4b2744e65f91fe0d870da05418276755f0"
COMPARATORS = {
    3:"d4672c6d7f776a9d20ce71c019c55fa7c29872df339474654ebe32151854080b",
    5:"24b2f7302edac179d9bb27f4fbaf350190ff97143f5ead1bb52b4fff84aab01e",
    30:"266e975a4e51b14002f23db99ad72ac5a86db011e3ad044addcd7499e447edc8",
}


@dataclass(frozen=True)
class Ref:
    id: int


@dataclass(frozen=True)
class Vector:
    count: int
    primitive: int
    offset: int


@dataclass
class Instance:
    name: str
    fields: dict


class Cache:
    """Allowlisted NRBF grammar. All floating-point payloads remain opaque byte ranges."""

    def __init__(self, data):
        if len(data)>MAX_BYTES:
            raise ValueError("Unpacked chart exceeds limit")
        self.data=data
        self.io=io.BytesIO(data)
        self.objects={}
        self.schemas={}
        self.library={}
        if self.byte()!=0 or self.sint()!=1 or self.sint()!=-1 or self.sint()!=1 or self.sint()!=0:
            raise ValueError("Unexpected NRBF version or root ID")
        while True:
            code=self.byte()
            if code==11:break
            self.record(code)
        if self.io.tell()!=len(data):
            raise ValueError("Unexpected trailer")
        root=self.objects.get(1)
        if not isinstance(root,Instance) or root.name!=ROOT_TYPE or set(root.fields)!=set(FIELDS):
            raise ValueError("Unexpected cTrader root")
        self.fields={}
        for name,v in root.fields.items():
            obj=self.resolve(v)
            if not isinstance(obj,Instance) or not obj.name.startswith("System.Collections.Generic.List`1"):
                raise ValueError("Expected managed list metadata")
            slots,count=self.resolve(obj.fields["_items"]), self.count(obj.fields["_size"])
            self.fields[name]=(slots,count)
        size=self.fields["_openTime"][1]
        if not size or any(n!=size for _,n in self.fields.values()):
            raise ValueError("Unaligned list lengths")
        for k,(a,n) in self.fields.items():
            if k=="_openTime":
                if not isinstance(a,list) or len(a)<n:raise ValueError("Truncated clock array")
            elif not isinstance(a,Vector) or a.primitive!=6 or a.count<n:raise ValueError("Expected Double[]")

    def take(self,n):
        if n<0 or n>MAX_BYTES:raise ValueError("Invalid field allocation")
        b=self.io.read(n)
        if len(b)!=n:raise ValueError("Truncated cache")
        return b

    def byte(self):return self.take(1)[0]
    def sint(self):return struct.unpack("<i",self.take(4))[0]

    def count(self,n):
        if not 0<=n<=MAX_ITEMS:raise ValueError("Unexpected array/list size")
        return n

    def text(self):
        n=0
        for shift in range(0,35,7):
            b=self.byte();n|=(b&127)<<shift
            if b<128:
                if n>16384:raise ValueError("Unbounded NRBF string")
                return self.take(n).decode("utf8")
        raise ValueError("Invalid length prefix")

    def resolve(self,obj):
        return self.objects[obj.id] if isinstance(obj,Ref) else obj

    def store(self,oid,obj):
        if oid in self.objects:raise ValueError("Repeated NRBF object ID")
        self.objects[oid]=obj
        return obj

    def extra(self,kind):
        if kind in (0,7):return self.byte()
        if kind==3:return self.text()
        if kind==4:return (self.text(),self.sint())
        if kind in (1,2,5,6):return None
        raise ValueError("Unsupported BinaryType")

    def field(self,name,kind,typ):
        if kind!=0:return self.record(self.byte())
        if typ==8 and name in ("_version","_size"):return self.sint()
        if typ==13 and name=="<DateTime>k__BackingField":return int.from_bytes(self.take(8),"little")
        if typ==5 and name=="<Offset>k__BackingField":return self.text()
        raise ValueError(f"Unsupported inline field {name}/{typ}")

    def instance(self,oid,layout):
        name,fields,kinds,types=layout
        obj=self.store(oid,Instance(name,{}))
        for f,kind,typ in zip(fields,kinds,types):obj.fields[f]=self.field(f,kind,typ)
        return obj

    def record(self,code):
        if code==12:
            oid=self.sint();self.library[oid]=self.text();return None
        if code==9:return Ref(self.sint())
        if code==1:
            oid=self.sint();schema=self.sint()
            return self.instance(oid,self.schemas[schema])
        if code in (4,5):
            oid=self.sint();name=self.text();n=self.count(self.sint())
            if name not in (ROOT_TYPE,CLOCK_TYPE) and not name.startswith("System.Collections.Generic.List`1"):
                raise ValueError("Unrecognized class descriptor")
            if n>16:raise ValueError("Unexpected class field count")
            fields=[self.text() for _ in range(n)]
            kinds=list(self.take(n));types=[self.extra(k) for k in kinds]
            if code==5 and self.sint() not in self.library:raise ValueError("Unknown library")
            self.schemas[oid]=(name,fields,kinds,types)
            return self.instance(oid,self.schemas[oid])
        if code==15:
            oid=self.sint();n=self.count(self.sint());primitive=self.byte()
            if primitive!=6:raise ValueError("Unexpected numeric array type")
            v=Vector(n,primitive,self.io.tell())
            if self.io.seek(n*8,io.SEEK_CUR)>len(self.data):raise ValueError("Truncated Double[]")
            return self.store(oid,v)
        if code==7:
            oid=self.sint()
            if self.byte()!=0 or self.sint()!=1:raise ValueError("Only a one-dimensional timestamp array is admitted")
            n=self.count(self.sint());kind=self.byte()
            if kind!=4 or self.extra(kind)[0]!=CLOCK_TYPE:raise ValueError("Unexpected array element")
            a=self.store(oid,[])
            for _ in range(n):a.append(self.record(self.byte()))
            return a
        raise ValueError(f"Unsupported NRBF record {code} at offset {self.io.tell()-1}")

    @classmethod
    def read(cls,path,sha=None):
        payload=Path(path).read_bytes()
        if len(payload)>MAX_BYTES or (sha and hashlib.sha256(payload).hexdigest()!=sha):
            raise ValueError("Unregistered cache or compressed limit exceeded")
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as f:
            raw=f.read(MAX_BYTES+1)
        return cls(raw)

    def times(self):
        a,n=self.fields["_openTime"];times=[]
        for val in a[:n]:
            obj=self.resolve(val)
            if not isinstance(obj,Instance) or obj.name!=CLOCK_TYPE or obj.fields["<Offset>k__BackingField"]!="0":
                raise ValueError("Unexpected clock object or nonzero offset")
            ticks=obj.fields["<DateTime>k__BackingField"]
            if ticks>>62!=1:raise ValueError("cTrader field is not a UTC DateTime")
            times.append(((ticks&((1<<62)-1))-EPOCH)*100)
        v=np.asarray(times,dtype=np.int64)
        if (np.diff(v)<=0).any():raise ValueError("Non-monotonic clock")
        return v

    def bars(self):
        ts=self.times()
        if (ts%60_000_000_000).any():raise ValueError("Not aligned to UTC minutes")
        df=pd.DataFrame(dict(minute=ts//60_000_000_000))
        for field,col in [("_open","open"),("_high","high"),("_low","low"),("_close","close"),("_volume","tick_volume")]:
            raw,size=self.fields[field]
            df[col]=np.frombuffer(self.data,dtype="<f8",count=size,offset=raw.offset).copy()
        if (not np.isfinite(df.to_numpy()).all() or (df.low<=0).any() or
            (df.low>df[["open","close"]].min(axis=1)).any() or (df.high<df[["open","close"]].max(axis=1)).any() or
            (df.tick_volume<0).any() or (df.tick_volume%1!=0).any()):
            raise ValueError("Invalid projected candle")
        df["tick_volume"]=df.tick_volume.astype("int64")
        return df


def aggregate_check(bars,other,minutes):
    """Compare only fully observed, aligned and closed bins in both independently stored timeframes."""
    key=bars.minute//minutes*minutes
    sampled=bars.groupby(key).agg(open=("open","first"),high=("high","max"),low=("low","min"),
              close=("close","last"),tick_volume=("tick_volume","sum"),size=("minute","size"),
              first=("minute","min"),last=("minute","max"))
    valid=(sampled["size"]==minutes)&(sampled["first"]==sampled.index)&(sampled["last"]==sampled.index+minutes-1)
    # A chart can be written with its latest candle still open.
    sampled=sampled[valid & (sampled["last"]<bars.minute.max())]
    pair=sampled.join(other.iloc[:-1].set_index("minute"),how="inner",rsuffix="_ref")
    cols=["open","high","low","close"]
    delta=pair[cols].to_numpy()-pair[[k+"_ref" for k in cols]].to_numpy()
    residual=np.abs(delta)
    good_price=(residual<=1e-7).all(axis=1);good_volume=pair.tick_volume.eq(pair.tick_volume_ref)
    return dict(period_min=minutes,paired_closed_bars=len(pair),all_ohlc_agree=int(good_price.sum()),
                ohlc_agreement=float(good_price.mean()) if len(pair) else None,
                maximum_absolute_price_difference=float(residual.max()) if len(pair) else None,
                count_sums_agree=int(good_volume.sum()),volume_agreement=float(good_volume.mean()) if len(pair) else None,
                first_comparison_minute=int(pair.index.min()) if len(pair) else None,
                last_comparison_minute=int(pair.index.max()) if len(pair) else None)


def certified_export(folder,freeze,cache_dir=CACHE_DIR):
    if folder.exists():raise FileExistsError(folder)
    if not freeze.is_file():raise ValueError("Missing signed experiment freeze")
    bars=Cache.read(cache_dir/"Minute.tdc37",PRIMARY_SHA).bars()
    controls={}
    for n,digest in COMPARATORS.items():
        other=Cache.read(cache_dir/f"Minute{n}.tdc37",digest).bars()
        controls[str(n)]=aggregate_check(bars,other,n)
    common=[controls["5"],controls["30"]]
    checks=dict(verified_expected_source_hash=True,strictly_increasing_unique_minutes=bars.minute.is_monotonic_increasing and bars.minute.is_unique,
                primary_exact_calendar=len(bars)==2000 and bars.minute.iloc[0]==int(pd.Timestamp("2026-11-12T14:18Z").timestamp())//60
                and bars.minute.iloc[-1]==int(pd.Timestamp("2026-11-16T01:37Z").timestamp())//60,
                matched_timeframes=all(q["paired_closed_bars"]>=20 for q in common),
                direct_scale_matches_independent_caches=all(q["ohlc_agreement"] is not None and q["ohlc_agreement"]>=.995 for q in common),
                volume_matches_aggregated_counts=all(q["volume_agreement"] is not None and q["volume_agreement"]>=.995 for q in common))
    folder.mkdir(parents=True,exist_ok=False)
    status="PASS" if all(checks.values()) else "FAIL"
    material=dict(status=status,source_sha256=PRIMARY_SHA,source=str(cache_dir/"Minute.tdc37"),broker="FxPro",
       rows=len(bars),first_utc=pd.to_datetime(bars.minute.min(),unit="m",utc=True).isoformat(),
       last_utc=pd.to_datetime(bars.minute.max(),unit="m",utc=True).isoformat(),bars_sha256=None,
       price_basis="cTrader broker chart OHLC in native displayed price units. Bid/ask origin of chart is not asserted.",
       volume_semantics="Broker chart activity count (cTrader trendbar volume); integer M1 counts compared to directly stored higher-timeframe chart counts. Not exchange contracts.",
       limitations="All checks use different timeframe records from one chart vendor. Comparable magnitude and aggregation are tested; independent venue truth is unavailable.",
       comparison_catalog={str(k):v for k,v in COMPARATORS.items()},comparisons=controls,checks={k:bool(x) for k,x in checks.items()},
       freeze_path=str(freeze),freeze_sha256=hashlib.sha256(freeze.read_bytes()).hexdigest(),
       decoder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),extracted_utc=datetime.now(timezone.utc).isoformat())
    if status=="PASS":
        path=folder/"bars.parquet"
        bars.to_parquet(path,index=False,compression="zstd")
        material["bars_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    (folder/"source_qa.json").write_text(json.dumps(material,indent=2,ensure_ascii=False))
    return material


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("mode",choices=["clock","certify"])
    p.add_argument("--file",type=Path,default=CACHE_DIR/"Minute.tdc37")
    p.add_argument("--sha",default=PRIMARY_SHA);p.add_argument("--out",type=Path)
    p.add_argument("--freeze",type=Path)
    a=p.parse_args()
    if a.mode=="clock":
        source=Cache.read(a.file,a.sha)
        v=pd.to_datetime(source.times(),utc=True)
        print(json.dumps(dict(bars=len(v),first=v.min().isoformat(),last=v.max().isoformat())))
    else:
        if a.out is None or a.freeze is None:raise ValueError("Explicit output and freeze paths required")
        qa=certified_export(a.out,a.freeze)
        print(json.dumps(qa,indent=2));raise SystemExit(qa["status"]!="PASS")


if __name__=="__main__":main()
