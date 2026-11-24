"""Manufactured NRBF input; these checks never open the November market records."""
import struct
import numpy as np
import pytest

from experiments.amplitude_player_v1.late_cache import (
    Cache,CLOCK_TYPE,EPOCH,FIELDS,ROOT_TYPE,aggregate_check,
)


def i(v):return struct.pack("<i",v)


def string(v):
    b=v.encode();n=len(b);parts=bytearray()
    while n>=128:
        parts.append(128+(n%128));n//=128
    parts.append(n)
    return bytes(parts)+b


def describe(code,oid,name,fields,kinds,types):
    return bytes([code])+i(oid)+string(name)+i(len(fields))+b"".join(map(string,fields))+bytes(kinds)+types+(i(2) if code==5 else b"")


def fake(n=30,invalid_volume=False):
    d=bytearray(b'\0'+i(1)+i(-1)+i(1)+i(0))
    d+=b'\x0c'+i(2)+string("Common.Domain")
    name="System.Collections.Generic.List`1"
    d+=describe(5,1,ROOT_TYPE,FIELDS,[3]*6,b"".join(string(name) for _ in FIELDS))
    d+=b"".join(b'\x09'+i(10+j) for j in range(6))
    for j in range(6):
        is_clock=FIELDS[j]=="_openTime"
        typ=string(CLOCK_TYPE+"[]")+i(2) if is_clock else b'\x06'
        d+=describe(4,10+j,name,["_items","_size","_version"],[4 if is_clock else 7,0,0],typ+b'\x08\x08')
        d+=b'\x09'+i(100+j)+i(n)+i(0)
    for j,k in enumerate(FIELDS):
        if k=="_openTime":
            d+=b'\x07'+i(100+j)+b'\x00'+i(1)+i(n)+b'\x04'+string(CLOCK_TYPE)+i(2)
            for ix in range(n):
                desc=describe(5,-1,CLOCK_TYPE,["<DateTime>k__BackingField","<Offset>k__BackingField"],[0,0],b'\x0d\x05')
                d+=desc if ix==0 else b'\x01'+i(-ix-1)+i(-1)
                ticks=((EPOCH + (1790000040+ix*60)*10_000_000) | (1<<62))
                d+=struct.pack('<Q',ticks)+string('0')
        else:
            seq=np.arange(n,dtype=float)+100
            if k=="_close":seq+=.2
            elif k=="_high":seq+=.5
            elif k=="_low":seq-=.7
            elif k=="_volume":seq[:]=.5 if invalid_volume else 11
            d+=b'\x0f'+i(100+j)+i(n)+b'\x06'+seq.astype('<f8').tobytes()
    return bytes(d)+b'\x0b'


def test_clock_only_uses_zero_market_values():
    # An invalid numeric payload can be timestamp-projected but cannot become a registered candle.
    data=fake(invalid_volume=True)
    cached=Cache(data)
    assert len(cached.times())==30 and np.all(np.diff(cached.times())==60_000_000_000)
    with pytest.raises(ValueError,match="candle"):cached.bars()


def test_explicit_field_order_and_aggregation():
    c=Cache(fake());bars=c.bars()
    assert np.allclose(bars.iloc[0][["open","high","low","close","tick_volume"]],[100,100.5,99.3,100.2,11])
    grouped=bars.groupby(bars.minute//5*5).agg(open=("open","first"),close=("close","last"),high=("high","max"),
        low=("low","min"),tick_volume=("tick_volume","sum")).reset_index()
    proof=aggregate_check(bars,grouped,5)
    assert proof["paired_closed_bars"]>=4 and proof["ohlc_agreement"]==1 and proof["volume_agreement"]==1
    broken=grouped.copy();broken["open"]*=1.1
    assert aggregate_check(bars,broken,5)["ohlc_agreement"]==0


def test_unknown_types_and_partial_buffers_fail_closed():
    src=fake();changed=src.replace(ROOT_TYPE.encode(),b"X"*len(ROOT_TYPE),1)
    with pytest.raises(ValueError,match="class descriptor"):Cache(changed)
    with pytest.raises(ValueError):Cache(src[:-3])
