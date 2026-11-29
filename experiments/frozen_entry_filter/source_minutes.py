"""Request only XAUUSD M1 trendbars from the account that produced the existing CSV."""
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import ssl
import struct
import time
import tempfile

from ctrader_open_api import EndPoints, Protobuf
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import ProtoMessage, ProtoHeartbeatEvent
from ctrader_open_api.messages.OpenApiMessages_pb2 import (
    ProtoOAApplicationAuthReq, ProtoOAApplicationAuthRes, ProtoOAAccountAuthReq, ProtoOAAccountAuthRes,
    ProtoOASymbolsListReq, ProtoOASymbolsListRes, ProtoOAGetTrendbarsReq, ProtoOAGetTrendbarsRes,
    ProtoOARefreshTokenReq, ProtoOARefreshTokenRes,
)
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import ProtoOATrendbarPeriod

SRC=Path("D:/Depth/m5")
DEST=Path(__file__).resolve().parents[2]/"research_results/frozen_entry_filter/coverage"
STAMP=lambda d:int(datetime.fromisoformat(d).replace(tzinfo=timezone.utc).timestamp()*1000)


def refresh_existing(path, original, request_new_pair):
    """Refuse concurrent writers; atomically replace just two rotated values, preserving the original ACL."""
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    open_file=kernel.CreateFileW
    open_file.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    open_file.restype=wintypes.HANDLE
    close_file=kernel.CloseHandle
    close_file.argtypes=[wintypes.HANDLE]
    replace=kernel.ReplaceFileW
    replace.argtypes=[wintypes.LPCWSTR,wintypes.LPCWSTR,wintypes.LPCWSTR,wintypes.DWORD,wintypes.LPVOID,wintypes.LPVOID]
    replace.restype=wintypes.BOOL
    handle=open_file(str(path),0x80000000,1|4,None,3,0,None)
    if handle==ctypes.c_void_p(-1).value: raise OSError("auth source in use")
    try:
        # Windows sharing rules allow readers and atomic replacement, and disallow writers.
        if json.loads(path.read_text(encoding="utf-8-sig"))!=original: raise RuntimeError("auth source changed before update")
        new_access,new_refresh=request_new_pair()
        if not new_access or not new_refresh: raise RuntimeError("incomplete OAuth response")
        updated=dict(original,accessToken=new_access,refreshToken=new_refresh)
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,prefix=".ctrader-rotation-",delete=False) as temp:
            json.dump(updated,temp,ensure_ascii=True,indent=2)
            temp.flush()
            os.fsync(temp.fileno())
        if json.loads(path.read_text(encoding="utf-8-sig"))!=original: raise RuntimeError("auth source changed during update")
        if not replace(str(path),temp.name,None,0,None,None): raise ctypes.WinError(ctypes.get_last_error())
        return updated
    finally:
        close_file(handle)


def exchange(conn, message, expected):
    wire=ProtoMessage(payload=message.SerializeToString(),payloadType=message.payloadType,clientMsgId="frozen-xau-minutes").SerializeToString()
    conn.sendall(struct.pack(">I",len(wire))+wire)
    def exact(n):
        data=bytearray()
        while len(data)<n:
            b=conn.recv(n-len(data))
            if not b: raise ConnectionError("remote EOF")
            data.extend(b)
        return bytes(data)
    while True:
        n=struct.unpack(">I",exact(4))[0]
        if n>15_000_000: raise ValueError("oversized market data response")
        msg=ProtoMessage.FromString(exact(n))
        if msg.payloadType==ProtoHeartbeatEvent().payloadType: continue
        res=Protobuf.extract(msg)
        if msg.payloadType!=expected().payloadType:
            code=str(getattr(res,"errorCode","unexpected response"))
            raise RuntimeError("broker error "+code[:70])
        return res


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--existing-session",choices=["export","collector","historical_app"],default="export")
    parser.add_argument("--refresh",action="store_true")
    args=parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    meta=json.loads((SRC/"data/xauusd_m1_full.csv.metadata.json").read_text(encoding="utf-8-sig"))
    auth_path={"export":SRC/"credentials.json","collector":Path("D:/Depth/CTS 2/xau-usd parser/credentials.json"),
               "historical_app":Path("D:/TFT Algorithm/may_app_project/config/credentials.json")}[args.existing_session]
    auth=json.loads(auth_path.read_text(encoding="utf-8-sig"))
    assert str(auth["accountId"])==str(meta["account_id"]) and meta["host"]=="live"
    assert meta["symbol_resolved"]=="XAUUSD" and meta["symbol_id"]==41
    host=EndPoints.PROTOBUF_LIVE_HOST
    stage="TLS connection"
    receipt=dict(official_host=host,matching_account=True,symbol="XAUUSD",symbol_id=41,period="M1",
                 from_utc="2026-09-09",until_exclusive_utc="2026-09-26",token_refresh=False)
    path=DEST/("fetch_receipt.json" if args.existing_session=="export" else "fetch_"+args.existing_session+"_receipt.json")
    if args.refresh:
        path=DEST/("fetch_refresh_"+args.existing_session+"_receipt.json")
    try:
        with socket.create_connection((host,EndPoints.PROTOBUF_PORT),timeout=12) as sock, ssl.create_default_context().wrap_socket(sock,server_hostname=host) as conn:
            conn.settimeout(20)
            stage="application auth"
            exchange(conn,ProtoOAApplicationAuthReq(clientId=auth["clientId"],clientSecret=auth["clientSecret"]),ProtoOAApplicationAuthRes)
            if args.refresh:
                stage="official OAuth refresh"
                receipt["token_refresh_attempted"]=True
                def request_new_pair():
                    response=exchange(conn,ProtoOARefreshTokenReq(refreshToken=auth["refreshToken"]),ProtoOARefreshTokenRes)
                    return response.accessToken,response.refreshToken
                auth=refresh_existing(auth_path,auth,request_new_pair)
                receipt["token_refresh"]=True
            stage="account auth"
            account=int(auth["accountId"])
            exchange(conn,ProtoOAAccountAuthReq(ctidTraderAccountId=account,accessToken=auth["accessToken"]),ProtoOAAccountAuthRes)
            stage="matching symbol"
            instruments=exchange(conn,ProtoOASymbolsListReq(ctidTraderAccountId=account),ProtoOASymbolsListRes).symbol
            assert any(x.symbolName=="XAUUSD" and x.symbolId==41 for x in instruments)
            stage="trendbar request"
            bars={}
            for day in range(9,26):
                lo=STAMP(f"2026-09-{day:02d}")
                hi=lo+86_400_000
                trend=exchange(conn,ProtoOAGetTrendbarsReq(ctidTraderAccountId=account,symbolId=41,
                    period=ProtoOATrendbarPeriod.M1,fromTimestamp=lo,toTimestamp=hi-1,count=2000),ProtoOAGetTrendbarsRes)
                for b in trend.trendbar:
                    minute=b.utcTimestampInMinutes*60_000
                    if lo<=minute<hi:
                        vals=[b.low+b.deltaOpen,b.low+b.deltaHigh,b.low,b.low+b.deltaClose,b.volume]
                        if minute in bars: assert bars[minute]==vals
                        bars[minute]=vals
                time.sleep(.4)
        with (DEST/"spot_native_bars.csv").open("w",encoding="utf-8",newline="") as f:
            writer=csv.writer(f);writer.writerow(["timestamp_ms","open_wire","high_wire","low_wire","close_wire","tick_volume"])
            for minute,vals in sorted(bars.items()): writer.writerow([minute,*vals])
        receipt.update(ok=True,rows=len(bars),sha256=hashlib.sha256((DEST/"spot_native_bars.csv").read_bytes()).hexdigest())
    except Exception as exc:
        # Do not log arbitrary responses or credential-bearing objects.
        detail=str(exc) if type(exc) is RuntimeError and str(exc).startswith("broker error ") else type(exc).__name__
        receipt.update(ok=False,stage=stage,detail=detail)
    path.write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps(receipt))
    return 0 if receipt["ok"] else 1


if __name__=="__main__":
    raise SystemExit(main())
