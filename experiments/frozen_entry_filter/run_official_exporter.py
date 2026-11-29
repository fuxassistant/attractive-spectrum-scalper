"""Run the originating exporter, with guarded credential replacement and redacted errors."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import os

from source_minutes import DEST, SRC, refresh_existing


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    script=SRC/"data/export_ctrader_ohlc.py"
    credential=SRC/"credentials.json"
    if "--collector" in sys.argv:
        credential=Path("D:/Depth/CTS 2/xau-usd parser/credentials.json")
    tag="collector" if "--collector" in sys.argv else "export"
    source_meta=json.loads((SRC/"data/xauusd_m1_full.csv.metadata.json").read_text())
    receipt=dict(source=str(script),source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                 matching_host=source_meta["host"],symbol=source_meta["symbol_resolved"],period="M1",
                 from_utc="2026-09-09",through_utc="2026-09-25",rotated=False)
    spec=importlib.util.spec_from_file_location("original_ctrader_ohlc",script)
    exporter=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=exporter
    spec.loader.exec_module(exporter)
    http_get=exporter.requests.get
    def observe_broker_code(*args,**kwargs):
        res=http_get(*args,**kwargs)
        try:
            payload=res.json()
            for name in ("errorCode","error"):
                code=payload.get(name)
                if isinstance(code,str) and code.replace("_","").isalnum() and len(code)<45:
                    receipt["broker_code"]=code
        except ValueError: pass
        receipt["http_status"]=res.status_code
        return res
    exporter.requests.get=observe_broker_code
    def load_checked(path):
        assert Path(path)==credential
        original=json.loads(credential.read_text(encoding="utf-8-sig"))
        assert str(original["accountId"])==str(source_meta["account_id"])
        assert original["env"]==source_meta["host"]=="live"
        assert exporter.TOKEN_URL=="https://openapi.ctrader.com/apps/token"
        def obtain():
            pair=exporter.refresh_access_token(str(original["clientId"]),str(original["clientSecret"]),str(original["refreshToken"]))
            return pair["accessToken"],pair["refreshToken"]
        receipt["stage"]="original HTTPS OAuth refresh"
        auth=refresh_existing(credential,original,obtain)
        receipt["rotated"]=True
        receipt["stage"]="original trendbar exporter"
        return {k:auth[k] for k in ["clientId","clientSecret","accountId","accessToken"]}
    exporter.load_credentials=load_checked
    output=DEST/"spot_xauusd_m1.csv"
    sys.argv=[str(script),"--credentials",str(credential),"--host","live","--symbol","XAUUSD",
              "--period","M1","--from-date",receipt["from_utc"],"--to-date",receipt["through_utc"],
              "--max-retries","1","--output",str(output)]
    try:
        with open(os.devnull,"w") as sink, redirect_stderr(sink),redirect_stdout(sink):
            exporter.main()
        result=json.loads(Path(str(output)+".metadata.json").read_text())
        assert result["csv_sha256"]==hashlib.sha256(output.read_bytes()).hexdigest()
        assert result["symbol_id"]==source_meta["symbol_id"] and result["account_id"]==source_meta["account_id"]
        receipt.update(ok=True,rows=result["bar_count"],sha256=result["csv_sha256"])
    except (Exception,SystemExit) as exc:
        message=str(exc).lower()
        description=next((t for t in ["invalid refresh token","invalid access token","invalid_grant",
                                      "token is expired","refresh token is expired","invalid_request",
                                      "ch_access_token_invalid","token is invalid","invalid token"] if t in message),"unclassified")
        receipt.update(ok=False,error_type=type(exc).__name__,error=description,
                       diagnostic_words=[word for word in ["expired","revoked","incorrect","not valid","invalid","missing","refresh","access token","not found","does not exist"] if word in message])
        if hasattr(exc,"response") and exc.response is not None:
            receipt["http_status"]=exc.response.status_code
            try:
                code=exc.response.json().get("errorCode")
                if code and str(code).replace("_","").isalnum() and len(str(code))<40: receipt["broker_code"]=code
            except ValueError: pass
    (DEST/("original_exporter_"+tag+".json")).write_text(json.dumps(receipt,indent=2),encoding="utf-8")
    print(json.dumps(receipt))
    return 0 if receipt["ok"] else 1


if __name__=="__main__":
    raise SystemExit(main())
