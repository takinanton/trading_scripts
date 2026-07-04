""
import json, os, time, sys
from pathlib import Path
from typing import Optional
import yfinance as yf
import pandas as pd

PAIRS = [
    "EUR.USD","USD.JPY","GBP.USD","AUD.USD","USD.CAD","USD.CHF","NZD.USD",
    "EUR.GBP","EUR.JPY","EUR.CHF","EUR.AUD","EUR.CAD","EUR.NZD",
    "GBP.JPY","GBP.CHF","GBP.AUD","GBP.CAD",
    "AUD.JPY","AUD.NZD","AUD.CAD","AUD.CHF",
    "CAD.JPY","CAD.CHF","CHF.JPY",
    "NZD.JPY","NZD.CAD","NZD.CHF",
    "EUR.SEK","EUR.NOK","USD.SEK","USD.NOK","USD.DKK",
    "USD.CNH","USD.HKD","USD.SGD","USD.ZAR","USD.MXN","USD.TRY",
]

OUT = Path("data/fx_ohlc_1y")
OUT.mkdir(parents=True, exist_ok=True)

def to_yahoo(sym: str) -> str:

    return sym.replace(".", "") + "=X"

def fetch(sym: str) -> Optional[dict]:
    yticker = to_yahoo(sym)
    try:
        df = yf.download(yticker, period="730d", interval="1h",
                         progress=False, auto_adjust=False)
        if df is None or df.empty:
            return None

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Open","High","Low","Close"])
        if df.empty:
            return None

        candles_1h = []
        for ts, row in df.iterrows():
            ts_ms = int(ts.value // 10**6)
            v = float(row.get("Volume", 0.0) or 0.0)
            candles_1h.append([ts_ms, float(row["Open"]), float(row["High"]),
                               float(row["Low"]), float(row["Close"]), v])

        df_4h = df.resample("4h").agg({"Open":"first","High":"max","Low":"min",
                                         "Close":"last","Volume":"sum"}).dropna()
        candles_4h = []
        for ts, row in df_4h.iterrows():
            ts_ms = int(ts.value // 10**6)
            v = float(row.get("Volume", 0.0) or 0.0)
            candles_4h.append([ts_ms, float(row["Open"]), float(row["High"]),
                               float(row["Low"]), float(row["Close"]), v])
        return {"symbol": sym, "yahoo": yticker,
                "candles_1h": candles_1h, "candles_4h": candles_4h}
    except Exception as e:
        return {"symbol": sym, "error": str(e)}

if __name__ == "__main__":
    res = {}
    for i, sym in enumerate(PAIRS):
        out = OUT / (sym.replace(".", "_") + ".json")
        if out.exists() and "--force" not in sys.argv:
            d = json.load(open(out))
            n1, n4 = len(d.get("candles_1h",[])), len(d.get("candles_4h",[]))
            print(f"[{i+1:2d}/38] {sym}: cached 1h={n1} 4h={n4}")
            res[sym] = (n1, n4)
            continue
        print(f"[{i+1:2d}/38] {sym} -> {to_yahoo(sym)}...", end=" ", flush=True)
        d = fetch(sym)
        if d is None:
            print("EMPTY")
            res[sym] = (0,0)
            continue
        if "error" in d:
            print(f"ERR: {d['error']}")
            res[sym] = (0,0)
            continue
        json.dump(d, open(out,"w"))
        n1, n4 = len(d["candles_1h"]), len(d["candles_4h"])
        print(f"1h={n1} 4h={n4}")
        res[sym] = (n1, n4)
        time.sleep(0.6)
    print("\n=== summary ===")
    for s,(n1,n4) in res.items():
        flag = "OK" if n1>3000 else ("THIN" if n1>500 else "MISSING")
        print(f"  {s:10s} 1h={n1:5d} 4h={n4:5d} [{flag}]")
    nonempty = sum(1 for v in res.values() if v[0] > 500)
    print(f"\ncovered (1h>500): {nonempty}/38")
