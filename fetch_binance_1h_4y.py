""
from __future__ import annotations
import os, json, time, urllib.request, urllib.error

OUT_DIR = "<REMOVED>"
os.makedirs(OUT_DIR, exist_ok=True)

EXTRA_COINS = [
    "ADA","BNB","LINK","LTC","BCH","DOT","UNI","AVAX","MATIC","ALGO",
    "ATOM","FIL","ETC","XLM","TRX","NEAR","EOS","HBAR","ICP","AXS",
    "SAND","MANA","SUSHI","CRV","COMP","YFI","MKR","ENJ","SNX","CHZ",
    "GRT","FTM","ZIL","NEO","WAVES","DASH","XMR","ICX","KSM","RUNE",
]

API_BASE = "https://fapi.binance.com/fapi/v1/klines"
NOW_MS = int(time.time() * 1000)
START_MS_4Y = NOW_MS - 4 * 365 * 24 * 3600 * 1000

def fetch_klines(symbol: str, start_ms: int, end_ms: int) -> list:
    ""
    out = []
    cur = start_ms
    while cur < end_ms:
        url = f"{API_BASE}?symbol={symbol}USDT&interval=1h&startTime={cur}&endTime={end_ms}&limit=1500"
        try:
            with urllib.request.urlopen(url, timeout=15) as r:
                data = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return []
            print(f"    HTTPError {e.code}: {e.reason}")
            break
        except Exception as e:
            print(f"    err: {e}")
            break
        if not data: break
        out.extend(data)
        last_close_time = data[-1][6]
        cur = last_close_time + 1
        if len(data) < 1500: break
        time.sleep(0.05)
    return out

def klines_to_candles(raw: list) -> list:

    return [[k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])] for k in raw]

def fetch_24h_vol(symbol: str) -> float:
    try:
        url = f"https://fapi.binance.com/fapi/v1/ticker/24hr?symbol={symbol}USDT"
        with urllib.request.urlopen(url, timeout=10) as r:
            d = json.loads(r.read())
        return float(d.get("quoteVolume", 0))
    except: return 0.0

def main():

    existing = set()
    for f in os.listdir("<REMOVED>"):
        if f.endswith(".json"):
            existing.add(f[:-5])
    print(f"Existing in binance_1h_long: {sorted(existing)}")
    todo = [c for c in EXTRA_COINS if c not in existing]
    print(f"To fetch: {len(todo)} coins")

    for i, coin in enumerate(todo, 1):
        out_path = os.path.join(OUT_DIR, f"{coin}.json")
        if os.path.exists(out_path):
            print(f"[{i}/{len(todo)}] {coin}: skip (already saved)")
            continue
        print(f"[{i}/{len(todo)}] {coin}: fetching...", flush=True)
        t0 = time.time()
        raw = fetch_klines(coin, START_MS_4Y, NOW_MS)
        if len(raw) < 1000:
            print(f"  too few bars ({len(raw)}), skip")
            continue
        candles = klines_to_candles(raw)

        candles = [c for c in candles if c[0] >= START_MS_4Y]
        vol = fetch_24h_vol(coin)
        first_yr = (NOW_MS - candles[0][0]) / 1000 / (365 * 86400)
        with open(out_path, "w") as f:
            json.dump({"symbol": coin, "vol_24h": vol, "candles": candles}, f)
        print(f"  saved {len(candles)} bars ({first_yr:.1f}y), vol_24h=${vol:,.0f} [{time.time()-t0:.1f}s]")

    print("\nDone.")

if __name__ == "__main__":
    main()
