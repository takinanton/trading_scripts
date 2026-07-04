""
from __future__ import annotations
import os, json, time, urllib.request, urllib.error

OUT_DIR = "<REMOVED>"
os.makedirs(OUT_DIR, exist_ok=True)

MISSING_COINS = [
    "APT","CRV","DOT","FARTCOIN","FIL","GALA","HYPE","INJ","PYTH","RIVER",
    "SAGA","SHIB","STRK","TIA","TON","TRUMP","UNI","WIF","WLD","XAUT","XLM","XMR",
]

MIN_DEPTH_CUTOFF_MS = int(time.mktime(time.strptime("2023-05-15", "%Y-%m-%d")) * 1000)

API_BASE = "https://fapi.binance.com/fapi/v1/klines"
NOW_MS = int(time.time() * 1000)

START_MS = int(time.mktime(time.strptime("2017-01-01", "%Y-%m-%d")) * 1000)

def fetch_klines(symbol: str, max_retries: int = 3) -> list:
    ""
    out = []
    cur = START_MS
    retries = 0
    while cur < NOW_MS:
        url = f"{API_BASE}?symbol={symbol}USDT&interval=15m&startTime={cur}&endTime={NOW_MS}&limit=1500"
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                data = json.loads(r.read())
            retries = 0
        except urllib.error.HTTPError as e:
            if e.code == 400:
                return []
            print(f"    HTTPError {e.code}: {e.reason}")
            retries += 1
            if retries >= max_retries:
                print(f"    GAVE_UP after {max_retries} retries")
                return out
            time.sleep(2)
            continue
        except Exception as e:
            print(f"    err: {e}")
            retries += 1
            if retries >= max_retries:
                print(f"    GAVE_UP after {max_retries} retries")
                return out
            time.sleep(2)
            continue
        if not data:
            break
        out.extend(data)
        last_open_time = data[-1][0]
        if last_open_time <= cur:
            break
        cur = last_open_time + 15 * 60 * 1000
        if len(data) < 1500:
            break
        time.sleep(0.05)
    return out

def main():
    skipped_existing = []
    too_young = []
    too_recent = []
    ok = []
    not_listed = []

    for i, coin in enumerate(MISSING_COINS, 1):
        out_path = os.path.join(OUT_DIR, f"{coin}.json")
        if os.path.exists(out_path):
            skipped_existing.append(coin)
            print(f"[{i:>2}/{len(MISSING_COINS)}] {coin}: skip (already saved)")
            continue

        print(f"[{i:>2}/{len(MISSING_COINS)}] {coin}USDT: fetching...")
        raw = fetch_klines(coin)
        if not raw:
            not_listed.append(coin)
            print(f"    NOT_LISTED on Binance USDM")
            continue

        first_ts = raw[0][0]
        last_ts = raw[-1][0]
        first_dt = time.strftime("%Y-%m-%d", time.gmtime(first_ts / 1000))
        last_dt = time.strftime("%Y-%m-%d", time.gmtime(last_ts / 1000))
        depth_y = (last_ts - first_ts) / (365.25 * 24 * 3600 * 1000)

        if first_ts > MIN_DEPTH_CUTOFF_MS:
            too_young.append((coin, first_dt, depth_y))
            print(f"    TOO_YOUNG: {first_dt} ({depth_y:.1f}y) < 3y cutoff")
            continue

        candles = [[k[0], float(k[1]), float(k[2]), float(k[3]), float(k[4]), float(k[5])] for k in raw]
        out_data = {"symbol": coin, "candles": candles, "n": len(candles), "first": first_dt, "last": last_dt}
        with open(out_path, "w") as fh:
            json.dump(out_data, fh)
        ok.append((coin, first_dt, depth_y, len(candles)))
        print(f"    OK: {len(candles)} bars, {first_dt} → {last_dt} ({depth_y:.1f}y)")

    print()
    print("=== SUMMARY ===")
    print(f"Saved (≥3y depth): {len(ok)}")
    for c, fd, dy, n in ok:
        print(f"  {c}: {fd} ({dy:.1f}y, {n} bars)")
    print(f"Skipped (<3y young): {len(too_young)}")
    for c, fd, dy in too_young:
        print(f"  {c}: {fd} ({dy:.1f}y)")
    print(f"Not on Binance USDM: {len(not_listed)} — {not_listed}")
    print(f"Already saved: {len(skipped_existing)}")

if __name__ == "__main__":
    main()
