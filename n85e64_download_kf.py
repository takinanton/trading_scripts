""
from __future__ import annotations
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import ccxt

OUT_DIR  = r"C:\Users\user\Desktop\HL\data\kf_1h_full"
LOG_FILE = r"C:\Users\user\Desktop\HL\data\backtest_params_2026-05-08\logs\kf_download.log"
SUFFIX   = "_USD_USD.json"
TF       = "1h"
TF_MS    = 3600 * 1000
YEARS    = 4
SINCE_MS = int((time.time() - YEARS * 365 * 86400) * 1000)
LIMIT    = 5000
WORKERS  = 6

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
log_fh = open(LOG_FILE, "a", encoding="utf-8")

def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    log_fh.write(line + "\n"); log_fh.flush()

def file_for(coin: str) -> str:

    return os.path.join(OUT_DIR, f"{coin}{SUFFIX}")

def list_missing(exchange) -> list[tuple[str, str]]:
    exchange.load_markets()
    out = []
    for sym, m in sorted(exchange.markets.items()):
        if not (m.get("swap") and m.get("linear")):
            continue
        coin = sym.split("/")[0].upper()
        if os.path.exists(file_for(coin)):
            continue
        out.append((coin, sym))
    return out

def _find_seed_since(ex, sym: str) -> int | None:
    ""
    now_ms = int(time.time() * 1000)
    for years_back in (4, 3, 2, 1, 0.5, 0.25, 0.083, 0.02):
        since = now_ms - int(years_back * 365 * 86400 * 1000)
        try:
            probe = ex.fetch_ohlcv(sym, timeframe=TF, since=since, limit=10)
        except Exception:
            time.sleep(0.4); continue
        if probe:
            return since
        time.sleep(0.2)
    return None

def fetch_one(coin_sym: tuple[str, str]) -> tuple[str, int, str]:
    coin, sym = coin_sym
    ex = ccxt.krakenfutures({"enableRateLimit": True})
    all_candles: list[list[float]] = []
    seed = _find_seed_since(ex, sym)
    if seed is None:
        return coin, 0, "no_data (no listing window matched)"
    since = seed
    last_ts = -1
    pages = 0
    try:
        while True:
            batch = ex.fetch_ohlcv(sym, timeframe=TF, since=since, limit=LIMIT)
            if not batch:
                break

            batch = [c for c in batch if c[0] > last_ts]
            if not batch:
                break
            all_candles.extend(batch)
            last_ts = batch[-1][0]
            pages += 1
            since = last_ts + TF_MS
            if since >= int(time.time() * 1000):
                break
            time.sleep(0.3)
        if not all_candles:
            return coin, 0, "no_data"
        out = {
            "symbol": sym,
            "vol_24h": 0.0,
            "candles": all_candles,
        }
        path = file_for(coin)
        with open(path, "w") as f:
            json.dump(out, f)
        return coin, len(all_candles), f"OK pages={pages}"
    except Exception as e:
        return coin, 0, f"ERR {type(e).__name__}: {e}"

def main():
    ex = ccxt.krakenfutures({"enableRateLimit": True})
    missing = list_missing(ex)
    log(f"Universe missing: {len(missing)} coins")
    if "--dry" in sys.argv:
        for c, s in missing[:20]:
            print(f"  - {c}  ({s})")
        log("dry run, exit")
        return

    t0 = time.time()
    done = 0
    ok = 0
    skipped = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {pool.submit(fetch_one, cs): cs for cs in missing}
        for fut in as_completed(futs):
            coin, n, status = fut.result()
            done += 1
            if n > 0:
                ok += 1
                if done % 10 == 0 or done == len(missing):
                    elapsed = time.time() - t0
                    rate = done / max(elapsed, 1)
                    eta = (len(missing) - done) / max(rate, 1e-6)
                    log(f"  {done}/{len(missing)}  ok={ok}  last={coin} n={n} {status}  "
                        f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")
            else:
                skipped.append((coin, status))
    log(f"Done. {ok}/{len(missing)} succeeded in {time.time()-t0:.0f}s")
    if skipped:
        log(f"Skipped/failed: {len(skipped)}")
        for c, st in skipped[:30]:
            log(f"  - {c}: {st}")

if __name__ == "__main__":
    main()
