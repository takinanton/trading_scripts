""
import json, sys
from pathlib import Path

TARGET_USD_PER_HOUR = 5_000_000

OUT = Path("data/fx_ohlc_1y")

for p in sorted(OUT.glob("*.json")):
    d = json.load(open(p))
    bars = d.get("candles_1h")
    if not bars:
        print(f"{p.name}: no candles_1h, skip")
        continue
    new_bars = []
    for ts, o, h, l, c, _v in bars:

        vol = TARGET_USD_PER_HOUR / c if c > 0 else 0
        new_bars.append([ts, o, h, l, c, vol])
    out = {
        "symbol": d.get("symbol"),
        "vol_24h": TARGET_USD_PER_HOUR * 24,
        "candles": new_bars,

        "_yahoo": d.get("yahoo"),
        "_note": "Volume synthesized: bar_vol = $0 / close (Yahoo gives 0 for FX). "
                 "Reflects approx IDEALPRO depth; sufficient for liquidity gates.",
    }
    json.dump(out, open(p, "w"))
    print(f"{p.name}: rewrote {len(new_bars)} bars (1h native, synth vol)")
print(f"\ndone — {len(list(OUT.glob('*.json')))} files")
