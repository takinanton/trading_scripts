""
from __future__ import annotations
import json
import os
import sys
import time
from itertools import product
from multiprocessing import Pool, set_start_method
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from realistic_strategy_test import scan_coin_lsr, aggregate_and_render

DATASETS = [
    ("KF", "<REMOVED>"),
    ("Binance-majors", "<REMOVED>"),
    ("Binance-alts", "<REMOVED>"),
    ("Binance-15m", "<REMOVED>"),
]

SL_BUFFERS = [0.2, 0.5, 1.0, 1.5, 2.0, 3.0]
WICK_MULTS = [0.3, 0.5, 1.0, 1.5]
LOOKBACKS = [20, 50]
TFS = ["1h", "4h", "15m"]

def run_config(strategy: str, tf: str, data_dir: str, lsr_kwargs: dict,
               workers: int = 14) -> dict:
    ""
    import numpy as np
    files = sorted([str(p) for p in Path(data_dir).glob("*.json")
                    if p.stat().st_size > 1000])
    inputs = [(p, tf, lsr_kwargs) for p in files]
    all_trades = []
    with Pool(workers) as pool:
        for coin, recs in pool.imap_unordered(scan_coin_lsr, inputs):
            if recs and "error" in recs[0]:
                continue
            all_trades.extend(recs)
    valid = [t for t in all_trades if "R_close" in t]
    if not valid:
        return {"n": 0}
    R_c = np.array([t["R_close"] for t in valid])
    R_w = np.array([t["R_wick"] for t in valid])
    return {
        "n": len(valid),
        "close_avgR": float(R_c.mean()),
        "wick_avgR": float(R_w.mean()),
        "close_sumR": float(R_c.sum()),
        "wick_sumR": float(R_w.sum()),
        "close_winp": float((R_c > 0).mean() * 100),
        "wick_winp": float((R_w > 0).mean() * 100),
    }

def main() -> int:
    workers = max(1, os.cpu_count() - 1)
    rows = []
    configs = list(product(LOOKBACKS, WICK_MULTS, SL_BUFFERS))
    pairs = list(product(TFS, DATASETS))

    total = len(configs) * len(pairs)
    print(f"sweep: {len(configs)} LSR configs × {len(pairs)} TF/dataset pairs = {total} runs",
          flush=True)
    t0 = time.time()
    i = 0
    for lookback, wick_mult, sl_buf in configs:
        for tf, (ds_name, ds_path) in pairs:

            if "15m" in ds_path and tf != "15m":
                continue
            if tf == "15m" and "15m" not in ds_path:
                continue
            i += 1
            cfg = {
                "lookback": lookback,
                "wick_atr_mult": wick_mult,
                "sl_buffer_atr": sl_buf,
            }
            t_start = time.time()
            res = run_config("lsr", tf, ds_path, cfg, workers=workers)
            elapsed = time.time() - t_start
            row = {
                "lookback": lookback,
                "wick_mult": wick_mult,
                "sl_buf": sl_buf,
                "tf": tf,
                "dataset": ds_name,
                **res,
            }
            rows.append(row)
            print(f"  [{i}/{total}] lb={lookback} wm={wick_mult} sl={sl_buf} "
                  f"tf={tf} ds={ds_name}: n={res.get('n',0)} "
                  f"wick_avgR={res.get('wick_avgR',float('nan')):+.3f} "
                  f"close_avgR={res.get('close_avgR',float('nan')):+.3f} "
                  f"({elapsed:.0f}s, cum {time.time()-t0:.0f}s)",
                  flush=True)

    sorted_rows = sorted([r for r in rows if r.get("n", 0) >= 100],
                         key=lambda r: -r["wick_avgR"])

    out = []
    out.append("# LSR parameter sweep — wick-aware exit\n")
    out.append("Ranked by `wick_avgR` (live reality). Min n=100 filter.\n")
    out.append("| rank | lookback | wick_mult | sl_buf | TF | dataset | n | **wick avgR** | close avgR | Δ | wick ΣR | wick win% |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rank, r in enumerate(sorted_rows, 1):
        out.append(
            f"| {rank} | {r['lookback']} | {r['wick_mult']} | {r['sl_buf']} | "
            f"{r['tf']} | {r['dataset']} | {r['n']} | **{r['wick_avgR']:+.3f}** | "
            f"{r['close_avgR']:+.3f} | {r['close_avgR']-r['wick_avgR']:+.3f} | "
            f"{r['wick_sumR']:+.0f} | {r['wick_winp']:.1f}% |"
        )
    md = "\n".join(out)
    out_path = "/app"
    Path(out_path).write_text(md)
    json_path = "/app/sweep_lsr_wick.json"
    Path(json_path).write_text(json.dumps(rows, default=str))
    print(f"\nmd  → {out_path}")
    print(f"json → {json_path}")
    print("\n--- TOP 20 ---")
    print("\n".join(out[3:23]))
    return 0

if __name__ == "__main__":
    try:
        set_start_method("fork", force=True)
    except RuntimeError:
        pass
    sys.exit(main())
