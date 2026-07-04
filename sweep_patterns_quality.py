""
from __future__ import annotations
import argparse
import glob
import json
import os
import sys
import time
from itertools import product
from multiprocessing import Pool, set_start_method
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from _honest_backtest import (
    Signal, load_ohlc, aggregate_tf, apply_costs, simulate_portfolio,
    top_vol_basket_benchmark, _ts_ms, btc_macro_at,
)
from sweep_patterns_honest import _process_filtered_signals

HIGHER_TREND_FILTERS = ["any", "aligned"]
MIN_RRS = [1.0, 1.5, 2.0]
STRUCT_BUFFERS = [0.001, 0.003]

BTC_MACRO_FILTERS = ["off", "simple", "two_layer"]

def filter_signals(signals: list[dict], min_rr: float,
                   higher_filter: str, btc_macro: str) -> list[dict]:
    ""
    import pandas as pd
    out = []
    for s in signals:
        if s.get("_error") or s.get("_err"):
            continue
        if s.get("rr") is not None and s["rr"] < min_rr:
            continue
        ht = s.get("higher_trend")
        if higher_filter == "aligned":
            if s["direction"] == "long" and ht != "up":
                continue
            if s["direction"] == "short" and ht != "down":
                continue

        if btc_macro != "off":

            ts_ms = s.get("detected_ts_ms")
            if ts_ms is None and s.get("ts"):
                try:
                    ts_ms = int(pd.Timestamp(s["ts"]).timestamp() * 1000)
                except Exception:
                    ts_ms = None
            if ts_ms is None:
                continue
            macro = btc_macro_at(int(ts_ms), mode=btc_macro)
            if s["direction"] == "long" and macro != "up":
                continue
            if s["direction"] == "short" and macro != "down":
                continue
        out.append(s)
    return out

def run_config(cache_data, ds_path, exchange, min_rr, higher_filter,
               btc_macro, struct_buffer, workers) -> dict:
    filt = filter_signals(cache_data["signals"], min_rr, higher_filter, btc_macro)
    if not filt:
        return {"n_signals": 0}
    by_coin: dict[str, list] = {}
    for s in filt:
        by_coin.setdefault(s["coin"], []).append(s)
    tf = cache_data["tf"]
    inputs = []
    for coin, sigs in by_coin.items():
        coin_path = str(Path(ds_path) / f"{coin}.json")
        if not Path(coin_path).exists():
            continue
        inputs.append((coin_path, tf, sigs, struct_buffer))
    all_trades = []
    with Pool(workers) as pool:
        for trades in pool.imap_unordered(_process_filtered_signals, inputs):
            if trades and "_err" in trades[0]:
                continue
            all_trades.extend(trades)
    if not all_trades:
        return {"n_signals": 0}
    ts_min = min(t["detected_ts_ms"] for t in all_trades)
    ts_max = max(t["exit_ts_ms"] for t in all_trades)
    port = simulate_portfolio(all_trades, exchange=exchange,
                              initial_equity=50000.0, risk_per_trade=0.01,
                              mm_cap_pct=0.50)
    mirror = top_vol_basket_benchmark(ts_min, ts_max, initial_eq=50000.0)
    import numpy as np
    R_net_arr = np.array([t["R_net"] for t in all_trades])
    return {
        "n_signals": len(all_trades),
        "accepted": port["accepted"],
        "rejected_by_mm": port["rejected_by_mm"],
        "avgR_net": float(R_net_arr.mean()),
        "win_pct_net": float((R_net_arr > 0).mean() * 100),
        "final_equity": port["final_equity"],
        "max_dd_pct": port["max_dd_pct"],
        "avg_mm_pct": port.get("avg_mm_pct", 0.0),
        "peak_mm_pct": port.get("peak_mm_pct", 0.0),
        "mirror_return_pct": mirror["return_pct"],
        "strategy_return_pct": (port["final_equity"] / 50000.0 - 1) * 100,
        "vs_mirror_pct": ((port["final_equity"] - mirror["final_equity"]) / mirror["final_equity"] * 100)
                          if mirror["final_equity"] else None,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-glob", required=True,
                    help="Glob pattern for quality caches, e.g. '/app*.json'")
    ap.add_argument("--ds-path", required=True)
    ap.add_argument("--exchange", required=True)
    ap.add_argument("--out", default="/app")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    workers = args.workers or max(1, os.cpu_count() - 1)
    caches = sorted(glob.glob(args.cache_glob))
    if not caches:
        raise SystemExit(f"No caches matched: {args.cache_glob}")
    print(f"caches: {caches}")
    rows = []
    t0 = time.time()
    for ci, cache_path in enumerate(caches):
        cache_tag = Path(cache_path).stem.split("_")[-1]
        cd = json.loads(Path(cache_path).read_text())
        print(f"\n## cache {ci+1}/{len(caches)}: {cache_tag} | n_signals={cd['n_signals']}")
        configs = list(product(MIN_RRS, HIGHER_TREND_FILTERS,
                                 BTC_MACRO_FILTERS, STRUCT_BUFFERS))
        for i, (min_rr, hf, bm, sb) in enumerate(configs, 1):
            ts0 = time.time()
            res = run_config(cd, args.ds_path, args.exchange, min_rr, hf, bm,
                             sb, workers)
            elapsed = time.time() - ts0
            row = {
                "quality": cache_tag, "min_rr": min_rr,
                "higher_filter": hf, "btc_macro": bm,
                "struct_buf": sb, **res,
            }
            rows.append(row)
            vs = res.get("vs_mirror_pct")
            vs_str = f"{vs:+.0f}%" if vs is not None else "n/a"
            print(f"  [{ci+1}.{i:02d}/{len(configs):02d}] q={cache_tag} rr={min_rr} "
                  f"ht={hf:<7} btc={bm:<9} sb={sb}: "
                  f"acc={res.get('accepted',0)} avgR={res.get('avgR_net',float('nan')):+.3f} "
                  f"strat={res.get('strategy_return_pct',float('nan')):+.0f}% "
                  f"mir={res.get('mirror_return_pct',float('nan')):+.0f}% "
                  f"vs_mir={vs_str} mm={res.get('avg_mm_pct',0):.1f}% "
                  f"dd={res.get('max_dd_pct',0):.0f}% ({elapsed:.0f}s)", flush=True)

    out_json = args.out.replace(".md", ".json")
    Path(out_json).write_text(json.dumps(rows, default=str))
    valid = [r for r in rows if r.get("accepted", 0) >= 30 and r.get("vs_mirror_pct") is not None]
    valid.sort(key=lambda r: -r["vs_mirror_pct"])
    md = ["# Patterns QUALITY sweep — vs top-vol basket\n"]
    md.append("Sweeping QUALITY params: swing_atr_mult (pre-baked), min_rr, higher_trend alignment, struct_buffer\n")
    md.append("All patterns + both directions enabled — quality filter is the discriminator.\n")
    md.append("| rank | quality | min_rr | trend | btc | sb | accepted | avgR_net | win% | strat% | basket% | **vs Mirror** | avgMM | maxDD |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rank, r in enumerate(valid[:30], 1):
        md.append(
            f"| {rank} | {r['quality']} | {r['min_rr']} | {r['higher_filter']} | "
            f"{r.get('btc_macro','off')} | {r['struct_buf']} | "
            f"{r['accepted']} | {r['avgR_net']:+.3f} | {r['win_pct_net']:.1f}% | "
            f"{r['strategy_return_pct']:+.0f}% | {r['mirror_return_pct']:+.0f}% | "
            f"**{r['vs_mirror_pct']:+.0f}%** | {r.get('avg_mm_pct',0):.1f}% | "
            f"{r['max_dd_pct']:.1f}% |"
        )
    Path(args.out).write_text("\n".join(md))
    print(f"\n--- TOP 10 ---")
    print("\n".join(md[5:15]))
    print(f"\nmd → {args.out}")

if __name__ == "__main__":
    try:
        set_start_method("fork", force=True)
    except RuntimeError:
        pass
    main()
