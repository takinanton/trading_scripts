""
from __future__ import annotations
import argparse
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
    top_vol_basket_benchmark, _ts_ms,
)

def _process_filtered_signals(args):
    ""
    coin_path, tf, sig_list, struct_buffer = args
    try:
        from _honest_backtest import (
            load_ohlc, aggregate_tf, simulate_signal_exit_wick, apply_costs,
            _ts_ms, _ensure_bot_imports,
        )
        _ensure_bot_imports()
        from bot.swings import find_swings
        df = load_ohlc(coin_path)
        if df is None or len(df) < 100:
            return []

        gaps_min = (df["time"].diff().dt.total_seconds() / 60).dropna()
        native_min = float(gaps_min.median()) if not gaps_min.empty else 60
        target_min = {"15m": 15, "1h": 60, "4h": 240}[tf]
        if abs(native_min - target_min) > 1:
            if native_min < target_min:
                df = aggregate_tf(df, tf)
                df["ts_ms"] = _ts_ms(df["time"])
            else:
                return []
        if "ts_ms" not in df.columns:
            df["ts_ms"] = _ts_ms(df["time"])
        swings = find_swings(df, k=3, min_atr_mult=1.0)
        out = []
        for s in sig_list:
            sig = Signal(
                coin=s["coin"], pattern=s["pattern"], direction=s["direction"],
                entry_idx=int(s["entry_idx"]), entry=float(s["entry"]),
                stop_loss=float(s["stop_loss"]),
                rr=float(s["rr"]) if s.get("rr") else None,
                detected_ts_ms=int(df["ts_ms"].iloc[int(s["entry_idx"])]),
            )
            exit_idx, exit_px, R_gross = simulate_signal_exit_wick(
                sig, df, swings_cache=swings, buffer_pct=struct_buffer,
            )
            R_net = apply_costs(R_gross, entry=sig.entry,
                                stop_loss=sig.stop_loss, exchange="kf")
            exit_ts_ms = int(df["ts_ms"].iloc[exit_idx])
            out.append({
                "coin": sig.coin, "pattern": sig.pattern,
                "direction": sig.direction,
                "entry": sig.entry, "stop_loss": sig.stop_loss,
                "entry_idx": sig.entry_idx, "exit_idx": int(exit_idx),
                "detected_ts_ms": sig.detected_ts_ms,
                "exit_ts_ms": exit_ts_ms,
                "R_gross": float(R_gross), "R_net": float(R_net),
            })
        return out
    except Exception as e:
        return [{"_err": str(e)[:200]}]

def import_signal_module():
    ""
    from _honest_backtest import Signal
    return Signal

def run_filter_combo(cache_data, ds_path: str, exchange: str,
                     min_rr: float, direction_filter: str,
                     pattern_set: tuple, struct_buffer: float,
                     workers: int) -> dict:
    ""
    signals = cache_data["signals"]

    filt = []
    for s in signals:
        if s.get("_error"):
            continue

        if s.get("rr") and s["rr"] < min_rr:
            continue

        if direction_filter == "long" and s["direction"] != "long":
            continue
        if direction_filter == "short" and s["direction"] != "short":
            continue

        if pattern_set != ("*",) and s["pattern"] not in pattern_set:
            continue
        filt.append(s)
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
        "mirror_n_coins": mirror["n_coins"],
        "strategy_return_pct": (port["final_equity"] / 50000.0 - 1) * 100,
        "vs_mirror_pct": ((port["final_equity"] - mirror["final_equity"]) / mirror["final_equity"] * 100)
                          if mirror["final_equity"] else None,
    }

PATTERN_SETS = [
    ("*",),
    ("flag_long", "flag_short"),
    ("triangle_long", "triangle_short"),
    ("123_long", "123_short"),
    ("flag_long", "triangle_long", "123_long"),
    ("flag_short", "triangle_short", "123_short"),
    ("flag_long", "flag_short", "triangle_long", "triangle_short"),
]

MIN_RRS = [1.0, 1.5, 2.0, 3.0]
DIRECTIONS = ["both", "long", "short"]
STRUCT_BUFFERS = [0.001, 0.003, 0.005]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ds-path", required=True)
    ap.add_argument("--exchange", required=True)
    ap.add_argument("--out", default="/app")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    workers = args.workers or max(1, os.cpu_count() - 1)
    cache_data = json.loads(Path(args.cache).read_text())
    print(f"loaded {cache_data['n_signals']} signals from {args.cache}")
    print(f"tf={cache_data['tf']} ds={args.ds_path} exchange={args.exchange}")

    configs = []
    for pat_set in PATTERN_SETS:
        for min_rr in MIN_RRS:
            for direction in DIRECTIONS:
                for sb in STRUCT_BUFFERS:
                    configs.append((pat_set, min_rr, direction, sb))

    rows = []
    t0 = time.time()
    print(f"sweeping {len(configs)} filter combos")
    for i, (pat_set, min_rr, direction, sb) in enumerate(configs, 1):
        ts0 = time.time()
        res = run_filter_combo(cache_data, args.ds_path, args.exchange,
                                min_rr, direction, pat_set, sb, workers)
        elapsed = time.time() - ts0
        pat_name = "all" if pat_set == ("*",) else "+".join(pat_set)[:30]
        row = {
            "pattern_set": pat_name, "min_rr": min_rr,
            "direction": direction, "struct_buf": sb, **res,
        }
        rows.append(row)
        vs_mir = res.get("vs_mirror_pct")
        vs_str = f"{vs_mir:+.0f}%" if vs_mir is not None else "n/a"
        print(f"  [{i}/{len(configs)}] pats={pat_name[:20]:<20} rr={min_rr} dir={direction:<5} sb={sb}: "
              f"n={res.get('accepted',0)} avgR={res.get('avgR_net',float('nan')):+.3f} "
              f"strat={res.get('strategy_return_pct',float('nan')):+.0f}% "
              f"mir={res.get('mirror_return_pct',float('nan')):+.0f}% "
              f"vs_mir={vs_str} ({elapsed:.0f}s, cum {time.time()-t0:.0f}s)",
              flush=True)

    out_json = args.out.replace(".md", ".json")
    Path(out_json).write_text(json.dumps(rows, default=str))
    valid = [r for r in rows if r.get("accepted", 0) >= 30 and r.get("vs_mirror_pct") is not None]
    valid.sort(key=lambda r: -r["vs_mirror_pct"])

    md = ["# Patterns honest sweep — vs top-vol basket\n"]
    md.append(f"Cache: {args.cache} | exchange: {args.exchange}\n")
    md.append("| rank | patterns | min_rr | dir | sb | accepted | avgR_net | win% | strat% | basket% | **vs Mirror** | maxDD |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rank, r in enumerate(valid[:50], 1):
        md.append(
            f"| {rank} | {r['pattern_set']} | {r['min_rr']} | {r['direction']} | {r['struct_buf']} | "
            f"{r['accepted']} | {r['avgR_net']:+.3f} | {r['win_pct_net']:.1f}% | "
            f"{r['strategy_return_pct']:+.0f}% | {r['mirror_return_pct']:+.0f}% | "
            f"**{r['vs_mirror_pct']:+.0f}%** | {r['max_dd_pct']:.1f}% |"
        )
    Path(args.out).write_text("\n".join(md))
    print("\n--- TOP 15 ---")
    print("\n".join(md[3:18]))
    print(f"\nmd → {args.out}")

if __name__ == "__main__":
    try:
        set_start_method("fork", force=True)
    except RuntimeError:
        pass
    main()
