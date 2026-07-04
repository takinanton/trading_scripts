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

from _honest_backtest import (
    Signal, load_ohlc, aggregate_tf, generate_signals_lsr,
    simulate_signal_exit_wick, apply_costs, simulate_portfolio,
    top_vol_basket_benchmark, _ts_ms, FEE_RT, TOP_VOL_BASKET,
)

DATASETS = [
    ("KF", "<REMOVED>", "kf"),
    ("Bin-majors", "<REMOVED>", "binance"),
    ("Bin-alts", "<REMOVED>", "binance"),
    ("Bin-15m", "<REMOVED>", "binance"),
]

SL_BUFFERS = [0.2, 0.5, 1.0, 1.5, 2.0]
WICK_MULTS = [0.3, 0.5, 1.0, 1.5]
LOOKBACKS = [20, 50]
TFS = ["1h", "4h", "15m"]

def _process_coin(args):
    ""
    coin_path, tf, lsr_kwargs = args
    try:
        from _honest_backtest import (
            load_ohlc, aggregate_tf, generate_signals_lsr,
            simulate_signal_exit_wick, apply_costs, FEE_RT, _ensure_bot_imports,
        )
        _ensure_bot_imports()
        from bot.swings import find_swings
        df = load_ohlc(coin_path)
        if df is None or len(df) < 100:
            return []

        import pandas as pd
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
        if len(df) < 60:
            return []

        coin = Path(coin_path).stem
        sigs = generate_signals_lsr(df, coin, **lsr_kwargs)
        if not sigs:
            return []
        swings = find_swings(df, k=3, min_atr_mult=1.0)
        out = []
        for sig in sigs:
            exit_idx, exit_px, R_gross = simulate_signal_exit_wick(
                sig, df, swings_cache=swings,
            )
            R_net = apply_costs(R_gross, entry=sig.entry,
                                stop_loss=sig.stop_loss, exchange="kf")
            exit_ts_ms = int(df["ts_ms"].iloc[exit_idx])
            out.append({
                "coin": coin, "direction": sig.direction,
                "entry": sig.entry, "stop_loss": sig.stop_loss,
                "entry_idx": sig.entry_idx, "exit_idx": int(exit_idx),
                "detected_ts_ms": sig.detected_ts_ms,
                "exit_ts_ms": exit_ts_ms,
                "R_gross": float(R_gross), "R_net": float(R_net),
            })
        return out
    except Exception as e:
        return [{"_err": str(e)[:200]}]

def run_config(tf: str, ds_path: str, exchange: str, lsr_kwargs: dict,
               workers: int) -> dict:
    files = sorted([str(p) for p in Path(ds_path).glob("*.json")
                    if p.stat().st_size > 1000])
    inputs = [(p, tf, lsr_kwargs) for p in files]
    all_trades = []
    with Pool(workers) as pool:
        for trades in pool.imap_unordered(_process_coin, inputs):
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
    R_gross_arr = np.array([t["R_gross"] for t in all_trades])
    return {
        "n_signals": len(all_trades),
        "accepted": port["accepted"],
        "rejected_by_mm": port["rejected_by_mm"],
        "avgR_gross": float(R_gross_arr.mean()),
        "avgR_net": float(R_net_arr.mean()),
        "win_pct_net": float((R_net_arr > 0).mean() * 100),
        "final_equity": port["final_equity"],
        "max_dd_pct": port["max_dd_pct"],
        "avg_mm_pct": port.get("avg_mm_pct", 0.0),
        "peak_mm_pct": port.get("peak_mm_pct", 0.0),
        "mirror_final_equity": mirror["final_equity"],
        "mirror_return_pct": mirror["return_pct"],
        "mirror_n_coins": mirror["n_coins"],
        "strategy_return_pct": (port["final_equity"] / 50000.0 - 1) * 100,
        "vs_mirror_pct": ((port["final_equity"] - mirror["final_equity"]) / mirror["final_equity"] * 100)
                          if mirror["final_equity"] else None,
        "period_start_ms": ts_min, "period_end_ms": ts_max,
    }

def main():
    workers = max(1, os.cpu_count() - 1)
    t0 = time.time()
    rows = []
    configs = list(product(LOOKBACKS, WICK_MULTS, SL_BUFFERS))
    pairs = []
    for tf in TFS:
        for name, path, exch in DATASETS:
            if "15m" in path and tf != "15m":
                continue
            if tf == "15m" and "15m" not in path:
                continue
            pairs.append((tf, name, path, exch))

    total = len(configs) * len(pairs)
    print(f"sweep: {len(configs)} configs × {len(pairs)} TF/ds = {total} runs",
          flush=True)
    i = 0
    for lb, wm, sl in configs:
        for tf, ds_name, ds_path, exch in pairs:
            i += 1
            cfg = {"lookback": lb, "wick_atr_mult": wm, "sl_buffer_atr": sl}
            ts0 = time.time()
            res = run_config(tf, ds_path, exch, cfg, workers)
            elapsed = time.time() - ts0
            row = {
                "lookback": lb, "wick_mult": wm, "sl_buf": sl,
                "tf": tf, "dataset": ds_name, **res,
            }
            rows.append(row)
            verdict_pct = res.get("vs_mirror_pct")
            verdict = f"{verdict_pct:+.0f}%" if verdict_pct is not None else "n/a"
            print(f"  [{i}/{total}] lb={lb} wm={wm} sl={sl} tf={tf} ds={ds_name}: "
                  f"n={res.get('n_signals',0)} acc={res.get('accepted',0)} "
                  f"avgR_net={res.get('avgR_net',float('nan')):+.3f} "
                  f"strat={res.get('strategy_return_pct',float('nan')):+.0f}% "
                  f"mir={res.get('mirror_return_pct',float('nan')):+.0f}% "
                  f"vs_mir={verdict} ({elapsed:.0f}s, cum {time.time()-t0:.0f}s)",
                  flush=True)

    out_json = "/app/sweep_lsr_honest.json"
    Path(out_json).write_text(json.dumps(rows, default=str))

    valid_rows = [r for r in rows if r.get("accepted", 0) >= 50 and r.get("vs_mirror_pct") is not None]
    valid_rows.sort(key=lambda r: -r["vs_mirror_pct"])

    md = ["# LSR honest sweep — vs Mirror benchmark\n"]
    md.append("Filter: accepted ≥ 50 trades. Costs: fees + slip 0.0024/side. MM cap 50%.\n")
    md.append("| rank | lb | wm | sl | TF | dataset | n_sig | accepted | rej% | avgR_net | win% | **strat%** | mirror% | **vs Mirror** | max DD |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for rank, r in enumerate(valid_rows[:50], 1):
        rej_pct = (r["rejected_by_mm"] / r["n_signals"] * 100) if r["n_signals"] else 0
        md.append(
            f"| {rank} | {r['lookback']} | {r['wick_mult']} | {r['sl_buf']} | "
            f"{r['tf']} | {r['dataset']} | {r['n_signals']} | {r['accepted']} | "
            f"{rej_pct:.0f}% | {r['avgR_net']:+.3f} | {r['win_pct_net']:.1f}% | "
            f"**{r['strategy_return_pct']:+.0f}%** | {r['mirror_return_pct']:+.0f}% | "
            f"**{r['vs_mirror_pct']:+.0f}%** | {r['max_dd_pct']:.1f}% |"
        )
    out_md = "/app"
    Path(out_md).write_text("\n".join(md))
    print("\n--- TOP 20 (by vs Mirror) ---")
    print("\n".join(md[3:23]))
    print(f"\nmd → {out_md}")
    print(f"json → {out_json}")

if __name__ == "__main__":
    try:
        set_start_method("fork", force=True)
    except RuntimeError:
        pass
    main()
