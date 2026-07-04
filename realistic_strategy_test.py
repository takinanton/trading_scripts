""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from multiprocessing import Pool, set_start_method
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

BUFFER_PCT = 0.003
SWING_K = 3
SWING_ATR_MULT = 1.0
MAX_HOLDING = 200

def _bootstrap_imports(bot_name: str = "hl"):
    ""
    mirror_root = Path(os.path.expanduser("/app Support/HL/_live_bots"))
    bot_dir = mirror_root / bot_name
    if not (bot_dir / "bot" / "patterns_v2.py").exists():
        for fb in ["hl", "pacifica_15m", "pacifica", "kf", "nado", "extended", "ib"]:
            if (mirror_root / fb / "bot" / "patterns_v2.py").exists():
                bot_dir = mirror_root / fb
                break
    if str(bot_dir) not in sys.path:
        sys.path.insert(0, str(bot_dir))
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from bot.patterns_v2 import detect_all_v2
    from bot.swings import find_swings, SwingKind
    from bot.vstop_structure import find_structure_exit
    from lsr_detector import detect_lsr
    return detect_all_v2, find_swings, SwingKind, find_structure_exit, detect_lsr

def find_structure_exit_wick(df, swings, direction, entry_idx, initial_stop,
                             SwingKind,
                             buffer_pct=BUFFER_PCT, swing_confirm_lag=SWING_K,
                             max_holding_bars=MAX_HOLDING):
    ""
    if entry_idx >= len(df) - 1:
        return entry_idx, float(df.iloc[entry_idx]["Close"]), "timeout"
    current_stop = initial_stop
    swings_sorted = sorted(swings, key=lambda s: s.idx)
    nptr = 0
    end_bar = min(entry_idx + max_holding_bars, len(df))
    Lc = df["Low"].values
    Hc = df["High"].values
    Cc = df["Close"].values
    for i in range(entry_idx + 1, end_bar):

        if direction == "long" and Lc[i] <= current_stop:
            return i, current_stop, "wick_sl"
        if direction == "short" and Hc[i] >= current_stop:
            return i, current_stop, "wick_sl"

        confirm_cutoff = i - swing_confirm_lag
        while nptr < len(swings_sorted):
            s = swings_sorted[nptr]
            if s.idx > confirm_cutoff:
                break
            if s.idx > entry_idx:
                if direction == "long" and s.kind == SwingKind.LOW:
                    candidate = s.price * (1 - buffer_pct)
                    if candidate > current_stop:
                        current_stop = candidate
                elif direction == "short" and s.kind == SwingKind.HIGH:
                    candidate = s.price * (1 + buffer_pct)
                    if candidate < current_stop:
                        current_stop = candidate
            nptr += 1
    last_idx = end_bar - 1
    return last_idx, float(Cc[last_idx]), "timeout"

def aggregate_tf(df, tf: str):
    import pandas as pd
    rule_map = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}
    rule = rule_map[tf]
    df2 = df.set_index("time")
    agg = df2.resample(rule, label="left", closed="left").agg(
        Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
        Close=("Close", "last"), Volume=("Volume", "sum"),
    ).dropna().reset_index()
    return agg

def tf_pair(working: str) -> str:
    return {"15m": "1h", "1h": "4h", "4h": "1d"}[working]

def load_coin_df(path: str):
    import pandas as pd
    with open(path) as f:
        obj = json.load(f)
    candles = obj.get("candles") if isinstance(obj, dict) else obj
    if not candles:
        return None
    df = pd.DataFrame(candles, columns=["ts_ms", "Open", "High", "Low", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df

def _signal_to_records(coin, sig, sig_idx, df_work, swings, mods):
    detect_all_v2, find_swings, SwingKind, find_structure_exit, detect_lsr = mods
    if sig.entry <= 0 or sig.stop_loss <= 0:
        return None
    risk = abs(sig.entry - sig.stop_loss)
    if risk <= 0:
        return None
    try:
        exit_c_idx, exit_c_px, reason_c = find_structure_exit(
            df_work, swings, sig.direction, sig_idx, sig.stop_loss,
            buffer_pct=BUFFER_PCT, swing_confirm_lag=SWING_K,
            max_holding_bars=MAX_HOLDING,
        )
        exit_w_idx, exit_w_px, reason_w = find_structure_exit_wick(
            df_work, swings, sig.direction, sig_idx, sig.stop_loss, SwingKind,
        )
    except Exception:
        return None
    if sig.direction == "long":
        R_close = (exit_c_px - sig.entry) / risk
        R_wick = (exit_w_px - sig.entry) / risk
    else:
        R_close = (sig.entry - exit_c_px) / risk
        R_wick = (sig.entry - exit_w_px) / risk
    return {
        "coin": coin,
        "pattern": getattr(sig, "pattern", "lsr"),
        "direction": sig.direction,
        "entry_idx": int(sig_idx),
        "exit_c_idx": int(exit_c_idx),
        "exit_w_idx": int(exit_w_idx),
        "stop_pct": float(risk / sig.entry),
        "rr": float(sig.rr) if getattr(sig, "rr", None) else None,
        "reason_c": reason_c,
        "reason_w": reason_w,
        "R_close": float(R_close),
        "R_wick": float(R_wick),
    }

def scan_coin_patterns(args_tuple):
    ""
    path, working_tf = args_tuple
    coin = Path(path).stem
    try:
        mods = _bootstrap_imports()
        detect_all_v2, find_swings, _SwingKind, find_structure_exit, _detect_lsr = mods
        df = load_coin_df(path)
        if df is None or len(df) < 100:
            return coin, []
        df_work = df
        higher_tf = tf_pair(working_tf)
        df_higher = aggregate_tf(df_work, higher_tf)
        if len(df_work) < 60 or len(df_higher) < 30:
            return coin, []
        full_swings = find_swings(df_work, k=SWING_K, min_atr_mult=SWING_ATR_MULT)
        results = []
        open_until = -1
        for i in range(60, len(df_work) - 1):
            if i < open_until:
                continue
            ts = df_work["time"].iloc[i]
            df_h = df_higher[df_higher["time"] <= ts]
            if len(df_h) < 30:
                continue
            df_curr = df_work.iloc[: i + 1]
            try:
                sigs = detect_all_v2(df_curr, df_h, coin=coin, timeframe=working_tf)
            except Exception:
                continue
            if not sigs:
                continue
            sig = sigs[0]
            if getattr(sig, "rr", None) is not None and sig.rr < 1.5:
                continue
            rec = _signal_to_records(coin, sig, i, df_work, full_swings, mods)
            if rec is None:
                continue
            results.append(rec)
            open_until = rec["exit_c_idx"]
        return coin, results
    except Exception as e:
        return coin, [{"error": str(e)[:200]}]

def scan_coin_lsr(args_tuple):
    ""

    if len(args_tuple) == 3:
        path, working_tf, lsr_kwargs = args_tuple
    else:
        path, working_tf = args_tuple
        lsr_kwargs = {}
    coin = Path(path).stem
    try:
        mods = _bootstrap_imports()
        _detect_all_v2, find_swings, _SwingKind, find_structure_exit, detect_lsr = mods
        df = load_coin_df(path)
        if df is None or len(df) < 100:
            return coin, []

        import pandas as pd
        gaps_min = (df["time"].diff().dt.total_seconds() / 60).dropna()
        native_min = float(gaps_min.median()) if not gaps_min.empty else 60
        target_min = {"15m": 15, "1h": 60, "4h": 240}[working_tf]
        if abs(native_min - target_min) > 1:
            if native_min < target_min:
                df_work = aggregate_tf(df, working_tf)
            else:

                return coin, []
        else:
            df_work = df
        if len(df_work) < 60:
            return coin, []
        full_swings = find_swings(df_work, k=SWING_K, min_atr_mult=SWING_ATR_MULT)
        sigs = detect_lsr(df_work, coin=coin, **lsr_kwargs)
        results = []
        open_until = -1
        for sig in sigs:
            i = sig.bar_index
            if i < open_until or i >= len(df_work) - 1:
                continue
            rec = _signal_to_records(coin, sig, i, df_work, full_swings, mods)
            if rec is None:
                continue
            results.append(rec)
            open_until = rec["exit_c_idx"]
        return coin, results
    except Exception as e:
        return coin, [{"error": str(e)[:200]}]

def aggregate_and_render(strategy: str, tf: str, all_trades: list[dict]) -> str:
    import numpy as np
    valid = [t for t in all_trades if "R_close" in t]
    if not valid:
        return f"\n## strategy={strategy} tf={tf} — NO TRADES\n"
    R_c = np.array([t["R_close"] for t in valid])
    R_w = np.array([t["R_wick"] for t in valid])

    def agg(R):
        return {
            "n": len(R), "avgR": float(R.mean()), "medianR": float(np.median(R)),
            "sumR": float(R.sum()), "win_pct": float((R > 0).mean() * 100),
            "p10": float(np.percentile(R, 10)), "p90": float(np.percentile(R, 90)),
        }
    sc = agg(R_c)
    sw = agg(R_w)
    out = [f"\n## strategy={strategy} tf={tf} | n={sc['n']}\n"]
    out.append("| mode | avgR | medianR | ΣR | win% | p10 R | p90 R |")
    out.append("|---|---|---|---|---|---|---|")
    out.append(f"| close (backtest) | **{sc['avgR']:+.3f}** | {sc['medianR']:+.2f} | {sc['sumR']:+.1f} | {sc['win_pct']:.1f}% | {sc['p10']:+.2f} | {sc['p90']:+.2f} |")
    out.append(f"| wick (live)      | **{sw['avgR']:+.3f}** | {sw['medianR']:+.2f} | {sw['sumR']:+.1f} | {sw['win_pct']:.1f}% | {sw['p10']:+.2f} | {sw['p90']:+.2f} |")
    out.append(f"| **Δ (close − wick)** | **{sc['avgR']-sw['avgR']:+.3f}** | | {sc['sumR']-sw['sumR']:+.1f} | {sc['win_pct']-sw['win_pct']:+.1f}pp | | |")

    by_pat = defaultdict(list)
    for t in valid:
        by_pat[t["pattern"]].append(t)
    if len(by_pat) > 1:
        out.append("\n### per-pattern breakdown\n")
        out.append("| pattern | n | close avgR | wick avgR | Δ avgR | close win% | wick win% |")
        out.append("|---|---|---|---|---|---|---|")
        for pat in sorted(by_pat):
            ts = by_pat[pat]
            if len(ts) < 5:
                continue
            rc = np.array([t["R_close"] for t in ts])
            rw = np.array([t["R_wick"] for t in ts])
            out.append(f"| {pat} | {len(rc)} | {rc.mean():+.3f} | {rw.mean():+.3f} | "
                       f"{(rc.mean()-rw.mean()):+.3f} | {(rc>0).mean()*100:.1f}% | {(rw>0).mean()*100:.1f}% |")
    return "\n".join(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", required=True, choices=["patterns", "lsr"])
    ap.add_argument("--tf", required=True, choices=["15m", "1h", "4h"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--max-coins", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=0,
                    help="0 = use all cores")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    files = sorted([p for p in data_dir.glob("*.json") if p.stat().st_size > 1000])
    if args.max_coins > 0:
        files = files[:args.max_coins]
    workers = args.workers or max(1, os.cpu_count() - 1)
    print(f"[realistic] strategy={args.strategy} tf={args.tf} "
          f"coins={len(files)} workers={workers}", flush=True)

    inputs = [(str(p), args.tf) for p in files]
    scan_fn = scan_coin_patterns if args.strategy == "patterns" else scan_coin_lsr

    all_trades = []
    t0 = time.time()
    with Pool(workers) as pool:
        for fi, (coin, recs) in enumerate(pool.imap_unordered(scan_fn, inputs)):
            if recs and "error" in recs[0]:
                print(f"  [{fi+1}/{len(files)}] {coin} ERR: {recs[0]['error']}", flush=True)
                continue
            all_trades.extend(recs)
            print(f"  [{fi+1}/{len(files)}] {coin}: {len(recs)} sig "
                  f"(cum {time.time()-t0:.0f}s, total trades {len(all_trades)})",
                  flush=True)

    md = aggregate_and_render(args.strategy, args.tf, all_trades)
    print(md)
    out_path = args.out or f"/app{args.strategy}_{args.tf}.json"
    with open(out_path, "w") as f:
        json.dump(all_trades, f, default=str)
    md_path = out_path.replace(".json", ".md")
    with open(md_path, "w") as f:
        f.write(md)
    print(f"\n[realistic] json → {out_path}", flush=True)
    print(f"[realistic] md   → {md_path}", flush=True)

if __name__ == "__main__":
    try:
        set_start_method("fork", force=True)
    except RuntimeError:
        pass
    main()
