""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool, set_start_method
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SWING_K = 3
SWING_ATR_MULT = 1.0

def _bootstrap():
    mirror_root = Path(os.path.expanduser("/app Support/HL/_live_bots"))
    for fb in ["hl", "pacifica_15m", "pacifica", "kf", "nado", "extended", "ib"]:
        if (mirror_root / fb / "bot" / "patterns_v2.py").exists():
            if str(mirror_root / fb) not in sys.path:
                sys.path.insert(0, str(mirror_root / fb))
            break
    from bot.patterns_v2 import detect_all_v2
    from bot.swings import find_swings
    return detect_all_v2, find_swings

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

def precompute_one(args_tuple):
    if len(args_tuple) == 4:
        path, working_tf, sample_every, quality = args_tuple
    else:
        path, working_tf, sample_every = args_tuple
        quality = {}
    swing_k = quality.get("swing_k", 3)
    swing_atr_mult = quality.get("swing_atr_mult", 1.0)
    coin = Path(path).stem
    try:
        detect_all_v2, find_swings = _bootstrap()
        df = load_coin_df(path)
        if df is None or len(df) < 100:
            return coin, []

        import pandas as pd
        gaps_min = (df["time"].diff().dt.total_seconds() / 60).dropna()
        native_min = float(gaps_min.median()) if not gaps_min.empty else 60
        target_min = {"15m": 15, "1h": 60, "4h": 240}[working_tf]
        if abs(native_min - target_min) > 1:
            if native_min < target_min:
                df = aggregate_tf(df, working_tf)
            else:
                return coin, []
        higher_tf = {"15m": "1h", "1h": "4h", "4h": "1d"}[working_tf]
        df_higher = aggregate_tf(df, higher_tf)
        if len(df) < 60 or len(df_higher) < 30:
            return coin, []
        sigs_out = []
        for i in range(60, len(df) - 1, sample_every):
            ts = df["time"].iloc[i]
            df_h = df_higher[df_higher["time"] <= ts]
            if len(df_h) < 30:
                continue
            df_curr = df.iloc[: i + 1]
            try:
                sigs = detect_all_v2(df_curr, df_h, coin=coin, timeframe=working_tf,
                                     swing_k=swing_k, swing_atr_mult=swing_atr_mult)
            except Exception:
                continue
            if not sigs:
                continue
            sig = sigs[0]
            if not sig or sig.entry <= 0 or sig.stop_loss <= 0:
                continue
            sigs_out.append({
                "coin": coin,
                "pattern": sig.pattern,
                "direction": sig.direction,
                "entry_idx": int(i),
                "entry": float(sig.entry),
                "stop_loss": float(sig.stop_loss),
                "rr": float(sig.rr) if sig.rr else None,
                "higher_trend": getattr(sig, "higher_trend", None),
                "ts": str(ts),
            })
        return coin, sigs_out
    except Exception as e:
        return coin, [{"_error": str(e)[:200]}]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", required=True, choices=["15m", "1h", "4h"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-coins", type=int, default=0)
    ap.add_argument("--sample-every", type=int, default=1,
                    help="Sample every Nth bar (1 = all bars; speed vs density trade)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--swing-k", type=int, default=3,
                    help="Bars to confirm a swing (detector quality)")
    ap.add_argument("--swing-atr-mult", type=float, default=1.0,
                    help="Min swing size in ATR multiples (detector quality)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    files = sorted([str(p) for p in data_dir.glob("*.json")
                    if p.stat().st_size > 1000])
    if args.max_coins:
        files = files[:args.max_coins]
    workers = args.workers or max(1, os.cpu_count() - 1)
    print(f"[precompute] tf={args.tf} data={args.data_dir} "
          f"coins={len(files)} workers={workers} sample_every={args.sample_every}",
          flush=True)

    quality = {"swing_k": args.swing_k, "swing_atr_mult": args.swing_atr_mult}
    inputs = [(p, args.tf, args.sample_every, quality) for p in files]
    all_sigs = []
    by_coin = {}
    t0 = time.time()
    with Pool(workers) as pool:
        for fi, (coin, sigs) in enumerate(pool.imap_unordered(precompute_one, inputs)):
            if sigs and "_error" in sigs[0]:
                print(f"  [{fi+1}/{len(files)}] {coin} ERR: {sigs[0]['_error']}", flush=True)
                continue
            all_sigs.extend(sigs)
            by_coin[coin] = len(sigs)
            print(f"  [{fi+1}/{len(files)}] {coin}: {len(sigs)} sig "
                  f"(cum {time.time()-t0:.0f}s, total {len(all_sigs)})", flush=True)

    out = {
        "tf": args.tf, "data_dir": args.data_dir, "sample_every": args.sample_every,
        "n_signals": len(all_sigs), "by_coin": by_coin, "signals": all_sigs,
    }
    Path(args.out).write_text(json.dumps(out, default=str))
    print(f"\n[precompute] {len(all_sigs)} signals → {args.out}", flush=True)

if __name__ == "__main__":
    try:
        set_start_method("fork", force=True)
    except RuntimeError:
        pass
    main()
