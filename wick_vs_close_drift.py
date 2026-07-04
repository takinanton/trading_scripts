""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

def load_coin(coin: str, data_dir: str) -> pd.DataFrame | None:
    p = Path(data_dir) / f"{coin}.json"
    if not p.exists():
        return None
    with p.open() as f:
        obj = json.load(f)
    candles = obj.get("candles") if isinstance(obj, dict) else obj
    if not candles:
        return None
    df = pd.DataFrame(candles, columns=["ts_ms", "O", "H", "L", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df

def simulate(df: pd.DataFrame, stop_pct: float, forward: int) -> dict:
    ""
    arr_close = df["Close"].values
    arr_low = df["L"].values
    arr_high = df["H"].values
    n = len(arr_close)

    long_close_R = []
    long_wick_R = []
    short_close_R = []
    short_wick_R = []

    for i in range(n - forward - 1):
        entry = arr_close[i]

        stop_l = entry * (1 - stop_pct)
        risk_l = entry - stop_l

        close_exit_idx_l = -1
        for j in range(i + 1, i + 1 + forward):
            if arr_close[j] < stop_l:
                close_exit_idx_l = j
                break
        if close_exit_idx_l >= 0:
            R_close_l = -1.0
        else:
            R_close_l = (arr_close[i + forward] - entry) / risk_l

        wick_exit_idx_l = -1
        for j in range(i + 1, i + 1 + forward):
            if arr_low[j] <= stop_l:
                wick_exit_idx_l = j
                break
        if wick_exit_idx_l >= 0:
            R_wick_l = -1.0
        else:
            R_wick_l = (arr_close[i + forward] - entry) / risk_l
        long_close_R.append(R_close_l)
        long_wick_R.append(R_wick_l)

        stop_s = entry * (1 + stop_pct)
        risk_s = stop_s - entry

        close_exit_idx_s = -1
        for j in range(i + 1, i + 1 + forward):
            if arr_close[j] > stop_s:
                close_exit_idx_s = j
                break
        if close_exit_idx_s >= 0:
            R_close_s = -1.0
        else:
            R_close_s = (entry - arr_close[i + forward]) / risk_s

        wick_exit_idx_s = -1
        for j in range(i + 1, i + 1 + forward):
            if arr_high[j] >= stop_s:
                wick_exit_idx_s = j
                break
        if wick_exit_idx_s >= 0:
            R_wick_s = -1.0
        else:
            R_wick_s = (entry - arr_close[i + forward]) / risk_s
        short_close_R.append(R_close_s)
        short_wick_R.append(R_wick_s)

    return {
        "long": {"close": np.array(long_close_R), "wick": np.array(long_wick_R)},
        "short": {"close": np.array(short_close_R), "wick": np.array(short_wick_R)},
        "n": n - forward - 1,
    }

def stats(close_R: np.ndarray, wick_R: np.ndarray) -> dict:
    delta = close_R - wick_R
    return {
        "n": int(len(close_R)),
        "wick_only_breach": int(((wick_R == -1.0) & (close_R != -1.0)).sum()),
        "close_only_breach": int(((close_R == -1.0) & (wick_R != -1.0)).sum()),
        "both_breach": int(((close_R == -1.0) & (wick_R == -1.0)).sum()),
        "neither_breach": int(((close_R != -1.0) & (wick_R != -1.0)).sum()),
        "avgR_close": float(close_R.mean()),
        "avgR_wick": float(wick_R.mean()),
        "avgR_delta": float(delta.mean()),
        "median_delta": float(np.median(delta)),
        "p90_delta": float(np.percentile(delta, 90)),
        "max_delta": float(delta.max()),
        "pct_trades_with_drift": float((delta != 0).mean() * 100),
    }

def render(coin: str, stop_pct: float, forward: int, res: dict) -> str:
    out = [f"## {coin} — stop={stop_pct*100:.2f}%, forward={forward} bars, n={res['n']}"]
    out.append("")
    out.append("| dir | n | wick-only breach | both | neither | avgR close | avgR wick | Δ avgR (close − wick) | median Δ | p90 Δ | drift trades |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for d in ("long", "short"):
        s = stats(res[d]["close"], res[d]["wick"])
        out.append(
            f"| {d} | {s['n']} | {s['wick_only_breach']} ({s['wick_only_breach']/s['n']*100:.1f}%) | "
            f"{s['both_breach']} | {s['neither_breach']} | "
            f"{s['avgR_close']:+.3f} | {s['avgR_wick']:+.3f} | "
            f"**{s['avgR_delta']:+.3f}R** | {s['median_delta']:+.3f} | {s['p90_delta']:+.3f} | "
            f"{s['pct_trades_with_drift']:.1f}% |"
        )
    return "\n".join(out)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stop-pct", type=float, default=0.02,
                    help="SL distance %. Default 2%% (median real signal stop).")
    ap.add_argument("--forward", type=int, default=50,
                    help="Forward bars for exit search.")
    ap.add_argument("--coin", default=None, help="Single coin (else default set).")
    ap.add_argument("--data-dir", default="<REMOVED>",
                    help="Directory with {COIN}.json OHLCV files.")
    ap.add_argument("--coins-list", default=None,
                    help="Comma-separated coin list. Default: scan data-dir for top coins.")
    ap.add_argument("--max-coins", type=int, default=6, help="Max coins when auto-scanning.")
    args = ap.parse_args()

    if args.coin:
        coins = [args.coin]
    elif args.coins_list:
        coins = [c.strip() for c in args.coins_list.split(",") if c.strip()]
    else:

        data_path = Path(args.data_dir)
        files = sorted(data_path.glob("*.json"), key=lambda p: -p.stat().st_size)
        coins = [f.stem for f in files[:args.max_coins]]

    all_reports = []
    aggregate_long_close, aggregate_long_wick = [], []
    aggregate_short_close, aggregate_short_wick = [], []

    print(f"\n# wick-vs-close exit drift — data={args.data_dir}")
    print(f"stop_pct={args.stop_pct*100:.2f}% forward={args.forward} bars\n")

    for c in coins:
        df = load_coin(c, args.data_dir)
        if df is None or len(df) < args.forward + 10:
            print(f"[skip] {c} — no/short data")
            continue
        res = simulate(df, args.stop_pct, args.forward)
        all_reports.append(render(c, args.stop_pct, args.forward, res))
        aggregate_long_close.append(res["long"]["close"])
        aggregate_long_wick.append(res["long"]["wick"])
        aggregate_short_close.append(res["short"]["close"])
        aggregate_short_wick.append(res["short"]["wick"])

    for r in all_reports:
        print(r)
        print()

    if aggregate_long_close:
        print("## AGGREGATE")
        print()
        agg_long_close = np.concatenate(aggregate_long_close)
        agg_long_wick = np.concatenate(aggregate_long_wick)
        agg_short_close = np.concatenate(aggregate_short_close)
        agg_short_wick = np.concatenate(aggregate_short_wick)
        out = ["| dir | n | wick-only breach | both | neither | avgR close | avgR wick | Δ avgR (close − wick) | median Δ | p90 Δ | drift trades |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        for d, c_arr, w_arr in (("long", agg_long_close, agg_long_wick),
                                ("short", agg_short_close, agg_short_wick)):
            s = stats(c_arr, w_arr)
            out.append(
                f"| {d} | {s['n']} | {s['wick_only_breach']} ({s['wick_only_breach']/s['n']*100:.1f}%) | "
                f"{s['both_breach']} | {s['neither_breach']} | "
                f"{s['avgR_close']:+.3f} | {s['avgR_wick']:+.3f} | "
                f"**{s['avgR_delta']:+.3f}R** | {s['median_delta']:+.3f} | {s['p90_delta']:+.3f} | "
                f"{s['pct_trades_with_drift']:.1f}% |"
            )
        print("\n".join(out))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
