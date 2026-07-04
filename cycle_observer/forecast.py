""
from __future__ import annotations
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

LOG_PATH = Path(os.environ.get(
    "CYCLE_FORECAST_LOG",
    Path.home() / "Library" / "Logs" / "HL" / "cycle_forecast.log",
))

def find_swing_extremes(spx: pd.Series, lookback_days: int = 252):
    ""
    sub = spx.tail(lookback_days)
    return sub.idxmin(), sub.min(), sub.idxmax(), sub.max()

def fib_levels(low: float, high: float) -> dict:
    ""
    rng = high - low
    return {
        "0%":      low,
        "23.6%":   low + 0.236 * rng,
        "38.2%":   low + 0.382 * rng,
        "50%":     low + 0.500 * rng,
        "61.8%":   low + 0.618 * rng,
        "78.6%":   low + 0.786 * rng,
        "100%":    high,
        "127%":    high + 0.272 * rng,
        "161.8%":  high + 0.618 * rng,
        "261.8%":  high + 1.618 * rng,
    }

def period_of_risk_score(spx: pd.Series, vix: pd.Series, ret_12m: float, dd_52w: float) -> tuple[int, list[str]]:
    ""
    score = 0
    reasons = []
    last_vix = float(vix.iloc[-1])
    last_dd = float(dd_52w)
    last_r12 = float(ret_12m)

    if last_dd > -0.03:                         score += 1; reasons.append("price near 52w high")
    if last_vix < 16:                           score += 1; reasons.append(f"VIX low ({last_vix:.1f})")
    if last_r12 > 0.20:                         score += 1; reasons.append(f"12m return extended ({last_r12*100:.0f}%)")

    sma200 = spx.rolling(200).mean()
    above_200_pct = (spx.iloc[-1] / sma200.iloc[-1] - 1) * 100
    if above_200_pct > 10:                      score += 1; reasons.append(f"+{above_200_pct:.1f}% above 200d SMA")

    rolling_max = spx.rolling(60).max()
    days_since_5pct_dip = 0
    for i in range(len(spx) - 1, -1, -1):
        if i < 0 or pd.isna(rolling_max.iloc[i]): break
        if spx.iloc[i] / rolling_max.iloc[i] - 1 < -0.05:
            break
        days_since_5pct_dip += 1
        if days_since_5pct_dip > 200: break
    if days_since_5pct_dip > 60:                score += 1; reasons.append(f"{days_since_5pct_dip}d without 5% pullback")

    return score, reasons

def por_label(score: int) -> str:
    return {0: "calm", 1: "normal", 2: "watch", 3: "elevated", 4: "Period of Risk", 5: "Strong PoR"}.get(score, "?")

def fmt_log(spx: pd.Series, vix: pd.Series, today_state: dict) -> str:
    today = spx.index[-1]
    last = float(spx.iloc[-1])

    low_dt, low_px, high_dt, high_px = find_swing_extremes(spx, 252)
    fibs = fib_levels(low_px, high_px)
    above_fib = max([k for k, v in fibs.items() if last >= v], key=lambda k: fibs[k])
    nearest = sorted(fibs.items(), key=lambda kv: abs(last - kv[1]))[:3]

    sma200 = spx.rolling(200).mean().iloc[-1]
    sma50  = spx.rolling(50).mean().iloc[-1]
    dd_52w = last / spx.tail(252).max() - 1
    ret_12m = last / spx.iloc[-252] - 1 if len(spx) > 252 else 0

    score, reasons = period_of_risk_score(spx, vix, ret_12m, dd_52w)
    label = por_label(score)

    lines = []
    lines.append("=" * 72)
    lines.append(f"  CYCLE FORECAST — {today.date()}  ({today.strftime('%A')})")
    lines.append("=" * 72)
    lines.append(f"  SPX:   {last:.2f}   VIX: {float(vix.iloc[-1]):.2f}")
    lines.append(f"  SMA200: {sma200:.0f}  ({(last/sma200-1)*100:+.1f}%)   SMA50: {sma50:.0f}  ({(last/sma50-1)*100:+.1f}%)")
    lines.append(f"  52w DD: {dd_52w*100:+.2f}%   12m ret: {ret_12m*100:+.1f}%")
    lines.append(f"  Cycle state (observer): {today_state.get('cycle_state','?')}  "
                 f"mult_long={today_state.get('mult_long','?')}  mult_short={today_state.get('mult_short','?')}")
    lines.append("")
    lines.append(f"  PERIOD OF RISK SCORE: {score}/5  →  [{label}]")
    for r in reasons:
        lines.append(f"    • {r}")
    if not reasons:
        lines.append("    • (no risk factors elevated)")
    lines.append("")
    lines.append(f"  FIB LEVELS  (252d swing: {low_dt.date()} {low_px:.0f} → {high_dt.date()} {high_px:.0f})")
    lines.append(f"    Currently above: {above_fib}")
    lines.append(f"    Nearest 3 levels:")
    for name, val in nearest:
        delta = (val - last) / last * 100
        lines.append(f"      {name:<7} = {val:>8.0f}   ({delta:+.2f}%)")
    lines.append("")
    lines.append("  KEY DOWNSIDE LEVELS (if pullback):")
    for name in ["61.8%", "50%", "38.2%", "23.6%", "0%"]:
        v = fibs[name]
        if v < last:
            lines.append(f"    {name:<7} = {v:>8.0f}   ({(v/last-1)*100:+.1f}% from current)")
    lines.append("")
    lines.append("  KEY UPSIDE LEVELS (if continuation):")
    for name in ["100%", "127%", "161.8%", "261.8%"]:
        v = fibs[name]
        if v > last:
            lines.append(f"    {name:<7} = {v:>8.0f}   ({(v/last-1)*100:+.1f}% from current)")
    lines.append("")
    lines.append("  NOTES:")
    lines.append("    - Cycle harmonic auto-detection disabled (audit: 12/24/36w cycles too noisy in SPX)")
    lines.append("    - PROJECTED_LOW_WINDOWS in observe.py — manually update from askSlim/cycle services")
    lines.append("    - Period of Risk score 4-5 = consider reducing long size; 0-1 = normal")
    lines.append("=" * 72)
    return "\n".join(lines)

def write_forecast(spx_series: pd.Series, vix_series: pd.Series, today_state: dict, force: bool = False):
    today = spx_series.index[-1]
    if not force and today.weekday() != 4:
        return False
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    text = fmt_log(spx_series, vix_series, today_state)
    with LOG_PATH.open("a") as f:
        f.write("\n\n" + text + "\n")
    return True

if __name__ == "__main__":
    import argparse
    import yfinance as yf

    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="Write log regardless of weekday")
    p.add_argument("--print-only", action="store_true", help="Print to stdout, don't append to log")
    args = p.parse_args()

    end = datetime.now()
    spx = yf.download("^GSPC", start="2023-01-01", end=end.strftime("%Y-%m-%d"), auto_adjust=False, progress=False)
    vix = yf.download("^VIX", start="2023-01-01", end=end.strftime("%Y-%m-%d"), auto_adjust=False, progress=False)
    if isinstance(spx.columns, pd.MultiIndex): spx.columns = [c[0] for c in spx.columns]
    if isinstance(vix.columns, pd.MultiIndex): vix.columns = [c[0] for c in vix.columns]
    spx_series = spx["Close"]
    vix_series = vix["Close"]

    today_state = {"cycle_state": "(read from states.csv)", "mult_long": "?", "mult_short": "?"}
    states_path = Path.home() / "Library" / "Application Support" / "HL" / "data" / "cycle_observer" / "states.csv"
    if states_path.exists():
        last_row = pd.read_csv(states_path).iloc[-1].to_dict()
        today_state = {
            "cycle_state": last_row.get("cycle_state", "?"),
            "mult_long":   last_row.get("mult_long", "?"),
            "mult_short":  last_row.get("mult_short", "?"),
        }

    text = fmt_log(spx_series, vix_series, today_state)
    if args.print_only:
        print(text)
    else:
        write_forecast(spx_series, vix_series, today_state, force=args.force)
        print(f"Wrote to {LOG_PATH}")
