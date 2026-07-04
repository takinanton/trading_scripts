""
from __future__ import annotations
import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

_DEFAULT_DIR = Path.home() / "Library" / "Application Support" / "HL" / "data" / "cycle_observer"
OUT_DIR = Path(os.environ.get("CYCLE_OBSERVER_DATA_DIR", _DEFAULT_DIR))
OUT_CSV = OUT_DIR / "states.csv"

PROJECTED_LOW_WINDOWS = [
    ("2026-07-01", "2026-09-30"),
]

def fetch_data(start: str, end: str) -> pd.DataFrame:
    spx = yf.download("^GSPC", start=start, end=end, auto_adjust=False, progress=False)
    vix = yf.download("^VIX",  start=start, end=end, auto_adjust=False, progress=False)
    if isinstance(spx.columns, pd.MultiIndex): spx.columns = [c[0] for c in spx.columns]
    if isinstance(vix.columns, pd.MultiIndex): vix.columns = [c[0] for c in vix.columns]
    return pd.DataFrame({"spx": spx["Close"], "vix": vix["Close"]}).dropna()

def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    f = df.copy()
    f["sma200"]   = f["spx"].rolling(200, min_periods=200).mean()
    f["sma50"]    = f["spx"].rolling(50,  min_periods=50).mean()
    f["sma20"]    = f["spx"].rolling(20,  min_periods=20).mean()
    f["high_252"] = f["spx"].rolling(252, min_periods=252).max()
    f["dd_52w"]   = f["spx"] / f["high_252"] - 1.0
    f["ret_12m"]  = f["spx"].pct_change(252)
    f["above_200d"] = (f["spx"] > f["sma200"]).astype(int)
    f["above_50d"]  = (f["spx"] > f["sma50"]).astype(int)
    f["above_20d"]  = (f["spx"] > f["sma20"]).astype(int)
    f["vix_spike_60d"] = (f["vix"].rolling(60, min_periods=10).max() >= 30).astype(int)
    f["deep_dd_60d"]   = (f["dd_52w"].rolling(60, min_periods=10).min() <= -0.10).astype(int)
    return f

def classify_state(row, date) -> str:
    ""
    if pd.isna(row["sma200"]) or pd.isna(row["dd_52w"]) or pd.isna(row["ret_12m"]):
        return "warmup"

    bear_confirmed = (row["above_200d"] == 0) and (row["ret_12m"] < -0.05)
    capit_now = (row["vix_spike_60d"] == 1) and (row["deep_dd_60d"] == 1)
    froth = (row["dd_52w"] > -0.03) and (row["vix"] < 14) and (row["ret_12m"] > 0.20)

    in_window, in_pre, post_capit = False, False, False
    for ws, we in PROJECTED_LOW_WINDOWS:
        ws_t, we_t = pd.Timestamp(ws), pd.Timestamp(we)
        if (ws_t - pd.Timedelta(days=30)) <= date < ws_t:
            in_pre = True
        if ws_t <= date <= we_t:
            in_window = True
            if capit_now and row["dd_52w"] <= -0.05 and row["above_20d"] == 1:
                post_capit = True
            break

    if post_capit:                                    return "post_capit_in_window"
    if bear_confirmed and not in_window:              return "bear_no_window"
    if bear_confirmed:                                return "bear_in_window"
    if in_window:                                     return "in_window"
    if in_pre:                                        return "pre_window"
    if froth:                                         return "froth"
    return "baseline"

MULT_LONG = {
    "post_capit_in_window": 1.0,
    "bear_no_window":       0.0,
    "bear_in_window":       0.5,
    "in_window":            0.5,
    "pre_window":           0.7,
    "froth":                0.5,
    "baseline":             1.0,
    "warmup":               1.0,
}
MULT_SHORT = {
    "post_capit_in_window": 0.0,
    "bear_no_window":       1.3,
    "bear_in_window":       1.3,
    "in_window":            1.2,
    "pre_window":           1.0,
    "froth":                1.2,
    "baseline":             0.0,
    "warmup":               1.0,
}

def build_states(df: pd.DataFrame) -> pd.DataFrame:
    feat = compute_features(df)
    rows = []
    for date, row in feat.iterrows():
        st = classify_state(row, date)
        rows.append({
            "date": date.strftime("%Y-%m-%d"),
            "spx": round(row["spx"], 2),
            "vix": round(row["vix"], 2),
            "dd_52w_pct": round(row["dd_52w"] * 100, 2) if not pd.isna(row["dd_52w"]) else None,
            "ret_12m_pct": round(row["ret_12m"] * 100, 2) if not pd.isna(row["ret_12m"]) else None,
            "above_200d": int(row["above_200d"]) if not pd.isna(row["above_200d"]) else None,
            "vix_spike_60d": int(row["vix_spike_60d"]) if not pd.isna(row["vix_spike_60d"]) else None,
            "cycle_state": st,
            "mult_long": MULT_LONG[st],
            "mult_short": MULT_SHORT[st],
        })
    return pd.DataFrame(rows)

def upsert(new_df: pd.DataFrame) -> pd.DataFrame:
    if OUT_CSV.exists():
        old = pd.read_csv(OUT_CSV)
        combined = pd.concat([old, new_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["date"], keep="last")
        combined = combined.sort_values("date").reset_index(drop=True)
    else:
        combined = new_df.sort_values("date").reset_index(drop=True)
    combined.to_csv(OUT_CSV, index=False)
    return combined

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backfill", type=int, default=0,
                   help="Days back to fetch (e.g. 730 = ~24 months). 0 = just today.")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    end = datetime.now() + timedelta(days=1)
    start = end - timedelta(days=max(args.backfill, 365))

    fetch_start = start - timedelta(days=300)
    df = fetch_data(fetch_start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
    states = build_states(df)

    states = states[states["cycle_state"] != "warmup"]

    if args.backfill == 0:
        states = states.tail(5)

    combined = upsert(states)
    print(f"OK  rows in CSV: {len(combined)}  range: {combined['date'].min()} → {combined['date'].max()}")
    print(f"    last row: {combined.iloc[-1].to_dict()}")
    print()
    print("State distribution (full CSV):")
    print(combined["cycle_state"].value_counts().to_string())

    try:
        import sys
        sys.path.insert(0, str(Path(__file__).parent))
        from forecast import write_forecast
        last_state = combined.iloc[-1].to_dict()
        spx_series = df["spx"]
        vix_series = df["vix"]
        wrote = write_forecast(spx_series, vix_series, last_state, force=False)
        if wrote:
            print(f"\nForecast appended to weekly log (Friday).")
    except Exception as e:
        print(f"\n[warn] forecast hook failed: {type(e).__name__}: {e}")

if __name__ == "__main__":
    main()
