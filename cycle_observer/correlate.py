""
from __future__ import annotations
import argparse
import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_DB = ROOT / "hyperliquid_bot" / "data" / "trades.db"
_DEFAULT_STATES = Path.home() / "Library" / "Application Support" / "HL" / "data" / "cycle_observer" / "states.csv"
STATES_CSV = Path(os.environ.get("CYCLE_OBSERVER_STATES_CSV", _DEFAULT_STATES))

def load_trades(db_path: Path) -> pd.DataFrame:
    if not db_path.exists():
        sys.exit(f"DB not found: {db_path}")

    uri = f"file:{db_path}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        df = pd.read_sql_query(
            "SELECT id, detected_at, coin, pattern, timeframe, direction, "
            "entry, stop_loss, size, risk_dollars, status, closed_at, "
            "pnl_dollars, pnl_pct, notes "
            "FROM trades",
            con,
        )
    finally:
        con.close()
    return df

def compute_r_multiple(df: pd.DataFrame) -> pd.DataFrame:
    ""
    df = df.copy()
    df["r_mult"] = pd.NA
    closed = df["status"].isin(["closed", "closed_no_sl", "stopped", "tp_hit", "manual_close"])
    has_risk = df["risk_dollars"].fillna(0) > 0
    has_pnl = df["pnl_dollars"].notna()
    mask = closed & has_risk & has_pnl
    df.loc[mask, "r_mult"] = df.loc[mask, "pnl_dollars"] / df.loc[mask, "risk_dollars"]
    return df

def join_states(trades: pd.DataFrame, states: pd.DataFrame) -> pd.DataFrame:
    trades = trades.copy()
    trades["entry_date"] = pd.to_datetime(trades["detected_at"], errors="coerce", utc=True).dt.tz_convert(None).dt.strftime("%Y-%m-%d")
    states = states[["date", "cycle_state", "mult_long", "mult_short", "spx", "vix"]].copy()
    states.rename(columns={"date": "entry_date"}, inplace=True)
    merged = trades.merge(states, on="entry_date", how="left")
    return merged

def report(df: pd.DataFrame, label: str):
    print(f"\n=== {label} ===\n")
    closed = df[df["r_mult"].notna()]
    print(f"Total trades:   {len(df)}")
    print(f"Closed w/ R:    {len(closed)}")
    print(f"With cycle:     {df['cycle_state'].notna().sum()}")
    print(f"Date range:     {df['entry_date'].min()} → {df['entry_date'].max()}")
    if len(closed) == 0:
        print("\nNo closed trades with R-multiple — nothing to correlate yet.")
        return

    print("\n— By (cycle_state, direction) — avgR, winR, N —\n")
    grp = closed.groupby(["cycle_state", "direction"])["r_mult"].agg(
        N="count", avgR="mean", sumR="sum",
        winR=lambda x: (x > 0).mean()
    ).reset_index()
    grp["avgR"] = grp["avgR"].round(3)
    grp["sumR"] = grp["sumR"].round(2)
    grp["winR"] = (grp["winR"] * 100).round(1)
    print(grp.to_string(index=False))

    print("\n— Filter projection (apply mult to taken R) —\n")
    closed = closed.copy()
    closed["mult"] = closed.apply(
        lambda r: r["mult_long"] if r["direction"] == "long" else r["mult_short"],
        axis=1
    )
    closed["r_filtered"] = closed["r_mult"] * closed["mult"]
    taken = closed[closed["mult"] > 0]
    skipped = closed[closed["mult"] == 0]
    print(f"  RAW       N={len(closed):>4}  ΣR={closed['r_mult'].sum():>+7.2f}  avgR={closed['r_mult'].mean():>+.3f}")
    print(f"  FILTERED  N_taken={len(taken):>4}  ΣR_scaled={closed['r_filtered'].sum():>+7.2f}  avgR_taken={taken['r_mult'].mean() if len(taken)>0 else 0:>+.3f}")
    print(f"  SKIPPED   N={len(skipped):>4}  ΣR_avoided={skipped['r_mult'].sum():>+6.2f} (positive = filter cost; negative = filter saved)")

    print("\n— By (direction) only — quick sanity —\n")
    by_dir = closed.groupby("direction")["r_mult"].agg(N="count", avgR="mean", sumR="sum",
                                                       winR=lambda x: (x > 0).mean()).reset_index()
    by_dir["avgR"] = by_dir["avgR"].round(3)
    by_dir["sumR"] = by_dir["sumR"].round(2)
    by_dir["winR"] = (by_dir["winR"] * 100).round(1)
    print(by_dir.to_string(index=False))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=str, default=str(DEFAULT_DB), help="Path to trades.db (opened READ-ONLY)")
    p.add_argument("--label", type=str, default="local", help="Label for the report (e.g. HL, KF, Nado, Pacifica)")
    args = p.parse_args()

    if not STATES_CSV.exists():
        sys.exit(f"States CSV not found: {STATES_CSV}\nRun observe.py --backfill 730 first.")

    states = pd.read_csv(STATES_CSV)
    trades = load_trades(Path(args.db).expanduser())
    trades = compute_r_multiple(trades)
    merged = join_states(trades, states)
    report(merged, args.label)

if __name__ == "__main__":
    main()
