""
from __future__ import annotations
import os, sys, json, glob, time, argparse, warnings
from collections import defaultdict
from pathlib import Path

warnings.filterwarnings("ignore")

HL_ROOT = os.environ.get("HL_ROOT", "/app")
DATA_DIR = os.path.join(HL_ROOT, "data")

sys.path.insert(0, os.path.join(HL_ROOT, "scripts"))
from _live_env import load_live_env, load_env_file

ENV_FILE_OVERRIDE = os.environ.get("HL_ENV_FILE", "").strip()
if ENV_FILE_OVERRIDE:
    ENV_SOURCE = f"file:{ENV_FILE_OVERRIDE}"
    load_env_file(ENV_FILE_OVERRIDE)
else:
    ENV_SOURCE = "live:n7a0ff"
    load_live_env("hl")

CANDLE_DIR = os.path.join(DATA_DIR, os.environ.get("HL_CANDLE_SUBDIR", "hl_1h_full"))
SLIPPAGE_PATH = os.path.join(DATA_DIR, "hl_slippage.json")

def _disk_universe():
    coins = []
    for p in sorted(glob.glob(os.path.join(CANDLE_DIR, "*.json"))):
        n = os.path.basename(p)[:-5]
        if n.startswith("._"):
            continue
        coins.append(n)
    return coins

DISK_COINS = _disk_universe()
os.environ["COINS"] = ",".join(DISK_COINS)

sys.path.insert(0, os.path.join(HL_ROOT, "hyperliquid_bot"))
sys.path.insert(0, os.path.join(HL_ROOT, "scripts"))

import pandas as pd
import numpy as np

from _data_loader import load_prod, load_slippage, PROD_WORKING_TF, PROD_HIGHER_TF

from bot.config import (
    Settings, PATTERN_MIN_RR,
    FORCE_LONG_COINS, FORCE_SHORT_COINS,
)
from bot.patterns_v2 import detect_all_v2
from bot.vstop_structure import find_structure_exit
from bot.swings import find_swings
from bot.risk import required_rr, is_btc_regime_blocked, is_funding_blocked
from bot.trader import cold_combo_risk_mult

import honest_replay_hl as hr

from vsb_detector import detect_vsb

SETTINGS = Settings.from_env()
ACCOUNT = float(os.environ.get("ACCOUNT_USD", "0"))
HL_FEE_RT = 0.0009
STRUCT_BUF = SETTINGS.struct_buffer_pct
MM_CAP = float(os.getenv("MAX_MM_PCT", os.getenv("MAX_MARGIN_USED_PCT", "0.50")))
RISK_PCT = SETTINGS.risk_per_trade

VSB_KWARGS = dict(
    bb_period=20, bb_std=2.0,
    kc_period=20, kc_atr_mult=2.0,
    min_compression_bars=6,
    breakout_buffer_atr=0.0,
    bias_ema_period=50,
    sl_atr_mult=1.5,
    min_atr_pct=0.002,
)

def _xyz_strip(coin_filename):
    return coin_filename[4:] if coin_filename.startswith("xyz_") else coin_filename

def _vsb_to_sig(v, projected_target_mult: float = 1.0):
    ""
    risk = abs(v.entry - v.stop_loss)
    if risk <= 0:
        return None

    kc_width_estimate = (2 * VSB_KWARGS["kc_atr_mult"] / VSB_KWARGS["sl_atr_mult"]) * risk
    rr = projected_target_mult * kc_width_estimate / risk

    return {
        "entry": v.entry,
        "stop_loss": v.stop_loss,
        "direction": v.direction,
        "pattern": f"vsb_{v.direction}",
        "rr": float(rr),
        "higher_trend": "unknown",
        "bar_index": v.bar_index,
        "detected_at": v.detected_at,
    }

def scan_coin_combined(path: str, slip_map: dict) -> list[dict]:
    coin_file = os.path.basename(path)[:-5]
    df, df_h = load_prod(path)
    if df is None:
        return []
    coin = coin_file
    coin_for_force = _xyz_strip(coin_file).upper()
    coin_for_slip = _xyz_strip(coin_file)
    slip = slip_map.get(coin_for_slip, slip_map.get(coin_file, 0.002))

    vsb_sigs_all = detect_vsb(df, coin, **VSB_KWARGS)
    vsb_by_idx: dict[int, "VSBSignal"] = {v.bar_index: v for v in vsb_sigs_all}

    raw_signals: list[dict] = []
    open_until_idx = None

    HIP3_MARKET_HOURS_ONLY = os.getenv("HIP3_MARKET_HOURS_ONLY", "0") == "1"
    HIP3_MIN_SL_PCT = float(os.getenv("HIP3_MIN_SL_PCT", "0.015"))

    for i in range(60, len(df) - 1):
        ts = df["time"].iloc[i]
        if open_until_idx is not None and i < open_until_idx:
            continue
        df_higher = df_h[df_h["time"] <= ts]
        if df_higher.empty or len(df_higher) < 30:
            continue
        df_curr = df.iloc[: i + 1]

        try:
            existing_sigs = detect_all_v2(df_curr, df_higher, coin=coin, timeframe=PROD_WORKING_TF)
        except Exception:
            existing_sigs = []

        candidate_sigs = []
        for s in existing_sigs:
            candidate_sigs.append({
                "entry": s.entry, "stop_loss": s.stop_loss,
                "direction": s.direction, "pattern": s.pattern,
                "rr": float(s.rr),
                "higher_trend": s.higher_trend,
                "_source": "existing",
                "_sig_obj": s,
            })
        if i in vsb_by_idx:
            v = vsb_by_idx[i]
            converted = _vsb_to_sig(v)
            if converted is not None:
                converted["_source"] = "vsb"
                candidate_sigs.append(converted)

        if not candidate_sigs:
            continue

        for sig in candidate_sigs:
            pattern = sig["pattern"]
            direction = sig["direction"]

            if coin_for_force in FORCE_LONG_COINS and direction == "short":
                continue
            if coin_for_force in FORCE_SHORT_COINS and direction == "long":
                continue

            sig_coin_name = ("xyz:" + coin_file[4:]) if coin_file.startswith("xyz_") else coin_file
            if sig_coin_name.startswith("xyz:") and HIP3_MARKET_HOURS_ONLY:
                ts_utc = pd.Timestamp(ts).tz_convert("UTC") if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts).tz_localize("UTC")
                is_weekend = ts_utc.weekday() >= 5
                in_us_hours = (
                    (ts_utc.hour > 14 or (ts_utc.hour == 14 and ts_utc.minute >= 30))
                    and ts_utc.hour < 21
                )
                if is_weekend or not in_us_hours:
                    continue
            if sig_coin_name.startswith("xyz:"):
                sl_dist_pct = abs(sig["entry"] - sig["stop_loss"]) / sig["entry"] if sig["entry"] > 0 else 0
                if sl_dist_pct < HIP3_MIN_SL_PCT:
                    continue

            btc_blocked, _ = is_btc_regime_blocked(pattern, sig_coin_name, hr._btc_trend_at(ts))
            if btc_blocked:
                continue

            funding_hourly = hr._funding_at(coin_for_slip, ts)
            if is_funding_blocked(funding_hourly, direction, SETTINGS.funding_block_threshold):
                continue

            higher_trend = (
                "long" if sig["higher_trend"] == "up"
                else ("short" if sig["higher_trend"] == "down" else "unknown")
            )
            try:
                rr_min = required_rr(direction, higher_trend, SETTINGS)
            except Exception:
                rr_min = SETTINGS.min_rr
            pat_rr = PATTERN_MIN_RR.get(pattern)
            if pat_rr is not None:
                rr_min = max(rr_min, pat_rr)
            if sig["rr"] < rr_min:
                continue

            stop_pct_pre = abs(sig["entry"] - sig["stop_loss"]) / sig["entry"] if sig["entry"] > 0 else 0.0
            if stop_pct_pre > 0:
                drag_R = (HL_FEE_RT + 2 * slip) / stop_pct_pre
                if (sig["rr"] - drag_R) < SETTINGS.min_rr:
                    continue

            try:
                exit_idx, exit_px, _r = hr.find_struct_vstop_exit(
                    df, i, direction, sig["stop_loss"],
                    buffer_pct=STRUCT_BUF, max_holding_bars=200,
                )
            except Exception:
                continue
            risk_unit = abs(sig["entry"] - sig["stop_loss"])
            if risk_unit <= 0:
                continue

            cold_mult, _ = cold_combo_risk_mult(pattern, sig_coin_name)
            risk_dollars = ACCOUNT * RISK_PCT * cold_mult
            stop_pct = risk_unit / sig["entry"]
            if stop_pct <= 0:
                continue
            notional = risk_dollars / stop_pct
            pnl_dir = ((exit_px - sig["entry"]) if direction == "long"
                       else (sig["entry"] - exit_px))
            pnl_R_gross = pnl_dir / risk_unit
            fee_R = (notional * (HL_FEE_RT + 2 * slip * 1.5)) / risk_dollars
            pnl_R_net = pnl_R_gross - fee_R

            raw_signals.append({
                "coin": coin_file,
                "pattern": pattern,
                "source": sig["_source"],
                "direction": direction,
                "open_ts": str(ts),
                "close_ts": str(df["time"].iloc[exit_idx]),
                "i": int(i),
                "exit_idx": int(exit_idx),
                "entry": float(sig["entry"]),
                "stop_loss": float(sig["stop_loss"]),
                "exit_px": float(exit_px),
                "rr": float(sig["rr"]),
                "stop_pct": float(stop_pct),
                "notional": float(notional),
                "pnl_R_gross": float(pnl_R_gross),
                "fee_R": float(fee_R),
                "pnl_R_net": float(pnl_R_net),
                "hold_bars": int(exit_idx - i),
            })

            open_until_idx = exit_idx
            break

    return raw_signals

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(DATA_DIR, "honest_replay", "hl_combined.json"))
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    print(f"Universe: {len(DISK_COINS)} coins, env_source={ENV_SOURCE}")
    slip_map = load_slippage(SLIPPAGE_PATH)

    hr._build_btc_trend_series()
    hr._build_funding_maps()

    paths = sorted(glob.glob(os.path.join(CANDLE_DIR, "*.json")))
    paths = [p for p in paths if not os.path.basename(p).startswith("._")]

    all_trades = []
    t0 = time.time()
    for idx, p in enumerate(paths, 1):
        coin = os.path.basename(p)[:-5]
        try:
            tr = scan_coin_combined(p, slip_map)
        except Exception as e:
            print(f"  {coin}: error {e}", file=sys.stderr)
            continue
        all_trades.extend(tr)
        if idx % 25 == 0 or idx == len(paths):
            elapsed = time.time() - t0
            print(f"  {idx}/{len(paths)} {coin:<12s} cum={len(all_trades):4d}  elapsed={elapsed:.0f}s")

    print(f"\nTotal: {len(all_trades)} trades from {len(paths)} coins, {time.time()-t0:.0f}s")

    by_source = defaultdict(list)
    by_pattern = defaultdict(list)
    for t in all_trades:
        by_source[t["source"]].append(t["pnl_R_net"])
        by_pattern[t["pattern"]].append(t["pnl_R_net"])

    print("\nBy source:")
    for src, rs in by_source.items():
        if rs:
            print(f"  {src:<10s}  n={len(rs):4d}  avgR={sum(rs)/len(rs):+.4f}  sumR={sum(rs):+.2f}  win={sum(1 for r in rs if r>0)/len(rs):.1%}")

    print("\nBy pattern:")
    for pat, rs in sorted(by_pattern.items(), key=lambda x: -sum(x[1])):
        print(f"  {pat:<25s} n={len(rs):4d}  avgR={sum(rs)/len(rs):+.4f}  sumR={sum(rs):+.2f}  win={sum(1 for r in rs if r>0)/len(rs):.1%}")

    out_dir = os.path.dirname(args.out)
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            "env_source": ENV_SOURCE,
            "candle_dir": CANDLE_DIR,
            "n_coins": len(paths),
            "n_trades": len(all_trades),
            "vsb_kwargs": VSB_KWARGS,
            "by_source": {k: {"n": len(v), "avgR": sum(v)/len(v) if v else 0,
                              "sumR": sum(v),
                              "winR": sum(1 for r in v if r>0)/len(v) if v else 0}
                          for k, v in by_source.items()},
            "by_pattern": {k: {"n": len(v), "avgR": sum(v)/len(v) if v else 0,
                               "sumR": sum(v),
                               "winR": sum(1 for r in v if r>0)/len(v) if v else 0}
                           for k, v in by_pattern.items()},
            "trades": all_trades,
        }, f, indent=2, default=str)
    print(f"\nSaved → {args.out}")

if __name__ == "__main__":
    main()
