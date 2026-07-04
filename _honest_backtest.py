""
from __future__ import annotations
import json
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

FEE_RT = {
    "hl": 0.0009,
    "kf": 0.001,
    "nado": 0.001,
    "pacifica": 0.0006,
    "binance": 0.001,
    "extended": 0.001,
    "ib": 0.0005,
}

FALLBACK_SLIP_PER_SIDE = 0.0024

LIQ_TIER_HIGH_USD = 2_000_000
LIQ_TIER_MID_USD = 300_000
LIQ_MULT_HIGH = 2.0
LIQ_MULT_MID = 1.5

@dataclass
class Signal:
    coin: str
    pattern: str
    direction: str
    entry_idx: int
    entry: float
    stop_loss: float
    rr: float | None
    detected_ts_ms: int

def _ensure_bot_imports():
    ""
    mirror_root = Path(os.path.expanduser("/app Support/HL/_live_bots"))
    for fb in ["hl", "pacifica_15m", "pacifica", "kf", "nado", "extended", "ib"]:
        p = mirror_root / fb
        if (p / "bot" / "patterns_v2.py").exists():
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
            return p
    raise RuntimeError("No live bot mirror found")

def load_ohlc(path: str):
    import pandas as pd
    with open(path) as f:
        obj = json.load(f)
    candles = obj.get("candles") if isinstance(obj, dict) else obj
    if not candles:
        return None
    df = pd.DataFrame(candles, columns=["ts_ms", "Open", "High", "Low", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df

def aggregate_tf(df, tf: str):
    import pandas as pd
    rule = {"15m": "15min", "1h": "1h", "4h": "4h", "1d": "1D"}[tf]
    d = df.set_index("time").resample(rule, label="left", closed="left").agg(
        Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
        Close=("Close", "last"), Volume=("Volume", "sum"),
    ).dropna().reset_index()
    return d

def generate_signals_patterns(df, df_higher, coin: str, tf: str,
                              sample_every: int = 1) -> list[Signal]:
    _ensure_bot_imports()
    from bot.patterns_v2 import detect_all_v2
    out = []
    for i in range(60, len(df) - 1, sample_every):
        ts = df["time"].iloc[i]
        df_h = df_higher[df_higher["time"] <= ts]
        if len(df_h) < 30:
            continue
        try:
            sigs = detect_all_v2(df.iloc[: i + 1], df_h, coin=coin, timeframe=tf)
        except Exception:
            continue
        if not sigs:
            continue
        sig = sigs[0]
        if sig.entry <= 0 or sig.stop_loss <= 0:
            continue
        out.append(Signal(
            coin=coin, pattern=sig.pattern, direction=sig.direction,
            entry_idx=int(i), entry=float(sig.entry),
            stop_loss=float(sig.stop_loss),
            rr=float(sig.rr) if sig.rr else None,
            detected_ts_ms=int(df["ts_ms"].iloc[i]),
        ))
    return out

def generate_signals_lsr(df, coin: str, **lsr_kwargs) -> list[Signal]:
    sys.path.insert(0, str(HERE))
    from lsr_detector import detect_lsr
    sigs = detect_lsr(df, coin=coin, **lsr_kwargs)
    return [
        Signal(coin=coin, pattern="lsr", direction=s.direction,
               entry_idx=int(s.bar_index), entry=float(s.entry),
               stop_loss=float(s.stop_loss), rr=None,
               detected_ts_ms=int(df["ts_ms"].iloc[int(s.bar_index)]))
        for s in sigs
    ]

def simulate_signal_exit_wick(signal: Signal, df, *,
                              buffer_pct: float = 0.003,
                              swing_k: int = 3,
                              swing_atr_mult: float = 1.0,
                              max_holding_bars: int = 200,
                              swings_cache=None):
    ""
    _ensure_bot_imports()
    from bot.swings import find_swings, SwingKind
    if swings_cache is None:
        swings_cache = find_swings(df, k=swing_k, min_atr_mult=swing_atr_mult)
    entry_idx = signal.entry_idx
    if entry_idx >= len(df) - 1:
        return entry_idx, float(df["Close"].iloc[entry_idx]), 0.0
    current_stop = signal.stop_loss
    risk = abs(signal.entry - signal.stop_loss)
    if risk <= 0:
        return entry_idx, signal.entry, 0.0
    swings_sorted = sorted(swings_cache, key=lambda s: s.idx)
    nptr = 0
    end_bar = min(entry_idx + max_holding_bars, len(df))
    L = df["Low"].values
    H = df["High"].values
    C = df["Close"].values
    for i in range(entry_idx + 1, end_bar):

        if signal.direction == "long" and L[i] <= current_stop:
            r = (current_stop - signal.entry) / risk
            return i, current_stop, float(r)
        if signal.direction == "short" and H[i] >= current_stop:
            r = (signal.entry - current_stop) / risk
            return i, current_stop, float(r)

        cutoff = i - swing_k
        while nptr < len(swings_sorted):
            s = swings_sorted[nptr]
            if s.idx > cutoff:
                break
            if s.idx > entry_idx:
                if signal.direction == "long" and s.kind == SwingKind.LOW:
                    cand = s.price * (1 - buffer_pct)
                    if cand > current_stop:
                        current_stop = cand
                elif signal.direction == "short" and s.kind == SwingKind.HIGH:
                    cand = s.price * (1 + buffer_pct)
                    if cand < current_stop:
                        current_stop = cand
            nptr += 1

    last = end_bar - 1
    exit_px = float(C[last])
    if signal.direction == "long":
        r = (exit_px - signal.entry) / risk
    else:
        r = (signal.entry - exit_px) / risk
    return last, exit_px, float(r)

def apply_costs(R_gross: float, *, entry: float, stop_loss: float,
                exchange: str, slip_per_side: float | None = None) -> float:
    ""
    stop_pct = abs(entry - stop_loss) / entry if entry else 0.0
    if stop_pct <= 0:
        return R_gross
    fee_rt = FEE_RT.get(exchange.lower(), 0.001)
    slip = slip_per_side if slip_per_side is not None else FALLBACK_SLIP_PER_SIDE
    drag = (fee_rt + 2 * slip) / stop_pct
    return R_gross - drag

def simulate_portfolio(trades: list[dict], *,
                       initial_equity: float = 50000.0,
                       risk_per_trade: float = 0.01,
                       mm_cap_pct: float = 0.50,
                       maint_rate: float = 0.005,
                       exchange: str = "kf") -> dict:
    ""
    import pandas as pd
    if not trades:
        return {
            "n_in": 0, "accepted": 0, "rejected_by_mm": 0,
            "final_equity": initial_equity, "sum_R_net": 0.0,
            "max_dd_pct": 0.0, "equity_curve": [],
        }
    sorted_trades = sorted(trades, key=lambda t: t["detected_ts_ms"])

    eq = initial_equity
    peak = eq
    max_dd = 0.0
    accepted = []
    rejected = 0
    open_positions: dict[str, dict] = {}
    fee_rt = FEE_RT.get(exchange.lower(), 0.001)
    equity_curve = []

    mm_samples: list[tuple[int, float]] = []
    mm_peak = 0.0

    def _sample_mm(now_ts: int):
        cur_margin = sum(p["margin"] for p in open_positions.values())
        mm = (cur_margin / max(eq, 1.0)) * 100
        mm_samples.append((now_ts, mm))
        nonlocal mm_peak
        if mm > mm_peak:
            mm_peak = mm

    def close_due(now_ts: int):
        ""
        nonlocal eq, peak, max_dd
        to_close = [c for c, p in open_positions.items() if p["close_ts"] <= now_ts]
        for c in to_close:
            p = open_positions.pop(c)
            eq *= (1 + risk_per_trade * p["R_net"])
            if eq > peak:
                peak = eq
            else:
                dd = (peak - eq) / peak * 100
                if dd > max_dd:
                    max_dd = dd

    for t in sorted_trades:
        now_ts = t["detected_ts_ms"]
        close_due(now_ts)

        if t["coin"] in open_positions:
            rejected += 1
            continue

        notional_target = eq * risk_per_trade / max(abs(t["entry"] - t["stop_loss"]) / t["entry"], 1e-6)

        notional = min(notional_target, eq * 10)
        new_margin = notional * maint_rate
        open_margin_sum = sum(p["margin"] for p in open_positions.values())
        future_mm_pct = (open_margin_sum + new_margin) / max(eq, 1.0)
        if future_mm_pct > mm_cap_pct:
            rejected += 1
            continue

        open_positions[t["coin"]] = {
            "entry": t["entry"], "stop": t["stop_loss"],
            "margin": new_margin, "R_net": t["R_net"],
            "close_ts": t.get("exit_ts_ms", now_ts),
        }
        accepted.append(t)
        equity_curve.append((now_ts, eq))
        _sample_mm(now_ts)

    final_ts = max([p["close_ts"] for p in open_positions.values()] + [now_ts])
    close_due(final_ts)

    sum_R = sum(t["R_net"] for t in accepted)
    avg_mm_pct = (sum(m for _, m in mm_samples) / len(mm_samples)) if mm_samples else 0.0
    return {
        "n_in": len(sorted_trades),
        "accepted": len(accepted),
        "rejected_by_mm": rejected,
        "final_equity": eq,
        "sum_R_net": sum_R,
        "max_dd_pct": max_dd,
        "avg_mm_pct": float(avg_mm_pct),
        "peak_mm_pct": float(mm_peak),
        "equity_curve": equity_curve,
    }

_BTC_MACRO_CACHE: dict | None = None

def compute_btc_macro_series(ema_period_weeks: int = 13,
                              momentum_lookback_weeks: int = 4):
    ""
    global _BTC_MACRO_CACHE
    if _BTC_MACRO_CACHE is not None:
        return _BTC_MACRO_CACHE
    import pandas as pd
    df = load_ohlc("/app/BTC.json")
    if df is None or df.empty:
        raise RuntimeError("BTC data missing for macro gate")
    w = df.set_index("time").resample("1W", label="left", closed="left").agg(
        Close=("Close", "last"),
    ).dropna().reset_index()
    w["time_ms"] = _ts_ms(w["time"])
    w["ema"] = w["Close"].ewm(span=ema_period_weeks, adjust=False).mean()
    w["mom_pct"] = w["Close"] / w["Close"].shift(momentum_lookback_weeks) - 1
    w["regime_simple"] = (w["Close"] > w["ema"]).map({True: "up", False: "down"})
    def _two_layer(row):
        if row["Close"] > row["ema"] and (row["mom_pct"] or 0) > 0:
            return "up"
        if row["Close"] < row["ema"] and (row["mom_pct"] or 0) < 0:
            return "down"
        return "neutral"
    w["regime_two_layer"] = w.apply(_two_layer, axis=1)
    _BTC_MACRO_CACHE = w
    return w

def btc_macro_at(ts_ms: int, mode: str = "two_layer") -> str:
    ""
    w = compute_btc_macro_series()
    col = "regime_simple" if mode == "simple" else "regime_two_layer"

    idx = w["time_ms"].searchsorted(ts_ms, side="right") - 1
    if idx < 0:
        return "neutral"
    return str(w[col].iloc[idx])

TOP_VOL_BASKET = [

    "BTC", "ETH", "XRP", "ZEC", "DOGE", "AAVE", "PAXG", "SOL",
]
TOP_VOL_BASKET_SRC_DIR = "<REMOVED>"

def _ts_ms(series):
    ""
    raw = series.astype("int64")
    sample = int(raw.iloc[0]) if len(raw) else 0

    if sample > 10**16:
        return raw // 10**6
    if sample > 10**13:
        return raw // 10**3
    return raw

def top_vol_basket_benchmark(period_start_ms: int, period_end_ms: int,
                              initial_eq: float = 50000.0,
                              coins: list[str] | None = None,
                              src_dir: str | None = None) -> dict:
    ""
    import pandas as pd
    coins = coins or TOP_VOL_BASKET
    src_dir = src_dir or TOP_VOL_BASKET_SRC_DIR
    returns = []
    breakdown = []
    for coin in coins:
        path = Path(src_dir) / f"{coin}.json"
        if not path.exists():
            breakdown.append((coin, None, "no_file"))
            continue
        df = load_ohlc(str(path))
        if df is None or df.empty:
            breakdown.append((coin, None, "no_data"))
            continue
        if "ts_ms" not in df.columns:
            df["ts_ms"] = _ts_ms(df["time"])
        d = df[(df["ts_ms"] >= period_start_ms) & (df["ts_ms"] <= period_end_ms)]
        if len(d) < 2:
            breakdown.append((coin, None, "no_overlap"))
            continue
        ret = float(d["Close"].iloc[-1] / d["Close"].iloc[0] - 1)
        returns.append(ret)
        breakdown.append((coin, ret * 100, "ok"))
    if not returns:
        return {"final_equity": initial_eq, "return_pct": 0.0,
                "n_coins": 0, "breakdown": breakdown}
    avg_return = sum(returns) / len(returns)
    median_return = sorted(returns)[len(returns) // 2]
    return {
        "final_equity": initial_eq * (1 + avg_return),
        "return_pct": float(avg_return * 100),
        "median_return_pct": float(median_return * 100),
        "n_coins": len(returns),
        "min_return_pct": float(min(returns) * 100),
        "max_return_pct": float(max(returns) * 100),
        "breakdown": breakdown,
    }

def universe_benchmark(coin_paths: list[str], period_start_ms: int,
                       period_end_ms: int,
                       initial_eq: float = 50000.0) -> dict:
    import pandas as pd
    returns = []
    n_coins_used = 0
    for p in coin_paths:
        df = load_ohlc(p)
        if df is None or df.empty:
            continue
        if "ts_ms" not in df.columns:
            df["ts_ms"] = _ts_ms(df["time"])
        d = df[(df["ts_ms"] >= period_start_ms) & (df["ts_ms"] <= period_end_ms)]
        if len(d) < 2:
            continue
        ret = float(d["Close"].iloc[-1] / d["Close"].iloc[0] - 1)
        returns.append(ret)
        n_coins_used += 1
    if not returns:
        return {"final_equity": initial_eq, "return_pct": 0.0, "n_coins": 0}
    avg_return = sum(returns) / len(returns)
    return {
        "final_equity": initial_eq * (1 + avg_return),
        "return_pct": float(avg_return * 100),
        "n_coins": n_coins_used,
    }

def btc_benchmark(*args, **kwargs):
    raise DeprecationWarning(
        "btc_benchmark deprecated. Use top_vol_basket_benchmark "
        "(canonical apples-to-apples cross-strategy benchmark)."
    )
