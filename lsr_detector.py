""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd
import numpy as np

@dataclass
class LSRSignal:
    entry: float
    stop_loss: float
    direction: str
    bar_index: int
    detected_at: pd.Timestamp

def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    pc = c.shift(1)
    tr = pd.concat([(h - l), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()

def detect_lsr(
    df: pd.DataFrame,
    coin: str | None = None,
    lookback: int = 20,
    wick_atr_mult: float = 0.3,
    sl_buffer_atr: float = 0.2,
    atr_period: int = 14,
) -> list[LSRSignal]:
    if df is None or len(df) < max(lookback, atr_period) + 2:
        return []
    H = df["High"].values
    L = df["Low"].values
    O = df["Open"].values
    C = df["Close"].values
    atr = _atr(df, period=atr_period).values
    out: list[LSRSignal] = []

    start = max(lookback, atr_period)
    for i in range(start, len(df)):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue

        prev_hi = H[i - lookback:i].max()
        prev_lo = L[i - lookback:i].min()
        body_top = max(C[i], O[i])
        body_bot = min(C[i], O[i])

        if H[i] > prev_hi and C[i] < prev_hi:
            wick_top = H[i] - body_top
            if wick_top >= wick_atr_mult * a:
                entry = float(C[i])
                sl = float(H[i] + sl_buffer_atr * a)
                if sl > entry:
                    out.append(LSRSignal(
                        entry=entry, stop_loss=sl, direction="short",
                        bar_index=int(i), detected_at=df["time"].iloc[i],
                    ))
                    continue

        if L[i] < prev_lo and C[i] > prev_lo:
            wick_bot = body_bot - L[i]
            if wick_bot >= wick_atr_mult * a:
                entry = float(C[i])
                sl = float(L[i] - sl_buffer_atr * a)
                if sl < entry:
                    out.append(LSRSignal(
                        entry=entry, stop_loss=sl, direction="long",
                        bar_index=int(i), detected_at=df["time"].iloc[i],
                    ))

    return out

if __name__ == "__main__":
    import json, glob, os
    sample = sorted(glob.glob("/app*.json"))[:1]
    if not sample:
        raise SystemExit("no candles")
    d = json.load(open(sample[0]))
    cs = d.get("candles_1h") or d.get("candles")
    df = pd.DataFrame(cs, columns=["time", "Open", "High", "Low", "Close", "Volume"])
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    sigs = detect_lsr(df, coin=os.path.basename(sample[0])[:-5])
    print(f"{os.path.basename(sample[0])}: {len(sigs)} signals over {len(df)} bars")
    for s in sigs[:5]:
        print(" ", s)
