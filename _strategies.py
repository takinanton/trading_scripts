""
from __future__ import annotations
import os, sys
import pandas as pd

for p in ['/app',
          '/app',
          '/app',
          '/app',
          '/app',
          '/app']:
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from _data_loader import load_prod, load_at_tf, load_slippage

PROD_ENV = {
    'RISK_PER_TRADE': '0.01', 'MIN_RR': '1.1', 'MIN_RR_COUNTERTREND': '1.1',
    'LOW_LEV_MIN_RR': '1.5', 'MID_LEV_MIN_RR': '1.1',
    'LOW_LEV_THRESHOLD': '3', 'MID_LEV_THRESHOLD': '5',
    'PATTERN_MIN_RR': 'flag_short:1.5',
    'PREMIUM_RISK_MULT': '2.5', 'PREMIUM_EXTREMUM_WINDOW': '5',
    'ATR_REGIME_THRESHOLD': '0.7', 'STRUCT_BUFFER_PCT': '0.003',
    'MAX_OPENS_PER_DAY': '999', 'MAX_OPENS_PER_CYCLE': '999',
    'MAX_NET_POSITIONS': '30', 'INITIAL_BUFFER_PCT': '0.0001',
    'QF_VOL_USD_MIN': '0',
}
for k, v in PROD_ENV.items():
    os.environ.setdefault(k, v)

ACCOUNT = 50_000
LEV = 10
FEE_RT = 0.0010
PREMIUM_MULT = 2.5

def gen_pattern_trades(path: str, slip_map: dict, settings,
                       pattern_min_rr_map: dict,
                       extra_filter=None) -> list[dict]:
    ""
    from bot.patterns_v2 import detect_all_v2
    from bot.vstop import find_struct_vstop_exit
    from bot.risk import required_rr
    from bot.oscillators import is_premium_signal

    coin = (os.path.basename(path)
            .replace('_USD_USD.json', '')
            .replace('.json', ''))
    df, df_h = load_prod(path)
    if df is None: return []
    slip = slip_map.get(coin, 0.002)
    trades: list[dict] = []
    open_until = None

    for i in range(60, len(df) - 1):
        ts = df['time'].iloc[i]
        if open_until is not None and ts < open_until: continue
        df_higher = df_h[df_h['time'] <= ts]
        if df_higher.empty or len(df_higher) < 30: continue
        df_curr = df.iloc[:i + 1]
        try:
            sigs = detect_all_v2(df_curr, df_higher, coin=coin, timeframe='4h')
        except Exception:
            continue
        if not sigs: continue
        sig = sigs[0]
        higher_trend = ('long' if sig.higher_trend == 'up'
                        else ('short' if sig.higher_trend == 'down' else 'unknown'))
        try:
            rr_min = required_rr(sig.direction, higher_trend, settings)
        except Exception:
            rr_min = settings.min_rr
        pattern_rr = pattern_min_rr_map.get(sig.pattern)
        if pattern_rr is not None: rr_min = max(rr_min, pattern_rr)
        if sig.rr < rr_min: continue

        if extra_filter is not None and not extra_filter(df, i, sig):
            continue

        try:
            exit_idx, exit_px, _ = find_struct_vstop_exit(
                df, i, sig.direction, sig.stop_loss,
                buffer_pct=0.003, max_holding_bars=200)
        except Exception:
            continue
        risk = abs(sig.entry - sig.stop_loss)
        if risk <= 0: continue
        stop_pct = risk / sig.entry
        try:
            ip = is_premium_signal(sig, df_curr, df_higher, extremum_window=5)
        except Exception:
            ip = False
        rmult = PREMIUM_MULT if ip else 1.0
        notional = ACCOUNT * 0.01 * rmult / stop_pct
        pnl_dir = ((exit_px - sig.entry) if sig.direction == 'long'
                   else (sig.entry - exit_px))
        pnl_R_gross = pnl_dir / risk
        fee_R = (notional * (FEE_RT + 2 * slip)) / (ACCOUNT * 0.01 * rmult)
        trades.append({
            'pattern': sig.pattern, 'coin': coin, 'direction': sig.direction,
            'is_premium': bool(ip), 'source': 'pattern',
            'open_ts': str(ts), 'close_ts': str(df['time'].iloc[exit_idx]),
            'pnl_R_net': float(pnl_R_gross - fee_R), 'risk_mult': float(rmult),
            'stop_pct': float(stop_pct), 'notional': float(notional),
            'rr': float(sig.rr),
        })
        open_until = df['time'].iloc[exit_idx]
    return trades

def generate_all_trades(path: str, slip_map: dict, settings,
                        pattern_min_rr_map: dict,
                        extra_filter=None,
                        include_patterns: bool = True) -> list[dict]:
    ""
    out = []
    if include_patterns:
        out.extend(gen_pattern_trades(path, slip_map, settings,
                                      pattern_min_rr_map,
                                      extra_filter=extra_filter))
    return out
