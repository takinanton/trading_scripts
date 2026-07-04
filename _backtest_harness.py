""
from __future__ import annotations
import os
import sys
from typing import Callable

import pandas as pd

HL_BASE = os.environ.get('HL_BASE', '/app')
if f'{HL_BASE}/hyperliquid_bot' not in sys.path:
    sys.path.insert(0, f'{HL_BASE}/hyperliquid_bot')
if f'{HL_BASE}/scripts' not in sys.path:
    sys.path.insert(0, f'{HL_BASE}/scripts')

from _data_loader import PROD_WORKING_TF, PROD_HIGHER_TF

class FakeClient:
    ""
    def __init__(self, df_w: pd.DataFrame, df_h: pd.DataFrame,
                 btc_df_w: pd.DataFrame | None = None,
                 btc_df_h: pd.DataFrame | None = None,
                 ticker: str | None = None,
                 btc_ticker: str = 'BTC'):
        self.df_w = df_w
        self.df_h = df_h
        self.btc_df_w = btc_df_w
        self.btc_df_h = btc_df_h
        self.ticker = ticker
        self.btc_ticker = btc_ticker
        self.idx = 0

    def candles(self, coin: str, tf: str) -> pd.DataFrame:
        if coin == self.btc_ticker and self.btc_df_w is not None:
            df_w_src = self.btc_df_w
            df_h_src = self.btc_df_h
        else:
            df_w_src = self.df_w
            df_h_src = self.df_h

        cur_t = self.df_w['time'].iloc[self.idx]
        if tf == PROD_WORKING_TF:

            return df_w_src.iloc[:self.idx + 1].reset_index(drop=True) \
                if df_w_src is self.df_w \
                else df_w_src[df_w_src['time'] <= cur_t].reset_index(drop=True)

        return df_h_src[df_h_src['time'] <= cur_t].reset_index(drop=True)

    def funding_rate(self, coin: str) -> float:
        return 0.0

def build_btc_trend_fn(btc_w: pd.DataFrame, btc_h: pd.DataFrame,
                        coin_w_times: pd.Series) -> Callable[[int], str]:
    ""
    from bot.risk import higher_tf_trend

    trends = []
    btc_h_times = pd.to_datetime(btc_h['time'], utc=True)
    btc_h_close = btc_h['Close'].values
    for ts in coin_w_times:

        mask = btc_h_times <= ts
        if not mask.any() or mask.sum() < 200:
            trends.append('unknown')
            continue
        sub = btc_h.iloc[:mask.sum()]
        try:
            tr = higher_tf_trend(sub)
        except Exception:
            tr = 'unknown'
        trends.append(tr)
    arr = pd.Series(trends)
    def fn(i: int) -> str:
        return arr.iloc[i] if 0 <= i < len(arr) else 'unknown'
    return fn

def _find_exit_struct_higher_tf(df_w: pd.DataFrame, df_h: pd.DataFrame,
                                  entry_idx_w: int, direction: str,
                                  initial_stop: float,
                                  buffer_pct: float = 0.003,
                                  max_holding_bars_w: int = 480) -> tuple[int, float, str]:
    ""
    from bot.swings import find_swings, SwingKind

    end = min(entry_idx_w + max_holding_bars_w, len(df_w) - 1)
    current_stop = float(initial_stop)
    initial_unchanged = True
    entry_time = df_w['time'].iloc[entry_idx_w]
    if hasattr(entry_time, 'tzinfo') and entry_time.tzinfo is None:
        entry_time = entry_time.tz_localize('UTC') if hasattr(entry_time, 'tz_localize') else entry_time

    df_h_times = df_h['time'].values

    for i in range(entry_idx_w + 1, end + 1):
        cur_t = df_w['time'].iloc[i]

        h_mask_n = (df_h_times <= cur_t.to_datetime64()).sum() if hasattr(cur_t, 'to_datetime64') else (df_h_times <= cur_t).sum()
        if h_mask_n >= 20:
            df_h_slice = df_h.iloc[:h_mask_n]
            try:
                swings = find_swings(df_h_slice, k=3, min_atr_mult=1.0)
            except Exception:
                swings = []
            confirmed_cutoff = len(df_h_slice) - 4
            new_candidate = current_stop
            for s in swings:
                if s.idx > confirmed_cutoff:
                    continue
                s_time = s.time if (hasattr(s.time, 'tzinfo') and s.time.tzinfo is not None) else (
                    s.time.tz_localize('UTC') if hasattr(s.time, 'tz_localize') else s.time)
                try:
                    if s_time <= entry_time:
                        continue
                except Exception:
                    pass
                if direction == 'long' and s.kind == SwingKind.LOW:
                    cand = s.price * (1 - buffer_pct)
                    if cand > new_candidate:
                        new_candidate = cand
                elif direction == 'short' and s.kind == SwingKind.HIGH:
                    cand = s.price * (1 + buffer_pct)
                    if cand < new_candidate:
                        new_candidate = cand

            if new_candidate == current_stop:
                try:
                    from bot.swings import atr as _atr
                    atr_val = float(_atr(df_h_slice, 14).iloc[-1])
                    last_close = float(df_h_slice['Close'].iloc[-1])
                    atr_mult = float(os.environ.get('VSTOP_ATR_MULT', '2.5'))
                    if direction == 'long':
                        atr_stop = last_close - atr_mult * atr_val
                        if atr_stop > new_candidate:
                            new_candidate = atr_stop
                    else:
                        atr_stop = last_close + atr_mult * atr_val
                        if atr_stop < new_candidate:
                            new_candidate = atr_stop
                except Exception:
                    pass
            if new_candidate != current_stop:
                initial_unchanged = False
                current_stop = new_candidate

        bar = df_w.iloc[i]
        if direction == 'long' and bar['Low'] <= current_stop:
            reason = 'sl_hit' if initial_unchanged else 'vstop_struct'
            return i, float(current_stop), reason
        if direction == 'short' and bar['High'] >= current_stop:
            reason = 'sl_hit' if initial_unchanged else 'vstop_struct'
            return i, float(current_stop), reason

    return end, float(df_w['Close'].iloc[end]), 'timeout'

def simulate_coin(coin: str, df_w: pd.DataFrame, df_h: pd.DataFrame,
                  settings, btc_trend_fn: Callable[[int], str],
                  slip_per_side: float, fee_rt: float, slip_margin: float,
                  account: float = 50_000.0,
                  btc_df_w: pd.DataFrame | None = None,
                  btc_df_h: pd.DataFrame | None = None,
                  account_pct: float = 0.01,
                  ) -> list[dict]:
    ""
    from bot.main import _collect_signals

    _btc_ticker = os.environ.get('BTC_REGIME_TICKER', 'BTC') or 'BTC'
    fake = FakeClient(df_w, df_h, btc_df_w, btc_df_h, ticker=coin,
                       btc_ticker=_btc_ticker)
    rt_cost = fee_rt + 2 * slip_per_side * slip_margin
    risk_dollars = account * account_pct

    trades = []
    open_until_idx = -1

    n_bars = len(df_w)
    for i in range(60, n_bars - 1):
        if i <= open_until_idx:
            continue
        fake.idx = i
        try:
            sigs = _collect_signals(fake, settings, coin, btc_trend_fn(i))
        except Exception:
            continue
        if not sigs:
            continue

        for sig_tuple in sigs:
            if len(sig_tuple) == 4:
                sig, funding, higher_trend_str, premium = sig_tuple
            else:
                sig, funding, higher_trend_str = sig_tuple
                premium = False
            risk = abs(sig.entry - sig.stop_loss)
            if risk <= 0:
                continue
            stop_pct = risk / sig.entry

            try:
                from bot.risk import required_rr
                _ht = sig.higher_trend if hasattr(sig, 'higher_trend') else 'unknown'
                rr_min = required_rr(sig.direction, _ht, settings)
            except Exception:
                rr_min = getattr(settings, 'min_rr', 0.9)

            _drag_rt = fee_rt + 2 * slip_per_side * slip_margin
            drag_R = _drag_rt / stop_pct if stop_pct > 0 else 9.99
            if (sig.rr - drag_R) < rr_min:
                continue
            try:

                from bot.vstop import find_struct_vstop_exit
                if PROD_WORKING_TF == '4h':
                    exit_idx, exit_px, _ = find_struct_vstop_exit(
                        df_w, i, sig.direction, sig.stop_loss,
                        buffer_pct=getattr(settings, 'struct_buffer_pct', 0.003),
                        max_holding_bars=200,
                    )
                else:

                    exit_idx, exit_px, _ = _find_exit_struct_higher_tf(
                        df_w, df_h, i, sig.direction, sig.stop_loss,
                        buffer_pct=getattr(settings, 'struct_buffer_pct', 0.003),
                        max_holding_bars_w=480,
                    )
            except Exception:
                continue
            rmult = 1.0
            notional = risk_dollars * rmult / stop_pct
            pnl_dir = ((exit_px - sig.entry) if sig.direction == 'long'
                       else (sig.entry - exit_px))
            pnl_R_gross = pnl_dir / risk
            fee_R = (notional * rt_cost) / (risk_dollars * rmult)
            trades.append({
                'i': i,
                'open_ts': str(df_w['time'].iloc[i]),
                'close_ts': str(df_w['time'].iloc[exit_idx]),
                'exit_idx': int(exit_idx),
                'pattern': sig.pattern,
                'direction': sig.direction,
                'is_premium': bool(premium),
                'risk_mult': float(rmult),
                'rr': float(sig.rr),
                'higher_trend': higher_trend_str,
                'pnl_R_gross': float(pnl_R_gross),
                'fee_R': float(fee_R),
                'pnl_R_net': float(pnl_R_gross - fee_R),
                'stop_pct': float(stop_pct),
                'notional': float(notional),
                'coin': coin,
            })

            open_until_idx = exit_idx
            break
    return trades

def sanity_check_n_per_day(trades: list[dict], n_coins: int, n_days: float,
                           prod_n_per_day_per_coin: float = 0.36,
                           tolerance: tuple[float, float] = (0.5, 2.0),
                           label: str = 'backtest') -> dict:
    ""
    ""
    if n_days <= 0 or n_coins <= 0:
        return {'verdict': 'unknown'}
    n_per_day_per_coin = len(trades) / n_days / n_coins
    ratio = n_per_day_per_coin / prod_n_per_day_per_coin
    verdict = 'ok' if tolerance[0] <= ratio <= tolerance[1] else 'fail'
    if verdict == 'fail':
        msg = (f'PROD-FIDELITY VIOLATION ({label}): '
               f'backtest n/day/coin = {n_per_day_per_coin:.3f} vs prod {prod_n_per_day_per_coin:.3f}, '
               f'ratio = {ratio:.2f}× (outside {tolerance[0]}–{tolerance[1]}×).')
        print(msg, file=sys.stderr)
    return {
        'verdict': verdict, 'ratio': ratio,
        'n_per_day_per_coin': n_per_day_per_coin,
        'prod_n_per_day_per_coin': prod_n_per_day_per_coin,
        'n_trades': len(trades), 'n_days': n_days, 'n_coins': n_coins,
    }

if __name__ == '__main__':
    import json, glob, time
    from _data_loader import load_prod, load_slippage

    HL_BASE = os.environ.get('HL_BASE', '/app')

    PROD_ENV = {
        'EXCHANGE': 'backtest', 'RISK_PER_TRADE': '0.01',
        'MIN_RR': '1.1', 'MIN_RR_COUNTERTREND': '1.1',
        'LOW_LEV_MIN_RR': '1.5', 'MID_LEV_MIN_RR': '1.1',
        'LOW_LEV_THRESHOLD': '3', 'MID_LEV_THRESHOLD': '5',
        'PATTERN_MIN_RR': 'flag_short:1.5',
        'PREMIUM_RISK_MULT': '2.5', 'PREMIUM_EXTREMUM_WINDOW': '5',
        'ATR_REGIME_THRESHOLD': '0.7', 'STRUCT_BUFFER_PCT': '0.003',
        'MAX_OPENS_PER_DAY': '999', 'MAX_OPENS_PER_CYCLE': '999',
        'MAX_NET_POSITIONS': '30', 'INITIAL_BUFFER_PCT': '0.0001',
        'QF_VOL_USD_MIN': '0',
        'BTC_REGIME_TICKER': 'BTC',
    }
    for k, v in PROD_ENV.items():
        os.environ.setdefault(k, v)

    from bot.config import Settings
    settings = Settings.from_env()

    paths = sorted(glob.glob(f'{HL_BASE}/data/hl_1y/*.json'))
    btc_path = next((p for p in paths if 'BTC' in os.path.basename(p)), None)
    if btc_path is None:
        print('No BTC.json in hl_1y; BTC trend filter will be unknown', file=sys.stderr)
        btc_w, btc_h = None, None
    else:
        btc_w, btc_h = load_prod(btc_path)

    smoke_path = next(p for p in paths if 'AAVE' in os.path.basename(p))
    df_w, df_h = load_prod(smoke_path)
    print(f'AAVE 1h: {len(df_w)} bars, span '
          f'{df_w["time"].iloc[0]} → {df_w["time"].iloc[-1]}')
    if btc_w is not None:
        btc_fn = build_btc_trend_fn(btc_w, btc_h, df_w['time'])
    else:
        btc_fn = lambda i: 'unknown'
    t0 = time.time()
    trades = simulate_coin('AAVE', df_w, df_h, settings, btc_fn,
                           slip_per_side=0.0007, fee_rt=0.001, slip_margin=1.5)
    elapsed = time.time() - t0
    print(f'AAVE: {len(trades)} trades, {elapsed:.1f}s')
    if trades:
        print(f'  first: {trades[0]["open_ts"]}  pat={trades[0]["pattern"]}  R={trades[0]["pnl_R_net"]:+.3f}')
        print(f'  last : {trades[-1]["open_ts"]}  pat={trades[-1]["pattern"]}  R={trades[-1]["pnl_R_net"]:+.3f}')
        n_days = (df_w['time'].iloc[-1] - df_w['time'].iloc[0]).total_seconds() / 86400
        n_per_day = len(trades) / n_days
        print(f'  n/day on AAVE alone: {n_per_day:.2f}')
