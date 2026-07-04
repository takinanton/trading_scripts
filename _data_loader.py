from __future__ import annotations

""
import json
import os
import sys
import warnings

import pandas as pd

try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'hyperliquid_bot'))
    from bot.config import WORKING_TF as _PROD_WORKING_TF, HIGHER_TF as _PROD_HIGHER_TF
except Exception:
    _PROD_WORKING_TF = "1h"
    _PROD_HIGHER_TF = "4h"

PROD_WORKING_TF = _PROD_WORKING_TF
PROD_HIGHER_TF = _PROD_HIGHER_TF

def candles_to_df(candles):
    df = pd.DataFrame(candles, columns=['time', 'Open', 'High', 'Low', 'Close', 'Volume'])
    df['time'] = pd.to_datetime(df['time'], unit='ms', utc=True)
    return df.sort_values('time').reset_index(drop=True)

def _tf_to_pandas(tf: str) -> str:
    ""
    return tf.lower()

def _tf_seconds(tf: str) -> int:
    n = int(''.join(c for c in tf if c.isdigit()))
    unit = ''.join(c for c in tf if c.isalpha()).lower()
    return n * {'m': 60, 'h': 3600, 'd': 86400}[unit]

def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    return df.set_index('time').resample(_tf_to_pandas(tf)).agg({
        'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'
    }).dropna().reset_index()

def _detect_native_tf_seconds(df_raw: pd.DataFrame) -> int | None:
    ""
    if len(df_raw) < 2:
        return None
    return int((df_raw['time'].iloc[1] - df_raw['time'].iloc[0]).total_seconds())

def _raw_candles_from_json(d: dict):
    ""
    if d.get('candles_4h'):
        df = candles_to_df(d['candles_4h'])
        return df, 14400
    if d.get('candles'):
        df = candles_to_df(d['candles'])
        return df, _detect_native_tf_seconds(df)
    if d.get('candles_1h'):
        df = candles_to_df(d['candles_1h'])
        return df, 3600
    return None, None

def load_at_tf(path: str, working_tf: str, higher_tf: str, min_bars: int = 100):
    ""
    try:
        d = json.load(open(path))
    except Exception:
        return None, None

    df_raw, native_s = _raw_candles_from_json(d)
    if df_raw is None or native_s is None:
        return None, None

    target_s_w = _tf_seconds(working_tf)
    target_s_h = _tf_seconds(higher_tf)

    if native_s > target_s_w:

        raise ValueError(
            f'load_at_tf({path}, working_tf={working_tf}): native TF is {native_s}s '
            f'> target {target_s_w}s. Cannot interpolate down. '
            f'Need source data at <= {working_tf}.'
        )
    if native_s > target_s_h:
        raise ValueError(
            f'load_at_tf({path}, higher_tf={higher_tf}): native TF is {native_s}s '
            f'> target {target_s_h}s.'
        )

    if native_s == target_s_w:
        df_w = df_raw.copy()
    else:
        df_w = resample(df_raw, working_tf)

    df_h = resample(df_raw, higher_tf) if native_s != target_s_h else df_raw.copy()

    if len(df_w) < min_bars:
        return None, None
    return df_w, df_h

def load_prod(path: str, min_bars: int = 100):
    ""
    return load_at_tf(path, PROD_WORKING_TF, PROD_HIGHER_TF, min_bars=min_bars)

def load_4h(path: str, min_bars: int = 100):
    ""
    raise RuntimeError(
        f'PROD-FIDELITY VIOLATION: load_4h() is removed. '
        f'Prod uses WORKING_TF={PROD_WORKING_TF}, HIGHER_TF={PROD_HIGHER_TF}. '
        f'Use load_prod() (default) or load_at_tf(path, "4h", "1d") with '
        f'explicit reason. See memory: feedback_backtest_tf_must_match_prod.'
    )

def load_slippage(path, default=0.002):
    ""
    try:
        slip = json.load(open(path))
        return {c: float(cps)/100.0 for c, _, _, _, cps in slip if isinstance(cps, (int, float))}
    except Exception:
        return {}

if __name__ == '__main__':
    import glob

    print(f'PROD WORKING_TF = {PROD_WORKING_TF}')
    print(f'PROD HIGHER_TF  = {PROD_HIGHER_TF}')
    print()

    print('=== load_prod() smoke ===')
    for src in [
        '<REMOVED>',
        '<REMOVED>',
        '<REMOVED>',
        '<REMOVED>',
    ]:
        if not os.path.isdir(src):
            continue
        files = sorted(glob.glob(f'{src}/*.json'))
        if not files:
            continue
        f0 = files[0]
        try:
            df, dh = load_prod(f0)
            if df is None:
                print(f'  {src}: load_prod returned None (insufficient bars)')
            else:
                interval = (df['time'].iloc[1] - df['time'].iloc[0]).total_seconds() / 3600
                print(f'  {src}: load_prod OK — {len(df)} bars at {interval:.1f}h')
        except ValueError as e:
            print(f'  {src}: load_prod REJECTED (correct!) — {str(e)[:120]}')

    print('\n=== load_4h() (removed) smoke ===')
    try:
        load_4h('/dev/null')
        print('  FAIL: load_4h() did not raise')
    except RuntimeError as e:
        print(f'  OK: load_4h() raised — {str(e)[:80]}...')

    print('\n=== load_at_tf("4h","1d") smoke ===')
    for src in [
        '<REMOVED>',
    ]:
        files = sorted(glob.glob(f'{src}/*.json'))
        if not files:
            continue
        df, dh = load_at_tf(files[0], '4h', '1d')
        if df is not None:
            print(f'  {src}: load_at_tf 4h/1d OK — {len(df)} bars 4h, {len(dh)} bars 1d')
