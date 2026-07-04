""
import warnings; warnings.filterwarnings('ignore')
import os, sys, json, glob, time
from multiprocessing import Pool
sys.path.insert(0, '/app')
sys.path.insert(0, '/app')
from _data_loader import load_4h, load_slippage

ACCOUNT = 50_000; RISK = 0.01; LEV = 10; MM_CAP = 0.50
DATA_DIR = '<REMOVED>'
SLIP_FILE = '/app/kf_slippage.json'
FEE_RT = 0.0010

SLIP_MAP = load_slippage(SLIP_FILE)

VARIANTS = {}
for fast, slow in [(40,180), (50,200), (60,240)]:
    for atr_mult in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        for trend in [False, True]:
            key = f'{fast}_{slow}_atr{atr_mult}_{"t" if trend else "raw"}'
            VARIANTS[key] = {'fast':fast, 'slow':slow, 'atr_mult':atr_mult, 'trend':trend}

def backtest_one(args):
    path, vname = args
    import pandas as pd, numpy as np
    cfg = VARIANTS[vname]
    coin = os.path.basename(path).replace('_USD_USD.json','').replace('.json','')
    df, df_h = load_4h(path)
    if df is None: return None
    df = df.copy()
    df['ema_fast'] = df['Close'].ewm(span=cfg['fast'], adjust=False).mean()
    df['ema_slow'] = df['Close'].ewm(span=cfg['slow'], adjust=False).mean()
    h_l = df['High'] - df['Low']
    h_pc = (df['High'] - df['Close'].shift(1)).abs()
    l_pc = (df['Low'] - df['Close'].shift(1)).abs()
    tr = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
    df['atr'] = tr.ewm(alpha=1/14, adjust=False).mean()
    if cfg['trend']:
        df_h = df_h.copy()
        df_h['ema200'] = df_h['Close'].ewm(span=200, adjust=False).mean()
    fee_total = FEE_RT + 2 * SLIP_MAP.get(coin, 0.002)
    trades = []; in_pos = None
    for i in range(max(cfg['slow'], 60), len(df) - 1):
        row = df.iloc[i]
        prev = df.iloc[i-1]
        if pd.isna(row['ema_slow']) or pd.isna(row['atr']) or row['atr'] <= 0: continue
        ts = row['time']; close = float(row['Close'])
        trend_long_ok = trend_short_ok = True
        if cfg['trend']:
            df_h_now = df_h[df_h['time'] <= ts]
            if len(df_h_now) < 30 or pd.isna(df_h_now['ema200'].iloc[-1]):
                trend_long_ok = trend_short_ok = False
            else:
                ema200_h = df_h_now['ema200'].iloc[-1]
                close_h = df_h_now['Close'].iloc[-1]
                trend_long_ok = close_h > ema200_h
                trend_short_ok = close_h < ema200_h
        long_signal = (prev['ema_fast'] <= prev['ema_slow'] and row['ema_fast'] > row['ema_slow']
                       and close > row['ema_slow'])
        short_signal = (prev['ema_fast'] >= prev['ema_slow'] and row['ema_fast'] < row['ema_slow']
                        and close < row['ema_slow'])
        if in_pos:
            high = float(row['High']); low = float(row['Low'])
            exit_now = False; exit_px = None
            if in_pos['side'] == 'long':
                if low <= in_pos['sl']: exit_now=True; exit_px = in_pos['sl']
                elif short_signal: exit_now=True; exit_px = close
            else:
                if high >= in_pos['sl']: exit_now=True; exit_px = in_pos['sl']
                elif long_signal: exit_now=True; exit_px = close
            if exit_now:
                if in_pos['side'] == 'long':
                    pnl_R = (exit_px - in_pos['entry']) / in_pos['risk']
                else:
                    pnl_R = (in_pos['entry'] - exit_px) / in_pos['risk']
                fee_R = fee_total / (in_pos['risk'] / in_pos['entry'])
                trades.append({'pnl_R': pnl_R - fee_R, 'open_ts':str(in_pos['open_ts']),
                               'close_ts':str(ts), 'notional':in_pos['notional'],
                               'stop_pct':in_pos['risk']/in_pos['entry']})
                in_pos = None
        if not in_pos:
            atr = float(row['atr'])
            if long_signal and trend_long_ok:
                entry = close; sl = entry - cfg['atr_mult'] * atr
                if sl >= entry: continue
                risk = entry - sl
                in_pos = {'side':'long', 'entry':entry, 'sl':sl, 'risk':risk,
                          'open_ts':ts, 'notional':ACCOUNT*RISK*entry/risk}
            elif short_signal and trend_short_ok:
                entry = close; sl = entry + cfg['atr_mult'] * atr
                if sl <= entry: continue
                risk = sl - entry
                in_pos = {'side':'short', 'entry':entry, 'sl':sl, 'risk':risk,
                          'open_ts':ts, 'notional':ACCOUNT*RISK*entry/risk}
    return {'coin':coin, 'variant':vname, 'trades':trades}

def aggregate(results):
    ""
    import sys
    sys.path.insert(0, '/app')
    from _metrics import apply_mm_cap, compute_metrics
    by_v = {}
    for r in results:
        if r is None: continue
        by_v.setdefault(r['variant'], []).extend(r['trades'])
    out = []
    for v, trs in by_v.items():
        if not trs: continue
        accepted = apply_mm_cap(trs, mm_cap=MM_CAP, account=ACCOUNT, lev=LEV)
        if not accepted: continue
        m = compute_metrics(accepted, pnl_key='pnl_R',
                            account=ACCOUNT, risk=RISK, lev=LEV, label=v)
        if m is None: continue
        out.append({
            'variant': v, 'n': m['n'], 'wr': m['wr'], 'avgR': m['avg_r'],
            'ret_cmp': 100 * (m['final_eq'] / ACCOUNT - 1),
            'ann_cmp': m['cagr'], 'dd_cmp': m['max_dd'],
            'avg_dd': m['avg_dd'], 'avg_mm': m['avg_mm'], 'max_mm': m['max_mm'],
            'years': m['years'],
            'calmar': m['cagr'] / max(m['max_dd'], 1),
        })
    return out

if __name__ == '__main__':
    paths = sorted(glob.glob(f'{DATA_DIR}/*.json'))
    tasks = [(p, vname) for p in paths for vname in VARIANTS]
    print(f'{len(VARIANTS)} variants × {len(paths)} pairs = {len(tasks)} tasks', flush=True)
    t0 = time.time()
    with Pool(10) as p:
        results = list(p.imap_unordered(backtest_one, tasks))
    print(f'done in {time.time()-t0:.1f}s', flush=True)

    summary = aggregate(results)
    summary.sort(key=lambda x: -x['ret_cmp'])

    print(f'\n=== TOP 12 by ret_cmp ===')
    print(f'{"variant":<22} {"n":>4} {"WR%":>4} {"avgR":>7} | {"ret cmp":>10} {"ann cmp":>9} {"DD cmp":>7} {"Calmar":>7}')
    print('-'*100)
    for s in summary[:12]:
        print(f'{s["variant"]:<22} {s["n"]:>4} {s["wr"]:>3.0f}% {s["avgR"]:>+6.3f} | '
              f'{s["ret_cmp"]:>+9.1f}% {s["ann_cmp"]:>+8.1f}% {s["dd_cmp"]:>6.1f}% {s["calmar"]:>+6.2f}')

    summary_calmar = sorted(summary, key=lambda x: -x['calmar'])
    print(f'\n=== TOP 12 by Calmar (ann_cmp / DD) ===')
    print(f'{"variant":<22} {"n":>4} {"WR%":>4} {"avgR":>7} | {"ret cmp":>10} {"ann cmp":>9} {"DD cmp":>7} {"Calmar":>7}')
    print('-'*100)
    for s in summary_calmar[:12]:
        print(f'{s["variant"]:<22} {s["n"]:>4} {s["wr"]:>3.0f}% {s["avgR"]:>+6.3f} | '
              f'{s["ret_cmp"]:>+9.1f}% {s["ann_cmp"]:>+8.1f}% {s["dd_cmp"]:>6.1f}% {s["calmar"]:>+6.2f}')

    json.dump(summary, open('/app/ema_focused_summary.json','w'),
              default=str, indent=2)
    print(f'\nSaved: /app/ema_focused_summary.json')
