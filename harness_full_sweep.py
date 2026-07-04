""
from __future__ import annotations
import os, sys, json, time, glob
from multiprocessing import Pool

HL_BASE = os.environ.get('HL_BASE', '/app')
sys.path.insert(0, f'{HL_BASE}/scripts')
sys.path.insert(0, f'{HL_BASE}/hyperliquid_bot')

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
    os.environ[k] = v

from _data_loader import load_prod, load_slippage
from _backtest_harness import simulate_coin, build_btc_trend_fn, sanity_check_n_per_day

DEFAULT_SLIP = 0.0010
SLIP_MARGIN = 1.5
FEE_RT = 0.001

def _worker(args):
    ""
    coin, path, slip_map, btc_w_dict, btc_h_dict = args
    import sys, os, pandas as pd
    HL_BASE = os.environ.get('HL_BASE', '/app')
    sys.path.insert(0, f'{HL_BASE}/scripts')
    sys.path.insert(0, f'{HL_BASE}/hyperliquid_bot')
    from _data_loader import load_prod
    from _backtest_harness import simulate_coin, build_btc_trend_fn
    from bot.config import Settings
    settings = Settings.from_env()
    df_w, df_h = load_prod(path)
    if df_w is None:
        return {'coin': coin, 'trades': [], 'err': 'load_failed'}

    btc_w = pd.DataFrame(btc_w_dict)
    btc_w['time'] = pd.to_datetime(btc_w['time'], utc=True)
    btc_h = pd.DataFrame(btc_h_dict)
    btc_h['time'] = pd.to_datetime(btc_h['time'], utc=True)
    btc_fn = build_btc_trend_fn(btc_w, btc_h, df_w['time'])
    slip = slip_map.get(coin, DEFAULT_SLIP)
    trades = simulate_coin(coin, df_w, df_h, settings, btc_fn,
                           slip_per_side=slip, fee_rt=FEE_RT,
                           slip_margin=SLIP_MARGIN,
                           btc_df_w=btc_w, btc_df_h=btc_h)
    return {'coin': coin, 'n_bars': len(df_w),
            'first_ts': str(df_w['time'].iloc[0]),
            'last_ts': str(df_w['time'].iloc[-1]),
            'trades': trades}

def main():
    DATA_DIR = os.environ.get('HL_DATA_DIR', f'{HL_BASE}/data/hl_1h_full')
    SLIP_PATH = os.environ.get('SLIP_PATH', f'{HL_BASE}/data/hl_slippage.json')
    BTC_TICKER = os.environ.get('BTC_TICKER', 'BTC')
    paths = sorted(glob.glob(f'{DATA_DIR}/*.json'))
    print(f'Data: {DATA_DIR} ({len(paths)} files)', flush=True)
    slip_map = load_slippage(SLIP_PATH) if os.path.exists(SLIP_PATH) else {}

    btc_path = next(p for p in paths if os.path.basename(p).startswith(BTC_TICKER))
    btc_w, btc_h = load_prod(btc_path)
    btc_w_dict = {'time': btc_w['time'].astype(str).tolist(),
                  'Open': btc_w['Open'].tolist(),
                  'High': btc_w['High'].tolist(),
                  'Low': btc_w['Low'].tolist(),
                  'Close': btc_w['Close'].tolist(),
                  'Volume': btc_w['Volume'].tolist()}
    btc_h_dict = {'time': btc_h['time'].astype(str).tolist(),
                  'Open': btc_h['Open'].tolist(),
                  'High': btc_h['High'].tolist(),
                  'Low': btc_h['Low'].tolist(),
                  'Close': btc_h['Close'].tolist(),
                  'Volume': btc_h['Volume'].tolist()}

    wl = None
    wl_path = os.environ.get('WHITELIST_PATH', f'{HL_BASE}/data/coin_whitelist.json')
    if os.path.exists(wl_path):
        wl_data = json.load(open(wl_path))
        wl = set(wl_data.get('coins', []))

        wl_norm = set(c.replace(':', '_') for c in wl)
        print(f'Whitelist: {len(wl)} coins (filter ON)', flush=True)
    coins = []
    args_list = []
    skipped_wl = 0
    for p in paths:
        coin = os.path.basename(p).replace('.json', '').replace('_USD_USD', '')
        if wl is not None and coin not in wl_norm and coin not in wl:
            skipped_wl += 1
            continue
        coins.append(coin)
        args_list.append((coin, p, slip_map, btc_w_dict, btc_h_dict))
    if wl is not None:
        print(f'  skipped by whitelist: {skipped_wl}, kept: {len(coins)}', flush=True)

    print(f'Coins: {len(coins)}; running prod-fidelity backtest via harness…',
          flush=True)
    n_workers = int(os.environ.get('N_WORKERS', '8'))
    t0 = time.time()
    results = []
    with Pool(n_workers) as p:
        for i, r in enumerate(p.imap_unordered(_worker, args_list)):
            print(f'  [{i+1}/{len(args_list)}] {r["coin"]:<10} '
                  f'n={len(r["trades"])} {r.get("err","")}', flush=True)
            results.append(r)
    elapsed = time.time() - t0

    all_trades = []
    n_days = 0
    for r in results:
        all_trades.extend(r['trades'])
        if r.get('first_ts') and r.get('last_ts'):
            from datetime import datetime
            def _p(s): return datetime.fromisoformat(s.replace('+00:00', '+00:00'))
            n_days_coin = (_p(r['last_ts']) - _p(r['first_ts'])).total_seconds() / 86400
            n_days = max(n_days, n_days_coin)

    print(f'\nElapsed: {elapsed:.1f}s', flush=True)
    print(f'Total trades: {len(all_trades)} across {len(coins)} coins, ~{n_days:.0f} days')

    sc = sanity_check_n_per_day(all_trades, len(coins), n_days,
                                 prod_n_per_day_per_coin=0.36,
                                 label='hl_1h_harness')
    print(f'\nProd fidelity: {sc["verdict"]}, ratio={sc["ratio"]:.2f}× '
          f'(backtest {sc["n_per_day_per_coin"]:.3f}/coin/day vs prod 0.36)')

    out_label = os.path.basename(DATA_DIR.rstrip('/'))
    out = f'{HL_BASE}/data/rr_sweep_max/harness_{out_label}.json'
    json.dump({'trades': all_trades, 'n_coins': len(coins),
               'n_days': n_days, 'sanity': sc,
               'coins': coins, 'first_ts': min(r.get('first_ts','') for r in results if r.get('first_ts')),
               'last_ts': max(r.get('last_ts','') for r in results if r.get('last_ts'))},
              open(out, 'w'))
    print(f'Saved: {out}')

if __name__ == '__main__':
    main()
