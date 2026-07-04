""
import warnings; warnings.filterwarnings('ignore')
import os, sys, json, glob, time
sys.path.insert(0, '/app')
sys.path.insert(0, '/app')
from _strategies import generate_all_trades
from _data_loader import load_slippage
from _metrics import compute_metrics, apply_mm_cap

import _strategies
import pandas as pd
import numpy as np
from bot.config import Settings, PATTERN_MIN_RR
ACCOUNT = 50_000; LEV = 10; MM_CAP = 0.50
SLIP = load_slippage('/app/hl_slippage.json')
settings = Settings.from_env()

def gen_trades(path: str) -> list[dict]:
    ""
    return generate_all_trades(path, SLIP, settings, PATTERN_MIN_RR)

def by_hour_of_day(trades_df: pd.DataFrame) -> pd.DataFrame:
    ""
    g = trades_df.groupby('hour')
    return pd.DataFrame({
        'trades': g.size(),
        'wins': g.apply(lambda x: (x['pnl_R_net'] > 0).sum()),
        'wr_pct': g.apply(lambda x: 100 * (x['pnl_R_net'] > 0).mean()),
        'avg_R': g['pnl_R_net'].mean(),
        'sum_R': g['pnl_R_net'].sum(),
        'avg_win': g.apply(lambda x: x[x['pnl_R_net'] > 0]['pnl_R_net'].mean()),
        'avg_loss': g.apply(lambda x: x[x['pnl_R_net'] <= 0]['pnl_R_net'].mean()),
    }).round(3)

def by_day_of_week(trades_df: pd.DataFrame) -> pd.DataFrame:
    ""
    g = trades_df.groupby('dow')
    df = pd.DataFrame({
        'trades': g.size(),
        'wr_pct': g.apply(lambda x: 100 * (x['pnl_R_net'] > 0).mean()),
        'avg_R': g['pnl_R_net'].mean(),
        'sum_R': g['pnl_R_net'].sum(),
        'avg_win': g.apply(lambda x: x[x['pnl_R_net'] > 0]['pnl_R_net'].mean()),
        'avg_loss': g.apply(lambda x: x[x['pnl_R_net'] <= 0]['pnl_R_net'].mean()),
    }).round(3)
    days = ['Пн', 'Вт', 'Ср', 'Чт', 'Пт', 'Сб', 'Вс']
    df.index = [days[i] for i in df.index]
    return df

def find_losing_periods(trades_df: pd.DataFrame, window_days: int = 7,
                        min_loss_R: float = -3.0) -> list[dict]:
    ""
    df = trades_df.sort_values('open_ts').copy()
    df['date'] = df['open_ts'].dt.date
    daily_R = df.groupby('date')['pnl_R_net'].sum()
    daily_R.index = pd.to_datetime(daily_R.index)
    rolling = daily_R.rolling(f'{window_days}D').sum()
    losing = rolling[rolling < min_loss_R].sort_values()
    out = []
    for end_date, total_R in losing.head(5).items():
        start = end_date - pd.Timedelta(days=window_days)
        out.append({'period_end': str(end_date.date()),
                    'period_start': str(start.date()),
                    'total_R': round(float(total_R), 2)})
    return out

if __name__ == '__main__':

    sources = [
        '<REMOVED>',
        '<REMOVED>',
        '<REMOVED>',
    ]
    paths = []
    seen_coins = set()
    for src in sources:
        if not os.path.isdir(src): continue
        for f in sorted(glob.glob(f'{src}/*.json')):
            base = os.path.basename(f).replace('.json', '')

            coin = base.replace('xyz_xyz_', 'xyz:').replace('cash_cash_', 'cash:')
            coin = coin.replace('_USD_USD', '').replace('km_km_', 'km:').replace('flx_flx_', 'flx:')
            if coin in seen_coins: continue
            seen_coins.add(coin)
            paths.append(f)

    print(f'HL universe: {len(paths)} pairs (main + HIP-3)')
    print(f'QF: EMA align (1d direction-strict) + vol USD ≥ $0')
    print(f'   123 retr 50-85%, has_open_trade_for, orphan SL clean, MM cap 50%')
    print()

    t0 = time.time()
    all_t = []
    for i, p in enumerate(paths):
        try:
            all_t.extend(gen_trades(p))
        except Exception as e:
            print(f'  {os.path.basename(p)} skip: {e}')
        if (i + 1) % 25 == 0:
            print(f'  {i+1}/{len(paths)} elapsed={time.time()-t0:.0f}s '
                  f'trades_so_far={len(all_t)}', flush=True)
    print(f'\nGenerated {len(all_t)} signals in {time.time()-t0:.1f}s')

    accepted = apply_mm_cap(all_t, mm_cap=MM_CAP, account=ACCOUNT, lev=LEV)
    print(f'After MM cap 50%: {len(accepted)} trades (rejected {len(all_t) - len(accepted)})\n')

    if not accepted:
        print("...")
        sys.exit(0)

    json.dump(accepted, open('/app/hl_analyze_trades.json', 'w'),
              default=str, indent=2)

    print('═════════════════════════════════════════════════════════════════')
    print("...")
    print('═════════════════════════════════════════════════════════════════')
    patterns = sorted(set(t['pattern'] for t in accepted))
    rows = []
    for pat in patterns:
        trs = [t for t in accepted if t['pattern'] == pat]
        if not trs: continue
        m = compute_metrics(trs, label=pat)
        if m: rows.append(m)
    total = compute_metrics(accepted, label="...")
    print("..."
          "...")
    print('-' * 90)
    for r in sorted(rows, key=lambda x: -x['cagr']):
        print(f'{r["label"]:<22} {r["n"]:>7} {r["wr"]:>4.0f}% '
              f'{r["avg_r"]:>+6.3f} {r["sum_r"]:>+7.1f} {r["cagr"]:>+7.0f}% '
              f'{r["avg_mm"]:>6.1f}% {r["max_dd"]:>6.1f}%')
    print('-' * 90)
    print(f'{total["label"]:<22} {total["n"]:>7} {total["wr"]:>4.0f}% '
          f'{total["avg_r"]:>+6.3f} {total["sum_r"]:>+7.1f} {total["cagr"]:>+7.0f}% '
          f'{total["avg_mm"]:>6.1f}% {total["max_dd"]:>6.1f}%')

    df = pd.DataFrame(accepted)
    df['open_ts'] = pd.to_datetime(df['open_ts'], utc=True)
    df['hour'] = df['open_ts'].dt.hour
    df['dow'] = df['open_ts'].dt.dayofweek
    df['setup'] = df['pattern'] + '_' + df['direction']

    print()
    print('═════════════════════════════════════════════════════════════════')
    print('   PERFORMANCE BY HOUR OF DAY (UTC)')
    print('═════════════════════════════════════════════════════════════════')
    hh = by_hour_of_day(df)
    print("..."
          f'{"avg win":>8} {"avg loss":>9}')
    print('-' * 60)
    for hour, row in hh.iterrows():
        print(f'{hour:>4} {int(row["trades"]):>7} {row["wr_pct"]:>4.0f}% '
              f'{row["avg_R"]:>+6.3f} {row["sum_R"]:>+7.1f} '
              f'{row["avg_win"]:>+7.2f} {row["avg_loss"]:>+8.2f}')

    print()
    print('═════════════════════════════════════════════════════════════════')
    print('   PERFORMANCE BY DAY OF WEEK')
    print('═════════════════════════════════════════════════════════════════')
    dd = by_day_of_week(df)
    print("..."
          f'{"avg win":>8} {"avg loss":>9}')
    print('-' * 60)
    for day, row in dd.iterrows():
        print(f'{day:>5} {int(row["trades"]):>7} {row["wr_pct"]:>4.0f}% '
              f'{row["avg_R"]:>+6.3f} {row["sum_R"]:>+7.1f} '
              f'{row["avg_win"]:>+7.2f} {row["avg_loss"]:>+8.2f}')

    print()
    print('═════════════════════════════════════════════════════════════════')
    print('   PATTERN DETECTION')
    print('═════════════════════════════════════════════════════════════════')
    best_h = hh.sort_values('avg_R', ascending=False).head(1)
    worst_h = hh.sort_values('avg_R').head(1)
    setup_g = df.groupby('setup')['pnl_R_net'].agg(['count', 'mean', 'sum'])
    setup_g.columns = ['n', 'avg_R', 'sum_R']
    best_setup = setup_g[setup_g['n'] >= 20].sort_values('avg_R', ascending=False).head(1)
    worst_setup = setup_g[setup_g['n'] >= 20].sort_values('avg_R').head(1)

    print("..."
          "...")
    print("..."
          "...")
    if len(best_setup) > 0:
        bs = best_setup.iloc[0]
        print("..."
              f'avg R = {bs["avg_R"]:+.3f}  (n={int(bs["n"])})')
    if len(worst_setup) > 0:
        ws = worst_setup.iloc[0]
        print("..."
              f'avg R = {ws["avg_R"]:+.3f}  (n={int(ws["n"])})')

    print()
    losing = find_losing_periods(df, window_days=7, min_loss_R=-3.0)
    if losing:
        print("...")
        for p in losing:
            print(f'    {p["period_start"]} → {p["period_end"]}: '
                  f'cum R = {p["total_R"]:+.1f}')
    else:
        print("...")

    print()
    print('═════════════════════════════════════════════════════════════════')
    print("...")
    print('═════════════════════════════════════════════════════════════════')
    bp = sorted(rows, key=lambda x: -x['cagr'])[:1]
    if bp:
        print("..."
              "..."
              "...")
    bh = best_h.iloc[0]
    print("..."
          f'(avg R {bh["avg_R"]:+.3f})')
    wh = worst_h.iloc[0]
    print("...")
    bd = dd.sort_values('avg_R', ascending=False).head(1)
    print("...")
    if total:
        print("..."
              "..."
              f'avg R {total["avg_r"]:+.3f}')

    print("...")
