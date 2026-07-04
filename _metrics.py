""
from __future__ import annotations
import pandas as pd

ACCOUNT = 50_000
RISK = 0.01
LEV = 10
MM_CAP = 0.50

def apply_mm_cap(trades: list[dict], mm_cap: float = MM_CAP, account: float = ACCOUNT,
                 lev: int = LEV) -> list[dict]:
    ""
    trades = sorted(trades, key=lambda x: x['open_ts'])
    accepted = []
    open_pos = []
    for t in trades:
        ts = t['open_ts']
        open_pos = [(c, m) for c, m in open_pos if c > ts]
        cur = sum(m for _, m in open_pos)
        margin = t['notional'] / lev
        if (cur + margin) / account > mm_cap:
            continue
        accepted.append(t)
        open_pos.append((t['close_ts'], margin))
    return accepted

def compute_metrics(trades: list[dict], pnl_key: str = 'pnl_R_net',
                    account: float = ACCOUNT, risk: float = RISK,
                    lev: int = LEV, label: str = '') -> dict | None:
    ""
    if not trades:
        return None
    if pnl_key not in trades[0]:

        if 'pnl_R' in trades[0]:
            pnl_key = 'pnl_R'
        else:
            raise KeyError("...")

    trades_close = sorted(trades, key=lambda x: x['close_ts'])
    eq = account
    eq_curve = [(pd.to_datetime(trades[0]['open_ts']), account)]
    for t in trades_close:
        pnl = t[pnl_key] * (eq * risk * t.get('risk_mult', 1))
        eq += pnl
        eq_curve.append((pd.to_datetime(t['close_ts']), eq))
    final_eq = eq

    df_eq = pd.DataFrame(eq_curve, columns=['ts', 'eq']).set_index('ts').sort_index()
    daily = df_eq['eq'].resample('1D').last().ffill()
    days = max((daily.index[-1] - daily.index[0]).days, 1)
    years = days / 365.25
    cagr = ((final_eq / account) ** (1 / years) - 1) * 100 if final_eq > 0 else -100
    rp = daily.expanding().max()
    dd_d = 100 * (rp - daily) / rp
    avg_dd = float(dd_d.mean())
    max_dd = float(dd_d.max())

    n = len(trades)
    sR = sum(t[pnl_key] for t in trades)
    wins = [t[pnl_key] for t in trades if t[pnl_key] > 0]
    losses = [t[pnl_key] for t in trades if t[pnl_key] <= 0]

    events = []
    for t in trades:
        events.append((t['open_ts'], +1, t['notional'] / lev))
        events.append((t['close_ts'], -1, t['notional'] / lev))
    events.sort()
    cur_m = 0
    sm_m = []
    for ts, delta, m in events:
        cur_m += delta * m
        sm_m.append(cur_m)
    avg_mm = 100 * sum(sm_m) / len(sm_m) / account if sm_m else 0
    max_mm = 100 * max(sm_m) / account if sm_m else 0

    return {
        'label': label,
        'n': n,
        'wr': 100 * len(wins) / n if n else 0,
        'avg_r': sR / n if n else 0,
        'sum_r': sR,
        'avg_win': sum(wins) / max(len(wins), 1),
        'avg_loss': sum(losses) / max(len(losses), 1),
        'cagr': cagr,
        'avg_dd': avg_dd,
        'max_dd': max_dd,
        'final_eq': final_eq,
        'avg_mm': avg_mm,
        'max_mm': max_mm,
        'years': years,
    }

def print_table(rows: list[dict], total: dict | None = None) -> None:
    ""
    print("..."
          "...")
    print('-' * 100)
    for r in sorted(rows, key=lambda x: -x['cagr']):
        print(f'{r["label"]:<22} {r["n"]:>7} {r["wr"]:>4.0f}% '
              f'{r["avg_r"]:>+6.3f} {r["cagr"]:>+7.0f}% '
              f'{r["avg_mm"]:>6.1f}% {r["max_mm"]:>6.1f}% '
              f'{r["avg_dd"]:>6.1f}% {r["max_dd"]:>6.1f}%')
    if total:
        print('-' * 100)
        print(f'{total["label"]:<22} {total["n"]:>7} {total["wr"]:>4.0f}% '
              f'{total["avg_r"]:>+6.3f} {total["cagr"]:>+7.0f}% '
              f'{total["avg_mm"]:>6.1f}% {total["max_mm"]:>6.1f}% '
              f'{total["avg_dd"]:>6.1f}% {total["max_dd"]:>6.1f}%')
