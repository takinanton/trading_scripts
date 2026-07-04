""
from __future__ import annotations
import pandas as pd

def simulate_with_intrabar_dd(accepted, account, settings):
    ""
    risk_pct = settings.risk_per_trade

    def _ts(v):
        ts = pd.Timestamp(v)
        return ts.tz_localize("UTC") if ts.tzinfo is None else ts

    def _risk_dollars(t):

        return float(t['_eq_at_accept']) * risk_pct * float(t.get('risk_mult', 1.0)) * float(t.get('cap_ratio', 1.0))

    KIND_ORDER = {'close': 0, 'worst': 1, 'open': 2}
    events = []
    for idx, t in enumerate(accepted):
        events.append((_ts(t['open_ts']),  'open',  idx, t))
        wts = t.get('worst_ts')
        wR  = t.get('worst_R_unrealized')
        if wts is not None and wR is not None and wR < 0:
            wts_p = _ts(wts)

            ots = _ts(t['open_ts']); cts = _ts(t['close_ts'])
            if ots < wts_p < cts:
                events.append((wts_p, 'worst', idx, t))
        events.append((_ts(t['close_ts']), 'close', idx, t))
    events.sort(key=lambda e: (e[0], KIND_ORDER[e[1]]))

    eq_realized = float(account)
    unrealized_R = {}
    risk_dollars = {}

    peak_realtime = float(account)
    max_dd_pct = 0.0

    peak_realized = float(account)
    max_dd_realized_pct = 0.0

    for ts, kind, idx, t in events:
        if kind == 'open':
            unrealized_R[idx] = 0.0
            risk_dollars[idx] = _risk_dollars(t)
        elif kind == 'worst':
            unrealized_R[idx] = float(t['worst_R_unrealized'])
        elif kind == 'close':
            pnl = float(t['pnl_R_net']) * risk_dollars.get(idx, _risk_dollars(t))
            eq_realized += pnl
            unrealized_R.pop(idx, None)
            risk_dollars.pop(idx, None)

            if eq_realized > peak_realized:
                peak_realized = eq_realized
            else:
                dd_r = 100 * (peak_realized - eq_realized) / peak_realized
                if dd_r > max_dd_realized_pct:
                    max_dd_realized_pct = dd_r

        unreal_sum = 0.0
        for j, R in unrealized_R.items():
            unreal_sum += R * risk_dollars[j]
        eq_realtime = eq_realized + unreal_sum
        if eq_realtime > peak_realtime:
            peak_realtime = eq_realtime
        else:
            dd_rt = 100 * (peak_realtime - eq_realtime) / peak_realtime
            if dd_rt > max_dd_pct:
                max_dd_pct = dd_rt

    return {
        'final_equity': eq_realized,
        'peak_equity':  peak_realtime,
        'max_dd_pct':            round(max_dd_pct, 2),
        'max_dd_realized_pct':   round(max_dd_realized_pct, 2),
        'method': 'intrabar_worst_trough',
    }

def compute_worst_trough(df, open_idx, exit_idx, direction, entry, risk):
    ""
    if exit_idx <= open_idx or risk <= 0:
        return 0.0, None
    life = df.iloc[open_idx + 1: exit_idx + 1]
    if life.empty:
        return 0.0, None
    if direction == 'long':
        col = 'Low'
        idx_in_life = life[col].idxmin()
        worst_px = float(life.loc[idx_in_life, col])
        worst_R = (worst_px - entry) / risk
    else:
        col = 'High'
        idx_in_life = life[col].idxmax()
        worst_px = float(life.loc[idx_in_life, col])
        worst_R = (entry - worst_px) / risk
    worst_ts = life.loc[idx_in_life, 'time']

    return float(worst_R), worst_ts
