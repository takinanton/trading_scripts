""
from __future__ import annotations
import json, os, sys, datetime as dt
import numpy as np

sys.path.insert(0, r"C:\Users\user\Desktop\HL\scripts")
from clean_ema_sweep import (DATA_DIR, SLIP_PATH, FEE_RT, aggregate, ema_np, atr_np,
                             load_slip, load_coins)

CFG = dict(fast=21, slow=89, tf_factor=4, entry_kind="close_same",
           sl_kind="atr", sl_param=2.5,
           exit_kind="opposite_cross", exit_param=0.0)
RISK_PCT = 0.01
OUT = r"C:\Users\user\Desktop\HL\data\clean_ema_sweep_2026-05-10\cfg738_detail.json"

def simulate_with_log(c, fast, slow, ek, slk, slp, xtk, xtp, slip):
    if len(c) < slow + 60:
        return []
    ts = c[:, 0]; o = c[:, 1]; h = c[:, 2]; l = c[:, 3]; cl = c[:, 4]
    ef = ema_np(cl, fast); es = ema_np(cl, slow)
    diff = ef - es
    sign = np.sign(diff); sign[sign == 0] = 1.0
    a = atr_np(h, l, cl, 14)
    trades = []; pos = None; n = len(c)
    for i in range(slow + 1, n):
        if pos is not None:
            d = pos["dir"]; sl = pos["sl"]
            ru = pos["risk_unit"]; entry = pos["entry"]
            sl_pct = ru / entry; fee_R = FEE_RT / sl_pct
            exited = False
            if d == 1:
                if o[i] <= sl:
                    ep = o[i] * (1 - slip); R = (ep - entry) / ru - fee_R
                    trades.append((ts[i], pos["entry_ts"], d, entry, ep, R, "sl_gap")); pos = None; exited = True
                elif l[i] <= sl:
                    ep = sl * (1 - slip); R = (ep - entry) / ru - fee_R
                    trades.append((ts[i], pos["entry_ts"], d, entry, ep, R, "sl")); pos = None; exited = True
            else:
                if o[i] >= sl:
                    ep = o[i] * (1 + slip); R = (entry - ep) / ru - fee_R
                    trades.append((ts[i], pos["entry_ts"], d, entry, ep, R, "sl_gap")); pos = None; exited = True
                elif h[i] >= sl:
                    ep = sl * (1 + slip); R = (entry - ep) / ru - fee_R
                    trades.append((ts[i], pos["entry_ts"], d, entry, ep, R, "sl")); pos = None; exited = True
        crossed_up = sign[i] == 1 and sign[i - 1] != 1
        crossed_dn = sign[i] == -1 and sign[i - 1] != -1
        new_dir = 1 if crossed_up else (-1 if crossed_dn else 0)
        if new_dir != 0:
            if pos is not None:
                d = pos["dir"]; entry = pos["entry"]; ru = pos["risk_unit"]
                sl_pct = ru / entry; fee_R = FEE_RT / sl_pct
                ep = cl[i] * (1 - slip * d); R = d * (ep - entry) / ru - fee_R
                trades.append((ts[i], pos["entry_ts"], d, entry, ep, R, "opp_cross")); pos = None
            if pos is None:
                entry_idx = i; raw_entry = cl[i]
                entry = raw_entry * (1 + slip * new_dir)
                sl_dist = slp * a[entry_idx]
                if sl_dist <= 1e-9 or sl_dist / entry > 0.5:
                    continue
                sl = entry - sl_dist if new_dir == 1 else entry + sl_dist
                pos = {"dir": new_dir, "entry": entry, "sl": sl,
                       "risk_unit": sl_dist, "entry_ts": ts[i]}
    if pos is not None:
        d = pos["dir"]; entry = pos["entry"]; ru = pos["risk_unit"]
        sl_pct = ru / entry; fee_R = FEE_RT / sl_pct
        ep = cl[-1]; R = d * (ep - entry) / ru - fee_R
        trades.append((ts[-1], pos["entry_ts"], d, entry, ep, R, "eod"))
    return trades

def main():
    slip_map = load_slip()
    default_slip = float(np.median(list(slip_map.values())))
    coins = load_coins()
    print(f"loaded {len(coins)} coins")
    all_trades = []
    per_coin = {}
    for coin, candles in coins.items():
        c = aggregate(candles, CFG["tf_factor"])
        if c is None:
            per_coin[coin] = {"n": 0}; continue
        slip = slip_map.get(coin, default_slip)
        tr = simulate_with_log(c, CFG["fast"], CFG["slow"],
                               CFG["entry_kind"], CFG["sl_kind"], CFG["sl_param"],
                               CFG["exit_kind"], CFG["exit_param"], slip)
        for t in tr:
            all_trades.append((coin,) + t)
        Rs = [t[5] for t in tr]
        per_coin[coin] = {
            "n": len(Rs),
            "avgR": float(np.mean(Rs)) if Rs else 0.0,
            "sumR": float(np.sum(Rs)),
            "wr": float(np.mean([1 if r > 0 else 0 for r in Rs])) if Rs else 0.0,
            "best": float(max(Rs)) if Rs else 0.0,
            "worst": float(min(Rs)) if Rs else 0.0,
            "slip": slip,
        }
    print(f"total trades: {len(all_trades)}")

    all_trades.sort(key=lambda x: x[1])
    Rs = np.array([t[6] for t in all_trades], dtype=np.float64)

    eq = 1.0; peak = 1.0; max_dd = 0.0; max_dd_at = None
    eqs = []
    for r in Rs:
        eq *= (1 + r * RISK_PCT)
        if eq <= 0: eq = 1e-12
        eqs.append(eq)
        if eq > peak: peak = eq
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd
    print(f"final_x: {eq:.1f}, max_dd: {max_dd*100:.1f}%")

    per_year = {}
    for t in all_trades:
        coin, exit_ts, entry_ts, d, entry, exit_p, R, reason = t
        y = dt.datetime.utcfromtimestamp(exit_ts / 1000).year
        per_year.setdefault(y, []).append(R)
    per_year_stats = {}
    for y, rs in sorted(per_year.items()):
        rs = np.array(rs)

        eq_y = 1.0
        for r in rs:
            eq_y *= (1 + r * RISK_PCT)
        per_year_stats[y] = {
            "n": int(len(rs)),
            "avgR": float(rs.mean()),
            "sumR": float(rs.sum()),
            "wr": float((rs > 0).mean()),
            "year_x": float(eq_y),
            "best": float(rs.max()),
            "worst": float(rs.min()),
        }

    reasons = {}
    for t in all_trades:
        reasons[t[7]] = reasons.get(t[7], 0) + 1

    buckets = {"<-1R": 0, "-1..-0.5": 0, "-0.5..0": 0, "0..1": 0, "1..2": 0, "2..3": 0, "3..5": 0, "5..10": 0, ">10R": 0}
    for r in Rs:
        if r < -1: buckets["<-1R"] += 1
        elif r < -0.5: buckets["-1..-0.5"] += 1
        elif r < 0: buckets["-0.5..0"] += 1
        elif r < 1: buckets["0..1"] += 1
        elif r < 2: buckets["1..2"] += 1
        elif r < 3: buckets["2..3"] += 1
        elif r < 5: buckets["3..5"] += 1
        elif r < 10: buckets["5..10"] += 1
        else: buckets[">10R"] += 1

    out = {
        "cfg": CFG, "risk_pct": RISK_PCT,
        "summary": {
            "n_trades": int(len(Rs)),
            "avgR": float(Rs.mean()),
            "sumR": float(Rs.sum()),
            "wr": float((Rs > 0).mean()),
            "median_R": float(np.median(Rs)),
            "best": float(Rs.max()),
            "worst": float(Rs.min()),
            "final_x": float(eq),
            "max_dd": float(max_dd),
            "sharpe_per_trade": float(Rs.mean() / (Rs.std() + 1e-12)),
        },
        "per_coin": per_coin,
        "per_year": per_year_stats,
        "exit_reasons": reasons,
        "R_buckets": buckets,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2, default=float)
    print(f"saved: {OUT}")

    print("\n=== PER YEAR ===")
    for y, s in per_year_stats.items():
        print(f"  {y}: n={s['n']:4d}  avgR={s['avgR']:+.3f}  ΣR={s['sumR']:+6.0f}  WR={s['wr']*100:.0f}%  yr_x={s['year_x']:6.2f}  worst={s['worst']:+.2f}R  best={s['best']:+.2f}R")
    print("\n=== TOP 10 COINS by sumR ===")
    pc = sorted(per_coin.items(), key=lambda x: -x[1].get("sumR", 0))
    for c, s in pc[:10]:
        if s.get("n", 0) == 0: continue
        print(f"  {c:>10}: n={s['n']:3d}  avgR={s['avgR']:+.3f}  ΣR={s['sumR']:+6.1f}  WR={s['wr']*100:.0f}%  best={s['best']:+.1f}R  worst={s['worst']:+.1f}R")
    print("\n=== BOTTOM 5 COINS by sumR ===")
    for c, s in pc[-5:]:
        if s.get("n", 0) == 0: continue
        print(f"  {c:>10}: n={s['n']:3d}  avgR={s['avgR']:+.3f}  ΣR={s['sumR']:+6.1f}  WR={s['wr']*100:.0f}%")
    print("\n=== R DISTRIBUTION ===")
    for k, v in buckets.items():
        bar = "#" * int(v / max(buckets.values()) * 40)
        print(f"  {k:>10}: {v:5d}  {bar}")
    print("\n=== EXIT REASONS ===")
    for k, v in sorted(reasons.items(), key=lambda x: -x[1]):
        print(f"  {k:>10}: {v}")

if __name__ == "__main__":
    main()
