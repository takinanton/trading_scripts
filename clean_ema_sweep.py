""
from __future__ import annotations
import json
import os
import sys
import time
import math
import itertools
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np

WIN = sys.platform.startswith("win")
if WIN:
    BASE = r"C:\Users\user\Desktop\HL"
else:
    BASE = "/app"
DATA_DIR = os.path.join(BASE, "data", "kf_1h_full")
SLIP_PATH = os.path.join(BASE, "data", "kf_slippage.json")
OUT_DIR = os.path.join(BASE, "data", "clean_ema_sweep_2026-05-10")
os.makedirs(OUT_DIR, exist_ok=True)

FEE_RT = 0.0010

EMA_PAIRS = [(9, 21), (12, 26), (21, 55), (21, 89),
             (34, 89), (50, 100), (50, 200), (100, 300)]
TFS = [("1h", 1), ("4h", 4), ("1d", 24)]
ENTRY_KINDS = ["close_same", "open_next"]
SL_KINDS = [("atr", 1.0), ("atr", 1.5), ("atr", 2.0), ("atr", 2.5),
            ("struct", 10), ("struct", 20)]
EXIT_KINDS = [("opposite_cross", 0.0),
              ("vstop", 2.0), ("vstop", 2.5),
              ("fixed_rr", 1.5), ("fixed_rr", 2.0), ("fixed_rr", 3.0)]

def load_slip() -> dict:
    with open(SLIP_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for row in raw:
        coin = row[0]

        vals = [float(v) for v in row[1:]]
        out[coin] = max(vals) / 100.0
    return out

def load_coins():
    files = sorted(f for f in os.listdir(DATA_DIR)
                   if f.endswith("_USD_USD.json") and not f.startswith("._"))
    out = {}
    for fn in files:
        coin = fn.replace("_USD_USD.json", "")
        with open(os.path.join(DATA_DIR, fn), encoding="utf-8") as f:
            d = json.load(f)
        c = np.asarray(d["candles"], dtype=np.float64)
        if len(c) < 1000:
            continue
        out[coin] = c
    return out

def aggregate(c1h: np.ndarray, factor: int) -> np.ndarray:
    if factor == 1:
        return c1h
    n = (len(c1h) // factor) * factor
    if n < factor * 50:
        return None
    c = c1h[:n]
    rs = c.reshape(-1, factor, 6)
    ts = rs[:, 0, 0]
    o = rs[:, 0, 1]
    h = rs[:, :, 2].max(axis=1)
    l = rs[:, :, 3].min(axis=1)
    cl = rs[:, -1, 4]
    v = rs[:, :, 5].sum(axis=1)
    return np.column_stack([ts, o, h, l, cl, v])

def ema_np(arr: np.ndarray, n: int) -> np.ndarray:
    alpha = 2.0 / (n + 1.0)
    out = np.empty_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out

def atr_np(h: np.ndarray, l: np.ndarray, c: np.ndarray, n: int = 14) -> np.ndarray:
    prev_c = np.empty_like(c); prev_c[0] = c[0]; prev_c[1:] = c[:-1]
    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])
    a = np.empty_like(tr)
    a[0] = tr[0]
    alpha = 1.0 / n
    for i in range(1, len(tr)):
        a[i] = alpha * tr[i] + (1 - alpha) * a[i - 1]
    return a

def simulate_one(c: np.ndarray, fast: int, slow: int,
                 entry_kind: str, sl_kind: str, sl_param: float,
                 exit_kind: str, exit_param: float,
                 slip: float) -> list[float]:
    ""
    if len(c) < slow + 60:
        return []
    o = c[:, 1]; h = c[:, 2]; l = c[:, 3]; cl = c[:, 4]
    ef = ema_np(cl, fast)
    es = ema_np(cl, slow)
    diff = ef - es
    sign = np.sign(diff)
    sign[sign == 0] = 1.0
    a = atr_np(h, l, cl, 14)

    trades: list[float] = []
    pos = None
    n = len(c)
    for i in range(slow + 1, n):

        if pos is not None:
            d = pos["dir"]; sl = pos["sl"]; tp = pos.get("tp")
            risk_unit = pos["risk_unit"]; entry = pos["entry"]
            sl_pct = risk_unit / entry
            fee_R = FEE_RT / sl_pct
            exited = False

            if d == 1:
                if o[i] <= sl:
                    exit_p = o[i] * (1 - slip)
                    R = (exit_p - entry) / risk_unit - fee_R
                    trades.append(R); pos = None; exited = True
                elif l[i] <= sl:
                    exit_p = sl * (1 - slip)
                    R = (exit_p - entry) / risk_unit - fee_R
                    trades.append(R); pos = None; exited = True
            else:
                if o[i] >= sl:
                    exit_p = o[i] * (1 + slip)
                    R = (entry - exit_p) / risk_unit - fee_R
                    trades.append(R); pos = None; exited = True
                elif h[i] >= sl:
                    exit_p = sl * (1 + slip)
                    R = (entry - exit_p) / risk_unit - fee_R
                    trades.append(R); pos = None; exited = True

            if not exited and exit_kind == "fixed_rr" and tp is not None:
                if d == 1 and h[i] >= tp:
                    exit_p = tp * (1 - slip)
                    R = (exit_p - entry) / risk_unit - fee_R
                    trades.append(R); pos = None; exited = True
                elif d == -1 and l[i] <= tp:
                    exit_p = tp * (1 + slip)
                    R = (entry - exit_p) / risk_unit - fee_R
                    trades.append(R); pos = None; exited = True

            if not exited and exit_kind == "vstop":
                trail = exit_param * a[i]
                if pos["dir"] == 1:
                    pos["sl"] = max(pos["sl"], cl[i] - trail)
                else:
                    pos["sl"] = min(pos["sl"], cl[i] + trail)

        crossed_up = sign[i] == 1 and sign[i - 1] != 1
        crossed_dn = sign[i] == -1 and sign[i - 1] != -1
        new_dir = 1 if crossed_up else (-1 if crossed_dn else 0)

        if new_dir != 0:

            if pos is not None:
                if exit_kind == "opposite_cross" or new_dir != pos["dir"]:
                    d = pos["dir"]; entry = pos["entry"]; risk_unit = pos["risk_unit"]
                    sl_pct = risk_unit / entry; fee_R = FEE_RT / sl_pct
                    exit_p = cl[i] * (1 - slip * d)
                    R = d * (exit_p - entry) / risk_unit - fee_R
                    trades.append(R); pos = None
            if pos is None:

                if entry_kind == "close_same":
                    entry_idx = i
                    raw_entry = cl[i]
                else:
                    if i + 1 >= n:
                        continue
                    entry_idx = i + 1
                    raw_entry = o[i + 1]
                entry = raw_entry * (1 + slip * new_dir)

                if sl_kind == "atr":
                    sl_dist = sl_param * a[entry_idx]
                else:
                    look = int(sl_param)
                    lo_w = l[max(0, entry_idx - look):entry_idx + 1].min()
                    hi_w = h[max(0, entry_idx - look):entry_idx + 1].max()
                    sl_dist = (entry - lo_w) if new_dir == 1 else (hi_w - entry)
                if sl_dist <= 1e-9 or sl_dist / entry > 0.5:
                    continue
                sl = entry - sl_dist if new_dir == 1 else entry + sl_dist
                tp = (entry + new_dir * sl_dist * exit_param) if exit_kind == "fixed_rr" else None
                pos = {"dir": new_dir, "entry": entry, "sl": sl,
                       "risk_unit": sl_dist, "tp": tp}

    if pos is not None:
        d = pos["dir"]; entry = pos["entry"]; risk_unit = pos["risk_unit"]
        sl_pct = risk_unit / entry; fee_R = FEE_RT / sl_pct
        exit_p = cl[-1]
        R = d * (exit_p - entry) / risk_unit - fee_R
        trades.append(R)
    return trades

def equity_metrics(trades: list[float], risk_pct: float = 0.01) -> dict:
    if not trades:
        return {"n": 0, "avgR": 0.0, "sumR": 0.0, "wr": 0.0,
                "max_dd": 0.0, "final_x": 1.0, "sharpe": 0.0}
    arr = np.asarray(trades, dtype=np.float64)
    n = len(arr); avgR = float(arr.mean()); sumR = float(arr.sum())
    wr = float((arr > 0).mean())

    eq = 1.0; peak = 1.0; max_dd = 0.0
    eqs = []
    for r in arr:
        eq *= (1.0 + r * risk_pct)
        if eq <= 0:
            eq = 1e-12
        eqs.append(eq)
        peak = max(peak, eq)
        dd = (peak - eq) / peak
        if dd > max_dd:
            max_dd = dd
    eqs = np.asarray(eqs)
    sharpe = float(arr.mean() / (arr.std() + 1e-12)) * math.sqrt(min(len(arr), 252))
    return {"n": n, "avgR": avgR, "sumR": sumR, "wr": wr,
            "max_dd": max_dd, "final_x": eq, "sharpe": sharpe}

@dataclass
class Cfg:
    fast: int; slow: int
    tf_name: str; tf_factor: int
    entry_kind: str
    sl_kind: str; sl_param: float
    exit_kind: str; exit_param: float
    cfg_id: int

    def key(self) -> str:
        return (f"ema{self.fast}-{self.slow}_{self.tf_name}_{self.entry_kind}_"
                f"sl-{self.sl_kind}{self.sl_param}_xt-{self.exit_kind}{self.exit_param}")

def build_grid() -> list[Cfg]:
    out = []
    cid = 0
    for (f, s), (tfn, tff), ek, (slk, slp), (xtk, xtp) in itertools.product(
            EMA_PAIRS, TFS, ENTRY_KINDS, SL_KINDS, EXIT_KINDS):
        out.append(Cfg(f, s, tfn, tff, ek, slk, slp, xtk, xtp, cid)); cid += 1
    return out

def worker(args):
    coin, candles, slip, cfgs_packed = args
    rows = []

    agg_cache: dict[int, np.ndarray] = {}
    for cfg in cfgs_packed:
        if cfg["tf_factor"] not in agg_cache:
            agg_cache[cfg["tf_factor"]] = aggregate(candles, cfg["tf_factor"])
        c = agg_cache[cfg["tf_factor"]]
        if c is None:
            continue
        trades = simulate_one(
            c, cfg["fast"], cfg["slow"],
            cfg["entry_kind"], cfg["sl_kind"], cfg["sl_param"],
            cfg["exit_kind"], cfg["exit_param"], slip)

        rows.append((cfg["cfg_id"], coin, trades))
    return rows

def main():
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] loading slip…", flush=True)
    slip_map = load_slip()
    default_slip = float(np.median(list(slip_map.values())))
    print(f"[{time.strftime('%H:%M:%S')}] loading coins…", flush=True)
    coins = load_coins()
    print(f"  loaded {len(coins)} coins", flush=True)
    grid = build_grid()
    print(f"  grid size: {len(grid)}", flush=True)

    cfgs_packed = [
        {"cfg_id": c.cfg_id, "fast": c.fast, "slow": c.slow,
         "tf_factor": c.tf_factor, "entry_kind": c.entry_kind,
         "sl_kind": c.sl_kind, "sl_param": c.sl_param,
         "exit_kind": c.exit_kind, "exit_param": c.exit_param}
        for c in grid]

    per_cfg_trades: dict[int, list[float]] = {c.cfg_id: [] for c in grid}
    per_cfg_coin_n: dict[int, dict[str, int]] = {c.cfg_id: {} for c in grid}

    args_list = [
        (coin, candles, slip_map.get(coin, default_slip), cfgs_packed)
        for coin, candles in coins.items()]

    workers = min(15, max(1, os.cpu_count() - 4))
    print(f"[{time.strftime('%H:%M:%S')}] dispatching {len(args_list)} coins to {workers} workers…", flush=True)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, a): a[0] for a in args_list}
        done = 0
        for fut in as_completed(futs):
            coin = futs[fut]; done += 1
            try:
                rows = fut.result()
            except Exception as e:
                print(f"  ERR {coin}: {type(e).__name__}: {e}", flush=True); continue
            for cfg_id, c, trades in rows:
                per_cfg_trades[cfg_id].extend(trades)
                per_cfg_coin_n[cfg_id][c] = len(trades)
            if done % 5 == 0 or done == len(args_list):
                el = time.time() - t0
                print(f"  {done}/{len(args_list)} coins, elapsed={el:.0f}s", flush=True)

    out_csv = os.path.join(OUT_DIR, "results.csv")
    by_cfg = []
    for cfg in grid:
        tr = per_cfg_trades[cfg.cfg_id]
        m = equity_metrics(tr)
        coin_n = per_cfg_coin_n[cfg.cfg_id]
        by_cfg.append({
            "cfg_id": cfg.cfg_id,
            "key": cfg.key(),
            "fast": cfg.fast, "slow": cfg.slow,
            "tf": cfg.tf_name,
            "entry": cfg.entry_kind,
            "sl_kind": cfg.sl_kind, "sl_param": cfg.sl_param,
            "exit_kind": cfg.exit_kind, "exit_param": cfg.exit_param,
            "n_coins": sum(1 for v in coin_n.values() if v > 0),
            "n_trades": m["n"],
            "avgR": round(m["avgR"], 4),
            "sumR": round(m["sumR"], 2),
            "wr": round(m["wr"], 4),
            "max_dd": round(m["max_dd"], 4),
            "final_x": round(m["final_x"], 4),
            "sharpe": round(m["sharpe"], 3),
        })
    by_cfg.sort(key=lambda r: r["avgR"], reverse=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(by_cfg[0].keys()))
        w.writeheader(); w.writerows(by_cfg)

    top30 = by_cfg[:30]
    detail_csv = os.path.join(OUT_DIR, "top30_per_coin.csv")
    with open(detail_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cfg_id", "key", "coin", "n_trades"])
        for r in top30:
            cid = r["cfg_id"]
            for coin, nn in sorted(per_cfg_coin_n[cid].items()):
                w.writerow([cid, r["key"], coin, nn])

    print(f"[{time.strftime('%H:%M:%S')}] DONE in {time.time()-t0:.0f}s", flush=True)
    print(f"  results: {out_csv}", flush=True)
    print(f"  top-30 detail: {detail_csv}", flush=True)
    print(f"\nTop 10 by avgR (min 200 trades):", flush=True)
    filtered = [r for r in by_cfg if r["n_trades"] >= 200][:10]
    for r in filtered:
        print(f"  avgR={r['avgR']:+.3f}  n={r['n_trades']:5d}  ΣR={r['sumR']:+.0f}  "
              f"WR={r['wr']:.2f}  DD={r['max_dd']:.2f}  fx={r['final_x']:.2f}  "
              f"{r['key']}", flush=True)

if __name__ == "__main__":
    main()
