""
from __future__ import annotations

import polars as pl

def honest_sim(
    df_trades: pl.DataFrame,
    risk: float = 0.02,
    mm_cap_pct: float = 50.0,
    leverage: float = 5.0,
    starting_equity: float = 10_000.0,
) -> tuple[float, float, int]:
    ""
    events = []
    for idx, r in enumerate(df_trades.iter_rows(named=True)):
        events.append((int(r["entry_ts"]), 1, idx, r))
        events.append((int(r["exit_ts"]), 0, idx, r))
    events.sort()

    eq = peak = starting_equity
    dd = 0.0
    open_pos: dict[int, tuple[float, float, float]] = {}
    accepted = 0

    for ts, evt, idx, r in events:
        if evt == 0:
            if idx in open_pos:
                _margin, rd_entry, rr = open_pos.pop(idx)
                eq += rd_entry * rr
                peak = max(peak, eq)
                dd = max(dd, (peak - eq) / peak * 100)
        else:
            ep, si = r["entry_price"], r["sl_initial"]
            sld = abs(ep - si) / ep
            if sld <= 0:
                continue
            rd = eq * risk
            margin = (rd / sld) / leverage
            om = sum(m for m, _, _ in open_pos.values())
            if (om + margin) / eq * 100 > mm_cap_pct:
                continue
            open_pos[idx] = (margin, rd, r["realized_r"])
            accepted += 1
    return eq, dd, accepted

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: portfolio_real.py <trades.parquet> [risk=0.02]")
        sys.exit(1)
    df = pl.read_parquet(sys.argv[1]).sort("entry_ts")
    risk = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
    eq, dd, acc = honest_sim(df, risk=risk)
    cagr_4y = ((eq / 10000) ** (1 / 4) - 1) * 100
    print(f"trades: {len(df)}  accepted: {acc}")
    print(f"final equity: ${eq:,.0f}  return: {(eq/10000-1)*100:+.1f}%")
    print(f"max DD: {dd:.1f}%  CAGR(4y): {cagr_4y:+.2f}%/y")
