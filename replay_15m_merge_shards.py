""
import json, os, sys
from collections import defaultdict

def agg(trades):
    if not trades:
        return {'n': 0, 'win_pct': 0, 'avg_R_net': 0, 'sum_R_net': 0,
                'sum_R_long': 0, 'sum_R_short': 0, 'n_long': 0, 'n_short': 0,
                'max_dd_R': 0, 'avg_stop_pct': 0, 'long_pct': 0}
    trades = sorted(trades, key=lambda t: t['open_ts'])
    rs = [t['pnl_R_net'] for t in trades]
    wins = sum(1 for r in rs if r > 0)
    longs = [t for t in trades if t['direction'] == 'long']
    shorts = [t for t in trades if t['direction'] == 'short']
    cum = 0.0; peak = 0.0; max_dd = 0.0
    for r in rs:
        cum += r; peak = max(peak, cum); max_dd = min(max_dd, cum - peak)
    return {
        'n': len(trades),
        'win_pct': round(wins/len(trades)*100, 1),
        'avg_R_net': round(sum(rs)/len(rs), 3),
        'sum_R_net': round(sum(rs), 1),
        'sum_R_long': round(sum(t['pnl_R_net'] for t in longs), 1),
        'sum_R_short': round(sum(t['pnl_R_net'] for t in shorts), 1),
        'n_long': len(longs), 'n_short': len(shorts),
        'long_pct': round(len(longs)/len(trades)*100, 1),
        'max_dd_R': round(max_dd, 1),
        'avg_stop_pct': round(sum(t['stop_pct'] for t in trades)/len(trades)*100, 3),
    }

def per_pattern(trades):
    by = defaultdict(list)
    for t in trades:
        by[t['pattern']].append(t)
    out = {}
    for p, ts in sorted(by.items()):
        rs = [t['pnl_R_net'] for t in ts]
        wins = sum(1 for r in rs if r > 0)
        out[p] = {'n': len(ts), 'win_pct': round(wins/len(ts)*100, 1),
                  'avg_R_net': round(sum(rs)/len(rs), 3),
                  'sum_R_net': round(sum(rs), 1)}
    return out

def per_direction(trades):
    out = {}
    for d in ('long', 'short'):
        sub = [t for t in trades if t['direction'] == d]
        if not sub:
            out[d] = {'n': 0}
            continue
        rs = [t['pnl_R_net'] for t in sub]
        wins = sum(1 for r in rs if r > 0)
        out[d] = {'n': len(sub), 'win_pct': round(wins/len(sub)*100, 1),
                  'avg_R_net': round(sum(rs)/len(rs), 3),
                  'sum_R_net': round(sum(rs), 1)}
    return out

def main():
    shard_dir, out_path = sys.argv[1], sys.argv[2]
    shards = sorted([f for f in os.listdir(shard_dir) if f.startswith('shard_') and f.endswith('.json')])
    print(f"merging {len(shards)} shards from {shard_dir} → {out_path}")
    merged_trades = defaultdict(list)
    meta = {}
    for fn in shards:
        with open(os.path.join(shard_dir, fn)) as f:
            d = json.load(f)
        meta = d.get('meta', meta)
        for v, trades in d.get('trades', {}).items():
            merged_trades[v].extend(trades)
        print(f"  {fn}: { {v: len(d.get('trades', {}).get(v, [])) for v in d.get('trades', {})} }")

    summary = {}
    for v, trades in merged_trades.items():
        summary[v] = {
            'overall': agg(trades),
            'by_pattern': per_pattern(trades),
            'by_direction': per_direction(trades),
        }
        a = summary[v]['overall']
        print(f"\n{v}: n={a['n']}  win%={a['win_pct']}  avgR_net={a['avg_R_net']:+.3f}  "
              f"sumR={a['sum_R_net']:+.1f}  max_dd={a['max_dd_R']}  long%={a['long_pct']}")
        for p, st in summary[v]['by_pattern'].items():
            print(f"    {p:20} n={st['n']:5}  win%={st['win_pct']:5}  "
                  f"avgR={st['avg_R_net']:+.3f}  sumR={st['sum_R_net']:+.1f}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump({'meta': meta, 'summary': summary, 'trades': merged_trades}, f, indent=2, default=str)
    print(f"\nWrote → {out_path}")

if __name__ == '__main__':
    main()
