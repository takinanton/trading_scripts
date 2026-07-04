""
import os
import sys
import sqlite3
import time

LOG_PATH = "/app/naked_sl_sentinel.log"
ALERT_PATH = "/app/naked_sl_alert.log"

def _open_count(db_path: str) -> int:
    if not os.path.exists(db_path):
        return -1
    try:
        conn = sqlite3.connect(db_path, timeout=2.0)
        n = conn.execute(
            "SELECT COUNT(*) FROM trades "
            "WHERE sl_order_id IS NULL AND exit_price IS NULL"
        ).fetchone()[0]
        conn.close()
        return int(n)
    except Exception as e:
        return -2

def main(targets: list[tuple[str, str]]) -> None:
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    rows = []
    naked_total = 0
    for label, db in targets:
        n = _open_count(db)
        rows.append((label, db, n))
        if n > 0:
            naked_total += n

    line = f"{ts} sentinel " + " ".join(f"{lbl}={n}" for lbl, _, n in rows)
    try:
        with open(LOG_PATH, "a") as f:
            f.write(line + "\n")
    except OSError:
        pass

    if naked_total > 0:
        try:
            with open(ALERT_PATH, "a") as f:
                for lbl, _, n in rows:
                    if n > 0:
                        f.write(f"{ts} ALERT {lbl} naked_open_trades={n}\n")
        except OSError:
            pass
        print(line, file=sys.stderr)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: check_naked.py LABEL=DB [LABEL=DB ...]", file=sys.stderr)
        sys.exit(2)
    targets = []
    for arg in sys.argv[1:]:
        if "=" not in arg:
            continue
        label, db = arg.split("=", 1)
        targets.append((label, db))
    main(targets)
