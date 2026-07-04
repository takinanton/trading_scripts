""
import json
from pathlib import Path
import yfinance as yf
import pandas as pd

df = yf.download("^VIX", period="730d", interval="1h", progress=False, auto_adjust=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)
df = df.dropna(subset=["Close"])
rows = [[int(ts.value // 10**6), float(row["Close"])] for ts, row in df.iterrows()]
out = Path("data/vix_1h_730d.json")
json.dump({"ticker": "^VIX", "tf": "1h", "rows": rows}, open(out, "w"))
print(f"VIX: {len(rows)} 1h bars  first={rows[0]}  last={rows[-1]}")
