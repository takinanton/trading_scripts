import json, os, sys, glob
data_dir = r"C:\Users\user\Desktop\HL\data\kf_1h_full"
files = [f for f in os.listdir(data_dir) if f.endswith(".json") and not f.startswith("._")]
print(f"FILES: {len(files)}")
sample = files[0]
d = json.load(open(os.path.join(data_dir, sample)))
print(f"sample={sample}; keys={list(d.keys())}")
ck = [k for k in d if isinstance(d[k], list)][0]
print(f"candle_key={ck}; len={len(d[ck])}")
print(f"first={d[ck][0]}")
print(f"last={d[ck][-1]}")
print(f"step_sec={(d[ck][1][0]-d[ck][0][0])//1000}")
print(f"window_days={(d[ck][-1][0]-d[ck][0][0])/1000/86400:.0f}")
print()
print("--- ALL FILES (no leading dot) ---")
for f in sorted(files):
    print(f.replace("_USD_USD.json", ""))
