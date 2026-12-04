import pandas as pd
from pathlib import Path

files = {
    "online_retail": "data/samples/online_retail.csv",
    "supply_chain": "data/samples/supply_chain.csv",
}

for name, path in files.items():
    p = Path(path)
    if not p.exists():
        print(f"MISSING: {path}")
        continue

    df = pd.read_csv(p, encoding="latin1", low_memory=False)
    print(f"\n=== {name.upper()} ===")
    print(f"Full shape: {df.shape}")
    print("Columns:", list(df.columns))
    nulls = (df.isna().mean() * 100).round(1)
    print("Null % (>0):", nulls[nulls > 0].to_dict())

    # Save a reproducible 15,000-row sample for GitHub & Streamlit
    sample = df.sample(n=min(15000, len(df)), random_state=42)
    out_path = f"data/samples/{name}_sample.csv"
    sample.to_csv(out_path, index=False)
    print(f"Saved sample -> {out_path} ({sample.shape})")