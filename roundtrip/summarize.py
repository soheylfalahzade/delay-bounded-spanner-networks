#!/usr/bin/env python3
"""Aggregate results/roundtrip/*.csv: median over deletion orders, plus ranges."""
import glob
import os

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
files = sorted(glob.glob(os.path.join(ROOT, "results", "roundtrip", "*.csv")))
df = pd.concat([pd.read_csv(f) for f in files if not f.endswith("summary.csv")])
g = df.groupby(["network", "t", "method"])
out = g.agg(orders=("order", "count"), kept=("kept_pct", "median"),
            kept_min=("kept_pct", "min"), kept_max=("kept_pct", "max"),
            cost=("kept_cost_pct", "median"), worst_oneway=("max_oneway", "max"),
            worst_roundtrip=("max_roundtrip", "max")).round(3).reset_index()
out.to_csv(os.path.join(ROOT, "results", "roundtrip", "summary.csv"), index=False)
print(out.to_string(index=False))

# Paired saving: same network, t and deletion order.
w = df.pivot_table(index=["network", "t", "order"], columns="method", values="kept_pct")
w = w.dropna(subset=["minimal_oneway"])
for m in ("minimal_roundtrip", "roundtrip_from_oneway"):
    s = (w["minimal_oneway"] - w[m]).groupby(level=["network", "t"]).agg(["min", "median", "max"])
    print(f"\nArcs saved vs minimal_oneway (percentage points), {m}\n{s.round(2)}")
