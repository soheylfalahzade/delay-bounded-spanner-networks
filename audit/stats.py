#!/usr/bin/env python3
"""City-level statistics: one value per city, bootstrap CI, Holm-corrected Wilcoxon."""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def bootstrap_median_ci(x, reps=10000, seed=0):
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(x, size=(reps, len(x))), axis=1)
    return np.quantile(medians, [0.025, 0.975])


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def city_savings(df):
    """Saving against one-way per (city, t); several sizes of a city are averaged."""
    sp = df[df.part == "spanner"].copy()
    sp["city"] = sp.network.str.replace(r"_\d+$", "", regex=True)
    w = sp.pivot_table(index=["city", "t", "network"], columns="method", values="kept_pct")
    saving = w[["roundtrip", "anyhour"]].rsub(w["oneway"], axis=0)
    return saving.groupby(level=["t", "city"]).mean()


def table(df):
    s = city_savings(df)
    rows = []
    for t, g in s.groupby(level="t"):
        for mode in g.columns:
            x = g[mode].to_numpy()
            low, high = bootstrap_median_ci(x)
            rows.append(dict(t=t, mode=mode, cities=len(x), median=np.median(x),
                             ci_low=low, ci_high=high, p=wilcoxon(x).pvalue))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p)
    return out


def main():
    df = pd.concat(pd.read_csv(os.path.join(ROOT, "results", d, "all_results.csv"))
                   for d in ("final_multi", "final_large"))
    out = table(df)
    out.to_csv(os.path.join(ROOT, "results", "CITY_STATS.csv"), index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
