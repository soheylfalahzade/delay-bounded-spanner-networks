#!/usr/bin/env python3
"""Paired, per-network statistics over all finished runs."""
import glob
import os

import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")


def spread(x):
    return f"{x.median():.2f} [{x.min():.2f}, {x.max():.2f}]"


def main():
    out = []
    runs = {os.path.basename(os.path.dirname(f)): pd.read_csv(f) for f in
            sorted(glob.glob(os.path.join(RES, "final*", "all_results.csv")))}
    if {"final_multi", "final_large"} <= set(runs):  # all OSM networks, rho = 150 m
        runs["osm_all"] = pd.concat([runs["final_multi"], runs["final_large"]])
    for name, df in runs.items():
        sp = df[df.part == "spanner"]
        for t, g in sp.groupby("t"):
            w = g.pivot_table(index="network", columns="method", values="kept_pct")
            low = g.pivot_table(index="network", columns="method", values="forced_pct")
            for m in ("roundtrip", "anyhour"):
                d = w["oneway"] - w[m]
                p = wilcoxon(d).pvalue if len(d) >= 6 and (d != 0).any() else float("nan")
                out.append(dict(run=name, t=t, item=f"saving_{m}_pp", n=len(d),
                                value=spread(d), positive=int((d > 0).sum()), p=p))
            for m in w.columns:
                out.append(dict(run=name, t=t, item=f"gap_to_forced_{m}_pp", n=len(w),
                                value=spread(w[m] - low[m])))
        for (t, m), g in df[df.part == "disc"].groupby(["t", "method"]):
            rho = f"{g.rho.iloc[0]:g}"
            out.append(dict(run=name, t=t, item=f"{m}_rho{rho}_kept_pct",
                            n=len(g), value=spread(g.kept_pct)))
            out.append(dict(run=name, t=t, item=f"{m}_rho{rho}_violation_pct",
                            n=len(g), value=spread(g.random_disc_violation_pct)))
    shares = []
    for f in glob.glob(os.path.join(RES, "roundtrip", "frontier", "*.csv")):
        d = pd.read_csv(f)
        if d.network.iloc[0] == "metrla" or d.network.iloc[0].startswith("synthetic"):
            continue  # OSM networks only
        for t, g in d.groupby("t"):
            k = g.sort_values("beta").kept_pct.to_numpy()
            if len(k) == 5 and k[0] > k[-1]:  # beta/t = 1, 1.5, 2, 3, uncapped
                for i, factor in ((1, 1.5), (2, 2.0), (3, 3.0)):
                    shares.append(dict(city=d.network.iloc[0], t=t, factor=factor,
                                       share=100 * (k[0] - k[i]) / (k[0] - k[-1])))
    if shares:
        for (t, factor), g in pd.DataFrame(shares).groupby(["t", "factor"]):
            out.append(dict(run="frontier_osm", t=t, item=f"share_beta_{factor:g}t_pct",
                            n=len(g), value=spread(g.share)))
    table = pd.DataFrame(out)
    table.to_csv(os.path.join(RES, "ANALYSIS.csv"), index=False)
    print(table.to_string(index=False, na_rep=""))


if __name__ == "__main__":
    main()
