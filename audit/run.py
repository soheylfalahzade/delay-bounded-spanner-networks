#!/usr/bin/env python3
"""Run the independent checks on every graph in a directory (parallel, resumable)."""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from audit import exact, sensitivity, verify  # noqa: E402
from final import run_all as F  # noqa: E402
from roundtrip import roundtrip_spanner as S  # noqa: E402


def check_job(job):
    """Verify every construction independently and compare with the true optimum."""
    tag, source, t, limit, out = job
    target = os.path.join(out, "jobs", f"check_{tag}_t{t}.json")
    if os.path.exists(target):
        return f"skip {tag} t={t}"
    clock = time.perf_counter()
    net = S.Network(S.load(source))
    one = F.reverse_delete(net, t, "oneway")
    solutions = {"oneway": one,
                 "roundtrip": F.reverse_delete(net, t, "roundtrip", one),
                 "anyhour": F.reverse_delete(net, t, "anyhour", one)}
    rows = []
    for mode, keep in solutions.items():
        rows.append(dict(kind="certificate", network=tag, t=t, method=mode, arcs=net.m,
                         kept=int(keep.sum()), violations=verify.violations(
                             net.n, net.a, net.b, net.W, keep, t, mode),
                         arc_set=[int(e) for e in np.flatnonzero(keep)]))
    try:
        res = exact.minimum_spanner(net.n, net.a, net.b, net.H, t, time_limit=limit)
        keep = res["keep"]
        bad = None if keep is None else verify.violations(
            net.n, net.a, net.b, net.W, keep, t, "oneway")
        rows.append(dict(kind="exact", network=tag, t=t, method="milp", arcs=net.m,
                         kept=None if keep is None else int(keep.sum()), violations=bad,
                         lower_bound=res["lower_bound"], optimal=res["optimal"],
                         heuristic_kept=int(one.sum())))
    except exact.TooManyPaths:
        rows.append(dict(kind="exact", network=tag, t=t, method="path_cap_exceeded",
                         arcs=net.m, heuristic_kept=int(one.sum()), optimal=False))
    save(target, rows)
    return f"check {tag} t={t} ({time.perf_counter() - clock:.0f} s)"


def sensitivity_job(job):
    tag, source, t, profiles, out = job
    target = os.path.join(out, "jobs", f"sens_{tag}_t{t}.json")
    if os.path.exists(target):
        return f"skip {tag}"
    clock = time.perf_counter()
    G = S.load(source)
    base = S.Network(G)
    rows = []
    for name, W in sensitivity.variants(base.W, profiles).items():
        for e, (u, v) in enumerate(base.arcs):
            base.G[u][v]["alt"] = W[e].tolist()
        net = S.Network(base.G, attr="alt")
        one = F.reverse_delete(net, t, "oneway")
        rt = F.reverse_delete(net, t, "roundtrip", one)
        rows.append(dict(kind="sensitivity", network=tag, t=t, method=name, arcs=net.m,
                         oneway_pct=100 * float(one.mean()),
                         roundtrip_pct=100 * float(rt.mean())))
    save(target, rows)
    return f"sensitivity {tag} ({time.perf_counter() - clock:.0f} s)"


def save(target, rows):
    with open(target + ".tmp", "w") as fh:
        json.dump(rows, fh)
    os.replace(target + ".tmp", target)


def summarize(out):
    rows = [r for f in sorted(glob.glob(os.path.join(out, "jobs", "*.json")))
            for r in json.load(open(f))]
    df = pd.DataFrame(rows).drop(columns="arc_set", errors="ignore")
    df.to_csv(os.path.join(out, "audit.csv"), index=False)
    lines = []
    cert = df[df.kind == "certificate"]
    if len(cert):
        lines.append(f"Certificates re-checked: {len(cert)}; violating pairs: "
                     f"{int(cert.violations.sum())}")
    ex = df[(df.kind == "exact") & (df.optimal == True)]  # noqa: E712
    total = int((df.kind == "exact").sum())
    if len(ex):
        gap = 100 * (ex.heuristic_kept - ex.kept) / ex.kept
        lines.append(f"Exact one-way optimum proven in {len(ex)}/{total} cases; heuristic "
                     f"excess over optimum: median {gap.median():.2f}%, max {gap.max():.2f}%; "
                     f"violations of MILP solutions: {int(ex.violations.sum())}")
    sens = df[df.kind == "sensitivity"].copy()
    if len(sens):
        sens["saving_pp"] = sens.oneway_pct - sens.roundtrip_pct
        lines.append("Round-trip saving by traffic model (percentage points):\n" + sens.groupby(
            ["t", "method"]).saving_pp.agg(["count", "median", "min", "max"]).round(2).to_string())
    text = "\n".join(lines)
    with open(os.path.join(out, "AUDIT.md"), "w") as fh:
        fh.write("```\n" + text + "\n```\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default=os.path.join(ROOT, "cache_osm"))
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--t", type=float, nargs="+", default=[1.5, 2.0, 3.0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--time-limit", type=float, default=600, help="seconds per MILP")
    ap.add_argument("--no-metr", action="store_true", help="skip METR-LA profiles")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "audit"))
    args = ap.parse_args()
    graphs = ([(s.replace(":", "_"), s) for s in args.sources] if args.sources
              else F.discover(args.cache, 900))
    if not graphs:
        ap.error(f"no usable graph in {args.cache}")
    os.makedirs(os.path.join(args.out, "jobs"), exist_ok=True)
    profiles = None if args.no_metr else sensitivity.metr_profiles()
    with Pool(args.workers) as pool:
        checks = [(tag, src, t, args.time_limit, args.out) for tag, src in graphs for t in args.t]
        for msg in pool.imap_unordered(check_job, checks):
            print(msg, flush=True)
        sens = [(tag, src, 2.0, profiles, args.out) for tag, src in graphs]
        for msg in pool.imap_unordered(sensitivity_job, sens):
            print(msg, flush=True)
    summarize(args.out)


if __name__ == "__main__":
    main()
