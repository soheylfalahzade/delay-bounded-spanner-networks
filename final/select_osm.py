#!/usr/bin/env python3
"""Link one real OSM graph per city, within a node range, into a directory."""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--min-nodes", type=int, default=100)
ap.add_argument("--max-nodes", type=int, default=900)
ap.add_argument("--dir", default="cache_osm")
args = ap.parse_args()

best = {}
for root in ("~/repo", "~/delay-bounded-spanner-networks"):
    for m in sorted(glob.glob(os.path.expanduser(root) + "/results/graph_cache/*.meta.json")):
        p = m[:-len(".meta.json")] + ".pkl"
        with open(m) as fh:
            d = json.load(fh)
        city = os.path.basename(p).rsplit("_", 1)[0]
        if (os.path.exists(p) and d.get("source") == "osmnx" and city != "focus"
                and args.min_nodes <= d["nodes"] <= args.max_nodes
                and d["nodes"] > best.get(city, (0, ""))[0]):
            best[city] = (d["nodes"], p)
os.makedirs(args.dir, exist_ok=True)
for city, (n, p) in sorted(best.items()):
    link = os.path.join(args.dir, os.path.basename(p))
    if not os.path.lexists(link):
        os.symlink(p, link)
    print(city, n)
print(len(best), "cities")
