"""Where do the disc cuts of E7c sit, and what do they cut off? (diagnosis for suspicious cities, e.g. Isfahan)
For every pair with rho <= RMAX: centre of the minimal disc, sizes of the two sides left after closing it
(nodes still reachable from the base / still able to reach the site), then clusters of centres with map links.
A small side (< POCKET nodes) = base or site sits in a pocket; two large sides = a genuine bottleneck that splits the city.
Env: CITIES (default Isfahan), OUTER=3000, ACC=200, RMAX=300, POCKET=300, SYNTHETIC=1"""
import sys, os, json, math, random, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree
import run_spanner_benchmark as R
from terminal_spanner import farthest_point_bases
from e7_lib import xy_of, disc_min, reach_sizes, core_snap

SYN = os.environ.get("SYNTHETIC", "0") == "1"
CITIES = os.environ.get("CITIES", "Isfahan").split(",")
ACC = float(os.environ.get("ACC", "200")); RMAX = float(os.environ.get("RMAX", "300")); POCKET = int(os.environ.get("POCKET", "300"))
CAP = 600.0
if not SYN:
    import osmnx as ox
    from run_e1d_helpers import fetch_points, snap, BASE_TAGS, SITE_TAGS

os.makedirs("results/extensions", exist_ok=True)
for spec in [c for c in R._select_cities(False) if c["name"] in CITIES]:
    print(spec["name"], flush=True)
    G = R.build_city_network(dict(spec, dist=int(os.environ.get("OUTER", spec["dist"]))), grid_n=13, force_synthetic=SYN, use_cache=not SYN)
    if SYN:
        B = farthest_point_bases(G, 2); T = random.Random(1).sample([x for x in G.nodes() if x not in B], 20)
    else:
        lat, dist = spec["lat"], spec["dist"]
        B = snap(G, fetch_points(lat, spec["lon"], dist, BASE_TAGS), lat)
        T = [x for x in snap(G, fetch_points(lat, spec["lon"], dist, SITE_TAGS), lat) if x not in B]
        if not B:
            B = farthest_point_bases(G, 3)
        B = B[:6]
        B, _, _ = core_snap(G, B); T, _, _ = core_snap(G, T); T = [x for x in T if x not in B]
    nodes = list(G.nodes()); n = len(nodes); pos = {x: i for i, x in enumerate(nodes)}
    xy = xy_of(G, nodes); tree = cKDTree(xy)
    arcs = np.array([(pos[u], pos[v]) for u, v in G.edges()]); row, col = arcs[:, 0], arcs[:, 1]
    cx0 = spec["lon"] * 111000 * math.cos(math.radians(spec["lat"])); cy0 = spec["lat"] * 111000
    recs = []
    for b in B:
        dist_ff, paths = nx.single_source_dijkstra(G, b, weight="free_flow")
        for v in T:
            if v == b or v not in paths:
                continue
            pn = [pos[x] for x in paths[v]]
            R_, c = disc_min(xy, tree, row, col, n, pn, pos[b], pos[v], CAP, ACC)
            if c is None or R_ > RMAX:
                continue
            d = np.hypot(xy[:, 0] - xy[c, 0], xy[:, 1] - xy[c, 1]); inside = d <= R_
            fs, bs = reach_sizes(row, col, n, inside, pos[b], pos[v])
            recs.append(dict(base=b, site=v, rho=R_, centre=c, lat=G.nodes[nodes[c]]["y"], lon=G.nodes[nodes[c]]["x"],
                             dist_to_city_centre=float(np.hypot(xy[c, 0] - cx0, xy[c, 1] - cy0)),
                             base_side=fs, site_side=bs, small_side=min(fs, bs), n_inside=int(inside.sum())))
    name = spec["name"]
    with open("results/extensions/cuts_%s%s.csv" % (name, "_syn" if SYN else ""), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()) if recs else ["none"]); w.writeheader()
        for r in recs:
            w.writerow(r)
    print("  pairs with rho <= %.0f m: %d" % (RMAX, len(recs)))
    if not recs:
        continue
    small = [r for r in recs if r["small_side"] < POCKET]
    print("  of which cut off a pocket (< %d nodes on the small side): %d (%.0f%%); two large sides: %d" % (POCKET, len(small), 100 * len(small) / len(recs), len(recs) - len(small)))
    # greedy clusters of disc centres (250 m)
    pts = np.array([xy[r["centre"]] for r in recs]); left = list(range(len(recs))); clusters = []
    while left:
        cnt = [(sum(np.hypot(*(pts[j] - pts[i])) <= 250 for j in left), i) for i in left]
        _, i = max(cnt)
        mem = [j for j in left if np.hypot(*(pts[j] - pts[i])) <= 250]
        clusters.append(mem); left = [j for j in left if j not in mem]
    print("  top cut locations (OpenStreetMap link, #pairs, median rho, median small side, median distance to centre):")
    for mem in sorted(clusters, key=len, reverse=True)[:8]:
        rr = [recs[j] for j in mem]
        lat = float(np.median([r["lat"] for r in rr])); lon = float(np.median([r["lon"] for r in rr]))
        print("   https://www.openstreetmap.org/?mlat=%.5f&mlon=%.5f#map=17/%.5f/%.5f  pairs=%d  rho=%.0f m  small_side=%d  dist=%.0f m" % (
            lat, lon, lat, lon, len(mem), np.median([r["rho"] for r in rr]), np.median([r["small_side"] for r in rr]),
            np.median([r["dist_to_city_centre"] for r in rr])))
