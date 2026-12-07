"""E5: REGION faults (a disc of radius R metres closes every arc with an endpoint inside).
Backbone = base->site certified backbone (forward, t=1.5). Pairs whose base or site lies inside
the disc are skipped. Repair is trained on one set of discs and evaluated on a DIFFERENT held-out
set of discs, so the reported residual is an honest generalisation number (no guarantee beyond
the sampled family). Checked at FAULT_HOURS only."""
import sys, os, json, math, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import networkx as nx
import run_spanner_benchmark as R
from terminal_spanner import farthest_point_bases, INF
from run_e1c_lib import target_spanner

SYN = os.environ.get("SYNTHETIC", "0") == "1"
FAULT_HOURS = (4, 17)
TS = 1.5
RADII = (150, 300)
N_TRAIN, N_TEST = 60, 60


def graph_of(G, arcs):
    H = nx.DiGraph(); H.add_nodes_from(G.nodes())
    for u, v in arcs:
        H.add_edge(u, v, **G[u][v])
    return H


def disc(G, xy, nodes, center, rad):
    cx, cy = xy[center]
    d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
    inside = {nodes[i] for i in np.where(d <= rad)[0]}
    arcs = {(u, v) for u, v in G.edges() if u in inside or v in inside}
    return inside, arcs


def broken(G, H, B, T, inside, arcs, tau):
    w = lambda u, v, d: None if (u, v) in arcs else d["tt"][tau]
    out = []
    for b in B:
        if b in inside:
            continue
        dG, pG = nx.single_source_dijkstra(G, b, weight=w)
        dH, _ = nx.single_source_dijkstra(H, b, weight=w)
        for v in T:
            if v == b or v in inside or v not in dG or dG[v] <= 0:
                continue
            if dH.get(v, INF) > TS * dG[v] * (1 + 1e-9):
                out.append((b, v, pG[v]))
    return out


def share(G, H, B, T, faults):
    hit, pairs, tot = 0, 0, 0
    for inside, arcs in faults:
        bad = sum(len(broken(G, H, B, T, inside, arcs, tau)) for tau in FAULT_HOURS)
        hit += bad > 0; pairs += bad
        tot += len(B) * len(T) * len(FAULT_HOURS)
    return hit / max(1, len(faults)), pairs / max(1, tot)


def run_city(spec, G, B, T, rng):
    m = len(G.edges)
    kept, _ = target_spanner(G, B, T, TS)
    nodes = list(G.nodes())
    xy = np.array([[G.nodes[n]["x"] * 111000 * math.cos(math.radians(G.nodes[n]["y"])), G.nodes[n]["y"] * 111000] for n in nodes])
    idx = {n: i for i, n in enumerate(nodes)}
    rows = []
    for rad in RADII:
        # centres: random nodes of the whole network (train) and a disjoint random set (test)
        pool = rng.sample(range(len(nodes)), min(len(nodes), N_TRAIN + N_TEST))
        tr = [disc(G, xy, nodes, c, rad) for c in pool[:N_TRAIN]]
        te = [disc(G, xy, nodes, c, rad) for c in pool[N_TRAIN:N_TRAIN + N_TEST]]
        H0 = graph_of(G, kept)
        hit0, pr0 = share(G, H0, B, T, te)
        rep = set(kept)
        for _ in range(2):
            Hr = graph_of(G, rep); added = 0
            for inside, arcs in tr:
                for tau in FAULT_HOURS:
                    for b, v, path in broken(G, Hr, B, T, inside, arcs, tau):
                        for a in zip(path[:-1], path[1:]):
                            if a not in rep:
                                rep.add(a); Hr.add_edge(a[0], a[1], **G[a[0]][a[1]]); added += 1
            if not added:
                break
        Hr = graph_of(G, rep)
        hit1, pr1 = share(G, Hr, B, T, te)
        rows.append(dict(city=spec["name"], radius_m=rad, n=len(nodes), m=m, bases=len(B), targets=len(T),
                         backbone=len(kept) / m, repaired_retention=len(rep) / m,
                         test_faults_breaking_before=hit0, test_broken_pair_share_before=pr0,
                         test_faults_breaking_after=hit1, test_broken_pair_share_after=pr1))
        print(rows[-1], flush=True)
    return rows


if not SYN:
    import osmnx as ox
    from run_e1d_helpers import fetch_points, snap, BASE_TAGS, SITE_TAGS

rows = []
for spec in [c for c in R._select_cities(False) if c["name"] in ("Yazd", "Tehran", "Manhattan", "Tokyo", "Cairo", "Isfahan")]:
    print(spec["name"], flush=True)
    G = R.build_city_network(spec, grid_n=13, force_synthetic=SYN, use_cache=not SYN)
    if SYN:
        B = farthest_point_bases(G, 2)
        T = random.Random(1).sample([x for x in G.nodes() if x not in B], 20)
    else:
        lat, dist = spec["lat"], spec["dist"]
        B = snap(G, fetch_points(lat, spec["lon"], dist, BASE_TAGS), lat)
        T = [x for x in snap(G, fetch_points(lat, spec["lon"], dist, SITE_TAGS), lat) if x not in B]
        if not B:
            B = farthest_point_bases(G, 3)
        B = B[:6]
        if len(T) < 3:
            continue
    rows += run_city(spec, G, B, T, random.Random(11))
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/e5_regions%s.json" % ("_syn" if SYN else ""), "w"), indent=1)
