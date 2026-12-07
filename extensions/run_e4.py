"""E4: single-arc fault tolerance of the base->site backbone (forward direction, t=1.5).
1) How often does closing ONE backbone arc break the delay bound (or disconnect a site)?
2) Greedy repair: add the shortest path in G-e for every broken (base, site, e); retention after repair.
Checked only at hours FAULT_HOURS (peak + night) to keep runtime low; this is NOT an all-hours certificate."""
import sys, os, json, math, random
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import networkx as nx
import run_spanner_benchmark as R
from terminal_spanner import farthest_point_bases, INF
from run_e1c_lib import target_spanner

SYN = os.environ.get("SYNTHETIC", "0") == "1"
FAULT_HOURS = (4, 17)
T_STRETCH = 1.5
EPS = 1e-9


def sp(G, b, tau, skip=None):
    w = lambda u, v, d: INF if (u, v) == skip else d["tt"][tau]
    return nx.single_source_dijkstra(G, b, weight=lambda u, v, d: (None if (u, v) == skip else d["tt"][tau]))


def graph_of(G, arcs):
    H = nx.DiGraph(); H.add_nodes_from(G.nodes())
    for u, v in arcs:
        H.add_edge(u, v, **G[u][v])
    return H


def broken(G, H, B, T, e, tau):
    """(b, v, path_in_G_minus_e) triples whose bound fails after closing e."""
    out = []
    for b in B:
        dG, pG = sp(G, b, tau, skip=e)
        dH, _ = sp(H, b, tau, skip=e)
        for v in T:
            if v == b or v not in dG or dG[v] <= 0:
                continue
            if dH.get(v, INF) > T_STRETCH * dG[v] * (1 + 1e-9):
                out.append((b, v, pG[v]))
    return out


def run_city(spec, G, B, T):
    kept, _ = target_spanner(G, B, T, T_STRETCH)
    m = len(G.edges)
    base_ret = len(kept) / m
    H = graph_of(G, kept)
    nfail_arcs, nfail_pairs, npairs = 0, 0, 0
    for e in list(kept):
        bad = []
        for tau in FAULT_HOURS:
            bad += broken(G, H, B, T, e, tau)
        npairs += len(B) * len(T) * len(FAULT_HOURS)
        nfail_pairs += len(bad)
        nfail_arcs += bool(bad)
    # greedy repair (2 rounds)
    rep = set(kept)
    for rnd in range(2):
        Hr = graph_of(G, rep)
        added = 0
        for e in list(rep):
            for tau in FAULT_HOURS:
                for b, v, path in broken(G, Hr, B, T, e, tau):
                    for a in zip(path[:-1], path[1:]):
                        if a not in rep:
                            rep.add(a); Hr.add_edge(a[0], a[1], **G[a[0]][a[1]]); added += 1
        if not added:
            break
    # final check on repaired backbone
    Hr = graph_of(G, rep)
    left = 0
    for e in rep:
        for tau in FAULT_HOURS:
            left += len(broken(G, Hr, B, T, e, tau))
    return dict(city=spec["name"], n=G.number_of_nodes(), m=m, bases=len(B), targets=len(T), t=T_STRETCH,
                backbone=base_ret, arcs_whose_failure_breaks=nfail_arcs / max(1, len(kept)),
                broken_pair_share=nfail_pairs / max(1, npairs),
                repaired_retention=len(rep) / m, residual_broken_after_repair=left)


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
    rows.append(run_city(spec, G, B, T)); print(rows[-1], flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/e4_faults%s.json" % ("_syn" if SYN else ""), "w"), indent=1)
