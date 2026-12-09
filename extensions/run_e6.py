"""E6: systematic region-fault certification + disjoint-paths baseline.
Fault family F_R = all discs of radius R centred at ANY node (closed arc set = arcs with an endpoint inside).
Construction: start from the base->site backbone (t=TS, forward); for every fault that closes a backbone arc,
add the shortest path in G-F of every violated (base, site) pair. Adding arcs never breaks an already satisfied
constraint, so ONE pass gives a certificate for the whole family at FAULT_HOURS; a second full scan re-verifies it.
Pairs whose base or site lies inside the disc are skipped. Hours: FAULT_HOURS only (not an all-hours certificate).
Held-out check: discs centred at random arc midpoints (not nodes).
Baseline: greedy arc-disjoint pair (P1 = shortest path, P2 = shortest path avoiding P1's arcs) for every pair/hour,
then tested against the SAME fault family. Env: CITIES=Yazd,Tehran  RADII=150,300  SYNTHETIC=1"""
import sys, os, json, math, random, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import networkx as nx
import run_spanner_benchmark as R
from terminal_spanner import farthest_point_bases, INF
from run_e1c_lib import target_spanner

SYN = os.environ.get("SYNTHETIC", "0") == "1"
CITIES = os.environ.get("CITIES", "Yazd,Tehran,Manhattan,Tokyo,Cairo,Isfahan").split(",")
RADII = [int(x) for x in os.environ.get("RADII", "150,300").split(",")]
FAULT_HOURS = (4, 17)
TS = float(os.environ.get("TS", "1.5"))
STATIC = os.environ.get("STATIC", "0") == "1"   # congestion-free interval model: weights = free_flow
MU = float(os.environ.get("MU", "1.0"))          # certify for ANY weights in [ff, MU*ff]  ==> static stretch TS/MU
if STATIC:
    TS = TS / MU
    FAULT_HOURS = (17,)   # hours are identical in the congestion-free mode
N_HELD = 100


def graph_of(G, arcs):
    H = nx.DiGraph(); H.add_nodes_from(G.nodes())
    for u, v in arcs:
        H.add_edge(u, v, **G[u][v])
    return H


def make_fault(G, xy, nodes, cx, cy, rad):
    d = np.hypot(xy[:, 0] - cx, xy[:, 1] - cy)
    inside = {nodes[i] for i in np.where(d <= rad)[0]}
    arcs = set()
    for u in inside:
        arcs.update(G.out_edges(u)); arcs.update(G.in_edges(u))
    return frozenset(inside), frozenset(arcs)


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


def scan(G, H, B, T, faults, rep_arcs):
    """returns (faults_breaking, broken_pairs, total_pairs) over faults that close an arc of rep_arcs."""
    fb, bp, tot = 0, 0, 0
    for inside, arcs in faults:
        if not (arcs & rep_arcs):
            tot += len(B) * len(T) * len(FAULT_HOURS)
            continue
        n = sum(len(broken(G, H, B, T, inside, arcs, tau)) for tau in FAULT_HOURS)
        fb += n > 0; bp += n; tot += len(B) * len(T) * len(FAULT_HOURS)
    return fb / max(1, len(faults)), bp / max(1, tot)


def disjoint_pair_baseline(G, B, T):
    kept = set()
    for tau in FAULT_HOURS:
        w = lambda u, v, d: d["tt"][tau]
        for b in B:
            dG, pG = nx.single_source_dijkstra(G, b, weight=w)
            for v in T:
                if v == b or v not in pG:
                    continue
                p1 = pG[v]; a1 = set(zip(p1[:-1], p1[1:])); kept |= a1
                w2 = lambda u, x, d, a1=a1: None if (u, x) in a1 else d["tt"][tau]
                try:
                    p2 = nx.dijkstra_path(G, b, v, weight=w2)
                    kept |= set(zip(p2[:-1], p2[1:]))
                except nx.NetworkXNoPath:
                    pass
    return kept


def run_city(spec, G, B, T):
    if STATIC:
        for u, v, d in G.edges(data=True):
            d["tt"] = [d["free_flow"]] * 24
    nodes = list(G.nodes()); m = G.number_of_edges()
    xy = np.array([[G.nodes[n]["x"] * 111000 * math.cos(math.radians(G.nodes[n]["y"])), G.nodes[n]["y"] * 111000] for n in nodes])
    kept, _ = target_spanner(G, B, T, TS)
    base2 = disjoint_pair_baseline(G, B, T)
    arcs_list = list(G.edges()); rng = random.Random(5)
    pos_ = {x: i for i, x in enumerate(nodes)}
    if not SYN:   # held-out discs only in the INNER disc around the city centre (outer ring is just context)
        cx0 = spec["lon"] * 111000 * math.cos(math.radians(spec["lat"])); cy0 = spec["lat"] * 111000
        inner = float(os.environ.get("INNER", spec["dist"]))
        near = lambda x: math.hypot(xy[pos_[x], 0] - cx0, xy[pos_[x], 1] - cy0) <= inner
        arcs_list = [(u, v) for (u, v) in arcs_list if near(u) and near(v)]
    mid = []
    for (u, v) in rng.sample(arcs_list, min(N_HELD, len(arcs_list))):
        i, j = pos_[u], pos_[v]
        mid.append(((xy[i, 0] + xy[j, 0]) / 2, (xy[i, 1] + xy[j, 1]) / 2))
    rows = []
    for rad in RADII:
        t0 = time.time()
        fam = list({make_fault(G, xy, nodes, xy[i, 0], xy[i, 1], rad) for i in range(len(nodes))})
        held = [make_fault(G, xy, nodes, cx, cy, rad) for cx, cy in mid]
        rep = set(kept); Hr = graph_of(G, rep)
        order = list(fam); random.Random(3).shuffle(order)
        for inside, arcs in order:
            if not (arcs & rep):
                continue
            for tau in FAULT_HOURS:
                for b, v, path in broken(G, Hr, B, T, inside, arcs, tau):
                    for a in zip(path[:-1], path[1:]):
                        if a not in rep:
                            rep.add(a); Hr.add_edge(a[0], a[1], **G[a[0]][a[1]])
        # independent re-verification of the whole family, then held-out and baseline
        fb_fam, pr_fam = scan(G, Hr, B, T, fam, rep)
        H0 = graph_of(G, kept)
        fb_h0, pr_h0 = scan(G, H0, B, T, held, set(kept))
        fb_h1, pr_h1 = scan(G, Hr, B, T, held, rep)
        Hb = graph_of(G, base2)
        fb_b, pr_b = scan(G, Hb, B, T, fam, base2)
        rows.append(dict(city=spec["name"], outer_m=int(os.environ.get("OUTER", spec["dist"])), static=STATIC, mu=MU, t_input=TS * (MU if STATIC else 1), t_effective=TS, radius_m=rad, n=len(nodes), m=m, bases=len(B), targets=len(T),
                         distinct_faults=len(fam), backbone=len(kept) / m, certified_retention=len(rep) / m,
                         family_residual_faults=fb_fam, family_residual_pair_share=pr_fam,
                         heldout_breaking_before=fb_h0, heldout_breaking_after=fb_h1,
                         heldout_pair_share_after=pr_h1,
                         disjoint_baseline_retention=len(base2) / m,
                         disjoint_baseline_faults_breaking=fb_b, disjoint_baseline_pair_share=pr_b,
                         sec=round(time.time() - t0)))
        print(rows[-1], flush=True)
    return rows


if not SYN:
    import osmnx as ox
    from run_e1d_helpers import fetch_points, snap, BASE_TAGS, SITE_TAGS

rows = []
for spec in [c for c in R._select_cities(False) if c["name"] in CITIES]:
    print(spec["name"], flush=True)
    G = R.build_city_network(dict(spec, dist=int(os.environ.get("OUTER", spec["dist"]))), grid_n=13, force_synthetic=SYN, use_cache=not SYN)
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
    rows += run_city(spec, G, B, T)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/e6_systematic%s%s%s.json" % ("_syn" if SYN else "", ("_outer" + os.environ["OUTER"]) if "OUTER" in os.environ else "", ("_static_mu%s_t%s" % (MU, TS * MU)) if STATIC else ""), "w"), indent=1)
