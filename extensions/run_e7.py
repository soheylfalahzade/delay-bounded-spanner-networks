"""E7: structural resilience profile of base->site pairs (graph-theoretic part).

For every (base b, site v) pair (directed, free-flow metric for the reference path):
  lam   = max number of arc-disjoint b->v paths, capped at 3 (Menger). lam = 1 means a single arc cuts the pair.
  rho   = DISC-DISCONNECTION RADIUS: smallest radius R (metres, discs centred at graph nodes, the same family as E6,
          not covering b or v) whose closure leaves NO b->v path in G. 'inf' if none <= RCAP.
          Exact within the node-centred family: a closing disc must contain a node of the reference shortest path,
          so only centres within RCAP of that path are candidates; per centre the property is monotone in R.
Plus: bridge profile of the base backbone (union of base->site shortest paths, t=TS): share of its undirected
edges that are bridges, to compare with the E4 'lethal arc' share.
Outputs results/extensions/e7_pairs.csv and e7_summary.json. Env: CITIES, RCAP (default 600), SYNTHETIC=1"""
import sys, os, json, math, random, time, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order
from scipy.spatial import cKDTree
import run_spanner_benchmark as R
from terminal_spanner import farthest_point_bases
from run_e1c_lib import target_spanner

SYN = os.environ.get("SYNTHETIC", "0") == "1"
CITIES = os.environ.get("CITIES", "Yazd,Tehran,Manhattan,Tokyo,Cairo,Isfahan").split(",")
RCAP = float(os.environ.get("RCAP", "600"))
TS = float(os.environ.get("TS", "1.5"))
CAND = [150, 300, 600]


def reaches(row, col, n, inside, s, t):
    keep = ~(inside[row] | inside[col])
    A = sp.csr_matrix((np.ones(keep.sum(), dtype=np.int8), (row[keep], col[keep])), shape=(n, n))
    order = breadth_first_order(A, s, directed=True, return_predecessors=False)
    return t in set(order.tolist())


def disc_radius(xy, tree, idx, row, col, n, path_nodes, s, t, cap):
    """smallest node-distance radius R <= cap of a node-centred disc, not covering s or t, that disconnects s->t."""
    pts = xy[path_nodes]
    cands = set()
    for lst in tree.query_ball_point(pts, cap):
        cands.update(lst)
    best = cap + 1e-6          # strict improvement search
    found = False
    for c in cands:
        d = np.hypot(xy[:, 0] - xy[c, 0], xy[:, 1] - xy[c, 1])
        lim = min(d[s], d[t])  # disc must not cover s or t: R < lim
        hi = min(best, lim)
        # largest allowed disc: nodes with d < hi (strict) and d <= best
        mask_hi = d < hi
        if not mask_hi.any() or reaches(row, col, n, mask_hi, s, t):
            continue
        ds = np.unique(d[mask_hi])                # candidate radii = node distances (disc changes only there)
        lo_i, hi_i = 0, len(ds) - 1               # ds[hi_i] disconnects
        while lo_i < hi_i:
            mid = (lo_i + hi_i) // 2
            if reaches(row, col, n, d <= ds[mid], s, t):
                lo_i = mid + 1
            else:
                hi_i = mid
        if ds[hi_i] < best:
            best, found = float(ds[hi_i]), True
    return best if found else math.inf


def lam_arc(G, s, t):
    try:
        return len(list(nx.edge_disjoint_paths(G, s, t, cutoff=3)))
    except Exception:
        return -1


def run_city(spec, G, B, T, writer):
    nodes = list(G.nodes()); n = len(nodes); pos = {x: i for i, x in enumerate(nodes)}
    xy = np.array([[G.nodes[x]["x"] * 111000 * math.cos(math.radians(G.nodes[x]["y"])), G.nodes[x]["y"] * 111000] for x in nodes])
    tree = cKDTree(xy)
    arcs = np.array([(pos[u], pos[v]) for u, v in G.edges()])
    row, col = arcs[:, 0], arcs[:, 1]
    res = []
    t0 = time.time()
    for bi, b in enumerate(B):
        dist, paths = nx.single_source_dijkstra(G, b, weight="free_flow")
        for k, v in enumerate(T):
            if v == b or v not in paths:
                continue
            pn = [pos[x] for x in paths[v]]
            rho = disc_radius(xy, tree, pos, row, col, n, pn, pos[b], pos[v], RCAP)
            lam = lam_arc(G, b, v)
            res.append((lam, rho))
            writer.writerow([spec["name"], b, v, len(pn), round(dist[v], 1), lam, "inf" if math.isinf(rho) else round(rho, 1)])
        print("  base %d/%d done, %.0fs" % (bi + 1, len(B), time.time() - t0), flush=True)
    kept, _ = target_spanner(G, B, T, TS)
    U = nx.Graph(); U.add_edges_from(kept)
    br = sum(1 for _ in nx.bridges(U))
    lam_v = np.array([r[0] for r in res]); rho_v = np.array([r[1] for r in res])
    out = dict(city=spec["name"], pairs=len(res), bases=len(B), targets=len(T),
               lam1_share=float(np.mean(lam_v == 1)), lam2_share=float(np.mean(lam_v == 2)), lam3plus_share=float(np.mean(lam_v >= 3)),
               rho_le_150=float(np.mean(rho_v <= 150)), rho_le_300=float(np.mean(rho_v <= 300)), rho_le_600=float(np.mean(rho_v <= 600)),
               rho_none_within_cap=float(np.mean(np.isinf(rho_v))),
               rho_median_finite=float(np.median(rho_v[np.isfinite(rho_v)])) if np.isfinite(rho_v).any() else None,
               backbone_undirected_edges=U.number_of_edges(), backbone_bridge_share=br / max(1, U.number_of_edges()))
    print(out, flush=True)
    return out


if not SYN:
    import osmnx as ox
    from run_e1d_helpers import fetch_points, snap, BASE_TAGS, SITE_TAGS

os.makedirs("results/extensions", exist_ok=True)
summ = []
with open("results/extensions/e7_pairs%s.csv" % ("_syn" if SYN else ""), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["city", "base", "site", "path_nodes", "freeflow_s", "lambda_arc_cap3", "rho_m"])
    for spec in [c for c in R._select_cities(False) if c["name"] in CITIES]:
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
        summ.append(run_city(spec, G, B, T, w)); f.flush()
json.dump(summ, open("results/extensions/e7_summary%s.json" % ("_syn" if SYN else ""), "w"), indent=1)
