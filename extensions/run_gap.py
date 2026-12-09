"""Optimality gap of the certified backbone on small windows (one base, a few sites, one hour).

Window = nodes within W metres of the base (strongly connected part). Constraints = (fault F, site v) for F = no fault
and every node-centred disc of radius RAD, skipping pairs the disc disconnects or covers. A constraint that closes no
admissible arc of the fault-free constraint is identical to it and is dropped.
Greedy = the repair of run_e6.py restricted to this window/hour.
Lower bound = MILP  min sum x_e  s.t. for every constraint a unit flow b->v over its ADMISSIBLE arcs
(arcs on some path within the stretch budget), f <= x, sum w*f <= budget, f continuous. Relaxing f to continuous only
weakens the model, so the solver's dual bound is a valid lower bound on the true optimum. If the MILP solution also
satisfies all true constraints it is the exact optimum.
Env: CITIES, OUTER, W (default 800), TSEC (default 300), HOUR (17), TS (1.5), RAD (150), SYNTHETIC=1"""
import sys, os, json, math, random, time, heapq
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.optimize import milp, LinearConstraint, Bounds
import run_spanner_benchmark as R
from terminal_spanner import farthest_point_bases
from e7_lib import core_snap, xy_of

SYN = os.environ.get("SYNTHETIC", "0") == "1"
CITIES = os.environ.get("CITIES", "Manhattan,Tokyo,Tehran").split(",")
W0 = float(os.environ.get("W", "800")); TSEC = float(os.environ.get("TSEC", "300"))
TAG = os.environ.get("TAG", "")
HOUR = int(os.environ.get("HOUR", "17")); TS = float(os.environ.get("TS", "1.5")); RAD = float(os.environ.get("RAD", "150"))
MAXSITES = 8
INF = float("inf")
if not SYN:
    import osmnx as ox
    from run_e1d_helpers import fetch_points, snap, BASE_TAGS, SITE_TAGS


def dijkstra(adj, s, closed):
    dist, pred, pq = {s: 0.0}, {}, [(0.0, s)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u] + 1e-12:
            continue
        for x, w, a in adj.get(u, ()):
            if a in closed:
                continue
            nd = d + w
            if nd < dist.get(x, INF) - 1e-12:
                dist[x] = nd; pred[x] = (u, a); heapq.heappush(pq, (nd, x))
    return dist, pred


def path_arcs(pred, b, v):
    out = []
    while v != b:
        u, a = pred[v]; out.append(a); v = u
    return out


def build_window(G, b, T, W):
    nodes = list(G.nodes()); xy = xy_of(G, nodes); pos = {x: i for i, x in enumerate(nodes)}
    d = np.hypot(xy[:, 0] - xy[pos[b], 0], xy[:, 1] - xy[pos[b], 1])
    keep = {nodes[i] for i in np.where(d <= W)[0]}
    Gw = G.subgraph(keep).copy()
    comp = next(c for c in nx.strongly_connected_components(Gw) if b in c)
    Gw = Gw.subgraph(comp).copy()
    return Gw, [v for v in T if v in Gw and v != b]


def solve_city(spec, Gw, b, sites):
    nodes = list(Gw.nodes()); xy = xy_of(Gw, nodes); pos = {x: i for i, x in enumerate(nodes)}
    arcs = list(Gw.edges()); aid = {a: i for i, a in enumerate(arcs)}
    wgt = [Gw[u][v]["tt"][HOUR] for u, v in arcs]
    adj, radj = {}, {}
    for i, (u, v) in enumerate(arcs):
        adj.setdefault(u, []).append((v, wgt[i], i)); radj.setdefault(v, []).append((u, wgt[i], i))
    # faults: node-centred discs of radius RAD
    faults = {}
    for c in range(len(nodes)):
        d = np.hypot(xy[:, 0] - xy[c, 0], xy[:, 1] - xy[c, 1])
        inside = frozenset(nodes[i] for i in np.where(d <= RAD)[0])
        closed = frozenset(aid[(u, v)] for (u, v) in arcs if u in inside or v in inside)
        faults[closed] = inside
    flist = [(frozenset(), frozenset())] + [(cl, ins) for cl, ins in faults.items() if cl]
    cons = []                                   # dict(F, v, budget, adm(list of arc ids))
    adm0 = {}
    for cl, ins in flist:
        if b in ins:
            continue
        dist, _ = dijkstra(adj, b, cl)
        for v in sites:
            if v in ins or v not in dist or dist[v] <= 0:
                continue
            dv, _ = dijkstra(radj, v, cl)
            budget = TS * dist[v]
            adm = [i for i, (u, x) in enumerate(arcs) if i not in cl and u in dist and x in dv and dist[u] + wgt[i] + dv[x] <= budget * (1 + 1e-9)]
            if not cl:
                adm0[v] = set(adm)
            elif not (cl & adm0.get(v, set())):
                continue                         # identical to the fault-free constraint
            cons.append(dict(F=cl, v=v, budget=budget, adm=adm))
    byF = {}
    for c in cons:
        byF.setdefault(c["F"], []).append(c)

    def violated(Hset, F, cs):
        adjH = {}
        for i in Hset:
            u, v = arcs[i]; adjH.setdefault(u, []).append((v, wgt[i], i))
        dH, _ = dijkstra(adjH, b, F)
        return [c for c in cs if dH.get(c["v"], INF) > c["budget"] * (1 + 1e-9)]

    # greedy certified (fault-free first, then every fault)
    Hg = set(); ins = []                         # ins = insertion order of the greedy
    order = [frozenset()] + [F for F in byF if F]
    for F in order:
        cs = byF.get(F, [])
        if not cs:
            continue
        dist, pred = dijkstra(adj, b, F)
        for c in violated(Hg, F, cs):
            for a in path_arcs(pred, b, c["v"]):
                if a not in Hg:
                    Hg.add(a); ins.append(a)
    # reverse-delete pruning: try to drop each arc, re-checking only the constraints that can use it
    arc_cons = {}
    for ci, c in enumerate(cons):
        for a in c["adm"]:
            arc_cons.setdefault(a, []).append(ci)

    def prune(order_):
        H = set(Hg)
        for a in order_:
            if a not in H:
                continue
            H.remove(a); groups = {}
            for ci in arc_cons.get(a, []):
                groups.setdefault(cons[ci]["F"], []).append(cons[ci])
            if any(violated(H, F, cs) for F, cs in groups.items()):
                H.add(a)
        return H
    Hp_rev = prune(list(reversed(ins)))
    Hp_use = prune(sorted(Hg, key=lambda a: len(arc_cons.get(a, []))))
    for Hp in (Hp_rev, Hp_use):
        for F in order:
            assert not violated(Hp, F, byF.get(F, [])), "pruned certificate failed"
    for F in order:                              # re-verification pass (must be clean)
        assert not violated(Hg, F, byF.get(F, [])), "greedy certificate failed"
    # unrepaired (fault-free only) size for context
    H0 = set(); dist, pred = dijkstra(adj, b, frozenset())
    for c in byF.get(frozenset(), []):
        if violated(H0, frozenset(), [c]):
            H0.update(path_arcs(pred, b, c["v"]))
    # MILP lower bound
    m = len(arcs); nv = m; rows, cols, vals, lo, hi = [], [], [], [], []
    r = 0
    for c in cons:
        base_idx = nv; a_ids = c["adm"]; nv += len(a_ids)
        fidx = {a: base_idx + k for k, a in enumerate(a_ids)}
        incident = {}
        for a in a_ids:
            u, v = arcs[a]; incident.setdefault(u, []).append((a, 1)); incident.setdefault(v, []).append((a, -1))
        for u, lst in incident.items():
            for a, sgn in lst:
                rows.append(r); cols.append(fidx[a]); vals.append(sgn)
            rhs = 1 if u == b else (-1 if u == c["v"] else 0)
            lo.append(rhs); hi.append(rhs); r += 1
        for a in a_ids:
            rows += [r, r]; cols += [fidx[a], a]; vals += [1, -1]; lo.append(-INF); hi.append(0); r += 1
        for a in a_ids:
            rows.append(r); cols.append(fidx[a]); vals.append(wgt[a])
        lo.append(-INF); hi.append(c["budget"]); r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    cvec = np.zeros(nv); cvec[:m] = 1
    integ = np.zeros(nv); integ[:m] = 1
    t0 = time.time()
    res = milp(cvec, constraints=LinearConstraint(A, lo, hi), integrality=integ, bounds=Bounds(np.zeros(nv), np.ones(nv)),
               options={"time_limit": TSEC, "mip_rel_gap": 0.0, "disp": False})
    dual = getattr(res, "mip_dual_bound", None)
    out = dict(city=spec["name"], hour=HOUR, t=TS, radius=RAD, window_nodes=len(nodes), window_arcs=m, sites=len(sites),
               constraints=len(cons), flow_vars=nv - m, unrepaired_backbone=len(H0), greedy_certified=len(Hg),
               milp_status=int(res.status), milp_sec=round(time.time() - t0, 1),
               lower_bound=(int(math.ceil(dual - 1e-6)) if dual is not None else None))
    if res.x is not None:
        Hm = {i for i in range(m) if res.x[i] > 0.5}
        feas = all(not violated(Hm, F, byF[F]) for F in byF)
        out.update(milp_solution=len(Hm), milp_solution_feasible_for_true_constraints=bool(feas))
        if feas and res.status == 0:
            out["exact_optimum"] = len(Hm)
    out.update(pruned_reverse_insertion=len(Hp_rev), pruned_by_use=len(Hp_use), pruned_best=min(len(Hp_rev), len(Hp_use)))
    if out["lower_bound"]:
        out["greedy_over_lower_bound"] = round(len(Hg) / out["lower_bound"], 3)
        out["pruned_best_over_lower_bound"] = round(out["pruned_best"] / out["lower_bound"], 3)
    return out


rows_out = []
for spec in [c for c in R._select_cities(False) if c["name"] in CITIES]:
    print(spec["name"], flush=True)
    G = R.build_city_network(dict(spec, dist=int(os.environ.get("OUTER", spec["dist"]))), grid_n=13, force_synthetic=SYN, use_cache=not SYN)
    if SYN:
        B = farthest_point_bases(G, 2); T = random.Random(1).sample([x for x in G.nodes() if x not in B], 40)
    else:
        lat, dist = spec["lat"], spec["dist"]
        B = snap(G, fetch_points(lat, spec["lon"], dist, BASE_TAGS), lat)
        T = [x for x in snap(G, fetch_points(lat, spec["lon"], dist, SITE_TAGS), lat) if x not in B]
        if not B:
            B = farthest_point_bases(G, 3)
        B = B[:6]; B, _, _ = core_snap(G, B); T, _, _ = core_snap(G, T); T = [x for x in T if x not in B]
    best = None
    for W in (W0, W0 * 1.5, W0 * 2.25):
        for b in B:
            Gw, sites = build_window(G, b, T, W)
            if len(sites) >= 3 and (best is None or len(sites) > len(best[2])):
                best = (Gw, b, sites)
        if best:
            break
    if not best:
        print("  no window with >= 3 sites"); continue
    Gw, b, sites = best
    random.Random(0).shuffle(sites); sites = sites[:MAXSITES]
    print("  window: %d nodes, %d arcs, %d sites" % (Gw.number_of_nodes(), Gw.number_of_edges(), len(sites)), flush=True)
    rows_out.append(solve_city(spec, Gw, b, sites)); print(rows_out[-1], flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows_out, open("results/extensions/gap_windows%s%s.json" % ("_syn" if SYN else "", TAG), "w"), indent=1)
