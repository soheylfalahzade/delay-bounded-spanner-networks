"""E1d: real stations -> real critical sites, plus a static-free-flow baseline.
Bases  = OSM fire_station / ambulance_station inside the graph (fallback: 3 farthest points).
Targets= OSM hospital / clinic / police / school inside the graph (snapped to nearest node).
Baseline = union of FREE-FLOW shortest paths (ignores time of day): how badly does it
violate the delay bound in the 24-hour model?"""
import sys, os, json, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import networkx as nx
import osmnx as ox
import run_spanner_benchmark as R
from terminal_spanner import farthest_point_bases, INF
from run_e1c_lib import target_spanner, verify

BASE_TAGS = {"amenity": ["fire_station", "ambulance_station"]}
SITE_TAGS = {"amenity": ["hospital", "clinic", "police", "school"]}


def fetch_points(lat, lon, dist, tags):
    fn = getattr(getattr(ox, "features", None), "features_from_point", None) or ox.geometries_from_point
    try:
        gdf = fn((lat, lon), tags=tags, dist=dist)
    except Exception as e:
        print("  fetch failed:", repr(e)[:120]); return []
    pts = []
    for geom in gdf.geometry:
        c = geom.centroid
        pts.append((c.y, c.x))
    return pts


def snap(G, pts, lat0):
    nodes = list(G.nodes(data=True)); k = math.cos(math.radians(lat0)); out = set()
    for (la, lo) in pts:
        best = min(nodes, key=lambda nd: (nd[1]["y"] - la) ** 2 + ((nd[1]["x"] - lo) * k) ** 2)
        d = math.hypot((best[1]["y"] - la) * 111000, (best[1]["x"] - lo) * 111000 * k)
        if d < 150:
            out.add(best[0])
    return sorted(out)


def static_baseline(G, bases, targets, t):
    kept = set()
    for b in bases:
        dist, paths = nx.single_source_dijkstra(G, b, weight="free_flow")
        for v in targets:
            if v in paths and v != b:
                p = paths[v]
                kept |= set(zip(p[:-1], p[1:]))
    viol, worst = 0, 1.0
    H = nx.DiGraph(); H.add_nodes_from(G.nodes())
    for u, v in kept:
        H.add_edge(u, v, **G[u][v])
    for tau in R.HOURS:
        w = lambda u, v, d: d["tt"][tau]
        for b in bases:
            dG = nx.single_source_dijkstra_path_length(G, b, weight=w)
            dH = nx.single_source_dijkstra_path_length(H, b, weight=w)
            for v in targets:
                if v != b and v in dG and dG[v] > 0:
                    r = dH.get(v, INF) / dG[v]
                    worst = max(worst, r if r < INF else 99)
                    viol += r > t * (1 + 1e-9)
    return kept, viol, worst


rows = []
for spec in [c for c in R._select_cities(False) if c["name"] in ("Yazd", "Tehran", "Manhattan", "Tokyo", "Cairo", "Isfahan")]:
    print(spec["name"], flush=True)
    G = R.build_city_network(spec, force_synthetic=False, use_cache=True)
    n, m = G.number_of_nodes(), G.number_of_edges()
    lat, lon, dist = spec["lat"], spec["lon"], spec["dist"]
    B = snap(G, fetch_points(lat, lon, dist, BASE_TAGS), lat)
    T = [x for x in snap(G, fetch_points(lat, lon, dist, SITE_TAGS), lat) if x not in B]
    src = "osm_stations"
    if len(B) < 1:
        B, src = farthest_point_bases(G, 3), "farthest3"
    B = B[:6]
    print("  bases", len(B), src, "targets", len(T), flush=True)
    if len(T) < 3:
        rows.append(dict(city=spec["name"], skipped="too few snapped targets", targets=len(T))); continue
    Gr = G.reverse(copy=True)
    for t in (1.0, 1.5, 3.0):
        kf, _ = target_spanner(G, B, T, t)
        kb, _ = target_spanner(Gr, B, T, t)
        rt = kf | {(v, u) for u, v in kb}
        ks, sv, sw = static_baseline(G, B, T, 1.5)
        rows.append(dict(city=spec["name"], base_source=src, n=n, m=m, bases=len(B), targets=len(T), t=t,
                         forward=len(kf) / m, round_trip=len(rt) / m,
                         viol=verify(G, kf, B, T, t) + verify(Gr, kb, B, T, t),
                         static_ff_retention=len(ks) / m, static_ff_violations_at_1_5=int(sv), static_ff_worst_ratio=sw))
        print(rows[-1], flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/e1d_real_sites.json", "w"), indent=1)
