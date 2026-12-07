"""Crop-boundary diagnostic: are the cuts found by E7b artefacts of the 1500 m crop?
Per city: articulation points of the undirected graph, where they sit (distance from centre),
and whether the bases/sites lie in the largest biconnected component."""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, networkx as nx
import run_spanner_benchmark as R
import osmnx as ox
from run_e1d_helpers import fetch_points, snap, BASE_TAGS, SITE_TAGS
for spec in [c for c in R._select_cities(False) if c["name"] in ("Yazd","Tehran","Manhattan","Tokyo","Cairo","Isfahan")]:
    G = R.build_city_network(dict(spec, dist=int(os.environ.get("OUTER", spec["dist"]))), force_synthetic=False, use_cache=True)
    U = nx.Graph(G.to_undirected(as_view=False))
    lat0, lon0 = spec["lat"], spec["lon"]; k = math.cos(math.radians(lat0))
    dc = lambda x: math.hypot((G.nodes[x]["y"] - lat0) * 111000, (G.nodes[x]["x"] - lon0) * 111000 * k)
    art = set(nx.articulation_points(U))
    bcc = max(nx.biconnected_components(U), key=len)
    B = snap(G, fetch_points(lat0, lon0, spec["dist"], BASE_TAGS), lat0)
    T = [x for x in snap(G, fetch_points(lat0, lon0, spec["dist"], SITE_TAGS), lat0) if x not in B]
    band = spec["dist"] * 0.8
    d_art = np.array([dc(a) for a in art]) if art else np.array([0.0])
    print(spec["name"], dict(nodes=U.number_of_nodes(), graph_radius_m=int(os.environ.get("OUTER", spec["dist"])),
          articulation_pts=len(art), art_share=round(len(art) / U.number_of_nodes(), 3),
          art_in_outer_20pct_of_crop=round(float(np.mean(d_art >= band)), 3),
          in_largest_bcc=round(len(bcc) / U.number_of_nodes(), 3),
          bases_in_bcc=sum(1 for b in B if b in bcc), bases=len(B),
          sites_in_bcc=sum(1 for t in T if t in bcc), sites=len(T)), flush=True)
