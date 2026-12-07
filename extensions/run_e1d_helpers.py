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

BASE_TAGS = {"amenity": ["fire_station", "ambulance_station"]}
SITE_TAGS = {"amenity": ["hospital", "clinic", "police", "school"]}


import json, hashlib
def _poi_cache(lat, lon, dist, tags):
    os.makedirs("results/poi_cache", exist_ok=True)
    key = hashlib.md5(repr((round(lat, 4), round(lon, 4), dist, sorted((k, tuple(v)) for k, v in tags.items()))).encode()).hexdigest()
    return os.path.join("results/poi_cache", key + ".json")


def fetch_points(lat, lon, dist, tags):
    f = _poi_cache(lat, lon, dist, tags)
    if os.path.exists(f):
        return [tuple(x) for x in json.load(open(f))]
    pts = _fetch_points_online(lat, lon, dist, tags)
    if pts:                      # never cache a failed/empty download
        json.dump(pts, open(f, "w"))
    return pts


def _fetch_points_online(lat, lon, dist, tags):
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


