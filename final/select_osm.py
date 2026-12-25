"""Link one real OSM graph (100-900 nodes) per city into cache_osm/."""
import glob, json, os

best = {}
for root in ("~/repo", "~/delay-bounded-spanner-networks"):
    for m in sorted(glob.glob(os.path.expanduser(root) + "/results/graph_cache/*.meta.json")):
        p = m[:-len(".meta.json")] + ".pkl"
        d = json.load(open(m))
        city = os.path.basename(p).rsplit("_", 1)[0]
        if (os.path.exists(p) and d.get("source") == "osmnx" and 100 <= d["nodes"] <= 900
                and city != "focus" and d["nodes"] > best.get(city, (0, ""))[0]):
            best[city] = (d["nodes"], p)
os.makedirs("cache_osm", exist_ok=True)
for city, (n, p) in sorted(best.items()):
    link = os.path.join("cache_osm", os.path.basename(p))
    if not os.path.lexists(link):
        os.symlink(p, link)
    print(city, n)
print(len(best), "cities")
