import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import run_spanner_benchmark as R
from terminal_spanner import terminal_spanner, farthest_point_bases
from monitoring_sets import greedy_monitor_set, incident_cover
rows = []
for name in ("Yazd", "Manhattan", "Tehran"):
    spec = [c for c in R.CITY_REGISTRY if c["name"] == name][0]
    G = R.build_city_network(spec, grid_n=11, force_synthetic=False, use_cache=False)
    Hall = R.delay_bounded_greedy_spanner(G, 2.0, show_progress=False)
    Hterm = terminal_spanner(G, farthest_point_bases(G, 5), 2.0)
    for label, X in (("full", G), ("allpairs_t2", Hall), ("terminal_k5_t2", Hterm)):
        X = X.copy()
        r = greedy_monitor_set(X)
        inc = incident_cover(X)
        rows.append(dict(city=name, graph=label, nodes=X.number_of_nodes(), arcs=r["n_arcs"],
                         coverable=r["coverable_arcs"], dem_monitors=len(r["monitors"]),
                         dem_covered_all=r["covered"] == r["coverable_arcs"],
                         incident_cover=len(inc)))
        print(rows[-1], flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/e3_monitoring.json", "w"), indent=1)
