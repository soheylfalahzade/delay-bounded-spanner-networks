import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import run_spanner_benchmark as R
from terminal_spanner import terminal_spanner, verify_terminal, farthest_point_bases

cities = [c for c in R._select_cities(False) if c["name"] in ("Yazd","Tehran","Manhattan","Tokyo","Cairo","Isfahan")]
T_VALUES = [1.25, 1.5, 2.0, 3.0]
KS = [1, 3, 5, 10]
rows = []
for spec in cities:
    G = R.build_city_network(spec, grid_n=15, force_synthetic=False, use_cache=False)
    m = G.number_of_edges()
    for t in T_VALUES:
        Hall = R.delay_bounded_greedy_spanner(G, t, show_progress=False)
        all_ret = Hall.number_of_edges() / m
        for k in KS:
            bases = farthest_point_bases(G, k)
            t0 = time.time()
            H = terminal_spanner(G, bases, t)
            ver = verify_terminal(G, H, bases, t)
            rows.append(dict(city=spec["name"], t=t, k=k, edges=m,
                             terminal_ret=H.number_of_edges() / m, allpairs_ret=all_ret,
                             worst_ratio=ver["worst_ratio"], violations=ver["violations"],
                             sec=time.time() - t0))
            print(rows[-1], flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/e1_terminal.json", "w"), indent=1)
