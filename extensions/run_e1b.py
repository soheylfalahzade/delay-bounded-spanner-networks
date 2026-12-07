import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import run_spanner_benchmark as R
from terminal_spanner import terminal_spanner, verify_terminal, farthest_point_bases

rows = []
for spec in [c for c in R._select_cities(False) if c["name"] in ("Yazd","Tehran","Manhattan","Tokyo","Cairo","Isfahan")]:
    G = R.build_city_network(spec, force_synthetic=False, use_cache=True)
    n, m = G.number_of_nodes(), G.number_of_edges()
    Gr = G.reverse(copy=True)
    for k in (1, 5, 10):
        bases = farthest_point_bases(G, k)
        for t in (1.0, 1.5, 3.0):
            Hf = terminal_spanner(G, bases, t)
            Hb = terminal_spanner(Gr, bases, t)
            back = {(v, u) for u, v in Hb.edges()}
            fwd = set(Hf.edges())
            vb = verify_terminal(Gr, Hb, bases, t)
            row = dict(city=spec["name"], real_osm=bool(G.graph.get("used_real_osm")), n=n, m=m,
                       tree_floor=(n-1)/m, k=k, t=t,
                       forward=len(fwd)/m, round_trip=len(fwd | back)/m,
                       viol=verify_terminal(G, Hf, bases, t)["violations"] + vb["violations"])
            rows.append(row); print(row, flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/e1b_real.json", "w"), indent=1)
