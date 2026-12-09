"""How large are the congestion multipliers (tt / free_flow) of the synthetic hourly model on the real graphs?
These bound the MU worth certifying against in the congestion-free mode of run_e6.py."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import run_spanner_benchmark as R
SYN = os.environ.get("SYNTHETIC", "0") == "1"
rows = []
for spec in [c for c in R._select_cities(False) if c["name"] in ("Yazd", "Tehran", "Isfahan", "Manhattan", "Tokyo", "Cairo")]:
    G = R.build_city_network(dict(spec, dist=int(os.environ.get("OUTER", spec["dist"]))), grid_n=13, force_synthetic=SYN, use_cache=not SYN)
    M = np.array([np.array(d["tt"]) / d["free_flow"] for _, _, d in G.edges(data=True)])
    q = lambda x, p: float(np.percentile(x, p))
    rows.append(dict(city=spec["name"], arcs=len(M), median=q(M, 50), p95=q(M, 95), p99=q(M, 99), max=float(M.max()),
                     max_hour4=float(M[:, 4].max()), max_hour17=float(M[:, 17].max()), median_hour17=float(np.median(M[:, 17]))))
    print(rows[-1], flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(rows, open("results/extensions/multiplier_stats%s.json" % ("_syn" if SYN else ""), "w"), indent=1)
print("\n| city | arcs | median | p95 | p99 | max | max h4 | max h17 |\n|---|---|---|---|---|---|---|---|")
for r in rows:
    print("| %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f |" % (r["city"], r["arcs"], r["median"], r["p95"], r["p99"], r["max"], r["max_hour4"], r["max_hour17"]))
