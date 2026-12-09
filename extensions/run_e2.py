import sys, os, json, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import run_spanner_benchmark as R
import learned_intervals as L
import robust_certificate as C

city = sys.argv[1] if len(sys.argv) > 1 else "Tehran"
spec = [c for c in R.CITY_REGISTRY if c["name"] == city][0]
G = R.build_city_network(spec, grid_n=13, force_synthetic=False, use_cache=False)
arcs, Xe = L.edge_features(G)
ff = np.array([G[u][v]["free_flow"] for u, v in arcs])[:, None]
Ytrue = np.log(np.array([G[u][v]["tt"] for u, v in arcs]) / ff)
tiers = [G[u][v]["tier"] for u, v in arcs]
print("tiers:", {t: tiers.count(t) for t in set(tiers)}, "arcs", len(arcs))
SIG = {"arterial": 0.04, "collector": 0.08}
sigma = np.array([SIG.get(t, 0.12) for t in tiers])[:, None]
rng = np.random.RandomState(7)

def day():
    return Ytrue + rng.normal(0, 0.05) + rng.normal(0, 1, Ytrue.shape) * sigma

Y_train = np.mean([day() for _ in range(15)], axis=0)
Y_calib = day()
test_days = [day() for _ in range(5)]
alpha = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
T_LIST = [1.5, 2.0]
out = {"city": city, "alpha": alpha, "synthetic": True, "arcs": len(arcs), "models": {}}

def to_real(y):
    tt = ff * np.exp(y)
    return {a: list(tt[i]) for i, a in enumerate(arcs)}

reals = [to_real(y) for y in test_days]
true_tt = {a: G[a[0]][a[1]]["tt"] for a in arcs}
spanners = {}
for name, moe, mond in (("moe_mondrian", True, True), ("single_global", False, False), ("single_tier_mondrian", False, "tier")):
    t0 = time.time()
    pred, expert, res = L.cross_fit(Xe, Y_train, Y_calib, k=3, moe=moe)
    if mond == "tier":
        tcode = np.array([L.TIERS[t] for t in tiers])
        q = L.conformal_q(res, tcode, alpha, mondrian=True)
        qv = np.array([q[e] for e in tcode])[:, None]
    else:
        q = L.conformal_q(res, expert, alpha, mondrian=mond)
        qv = np.array([q[e] if mond else q[None] for e in expert])[:, None]
    lo, hi = ff * np.exp(pred - qv), ff * np.exp(pred + qv)
    cov = np.mean([((y >= pred - qv) & (y <= pred + qv)).mean() for y in test_days])
    bytier = {t: float(np.mean([((y >= pred - qv) & (y <= pred + qv))[[i for i, x in enumerate(tiers) if x == t]].mean() for y in test_days]))
              for t in set(tiers)}
    width = float(np.mean(2 * qv))
    out["models"][name] = dict(coverage=float(cov), coverage_by_tier=bytier, mean_log_width=width,
                               mae_log=float(np.mean(np.abs(pred - Ytrue))), sec=time.time() - t0)
    print(name, out["models"][name], flush=True)
    for i, a in enumerate(arcs):
        G[a[0]][a[1]][f"lo_{name}"] = list(lo[i]); G[a[0]][a[1]][f"hi_{name}"] = list(hi[i])
        G[a[0]][a[1]][f"pt_{name}"] = list(ff[i] * np.exp(pred[i]))

m = len(arcs)
out["spanners"] = []
for t in T_LIST:
    cand = {"point_on_true_profile": C.point_greedy(G, t, "tt"),
            "point_on_moe_prediction": C.point_greedy(G, t, "pt_moe_mondrian"),
            "robust_moe_mondrian": C.robust_greedy(G, t, "lo_moe_mondrian", "hi_moe_mondrian"),
            "robust_single_global": C.robust_greedy(G, t, "lo_single_global", "hi_single_global"),
            "robust_single_tier_mondrian": C.robust_greedy(G, t, "lo_single_tier_mondrian", "hi_single_tier_mondrian")}
    for name, kept in cand.items():
        vs = C.violation_stats(G, kept, t, reals)
        share = float(np.mean([v / max(1, tot) for v, tot in vs]))
        allok = float(np.mean([v == 0 for v, tot in vs]))
        row = dict(t=t, method=name, retention=len(kept) / m, violating_arc_share=share,
                   draws_fully_certified=allok)
        out["spanners"].append(row); print(row, flush=True)
os.makedirs("results/extensions", exist_ok=True)
json.dump(out, open(f"results/extensions/e2_{city}_a{alpha}.json", "w"), indent=1)
