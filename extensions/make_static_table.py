"""Table of the congestion-free (interval) certificates: weights anywhere in [ff, MU*ff]."""
import glob, json, re
rows = []
for f in glob.glob("results/extensions/e6_systematic_outer3000_static_mu*.json"):
    for r in json.load(open(f)):
        rows.append(r)
rows.sort(key=lambda r: (r["city"], r["radius_m"], r["mu"]))
out = ["| city | MU | stretch t (any weights in [ff, MU*ff]) | static stretch t/MU | radius | arcs | backbone | certified | disjoint-pair baseline | baseline breaks | held-out breaking after |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    m = r["m"]
    out.append("| %s | %.2f | %.1f | %.2f | %d | %d | %d | %d (%.1f%%) | %d | %.0f%% | %.0f%% |" % (
        r["city"], r["mu"], r["t_input"], r["t_effective"], r["radius_m"], m, round(r["backbone"] * m),
        round(r["certified_retention"] * m), 100 * r["certified_retention"], round(r["disjoint_baseline_retention"] * m),
        100 * r["disjoint_baseline_faults_breaking"], 100 * r["heldout_breaking_after"]))
txt = "\n".join(out)
open("results/static_mu_table.md", "w").write(txt + "\n")
print(txt)
