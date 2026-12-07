"""Consolidate E6 (outer graph) logs + E7c summary into results/summary_tables.md (counts and ratios, with caveats)."""
import ast, json, sys, os, glob
logs = sys.argv[1:] or ["e6_outer_log.txt", "e6_outer_log2.txt"]
rows = []
for f in logs:
    for line in open(f, errors="ignore"):
        line = line.strip()
        if line.startswith("{'city'") and "'certified_retention'" in line:
            rows.append(ast.literal_eval(line))
by = {}
for r in rows:
    by[(r["city"], r["radius_m"])] = r          # later logs override earlier ones
order = ["Yazd", "Tehran", "Isfahan", "Manhattan", "Tokyo", "Cairo"]
out = ["# Summary tables (generated)\n",
       "Synthetic hourly travel times (hours 4 and 17 only), forward direction, t=1.5, OSM graphs of 3000 m radius,",
       "pairs/faults inside the central 1500 m. Certificate = node-centred disc family at the given radius.\n",
       "## E6: certified region-fault-tolerant backbone vs baselines\n",
       "| city | bases | sites | arcs | backbone | certified 150 m | certified 300 m | ratio 150 | disjoint-pair baseline | baseline breaks (150/300 m) | held-out breaking after (150/300) |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for c in order:
    a, b = by.get((c, 150)), by.get((c, 300))
    if not a or not b:
        continue
    m = a["m"]; bb = round(a["backbone"] * m); c1 = round(a["certified_retention"] * m); c3 = round(b["certified_retention"] * m)
    base = round(a["disjoint_baseline_retention"] * m)
    out.append("| %s | %d | %d | %d | %d (%.1f%%) | %d (%.1f%%) | %d (%.1f%%) | %.2f | %d (%.1f%%) | %.0f%% / %.0f%% | %.0f%% / %.0f%% |" % (
        c, a["bases"], a["targets"], m, bb, 100 * bb / m, c1, 100 * c1 / m, c3, 100 * c3 / m, c1 / bb, base, 100 * base / m,
        100 * a["disjoint_baseline_faults_breaking"], 100 * b["disjoint_baseline_faults_breaking"],
        100 * a["heldout_breaking_after"], 100 * b["heldout_breaking_after"]))
out += ["", "Arcs are directed arcs of the OSM drive graph. 'ratio 150' = certified / backbone arcs.",
        "Certificate residual on the whole fault family is 0 by construction (re-verified by a second scan).", ""]
p = "results/extensions/e7c_summary_outer3000.json"
if os.path.exists(p):
    s = {r["city"]: r for r in json.load(open(p))}
    out += ["## E7c: structural resilience of base->site pairs (endpoints snapped to the biconnected core, 200 m access margin)\n",
            "| city | pairs | lambda>=3 (arc-disjoint) | pairs cut by a disc <=150 m | <=300 m | <=600 m | none <=600 m | median finite rho (m) |",
            "|---|---|---|---|---|---|---|---|"]
    for c in order:
        r = s.get(c)
        if r:
            out.append("| %s | %d | %.0f%% | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %s |" % (c, r["pairs"], 100 * r["lam3plus_share"], 100 * r["rho_le_150"],
                       100 * r["rho_le_300"], 100 * r["rho_le_600"], 100 * r["rho_none_within_cap"], r["rho_median_finite"]))
    out += ["", "rho = smallest node-centred disc radius whose closure disconnects the pair; rho=0 means one intersection suffices",
            "(vertex cut), although arc-connectivity is >= 3. Small sample for 1-base cities (22-28 pairs).", ""]
out += ["## Caveats", "- Hourly travel times are synthetic; only hours 4 and 17 are certified; forward direction only.",
        "- Certified size is a greedy upper bound; no lower bound / optimality gap yet.",
        "- Faults that disconnect a pair in G-F are skipped (see E7c for how many pairs are exposed).",
        "- OSM station tagging is incomplete (1-6 bases per city).", "- Isfahan: large share of pairs cut by a disc <=300 m; cause (river/bridges vs data) not verified.", ""]
open("results/summary_tables.md", "w").write("\n".join(out))
print("\n".join(out))
