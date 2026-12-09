"""Figures for README section 5z. Values are copied from the logged tables in
results/extensions_final/summary_tables.md and docs/EXTENSIONS.md (t=1.5, hours 4 and 17, 3000 m graphs).
The animation is synthetic and illustrative only: it feeds no number in the README.
Run from repo root: python extensions/make_figures.py"""
import os, random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import networkx as nx

OUT = "docs/assets"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})
C = ["Yazd", "Tehran", "Isfahan", "Manhattan", "Tokyo", "Cairo"]
ARCS = np.array([26028, 18905, 41977, 3496, 13566, 31719])
BB = np.array([365, 998, 744, 526, 677, 332])
C150 = np.array([1367, 2021, 1756, 977, 1704, 1093])
C300 = np.array([1394, 2283, 2014, 1099, 2041, 1257])
BASE = np.array([1006, 1910, 916, 1190, 1731, 884])
x = np.arange(len(C))


def fig_size():
    w = 0.2
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    for k, (v, lab, col) in enumerate([(BB, "Backbone (no fault tolerance)", "#4c78a8"),
                                       (C150, "Certificate, R = 150 m", "#f58518"),
                                       (C300, "Certificate, R = 300 m", "#e45756"),
                                       (BASE, "Disjoint-pair baseline", "#9d9d9d")]):
        ax.bar(x + (k - 1.5) * w, 100 * v / ARCS, w, label=lab, color=col)
    ax.set_xticks(x, C); ax.set_ylabel("% of arcs of the 3000 m graph")
    ax.set_title("Size of the base-to-site backbone and of fault-tolerant certificates")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout()
    fig.savefig(f"{OUT}/ext_size.png"); plt.close(fig)


def fig_break():
    b150 = [6, 4, 7, 1, 7, 4]; b300 = [13, 9, 14, 4, 16, 8]
    fig, ax = plt.subplots(figsize=(7.5, 3.8)); w = 0.38
    ax.bar(x - w / 2, b150, w, label="R = 150 m", color="#f58518")
    ax.bar(x + w / 2, b300, w, label="R = 300 m", color="#e45756")
    ax.set_xticks(x, C); ax.set_ylabel("% of disc faults that break the bound")
    ax.set_title("Disjoint-pair baseline: share of disc faults violating the delay bound")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(f"{OUT}/ext_baseline_breaks.png"); plt.close(fig)


def fig_rho():
    le150 = np.array([7.7, 12.8, 17.2, 1.1, 2.9, 8.0])
    le300 = np.array([7.7, 18.2, 59.8, 1.1, 2.9, 8.0])
    le600 = np.array([11.5, 19.5, 62.1, 1.1, 2.9, 12.0])
    parts = [le150, le300 - le150, le600 - le300, 100 - le600]
    labs = ["cut radius ≤ 150 m", "150–300 m", "300–600 m", "no cut ≤ 600 m"]
    cols = ["#e45756", "#f58518", "#eeca3b", "#54a24b"]
    fig, ax = plt.subplots(figsize=(8, 4)); bot = np.zeros(len(C))
    for p, l, c in zip(parts, labs, cols):
        ax.bar(x, p, bottom=bot, label=l, color=c); bot += p
    ax.set_xticks(x, C); ax.set_ylabel("% of base–site pairs")
    ax.set_title("Smallest node-centred disc that disconnects a pair")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout(); fig.savefig(f"{OUT}/ext_cut_radius.png"); plt.close(fig)


def fig_gap():
    cities = ["Manhattan\n(125 nodes)", "Tokyo\n(404)", "Tehran\n(500)"]
    g = [1.15, 1.26, 1.37]; p = [1.05, 1.10, 1.14]; xx = np.arange(3); w = 0.26
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.bar(xx - w, [1, 1, 1], w, label="Exact optimum (MILP)", color="#54a24b")
    ax.bar(xx, p, w, label="Greedy + reverse-delete pruning", color="#f58518")
    ax.bar(xx + w, g, w, label="Greedy repair", color="#e45756")
    for i in range(3):
        ax.text(i, p[i] + 0.01, f"{p[i]:.2f}", ha="center", fontsize=8)
        ax.text(i + w, g[i] + 0.01, f"{g[i]:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0.9, 1.5); ax.set_xticks(xx, cities); ax.set_ylabel("size / exact optimum")
    ax.set_title("Optimality gap on 800 m windows (8 sites, hour 17, R = 150 m)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/ext_gap.png"); plt.close(fig)


def fig_mu():
    mu = [1, 1.5, 2, 3]
    data = {"Cairo": ([1024, 1024, 1040, 1546], 748), "Manhattan": ([859, 856, 912, 1091], 951),
            "Tokyo": ([1591, 1644, 1691, 2220], 1436), "Yazd": ([1368, 1368, 1370, 1730], 687)}
    fig, ax = plt.subplots(figsize=(7, 4)); cols = ["#4c78a8", "#e45756", "#54a24b", "#f58518"]
    for (n, (v, b)), c in zip(data.items(), cols):
        ax.plot(mu, v, "o-", color=c, label=n); ax.axhline(b, color=c, ls=":", lw=1)
    ax.set_xticks(mu); ax.set_xlabel("congestion multiplier bound μ (travel time in [free-flow, μ·free-flow])")
    ax.set_ylabel("certificate size (arcs)")
    ax.set_title("Congestion-free certificate, t = 3, R = 150 m (dotted: baseline)")
    ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/ext_interval.png"); plt.close(fig)


def animation(path=f"{OUT}/disc_fault_demo.gif"):
    rnd = random.Random(7); n = 13
    G = nx.grid_2d_graph(n, n); pos = {v: (v[0] + rnd.uniform(-.2, .2), v[1] + rnd.uniform(-.2, .2)) for v in G}
    for e in list(G.edges()):
        if rnd.random() < 0.18:
            G.remove_edge(*e)
            if not nx.is_connected(G): G.add_edge(*e)
    for u, v in G.edges: G[u][v]["w"] = float(np.hypot(*(np.array(pos[u]) - pos[v])))
    s, d = (0, 0), (n - 1, n - 1)
    base = nx.shortest_path(G, s, d, weight="w"); L0 = nx.path_weight(G, base, "w")
    centres = base[2:-2] + rnd.sample([v for v in G if v not in base and abs(v[0]) + abs(v[1]) > 3], 10)
    R = 1.6
    fig, ax = plt.subplots(figsize=(5.2, 5.2)); ax.set_axis_off(); ax.set_aspect("equal")

    def draw(i):
        ax.clear(); ax.set_axis_off(); ax.set_aspect("equal")
        c = centres[i % len(centres)]; cx, cy = pos[c]
        gone = {v for v in G if np.hypot(pos[v][0] - cx, pos[v][1] - cy) <= R} - {s, d}
        H = G.copy(); H.remove_nodes_from(gone)
        for u, v in G.edges:
            bad = u in gone or v in gone
            ax.plot(*zip(pos[u], pos[v]), color="#d9a0a0" if bad else "#c8c8c8", lw=1, zorder=1)
        ax.add_patch(plt.Circle((cx, cy), R, color="#e45756", alpha=0.15, zorder=0))
        ax.plot(*zip(*[pos[v] for v in base]), color="#4c78a8", lw=1, ls="--", zorder=2)
        try:
            p = nx.shortest_path(H, s, d, weight="w"); L = nx.path_weight(H, p, "w")
            ax.plot(*zip(*[pos[v] for v in p]), color="#54a24b", lw=3, zorder=3)
            msg = f"route survives: detour factor {L / L0:.2f}"
        except nx.NetworkXNoPath:
            msg = "base and site disconnected by this fault"
        ax.scatter(*pos[s], s=110, c="#4c78a8", zorder=4, marker="s"); ax.scatter(*pos[d], s=110, c="#f58518", zorder=4, marker="*")
        ax.set_title("Disc fault (synthetic network, illustrative)\n" + msg, fontsize=9)

    FuncAnimation(fig, draw, frames=len(centres), interval=700).save(path, writer=PillowWriter(fps=1.4))
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_size, fig_break, fig_rho, fig_gap, fig_mu, animation): f()
    print("written to", OUT)
