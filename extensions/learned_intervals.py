"""Mixture-of-experts travel-time profile model with Mondrian conformal intervals.

Synthetic-data proof of pipeline: 'truth' is the repo's parametric field;
the model only sees OSM-like features (road class, length, distance to centre,
endpoint degrees, free-flow speed) and hour. Hidden: inbound, jitter, alpha.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier

TIERS = {}


def edge_features(G):
    arcs = list(G.edges())
    rows = []
    for u, v in arcs:
        d = G[u][v]
        tier = TIERS.setdefault(d["tier"], len(TIERS))
        rows.append([tier, d["length"], d["cbd"], G.degree(u) + G.degree(v), d["v_ff"]])
    return arcs, np.array(rows, float)


def hour_feats(h):
    a = 2 * np.pi * h / 24
    return np.array([np.sin(a), np.cos(a), h])


def design(Xe, hours):
    # one row per (edge, hour)
    n = len(Xe)
    H = np.array([hour_feats(h) for h in hours])
    X = np.repeat(Xe, len(hours), axis=0)
    Hh = np.tile(H, (n, 1))
    return np.hstack([X, Hh])


class MoE:
    def __init__(self, k=3, seed=0):
        self.k, self.seed = k, seed

    def fit(self, Xe, Y):  # Y: (n_edges, 24) log(tt/ff)
        self.km = KMeans(self.k, n_init=5, random_state=self.seed).fit(Y)
        lab = self.km.labels_
        self.gate = GradientBoostingClassifier(n_estimators=60, max_depth=2, random_state=self.seed)
        if len(set(lab)) > 1:
            self.gate.fit(Xe, lab)
            self.classes_ = self.gate.classes_
        else:
            self.gate = None
            self.classes_ = np.array([lab[0]])
        hours = np.arange(24)
        self.experts = {}
        for c in self.classes_:
            idx = np.where(lab == c)[0]
            gb = GradientBoostingRegressor(n_estimators=120, max_depth=3, random_state=self.seed)
            gb.fit(design(Xe[idx], hours), Y[idx].reshape(-1))
            self.experts[c] = gb
        return self

    def gate_probs(self, Xe):
        if self.gate is None:
            return np.ones((len(Xe), 1))
        return self.gate.predict_proba(Xe)

    def predict(self, Xe):
        hours = np.arange(24)
        P = self.gate_probs(Xe)
        D = design(Xe, hours)
        out = np.zeros((len(Xe), 24))
        for j, c in enumerate(self.classes_):
            out += P[:, [j]] * self.experts[c].predict(D).reshape(len(Xe), 24)
        return out, P.argmax(1)


def cross_fit(Xe, Y_train, Y_calib, k=3, folds=5, seed=0, moe=True):
    """Out-of-fold predictions and residuals on an independent calibration day."""
    n = len(Xe)
    rng = np.random.RandomState(seed)
    fold = rng.randint(0, folds, n)
    pred = np.zeros((n, 24)); expert = np.zeros(n, int)
    for f in range(folds):
        tr, te = fold != f, fold == f
        if moe:
            m = MoE(k, seed).fit(Xe[tr], Y_train[tr])
            p, e = m.predict(Xe[te])
        else:
            gb = GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=seed)
            gb.fit(design(Xe[tr], np.arange(24)), Y_train[tr].reshape(-1))
            p = gb.predict(design(Xe[te], np.arange(24))).reshape(-1, 24)
            e = np.zeros(te.sum(), int)
        pred[te], expert[te] = p, e
    res = np.abs(Y_calib - pred)
    return pred, expert, res


def conformal_q(res, expert, alpha, mondrian=True):
    n = res.shape[0]
    q = {}
    groups = np.unique(expert) if mondrian else [None]
    for g in groups:
        r = res[expert == g].reshape(-1) if g is not None else res.reshape(-1)
        k = int(np.ceil((len(r) + 1) * (1 - alpha)))
        q[g] = np.sort(r)[min(k, len(r)) - 1]
    return q
