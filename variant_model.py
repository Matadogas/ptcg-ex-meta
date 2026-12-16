"""Deck-version model: same Bradley-Terry model as analyze.py, but each list variant of a
major archetype is its own unit. Fit on 2025-01-01 onward (the window the variants were
clustered on). Writes out/variant_ev.csv and out/variant_matchups.csv.
"""
import collections
import warnings
warnings.filterwarnings("ignore")
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "out")
FROM = "2025-01-01"
RECENT_FROM = "2026-07-01"
HALF_LIFE_DAYS = 365
N_BOOT = 120
MIN_UNIT = 12
RNG = np.random.default_rng(11)

cv = json.load(open(os.path.join(OUT, "cv.json")))
C, SQ = cv["best"]
SQ = SQ or 0.5

P = pd.read_csv(os.path.join(D, "players_labeled.csv"))
P["date"] = pd.to_datetime(P.date)
cnt = P.arch.value_counts()
big = set(cnt[cnt >= 12].index) - {"rogue"}
P["bucket"] = np.where(P.arch.isin(big), P.arch, "other")
names = dict(zip(P.arch, P.arch_name))
names["other"] = "Other / rogue"
var = {}
for f in glob.glob(os.path.join(OUT, "variants_*.csv")):
    v = pd.read_csv(f)
    var.update(dict(zip(v.entry, v.variant)))
P["variant"] = P.entry.map(var)
P = P[P.date >= FROM].copy()
P["unit"] = P.bucket
for a, g in P.groupby("bucket"):
    vc = g.variant.value_counts()
    if len(vc) >= 2:
        ok = vc[vc >= MIN_UNIT].index
        m = g.variant.isin(ok)
        P.loc[g.index[m], "unit"] = a + "||" + g.variant[m]
unit_name = {u: (names[u.split("||")[0]] + (" | " + u.split("||")[1] if "||" in u else "")) for u in P.unit.unique()}

M = pd.read_csv(os.path.join(D, "matches.csv"))
M["date"] = pd.to_datetime(M.date)
ent = P.set_index("entry")
M = M[M.e1.isin(ent.index) & M.e2.isin(ent.index)].copy()
M["p1"], M["p2"] = M.e1.map(ent.player), M.e2.map(ent.player)
M["a1"], M["a2"] = M.e1.map(ent.unit), M.e2.map(ent.unit)
M["w"] = 0.5 ** ((M.date.max() - M.date).dt.days / HALF_LIFE_DAYS)

players = sorted(set(M.p1) | set(M.p2))
units = sorted(set(M.a1) | set(M.a2))
pi = {p: i for i, p in enumerate(players)}
ui = {u: i for i, u in enumerate(units)}
pairs = sorted({tuple(sorted((a, b))) for a, b in zip(M.a1, M.a2) if a != b})
qi = {p: i for i, p in enumerate(pairs)}
NP, NU, NQ = len(players), len(units), len(pairs)


def fit(m):
    m = m[m.res != 0.5]
    rows, cols, vals = [], [], []
    for r, (p1, p2, a1, a2) in enumerate(zip(m.p1, m.p2, m.a1, m.a2)):
        rows += [r, r]
        cols += [pi[p1], pi[p2]]
        vals += [1, -1]
        if a1 != a2:
            k = tuple(sorted((a1, a2)))
            rows += [r, r, r]
            cols += [NP + ui[a1], NP + ui[a2], NP + NU + qi[k]]
            vals += [1, -1, (1 if a1 == k[0] else -1) * SQ]
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(m), NP + NU + NQ))
    y = m.res.values.astype(int)
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=2000)
    lr.fit(sparse.vstack([X, -X]), np.r_[y, 1 - y], sample_weight=np.r_[m.w.values, m.w.values])
    b = lr.coef_[0]
    return b[NP:NP + NU], b[NP + NU:] * SQ


def mu(d, q):
    mat = np.full((NU, NU), 0.5)
    for i, a in enumerate(units):
        for j, b in enumerate(units):
            if a != b:
                k = tuple(sorted((a, b)))
                z = d[i] - d[j] + ((1 if a == k[0] else -1) * q[qi[k]] if k in qi else 0)
                mat[i, j] = 1 / (1 + np.exp(-z))
    return mat


field = P[P.date >= RECENT_FROM].unit.value_counts(normalize=True).reindex(units).fillna(0).values
d, q = fit(M)
MU = mu(d, q)
EV = MU @ field
tids = M.tid.unique()
bev, bmu = [], []
for _ in range(N_BOOT):
    pick = RNG.choice(tids, len(tids), replace=True)
    mb = pd.concat([M[M.tid == t] for t in pick], ignore_index=True)
    dd, qq = fit(mb)
    mm = mu(dd, qq)
    bmu.append(mm)
    bev.append(mm @ field)
bev, bmu = np.array(bev), np.array(bmu)
best = collections.Counter(np.argmax(bev, axis=1))

rows = []
for u in units:
    i = ui[u]
    g = P[P.unit == u]
    rows.append(dict(unit=u, name=unit_name[u], arch=u.split("||")[0], variant=u.split("||")[1] if "||" in u else "",
                     entries=len(g), entries_recent=(g.date >= RECENT_FROM).sum(), share_recent=field[i],
                     pilots=g.player.nunique(), ev=EV[i], ev_lo=np.percentile(bev[:, i], 5),
                     ev_hi=np.percentile(bev[:, i], 95), p_best=best.get(i, 0) / len(bev)))
VE = pd.DataFrame(rows).sort_values("ev", ascending=False)
VE.to_csv(os.path.join(OUT, "variant_ev.csv"), index=False)
mrows = []
for a in units:
    for b in units:
        if a == b:
            continue
        x = M[((M.a1 == a) & (M.a2 == b))]
        y = M[((M.a1 == b) & (M.a2 == a))]
        W = (x.res == 1).sum() + (y.res == 0).sum()
        Lz = (x.res == 0).sum() + (y.res == 1).sum()
        mrows.append(dict(unit=a, opp=b, name=unit_name[a], opp_name=unit_name[b], W=W, L=Lz, n=len(x) + len(y),
                          adj=MU[ui[a], ui[b]], lo=np.percentile(bmu[:, ui[a], ui[b]], 5),
                          hi=np.percentile(bmu[:, ui[a], ui[b]], 95)))
pd.DataFrame(mrows).to_csv(os.path.join(OUT, "variant_matchups.csv"), index=False)
print(VE[VE.entries_recent >= 5].head(25).to_string())
