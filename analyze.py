"""Metagame, matchup and list-level analysis for the Limitless EX (RS-PK) format.

Reads data/players_labeled.csv, data/matches.csv, data/lists.json.
Writes out/*.csv, out/*.json and out/fig_*.png for report.py.

Models
------
Skill-adjusted matchups: Bradley-Terry style logistic regression on match results,
  logit P(p1 beats p2) = s[p1] - s[p2] + d[A] - d[B] + q[A,B]
  s = player skill, d = deck strength, q = pair-specific matchup term (antisymmetric).
  L2 penalties (Gaussian priors) shrink small samples to 50%; hyperparameters picked
  by tournament-grouped cross validation. Time-decay weights (1-year half life).
  Bootstrap over tournaments gives intervals.
List-level: residual of each match vs the model's expectation (player skill +
  archetype matchup) = "wins above expected". Averaged by list variant and by card.
"""
import collections
import json
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import sparse  # noqa: E402
from scipy.cluster.hierarchy import fcluster, linkage  # noqa: E402
from scipy.spatial.distance import pdist  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "out")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "svg.fonttype": "none", "axes.spines.top": False,
                     "axes.spines.right": False})

MIN_ENTRIES_MODEL = 12       # archetypes below this go to "Other"
RECENT_FROM = "2026-07-01"   # field for expected value = last ~6 months
YEAR_FROM = "2026-01-01"
LIST_FROM = "2025-01-01"     # list-level window (current card pool use)
HALF_LIFE_DAYS = 365
N_BOOT = 150
RNG = np.random.default_rng(7)


def wilson(w, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = w / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# --------------------------------------------------------------------------- load
P = pd.read_csv(os.path.join(D, "players_labeled.csv"))
M = pd.read_csv(os.path.join(D, "matches.csv"))
L = json.load(open(os.path.join(D, "lists.json")))
P["date"] = pd.to_datetime(P["date"])
M["date"] = pd.to_datetime(M["date"])
cnt = P.arch.value_counts()
big = set(cnt[cnt >= MIN_ENTRIES_MODEL].index) - {"rogue"}
P["bucket"] = np.where(P.arch.isin(big), P.arch, "other")
names = dict(zip(P.arch, P.arch_name))
names["other"] = "Other / rogue"
ent = P.set_index("entry")
M = M[M.e1.isin(ent.index) & M.e2.isin(ent.index)].copy()
M["p1"] = M.e1.map(ent.player)
M["p2"] = M.e2.map(ent.player)
M["a1"] = M.e1.map(ent.bucket)
M["a2"] = M.e2.map(ent.bucket)
M["raw1"] = M.e1.map(ent.arch)
M["raw2"] = M.e2.map(ent.arch)
tmax = M.date.max()
M["w"] = 0.5 ** ((tmax - M.date).dt.days / HALF_LIFE_DAYS)
P["n_t"] = P.groupby("tid").entry.transform("size")
# top cut: top 8 in events of 16+, top 4 in 8-15
P["topcut"] = ((P.n_t >= 16) & (P.placing <= 8)) | ((P.n_t.between(8, 15)) & (P.placing <= 4))
P["won"] = P.placing == 1
P["q"] = P.date.dt.to_period("Q").astype(str)
P["era"] = pd.cut(P.date, pd.to_datetime(["2021-01-01", "2024-01-01", "2026-01-01", "2026-07-01", "2027-01-01"]),
                  labels=["2022-23", "2024-25", "2026 H1", "2026 H2"], right=False).astype(str)
M["era"] = pd.cut(M.date, pd.to_datetime(["2021-01-01", "2024-01-01", "2026-01-01", "2026-07-01", "2027-01-01"]),
                  labels=["2022-23", "2024-25", "2026 H1", "2026 H2"], right=False).astype(str)

# long format: one row per side of a match
def long_matches(m):
    a = pd.DataFrame(dict(tid=m.tid, date=m.date, era=m.era, entry=m.e1, opp_entry=m.e2, player=m.p1, opp=m.p2,
                          arch=m.a1, opp_arch=m.a2, res=m.res, w=m.w, mid=m.index))
    b = pd.DataFrame(dict(tid=m.tid, date=m.date, era=m.era, entry=m.e2, opp_entry=m.e1, player=m.p2, opp=m.p1,
                          arch=m.a2, opp_arch=m.a1, res=1 - m.res, w=m.w, mid=m.index))
    return pd.concat([a, b], ignore_index=True)


LM = long_matches(M)
LM_nm = LM[LM.arch != LM.opp_arch]

# --------------------------------------------------------------------------- model
players = sorted(set(M.p1) | set(M.p2))
decks = sorted(set(M.a1) | set(M.a2))
pi = {p: i for i, p in enumerate(players)}
di = {d: i for i, d in enumerate(decks)}
pairs = sorted({tuple(sorted((a, b))) for a, b in zip(M.a1, M.a2) if a != b})
qi = {p: i for i, p in enumerate(pairs)}
NP, ND, NQ = len(players), len(decks), len(pairs)


def design(m, sp, sd, sq):
    m = m[m.res != 0.5]
    n = len(m)
    rows, cols, vals = [], [], []
    for r, (p1, p2, a1, a2) in enumerate(zip(m.p1, m.p2, m.a1, m.a2)):
        rows += [r, r]
        cols += [pi[p1], pi[p2]]
        vals += [sp, -sp]
        if a1 != a2:
            rows += [r, r, r]
            k = tuple(sorted((a1, a2)))
            sgn = 1 if a1 == k[0] else -1
            cols += [NP + di[a1], NP + di[a2], NP + ND + qi[k]]
            vals += [sd, -sd, sgn * sq]
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(n, NP + ND + NQ))
    y = m.res.values.astype(int)
    w = m.w.values
    # both orientations -> no intercept needed, symmetric fit
    return sparse.vstack([X, -X]), np.r_[y, 1 - y], np.r_[w, w]


def fit(m, C, sp, sd, sq):
    X, y, w = design(m, sp, sd, sq)
    lr = LogisticRegression(C=C, fit_intercept=False, max_iter=2000, solver="lbfgs")
    lr.fit(X, y, sample_weight=w)
    b = lr.coef_[0]
    return dict(skill=b[:NP] * sp, deck=b[NP:NP + ND] * sd, pair=b[NP + ND:] * sq)


def predict(par, m):
    s = par["skill"]
    d = par["deck"]
    q = par["pair"]
    out = []
    for p1, p2, a1, a2 in zip(m.p1, m.p2, m.a1, m.a2):
        z = s[pi[p1]] - s[pi[p2]]
        if a1 != a2:
            k = tuple(sorted((a1, a2)))
            sgn = 1 if a1 == k[0] else -1
            z += d[di[a1]] - d[di[a2]] + sgn * q[qi[k]]
        out.append(z)
    return sigmoid(np.array(out))


def cv_score(C, sq):
    tids = M.tid.unique()
    RNG2 = np.random.default_rng(1)
    fold = dict(zip(tids, RNG2.integers(0, 5, len(tids))))
    f = M.tid.map(fold)
    ll, wt = 0.0, 0.0
    for k in range(5):
        tr, te = M[f != k], M[(f == k) & (M.res != 0.5)]
        # players never seen in train get skill 0 automatically (column untouched by L2)
        par = fit(tr, C, 1.0, 1.0, sq)
        p = np.clip(predict(par, te), 1e-6, 1 - 1e-6)
        y = te.res.values
        ll += -np.sum(te.w * (y * np.log(p) + (1 - y) * np.log(1 - p)))
        wt += te.w.sum()
    return ll / wt


grid = [(C, sq) for C in (0.03, 0.05, 0.1, 0.2) for sq in (0.0, 0.5, 1.0, 1.5, 2.0)]
cv = {g: cv_score(*g) for g in grid}
best = min(cv, key=cv.get)
C_BEST, SQ_BEST = best
json.dump({f"C={k[0]},pair_scale={k[1]}": v for k, v in cv.items()} | {"best": list(best)},
          open(os.path.join(OUT, "cv.json"), "w"), indent=1)
print("CV log-loss", {k: round(v, 4) for k, v in cv.items()}, "best", best)
# coin-flip baseline for reference
print("baseline log-loss", np.log(2))
if SQ_BEST == 0.0:
    SQ_USE = 0.5  # keep a pair term so specific matchups are reported; strongly shrunk
else:
    SQ_USE = SQ_BEST
PAR = fit(M, C_BEST, 1.0, 1.0, SQ_USE)


def mu_matrix(par):
    d, q = par["deck"], par["pair"]
    mat = np.full((ND, ND), 0.5)
    for i, a in enumerate(decks):
        for j, b in enumerate(decks):
            if a == b:
                continue
            k = tuple(sorted((a, b)))
            z = d[i] - d[j]
            if k in qi:
                z += (1 if a == k[0] else -1) * q[qi[k]]
            mat[i, j] = sigmoid(z)
    return mat


MU = mu_matrix(PAR)

# field shares
recent = P[P.date >= RECENT_FROM]
field = recent.bucket.value_counts(normalize=True).reindex(decks).fillna(0).values
year = P[P.date >= YEAR_FROM]
field_y = year.bucket.value_counts(normalize=True).reindex(decks).fillna(0).values
top_recent = recent[recent.topcut].bucket.value_counts(normalize=True).reindex(decks).fillna(0).values


def ev(mat, f):
    return mat @ f


EV = ev(MU, field)
EV_TOP = ev(MU, top_recent)
EV_Y = ev(MU, field_y)

# bootstrap over tournaments
tids = M.tid.unique()
boot_mu, boot_ev, boot_evtop = [], [], []
for b in range(N_BOOT):
    pick = RNG.choice(tids, len(tids), replace=True)
    mb = pd.concat([M[M.tid == t] for t in pick], ignore_index=True)
    try:
        par = fit(mb, C_BEST, 1.0, 1.0, SQ_USE)
    except Exception:  # noqa: BLE001
        continue
    mm = mu_matrix(par)
    boot_mu.append(mm)
    boot_ev.append(ev(mm, field))
    boot_evtop.append(ev(mm, top_recent))
boot_mu = np.array(boot_mu)
boot_ev = np.array(boot_ev)
boot_evtop = np.array(boot_evtop)
MU_LO, MU_HI = np.percentile(boot_mu, 5, axis=0), np.percentile(boot_mu, 95, axis=0)
EV_LO, EV_HI = np.percentile(boot_ev, 5, axis=0), np.percentile(boot_ev, 95, axis=0)
# probability each deck has the best EV
best_freq = collections.Counter(np.argmax(boot_ev, axis=1))
P_BEST = np.array([best_freq.get(i, 0) / len(boot_ev) for i in range(ND)])

# --------------------------------------------------------------------------- deck table
rows = []
for a in decks:
    i = di[a]
    pa = P[P.bucket == a]
    lm = LM_nm[LM_nm.arch == a]
    lm26 = lm[lm.date >= YEAR_FROM]
    lmr = lm[lm.date >= RECENT_FROM]
    def wl(x):
        w_ = (x.res == 1).sum()
        l_ = (x.res == 0).sum()
        t_ = (x.res == 0.5).sum()
        return w_, l_, t_
    W, Lz, T = wl(lm)
    W6, L6, T6 = wl(lm26)
    Wr, Lr, Tr = wl(lmr)
    n = W + Lz + T
    lo, hi = wilson(W + 0.5 * T, n)
    rows.append(dict(
        arch=a, name=names.get(a, a), entries=len(pa), entries_2026=(pa.date >= YEAR_FROM).sum(),
        entries_recent=(pa.date >= RECENT_FROM).sum(), share_recent=field[i], share_2026=field_y[i],
        pilots_2026=pa[pa.date >= YEAR_FROM].player.nunique(), pilots_all=pa.player.nunique(),
        W=W, L=Lz, T=T, winpct=(W + 0.5 * T) / n if n else np.nan, win_lo=lo, win_hi=hi,
        W26=W6, L26=L6, winpct_2026=(W6 + 0.5 * T6) / max(1, W6 + L6 + T6),
        winpct_recent=(Wr + 0.5 * Tr) / max(1, Wr + Lr + Tr), n_recent=Wr + Lr + Tr,
        topcuts=pa.topcut.sum(), topcut_rate=pa.topcut.mean(),
        topcuts_2026=pa[pa.date >= YEAR_FROM].topcut.sum(), titles=pa.won.sum(),
        titles_2026=pa[pa.date >= YEAR_FROM].won.sum(),
        strength=PAR["deck"][i], ev_recent=EV[i], ev_lo=EV_LO[i], ev_hi=EV_HI[i], ev_top=EV_TOP[i],
        ev_2026=EV_Y[i], p_best=P_BEST[i],
        top_pilot_share_2026=pa[pa.date >= YEAR_FROM].player.value_counts(normalize=True).iloc[0] if (pa.date >= YEAR_FROM).any() else np.nan,
        top_pilot_2026=pa[pa.date >= YEAR_FROM].name.value_counts().index[0] if (pa.date >= YEAR_FROM).any() else "",
        avg_pilot_skill=np.mean([PAR["skill"][pi[p]] for p in pa[pa.date >= YEAR_FROM].player if p in pi]) if (pa.date >= YEAR_FROM).any() else np.nan,
    ))
DT = pd.DataFrame(rows).sort_values("ev_recent", ascending=False)
DT.to_csv(os.path.join(OUT, "decks.csv"), index=False)

# tiers from EV vs recent field, among decks with real current play
def tier(r):
    if r.arch == "other":
        return "-"
    if r.entries_2026 < 8:
        return "Low data"
    if r.ev_recent >= 0.55 and r.ev_lo >= 0.5:
        return "Tier 1"
    if r.ev_recent >= 0.52:
        return "Tier 2"
    if r.ev_recent >= 0.48:
        return "Tier 3"
    return "Below field"


DT["tier"] = DT.apply(tier, axis=1)
DT.to_csv(os.path.join(OUT, "decks.csv"), index=False)

# --------------------------------------------------------------------------- matchup tables
mrows = []
for a in decks:
    for b in decks:
        if a == b:
            continue
        x = LM[(LM.arch == a) & (LM.opp_arch == b)]
        x26 = x[x.date >= YEAR_FROM]
        W = (x.res == 1).sum(); Lz = (x.res == 0).sum(); T = (x.res == 0.5).sum()
        n = W + Lz + T
        lo, hi = wilson(W + 0.5 * T, n)
        mrows.append(dict(arch=a, opp=b, name=names[a], opp_name=names[b], W=W, L=Lz, T=T, n=n,
                          raw=(W + 0.5 * T) / n if n else np.nan, raw_lo=lo, raw_hi=hi,
                          n_2026=len(x26), raw_2026=x26.res.mean() if len(x26) else np.nan,
                          adj=MU[di[a], di[b]], adj_lo=MU_LO[di[a], di[b]], adj_hi=MU_HI[di[a], di[b]]))
MT = pd.DataFrame(mrows)
MT.to_csv(os.path.join(OUT, "matchups.csv"), index=False)

# --------------------------------------------------------------------------- progression
share_q = P.pivot_table(index="q", columns="bucket", values="entry", aggfunc="count", fill_value=0)
share_q = share_q.div(share_q.sum(axis=1), axis=0)
share_q.to_csv(os.path.join(OUT, "share_by_quarter.csv"))
share_era = P.pivot_table(index="bucket", columns="era", values="entry", aggfunc="count", fill_value=0)
share_era = share_era.div(share_era.sum(axis=0), axis=1)
win_era = LM_nm.groupby(["arch", "era"]).res.agg(["mean", "size"]).unstack()
top_era = P[P.topcut].pivot_table(index="bucket", columns="era", values="entry", aggfunc="count", fill_value=0)
share_era.to_csv(os.path.join(OUT, "share_by_era.csv"))
win_era.to_csv(os.path.join(OUT, "win_by_era.csv"))
top_era.to_csv(os.path.join(OUT, "topcuts_by_era.csv"))

# --------------------------------------------------------------------------- players
pt = []
for p in players:
    pp = P[P.player == p]
    pt.append(dict(player=p, name=pp.name.iloc[-1], skill=PAR["skill"][pi[p]], events=len(pp),
                   events_2026=(pp.date >= YEAR_FROM).sum(), topcuts=pp.topcut.sum(), titles=pp.won.sum(),
                   main_deck_2026=pp[pp.date >= YEAR_FROM].arch_name.mode().iloc[0] if (pp.date >= YEAR_FROM).any() else "",
                   decks_2026=", ".join(f"{k} ({v})" for k, v in pp[pp.date >= YEAR_FROM].arch_name.value_counts().head(3).items())))
PT = pd.DataFrame(pt).sort_values("skill", ascending=False)
PT.to_csv(os.path.join(OUT, "players.csv"), index=False)

# --------------------------------------------------------------------------- residuals for list work
M["p_exp"] = predict(PAR, M)
M["p_exp_noskill"] = predict(dict(skill=np.zeros(NP), deck=PAR["deck"], pair=PAR["pair"]), M)
LMr = long_matches(M)
LMr["p_exp"] = np.r_[M.p_exp.values, 1 - M.p_exp.values]
LMr["resid"] = LMr.res - LMr.p_exp

# --------------------------------------------------------------------------- list level
def list_vec(e):
    return L.get(e, {})


def pretty(card):
    sec, nm = card.split("|", 1)
    return nm


LIST_DECKS = [a for a in DT.arch if a != "other" and (P[(P.bucket == a) & (P.date >= LIST_FROM)].shape[0] >= 25)]
deck_reports = {}
for a in LIST_DECKS:
    pa = P[(P.bucket == a) & (P.date >= LIST_FROM)].copy()
    es = [e for e in pa.entry if e in L]
    n = len(es)
    allc = collections.Counter()
    for e in es:
        for c in L[e]:
            allc[c] += 1
    freq = {c: v / n for c, v in allc.items()}
    # card usage table
    usage = []
    for c, f in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
        counts = [L[e].get(c, 0) for e in es]
        nz = [x for x in counts if x > 0]
        usage.append(dict(card=pretty(c), section=c.split("|")[0], play_rate=f,
                          avg_when_played=np.mean(nz), mode_count=collections.Counter(nz).most_common(1)[0][0]))
    usage = pd.DataFrame(usage)
    # ---- variants: cluster on flex card presence
    flex = [c for c, f in freq.items() if 0.12 <= f <= 0.88]
    variant = {e: "Stock" for e in es}
    vnames = {}
    sil = None
    if len(flex) >= 3 and n >= 30:
        X = np.array([[1 if L[e].get(c, 0) > 0 else 0 for c in flex] for e in es], dtype=bool)
        dist = pdist(X, metric="jaccard")
        dist = np.nan_to_num(dist)
        Z = linkage(dist, method="average")
        best_k, best_s, best_lab = 1, -1, None
        for k in range(2, 6):
            lab = fcluster(Z, k, criterion="maxclust")
            sizes = collections.Counter(lab)
            if min(sizes.values()) < max(6, 0.08 * n):
                continue
            from scipy.spatial.distance import squareform
            s = silhouette_score(squareform(dist), lab, metric="precomputed")
            if s > best_s:
                best_k, best_s, best_lab = k, s, lab
        sil = best_s
        if best_lab is not None and best_s >= 0.12:
            Xf = X.astype(float)
            for k in sorted(set(best_lab)):
                inn = Xf[best_lab == k].mean(axis=0)
                out = Xf[best_lab != k].mean(axis=0)
                diff = inn - out
                order = np.argsort(-np.abs(diff))
                pos = [pretty(flex[j]) for j in order if diff[j] >= 0.35][:3]
                neg = [pretty(flex[j]) for j in order if diff[j] <= -0.35][:3]
                if pos:
                    vnames[k] = "with " + ", ".join(pos)
                elif neg:
                    vnames[k] = "without " + ", ".join(neg)
                else:
                    vnames[k] = f"Variant {k}"
            for e, k in zip(es, best_lab):
                variant[e] = vnames[k]
    pa["variant"] = pa.entry.map(variant)
    # ---- variant performance
    lr_ = LMr[(LMr.arch == a) & (LMr.opp_arch != a) & (LMr.date >= LIST_FROM)].copy()
    lr_["variant"] = lr_.entry.map(variant)
    top_opps = [b for b in DT.sort_values("share_recent", ascending=False).arch if b not in (a,)][:8]
    vrows = []
    for v, g in lr_.groupby("variant"):
        pv = pa[pa.variant == v]
        r = dict(variant=v, lists=len(pv), lists_2026=(pv.date >= YEAR_FROM).sum(),
                 pilots=pv.player.nunique(), matches=len(g), winpct=g.res.mean(),
                 exp=g.p_exp.mean(), above_exp=g.resid.mean(), se=g.resid.std() / np.sqrt(max(1, len(g))),
                 topcuts=pv.topcut.sum(), titles=pv.won.sum(), last_seen=str(pv.date.max().date()),
                 top_pilot=pv.name.value_counts().index[0], top_pilot_share=pv.player.value_counts(normalize=True).iloc[0])
        for b in top_opps:
            gb = g[g.opp_arch == b]
            r[f"vs:{b}"] = (gb.res.mean(), len(gb), gb.resid.mean() if len(gb) else np.nan)
        vrows.append(r)
    VT = pd.DataFrame(vrows).sort_values("matches", ascending=False) if vrows else pd.DataFrame()
    # ---- card / count effects (performance over expectation)
    feats = {}
    for c, f in freq.items():
        counts = np.array([L[e].get(c, 0) for e in es])
        for k in sorted(set(counts[counts > 0])):
            share = (counts >= k).mean()
            if 0.12 <= share <= 0.88:
                lbl = pretty(c) if k == 1 else f"{k}+ {pretty(c)}"
                feats[lbl] = dict(zip(es, counts >= k))
    crow = []
    lr_e = lr_.entry.values
    for lbl, m_ in feats.items():
        has = np.array([m_.get(e, False) for e in lr_e])
        if has.sum() < 25 or (~has).sum() < 25:
            continue
        r1, r0 = lr_.resid.values[has], lr_.resid.values[~has]
        diff = r1.mean() - r0.mean()
        se = np.sqrt(r1.var(ddof=1) / len(r1) + r0.var(ddof=1) / len(r0))
        row = dict(feature=lbl, lists_with=sum(m_.values()), matches_with=int(has.sum()),
                   matches_without=int((~has).sum()), win_with=lr_.res.values[has].mean(),
                   win_without=lr_.res.values[~has].mean(), effect=diff, se=se, t=diff / se if se > 0 else 0)
        # per-opponent effects (where data allow)
        for b in top_opps:
            mb = (lr_.opp_arch.values == b)
            h1, h0 = has & mb, (~has) & mb
            if h1.sum() >= 6 and h0.sum() >= 6:
                row[f"vs:{b}"] = (lr_.res.values[h1].mean(), int(h1.sum()), lr_.res.values[h0].mean(), int(h0.sum()),
                                  lr_.resid.values[h1].mean() - lr_.resid.values[h0].mean())
        crow.append(row)
    CT = pd.DataFrame(crow)
    if len(CT):
        # empirical-Bayes shrinkage: many cards are tested, so pull noisy effects toward 0
        tau2 = max(1e-6, CT.effect.var() - (CT.se ** 2).mean())
        CT["shrunk"] = CT.effect * tau2 / (tau2 + CT.se ** 2)
        CT["evidence"] = pd.cut(CT.t.abs(), [-1, 1.5, 2.0, 2.5, 99], labels=["noise", "weak", "moderate", "strong"]).astype(str)
        CT = CT.sort_values("t", ascending=False)
    # ---- recommended list: medoid of strong recent lists in the best variant
    rec_variant = None
    if len(VT):
        cand = VT[(VT.matches >= 30) & (VT.lists_2026 >= 3)]
        if not len(cand):
            cand = VT
        rec_variant = cand.sort_values("above_exp", ascending=False).variant.iloc[0]
    pool = pa[(pa.variant == rec_variant) & (pa.date >= YEAR_FROM)] if rec_variant else pa[pa.date >= YEAR_FROM]
    pool = pool.assign(wr=(pool.wins + 0.5 * pool.ties) / (pool.wins + pool.losses + pool.ties).clip(lower=1))
    strong = pool[(pool.wr >= 0.6) & ((pool.wins + pool.losses + pool.ties) >= 4)]
    if len(strong) < 3:
        strong = pool.sort_values("wr", ascending=False).head(max(3, len(pool) // 3))
    se_ = [e for e in strong.entry if e in L]
    ref = None
    consensus = []
    if se_:
        def ldist(x, y):
            keys = set(L[x]) | set(L[y])
            num = sum(min(L[x].get(k, 0), L[y].get(k, 0)) for k in keys)
            den = sum(max(L[x].get(k, 0), L[y].get(k, 0)) for k in keys)
            return 1 - num / den
        tot = [sum(ldist(x, y) for y in se_) for x in se_]
        ref = se_[int(np.argmin(tot))]
        cc = collections.Counter()
        for e in se_:
            for c in L[e]:
                cc[c] += 1
        for c, v in sorted(cc.items(), key=lambda x: (-x[1], x[0])):
            counts = [L[e].get(c, 0) for e in se_]
            consensus.append(dict(card=pretty(c), section=c.split("|")[0], in_lists=v / len(se_),
                                  median=float(np.median(counts)), ref_count=L[ref].get(c, 0)))
    refrow = P[P.entry == ref].iloc[0].to_dict() if ref else None
    deck_reports[a] = dict(
        name=names[a], n_lists=n, silhouette=sil, usage=usage.to_dict("records"),
        variants=VT.to_dict("records") if len(VT) else [], cards=CT.to_dict("records") if len(CT) else [],
        top_opps=top_opps, rec_variant=rec_variant, n_strong=len(se_),
        ref_entry=ref, ref_list=L.get(ref) if ref else None,
        ref_meta=dict(tname=refrow["tname"], date=str(refrow["date"].date()), player=refrow["name"],
                      placing=int(refrow["placing"]), record=f"{int(refrow['wins'])}-{int(refrow['losses'])}-{int(refrow['ties'])}",
                      tid=refrow["tid"], n_players=int(refrow["n_t"])) if ref else None,
        consensus=consensus,
    )
    pa[["entry", "date", "player", "variant", "placing", "wins", "losses", "ties"]].to_csv(
        os.path.join(OUT, f"variants_{a.replace(':', '_')}.csv"), index=False)

json.dump(deck_reports, open(os.path.join(OUT, "lists.json"), "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))

# --------------------------------------------------------------------------- figures
main = [a for a in DT.sort_values("entries_2026", ascending=False).arch if a != "other"][:14]
# 1 share by quarter (lines for main decks, 2-quarter rolling)
qs = share_q.index.tolist()
fig, ax = plt.subplots(figsize=(10, 4.8))
cmap = plt.get_cmap("tab20")
top10 = main[:10]
for k, a in enumerate(top10):
    ax.plot(qs, share_q[a].values * 100 if a in share_q else np.zeros(len(qs)), marker="o", ms=3,
            lw=1.6, color=cmap(k), label=names[a])
ax.set_ylabel("Share of entries (%)")
ax.set_title("Metagame share by quarter, EX format (online)")
ax.tick_params(axis="x", rotation=45)
ax.legend(ncol=2, fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_share.png"), dpi=150)
plt.close(fig)

# 2 adjusted matchup heatmap for main decks
idx = [di[a] for a in main]
sub = MU[np.ix_(idx, idx)]
fig, ax = plt.subplots(figsize=(9.5, 8))
im = ax.imshow(sub * 100, cmap="RdBu", vmin=25, vmax=75)
ax.set_xticks(range(len(main)))
ax.set_xticklabels([names[a] for a in main], rotation=60, ha="right")
ax.set_yticks(range(len(main)))
ax.set_yticklabels([names[a] for a in main])
for i in range(len(main)):
    for j in range(len(main)):
        if i == j:
            continue
        raw = MT[(MT.arch == main[i]) & (MT.opp == main[j])].n.iloc[0]
        ax.text(j, i, f"{sub[i, j]*100:.0f}\n({raw})", ha="center", va="center", fontsize=6.2,
                color="white" if abs(sub[i, j] - 0.5) > 0.17 else "black")
ax.set_xlabel("Opponent")
ax.set_ylabel("Deck played")
ax.set_title("Skill-adjusted match win % (matches played)")
fig.colorbar(im, ax=ax, fraction=0.04, label="Win %")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_matchups.png"), dpi=150)
plt.close(fig)

# 3 EV vs share bubble
dd = DT[(DT.arch != "other") & (DT.entries_2026 >= 8)]
fig, ax = plt.subplots(figsize=(9, 5.2))
ax.axhline(50, color="grey", lw=0.8, ls="--")
ax.errorbar(dd.share_recent * 100, dd.ev_recent * 100,
            yerr=[(dd.ev_recent - dd.ev_lo) * 100, (dd.ev_hi - dd.ev_recent) * 100], fmt="none", ecolor="#bbb", lw=0.8)
ax.scatter(dd.share_recent * 100, dd.ev_recent * 100, s=30 + dd.topcuts_2026 * 12, color="#3b6fb6", alpha=0.75)
for _, r in dd.iterrows():
    ax.annotate(r["name"], (r.share_recent * 100, r.ev_recent * 100), fontsize=7, xytext=(4, 3), textcoords="offset points")
ax.set_xlabel("Share of entries, Jul to Dec 2026 (%)")
ax.set_ylabel("Expected win % vs that field")
ax.set_title("Expected win % vs the current field (bubble = 2026 top cuts, bar = 90% range)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_ev.png"), dpi=150)
plt.close(fig)

# 4 raw win% by era for main decks
eras = ["2022-23", "2024-25", "2026 H1", "2026 H2"]
fig, ax = plt.subplots(figsize=(10, 4.6))
for k, a in enumerate(main[:10]):
    ys = []
    for e in eras:
        g = LM_nm[(LM_nm.arch == a) & (LM_nm.era == e)]
        ys.append(g.res.mean() * 100 if len(g) >= 15 else np.nan)
    ax.plot(eras, ys, marker="o", color=cmap(k), label=names[a])
ax.axhline(50, color="grey", lw=0.8, ls="--")
ax.set_ylabel("Match win % (no mirrors)")
ax.set_title("Win % by era (eras with 15+ matches)")
ax.legend(ncol=2, fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig_win_era.png"), dpi=150)
plt.close(fig)

meta = dict(
    tournaments=int(P.tid.nunique()), entries=int(len(P)), players=int(P.player.nunique()),
    matches=int(len(M)), date_min=str(P.date.min().date()), date_max=str(P.date.max().date()),
    recent_tournaments=int(recent.tid.nunique()), recent_entries=int(len(recent)),
    tournaments_2026=int(year.tid.nunique()), entries_2026=int(len(year)),
    C=C_BEST, pair_scale=SQ_USE, pair_scale_cv=SQ_BEST, cv=cv[best], n_boot=len(boot_ev),
    decks_model=ND, relabelled=int((P.label_src != "limitless").sum()),
    rogue=int((P.arch == "rogue").sum()), main=main, list_decks=LIST_DECKS,
    bo3=int((M["mode"] == "BO3").sum()),
)
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1, default=str)
print(json.dumps(meta, indent=1, default=str))
print(DT[["name", "tier", "entries_2026", "share_recent", "winpct_2026", "ev_recent", "ev_lo", "ev_hi", "ev_top", "p_best", "topcuts_2026", "titles_2026", "pilots_2026"]].head(25).to_string())
