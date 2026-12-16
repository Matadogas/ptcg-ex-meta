"""Re-label Limitless 'other' / 'unknown' decks from their lists.

Step 1: kNN against lists Limitless already labelled (weighted Jaccard on Pokemon names).
Step 2: what is left is clustered among itself; clusters of >=5 lists get a name from
        their main non-support Pokemon, the rest stay 'Other (rogue)'.
Writes data/players_labeled.csv with columns arch (id) and arch_name.
"""
import collections
import json
import os

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "data")

SUPPORT = {"Pidgeot", "Pidgey", "Pidgeotto", "Holon's Castform", "Jirachi", "Holon's Magnemite",
           "Holon's Voltorb", "Holon's Electrode", "Unown", "Minun", "Plusle", "Stantler",
           "Sableye", "Smeargle", "Swellow", "Taillow", "Electrode ex", "Voltorb", "Holon's Magneton",
           "Delcatty", "Skitty", "Wobbuffet", "Pichu", "Tropius", "Holon's Lileep", "Holon's Kabuto",
           "Holon's Omanyte", "Holon's Ditto", "Ditto", "Sunflora", "Sunkern", "Spinda"}


def poke_vec(lst):
    v = collections.Counter()
    for k, c in lst.items():
        sec, card = k.split("|", 1)
        if sec == "pokemon":
            v[card.split(" (")[0]] += c
    return v


def wjacc(a, b):
    keys = set(a) | set(b)
    num = sum(min(a[k], b[k]) for k in keys)
    den = sum(max(a[k], b[k]) for k in keys)
    return num / den if den else 0.0


def name_cluster(vecs):
    freq = collections.Counter()
    tot = collections.Counter()
    for v in vecs:
        for k, c in v.items():
            freq[k] += 1
            tot[k] += c
    n = len(vecs)
    core = [k for k in freq if freq[k] >= 0.6 * n and k not in SUPPORT]
    core.sort(key=lambda k: -tot[k])
    if not core:
        core = [k for k, _ in tot.most_common(2)]
    return " / ".join(core[:2])


def main():
    P = pd.read_csv(os.path.join(D, "players.csv"))
    L = json.load(open(os.path.join(D, "lists.json")))
    V = {e: poke_vec(L[e]) for e in P.entry if e in L}
    lab = P[~P.deck_id.isin(["other", "unknown"])]
    unl = P[P.deck_id.isin(["other", "unknown"])]
    lab_e = [e for e in lab.entry if e in V]
    lab_deck = dict(zip(lab.entry, lab.deck_id))
    names = dict(zip(P.deck_id, P.deck_name))
    arch = dict(zip(P.entry, P.deck_id))
    how = {e: "limitless" for e in lab.entry}
    left = []
    for e in unl.entry:
        if e not in V:
            left.append(e)
            continue
        sims = sorted(((wjacc(V[e], V[x]), lab_deck[x]) for x in lab_e), reverse=True)[:7]
        votes = collections.Counter(d for s, d in sims if s >= 0.55)
        if votes:
            d, cnt = votes.most_common(1)[0]
            if cnt >= 4 and sims[0][0] >= 0.62:
                arch[e] = d
                how[e] = "knn"
                continue
        left.append(e)
    # cluster leftovers
    left_v = [e for e in left if e in V]
    if len(left_v) > 2:
        n = len(left_v)
        dm = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                dm[i, j] = dm[j, i] = 1 - wjacc(V[left_v[i]], V[left_v[j]])
        Z = linkage(squareform(dm), method="average")
        cl = fcluster(Z, t=0.5, criterion="distance")
        groups = collections.defaultdict(list)
        for e, c in zip(left_v, cl):
            groups[c].append(e)
        for c, es in groups.items():
            if len(es) >= 5:
                nm = name_cluster([V[e] for e in es])
                aid = "new:" + nm.lower().replace(" / ", "-").replace(" ", "-").replace("'", "")
                names[aid] = nm + " *"
                for e in es:
                    arch[e] = aid
                    how[e] = "cluster"
            else:
                for e in es:
                    arch[e] = "rogue"
                    how[e] = "rogue"
    for e in left:
        if e not in how:
            arch[e] = "rogue"
            how[e] = "rogue"
    names["rogue"] = "Other (rogue)"
    # hand-checked names for the self-built clusters (core cards printed by the audit step)
    FIX = {
        "new:anorith-armaldo-ex": ("new:armaldo-ex", "Armaldo ex *"),
        "new:beldum-metagross": ("new:metagross-magma", "Metagross / Magma Camerupt *"),
        "new:dratini-dragonite": ("new:dragonite-pidgeot", "Dragonite δ / Pidgeot *"),
        "new:jirachi-ex-houndour": ("new:houndoom-mime", "Houndoom / Mr. Mime ex *"),
        "new:mudkip-marshtomp": ("new:swampert-ray", "Swampert ex / Rayquaza ex *"),
        "new:oddish-vileplume": ("new:vileplume-bellossom", "Vileplume / Bellossom *"),
        "new:paras-parasect": ("new:parasect", "Parasect / Shuckle *"),
        "new:sharpedo-ex-carvanha": ("new:sharpedo-electrode", "Sharpedo ex / Electrode ex *"),
        "new:spinarak-ariados": ("new:ariados-stantler", "Ariados / Stantler *"),
        "new:team-magmas-groudon-umbreon-star": ("new:magma-groudon-stantler", "Magma Groudon / Stantler *"),
        "new:torchic-blaziken": ("new:blaziken-pidgeot", "Blaziken / Pidgeot *"),
        "new:trapinch-flygon-ex": ("flygon-ex", None),
        "new:weezing-koffing": ("new:weezing-raticate", "Weezing / Raticate *"),
    }
    for old, (new, nm) in FIX.items():
        for e, a in list(arch.items()):
            if a == old:
                arch[e] = new
        if nm:
            names[new] = nm
    P["arch"] = P.entry.map(arch)
    P["arch_name"] = P.arch.map(names)
    P["label_src"] = P.entry.map(how)
    P.to_csv(os.path.join(D, "players_labeled.csv"), index=False)
    print(P.label_src.value_counts().to_string())
    print(P[P.label_src != "limitless"].groupby("arch_name").size().sort_values(ascending=False).head(40).to_string())


if __name__ == "__main__":
    main()
