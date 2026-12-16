"""Turn cached Limitless JSON into tidy tables.

Outputs (data/):
  players.parquet-like CSV  players.csv   one row per player-entry
  matches.csv                              one row per played match (byes removed)
  games.csv                                one row per game (from match game detail)
  lists.json                               decklists keyed by entry id
"""
import collections
import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data")

BASIC_ENERGY = {"Grass Energy", "Fire Energy", "Water Energy", "Lightning Energy",
                "Psychic Energy", "Fighting Energy", "Darkness Energy", "Metal Energy"}


def card_key(section, c):
    """Pokemon keep their printing (EX has many same-name cards that differ);
    trainers/energy collapse to the name."""
    name = c["name"].strip()
    if section == "pokemon":
        return f"{name} ({c.get('set','?')} {c.get('number','?')})"
    return name


def parse_list(dl):
    if not dl or not isinstance(dl, dict):
        return None
    cards = collections.Counter()
    for section in ("pokemon", "trainer", "energy"):
        for c in dl.get(section, []) or []:
            cards[(section, card_key(section, c))] += int(c.get("count", 0))
    if sum(cards.values()) < 40:
        return None
    return cards


def main():
    players, matches, games, lists = [], [], [], {}
    for d in sorted(glob.glob(os.path.join(RAW, "*"))):
        tid = os.path.basename(d)
        pd_ = os.path.join(d, "details.json")
        ps = os.path.join(d, "standings.json")
        pp = os.path.join(d, "pairings.json")
        if not (os.path.exists(pd_) and os.path.exists(ps) and os.path.exists(pp)):
            continue
        det = json.load(open(pd_))
        if not det.get("isOnline"):
            continue
        stand = json.load(open(ps))
        pairs = json.load(open(pp))
        if not stand or not pairs:
            continue
        date = det["date"][:10]
        modes = {p["phase"]: p["mode"] for p in det.get("phases", [])}
        ptypes = {p["phase"]: p["type"] for p in det.get("phases", [])}
        n = len(stand)
        deck_of = {}
        for s in stand:
            eid = f"{tid}:{s['player']}"
            deck = s.get("deck") or {}
            cards = parse_list(s.get("decklist"))
            if cards:
                lists[eid] = {f"{k[0]}|{k[1]}": v for k, v in cards.items()}
            rec = s.get("record") or {}
            players.append(dict(
                entry=eid, tid=tid, tname=det["name"], date=date, n_players=n,
                player=s["player"], name=s.get("name"), country=s.get("country"),
                deck_id=deck.get("id") or "unknown", deck_name=deck.get("name") or "Unknown",
                placing=s.get("placing"), wins=rec.get("wins", 0), losses=rec.get("losses", 0),
                ties=rec.get("ties", 0), drop=s.get("drop"), has_list=bool(cards),
            ))
            deck_of[s["player"]] = eid
        for m in pairs:
            p1, p2 = m.get("player1"), m.get("player2")
            if not p1 or not p2:
                continue  # bye / no-show
            w = m.get("winner")
            if w == p1:
                res = 1.0
            elif w == p2:
                res = 0.0
            elif w == 0 or w == "0":
                res = 0.5
            else:
                continue  # double loss / unknown
            ph = m.get("phase")
            matches.append(dict(
                tid=tid, date=date, phase=ph, phase_type=ptypes.get(ph), mode=modes.get(ph, "BO1"),
                round=m.get("round"), e1=deck_of.get(p1, f"{tid}:{p1}"), e2=deck_of.get(p2, f"{tid}:{p2}"),
                res=res,
            ))
            for gno, g in (m.get("games") or {}).items():
                gw = g.get("winner") if isinstance(g, dict) else None
                if gw == p1:
                    gr = 1.0
                elif gw == p2:
                    gr = 0.0
                elif gw in (0, "0"):
                    gr = 0.5
                else:
                    continue
                games.append(dict(tid=tid, date=date, phase=ph, round=m.get("round"),
                                  game=int(gno), e1=deck_of.get(p1), e2=deck_of.get(p2), res=gr))
    P = pd.DataFrame(players)
    M = pd.DataFrame(matches)
    G = pd.DataFrame(games)
    P.to_csv(os.path.join(OUT, "players.csv"), index=False)
    M.to_csv(os.path.join(OUT, "matches.csv"), index=False)
    G.to_csv(os.path.join(OUT, "games.csv"), index=False)
    json.dump(lists, open(os.path.join(OUT, "lists.json"), "w"))
    print(f"tournaments={P.tid.nunique()} entries={len(P)} lists={len(lists)} matches={len(M)} games={len(G)}")
    print(P.date.min(), P.date.max())


if __name__ == "__main__":
    main()
