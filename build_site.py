"""Build the static GitHub Pages site into site/ from out/ and data/."""
import collections
import glob
import html
import json
import math
import os
import re
import shutil

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "out")
D = os.path.join(ROOT, "data")
SITE = os.path.join(ROOT, "docs")

E = html.escape
meta = json.load(open(os.path.join(OUT, "meta.json")))
import datetime
meta["date_max_fetch"] = datetime.date.fromtimestamp(os.path.getmtime(os.path.join(D, "tournaments.json"))).isoformat()
DT = pd.read_csv(os.path.join(OUT, "decks.csv"))
MT = pd.read_csv(os.path.join(OUT, "matchups.csv"))
VE = pd.read_csv(os.path.join(OUT, "variant_ev.csv"))
VM = pd.read_csv(os.path.join(OUT, "variant_matchups.csv"))
PT = pd.read_csv(os.path.join(OUT, "players.csv"))
R = json.load(open(os.path.join(OUT, "lists.json")))
SQ = pd.read_csv(os.path.join(OUT, "share_by_quarter.csv"), index_col=0)
WE = pd.read_csv(os.path.join(OUT, "win_by_era.csv"), header=[0, 1], index_col=0)
SE = pd.read_csv(os.path.join(OUT, "share_by_era.csv"), index_col=0)
P = pd.read_csv(os.path.join(D, "players_labeled.csv"))
P["date"] = pd.to_datetime(P.date)
names = dict(zip(DT.arch, DT.name))

# ----------------------------------------------------------------- version labels
OVR = {
    ("bombtar", "with Pidgeot"): "Pidgeot build",
    ("bombtar", "with Jirachi (HL 8), Lapras"): "Jirachi / Lapras build",
    ("dragtrode-sneasel", "with Strength Charm"): "Oak / Voltorb LM build",
    ("dragtrode-sneasel", "with Voltorb (RG 85)"): "Voltorb RG / Rainbow build",
    ("gardevoir-ex", "with Giant Stump"): "Sceptile ex / Giant Stump build",
    ("gardevoir-ex", "with Holon's Magneton"): "Magneton / Lugia ex build",
    ("banette-ex", "with Mew Star"): "Mew Star / Swoop build",
    ("banette-ex", "with Energy Removal 2"): "Energy Removal / Jolteon Star build",
    ("sceptile-rs", "with Team Magma's Numel"): "Magma Camerupt build",
    ("sceptile-rs", "with δ Rainbow Energy"): "Regirock ex / Giant Stump build",
    ("sceptile-rs", "with Latios Star"): "Latios Star build",
    ("bombcatty", "with Skitty (RS 44)"): "Master Ball / Boost build",
    ("bombcatty", "with Skitty (PK 62)"): "Holon Adventurer build",
    ("nidoqueen-frlg", "with Holon Adventurer"): "Holon engine build",
    ("nidoqueen-frlg", "with Great Ball"): "Milotic build",
    ("raieggs", "with Rocket's Admin."): "Admin / Cessation build",
    ("raieggs", "with Ancient Technical Machine"): "ATM Rock / ER2 build",
    ("meganium-ex", "with Mr. Briney's"): "Briney / Multi Energy build",
    ("meganium-ex", "with Chimecho"): "Chimecho / Latios Star build",
    ("camerupt-stantler", "with Celio's"): "Celio / Heal Energy build",
    ("camerupt-stantler", "with Psychic Energy"): "Entei Star build",
    ("flygon-ex", "with Holon's Castform"): "Holon engine build",
    ("flygon-ex", "with Holon's Electrode"): "Holon's Electrode build",
}


def vshort(arch, v):
    if not isinstance(v, str) or not v or v == "Stock":
        return "Standard list"
    for (a, pre), lab in OVR.items():
        if a == arch and v.startswith(pre):
            return lab
    first = re.sub(r"^(with|without) ", "", v).split(",")[0]
    return re.sub(r" \([A-Z0-9]+ [0-9A-Z]+\)$", "", first) + " build"


LISTS = json.load(open(os.path.join(D, "lists.json")))
VDESC = {}
for _f in glob.glob(os.path.join(OUT, "variants_*.csv")):
    _v = pd.read_csv(_f)
    if _v.variant.nunique() < 2:
        continue
    _a = _v.arch_id.iloc[0] if "arch_id" in _v else os.path.basename(_f)[9:-4].replace("new_", "new:")
    _cards = set()
    for _e in _v.entry:
        _cards |= set(LISTS[_e])
    for _k, _g in _v.groupby("variant"):
        _rest = _v[_v.variant != _k]
        rows_ = []
        for _c in _cards:
            fi = _g.entry.map(lambda e: LISTS[e].get(_c, 0) > 0).mean()
            fo = _rest.entry.map(lambda e: LISTS[e].get(_c, 0) > 0).mean()
            rows_.append((fi - fo, fi, _c.split("|", 1)[1]))
        plays = [f"{n} {fi*100:.0f}%" for d, fi, n in sorted(rows_, reverse=True) if d >= 0.4 and fi >= 0.7][:3]
        skips = [n for d, fi, n in sorted(rows_) if d <= -0.4 and fi <= 0.2][:3]
        txt = ("Plays " + ", ".join(plays)) if plays else ""
        if skips:
            txt += ("; " if txt else "") + "no " + ", ".join(skips)
        VDESC[(_a, _k)] = txt


def vdesc(arch, v):
    return VDESC.get((arch, v), "")


def unit_label(unit):
    a, _, v = unit.partition("||")
    return names.get(a, "Other / rogue") + ((" · " + vshort(a, v)) if v else "")


def slug(a):
    return re.sub(r"[^a-z0-9]+", "-", a.lower()).strip("-")


def pct(x, d=0):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x*100:.{d}f}"


def heat(p, n=None):
    """inline style for a win% cell: teal good, red bad, alpha by distance from 50."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ""
    t = min(1.0, abs(p - 0.5) / 0.22)
    a = 0.12 + 0.72 * t
    if n is not None and n < 8:
        a *= 0.55
    rgb = "18,140,126" if p >= 0.5 else "214,64,52"
    return f"background:rgba({rgb},{a:.2f});"


def verdict(p):
    if p >= 0.55:
        return '<span class="tag good">Favored</span>'
    if p <= 0.45:
        return '<span class="tag bad">Unfavored</span>'
    return '<span class="tag even">Even</span>'


# ----------------------------------------------------------------- shell
FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet">')


def page(title, body, depth=0, extra_head=""):
    up = "../" * depth
    nav = (f'<a href="{up}index.html#pick">Pick</a><a href="{up}index.html#tiers">Tiers</a>'
           f'<a href="{up}index.html#versions">Versions</a><a href="{up}index.html#matchups">Matchups</a>'
           f'<a href="{up}index.html#meta">Meta</a><a href="{up}decks/index.html">Decks</a>'
           f'<a href="{up}index.html#players">Players</a><a href="{up}index.html#method">Method</a>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)}</title>{FONTS}
<link rel="stylesheet" href="{up}assets/style.css">{extra_head}
<script>try{{var t=localStorage.getItem('theme');if(t)document.documentElement.dataset.theme=t;}}catch(e){{}}</script>
</head><body>
<header class="top"><a class="brand" href="{up}index.html">EX Meta</a><nav>{nav}</nav>
<button class="theme" id="theme" aria-label="Switch light or dark">◐</button></header>
<main>{body}</main>
<footer><p>Data: <a href="https://play.limitlesstcg.com/tournaments/completed?game=PTCG&format=EX&platform=all&type=online&time=all&show=100">Limitless completed online EX tournaments</a>, read through the public Limitless API on {meta['date_max_fetch']}. Not affiliated with Limitless or The Pokémon Company.</p></footer>
<script src="{up}assets/app.js"></script></body></html>"""


CSS = r"""
:root{--bg:#f4f2ec;--panel:#fffdf8;--ink:#16181d;--muted:#5c606b;--line:#dcd8cd;--accent:#b5541b;--accent-ink:#fff;
--good:#128c7e;--bad:#d64034;--chip:#ebe7dc;--mono:'IBM Plex Mono',ui-monospace,monospace;--sans:'IBM Plex Sans',sans-serif;
--cond:'IBM Plex Sans Condensed','IBM Plex Sans',sans-serif}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#121317;--panel:#1a1c21;--ink:#ecebe6;--muted:#a3a6ae;--line:#2c2f37;--accent:#e98a4c;--accent-ink:#121317;--chip:#24272e}}
:root[data-theme=dark]{--bg:#121317;--panel:#1a1c21;--ink:#ecebe6;--muted:#a3a6ae;--line:#2c2f37;--accent:#e98a4c;--accent-ink:#121317;--chip:#24272e}
*{box-sizing:border-box}html{scroll-padding-top:64px}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 var(--sans);text-rendering:optimizeLegibility}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
a:focus-visible,button:focus-visible,th:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.top{position:sticky;top:0;z-index:10;display:flex;align-items:center;gap:18px;padding:10px 24px;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.brand{font:700 18px var(--cond);letter-spacing:.02em;color:var(--ink);text-transform:uppercase}
.top nav{display:flex;gap:14px;flex-wrap:wrap;font:500 14px var(--cond);flex:1}.top nav a{color:var(--muted)}.top nav a:hover{color:var(--ink)}
.theme{background:var(--chip);border:1px solid var(--line);color:var(--ink);border-radius:6px;padding:4px 9px;cursor:pointer;font-size:15px}
main{max-width:1240px;margin:0 auto;padding:28px 24px 60px}
h1,h2,h3{font-family:var(--cond);line-height:1.15;text-wrap:balance;margin:0}
h1{font-size:44px;font-weight:700;letter-spacing:-.01em}
h2{font-size:28px;font-weight:700;margin:56px 0 6px;padding-top:6px;border-top:3px solid var(--ink)}
h3{font-size:19px;font-weight:600;margin:26px 0 8px}
p{max-width:78ch;text-wrap:pretty;margin:8px 0}
.lede{color:var(--muted);font-size:17px;margin-top:6px}
.sub{color:var(--muted);margin:0 0 14px}
.stats{display:flex;flex-wrap:wrap;gap:28px;margin:22px 0 4px}
.stat b{display:block;font:600 30px var(--mono);letter-spacing:-.02em}.stat span{color:var(--muted);font-size:13px;text-transform:uppercase;letter-spacing:.06em}
.picks{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin-top:14px}
.pick{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 18px}
.pick .rank{font:600 12px var(--cond);text-transform:uppercase;letter-spacing:.08em;color:var(--accent)}
.pick h3{margin:4px 0 2px;font-size:22px}.pick .ver{color:var(--muted);font-size:14px}
.pick .big{font:600 40px var(--mono);letter-spacing:-.03em;margin:10px 0 0}.pick .big small{font-size:14px;color:var(--muted);letter-spacing:0;margin-left:6px}
.pick ul{margin:10px 0 0;padding-left:18px}.pick li{margin:3px 0}
.pick ul.mus{list-style:none;padding:0;margin-top:4px}.mu{display:inline-block;min-width:34px;text-align:center;font-family:var(--mono);border-radius:4px;padding:0 4px;margin-right:6px}
.pick .big small{font-family:var(--sans)}
.cycle{display:flex;flex-wrap:wrap;align-items:center;gap:8px;margin:14px 0;font:500 14px var(--cond)}
.chip{background:var(--chip);border:1px solid var(--line);border-radius:999px;padding:3px 11px;white-space:nowrap}
.arrow{color:var(--muted);font-family:var(--mono);font-size:13px}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:var(--panel);margin:10px 0}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{font:600 12px var(--cond);text-transform:uppercase;letter-spacing:.05em;color:var(--muted);background:var(--panel);position:sticky;top:0;white-space:nowrap}
th.sort{cursor:pointer;user-select:none}th.sort:hover{color:var(--ink)}th.sort[aria-sort]::after{content:' ▾';font-size:10px}th.sort[aria-sort=ascending]::after{content:' ▴'}
td.n,th.n{text-align:right;font-family:var(--mono);font-variant-numeric:tabular-nums;white-space:nowrap}th.n{font-family:var(--cond)}.nw{white-space:nowrap}
tr:last-child td{border-bottom:0}tbody tr:hover td{background:color-mix(in srgb,var(--chip) 60%,transparent)}
.muted{color:var(--muted)}.small{font-size:12.5px}
.tag{font:600 11.5px var(--cond);text-transform:uppercase;letter-spacing:.05em;padding:2px 7px;border-radius:4px;white-space:nowrap}
.tag.good{background:rgba(18,140,126,.18);color:var(--good)}.tag.bad{background:rgba(214,64,52,.16);color:var(--bad)}.tag.even{background:var(--chip);color:var(--muted)}
.tier{font:700 12px var(--cond);padding:2px 8px;border-radius:4px;white-space:nowrap;text-transform:uppercase;letter-spacing:.04em}
.t1{background:var(--accent);color:var(--accent-ink)}.t2{background:color-mix(in srgb,var(--accent) 35%,transparent)}.t3{background:var(--chip)}.tb{background:rgba(214,64,52,.14);color:var(--bad)}.tl{color:var(--muted);border:1px dashed var(--line)}
.matrix td,.matrix th{padding:0;text-align:center;border:1px solid var(--line)}
.matrix th.row{text-align:right;padding:4px 8px;font:500 13px var(--cond);text-transform:none;letter-spacing:0;color:var(--ink);position:sticky;left:0;z-index:2;white-space:nowrap}
.matrix thead th{height:150px;vertical-align:bottom;padding:4px 2px;z-index:3}
.matrix thead th div{writing-mode:vertical-rl;transform:rotate(180deg);font:500 12.5px var(--cond);text-transform:none;letter-spacing:0;color:var(--ink);white-space:nowrap;margin:0 auto}
.matrix td{min-width:54px;height:46px;font-family:var(--mono)}.matrix td b{display:block;font-size:14px;font-weight:500}.matrix td i{display:block;font-style:normal;font-size:10.5px;color:var(--muted)}
.matrix td.self{background:repeating-linear-gradient(45deg,transparent 0 5px,var(--line) 5px 6px)}
.seg{display:inline-flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;margin:6px 0}
.seg button{background:var(--panel);color:var(--muted);border:0;padding:6px 12px;font:500 13px var(--cond);cursor:pointer}
.seg button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
.chart{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px;margin:10px 0;height:380px}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}
.decklist{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 18px}
.decklist h4{margin:0 0 6px;font:600 13px var(--cond);text-transform:uppercase;letter-spacing:.06em;color:var(--muted)}
.decklist div.c{display:flex;gap:10px;font-size:14px;padding:1px 0}.decklist div.c b{font-family:var(--mono);font-weight:500;min-width:16px;text-align:right}
.decks{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:10px;margin-top:12px}
.deckcard{display:block;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;color:var(--ink)}
.deckcard:hover{border-color:var(--accent);text-decoration:none}.deckcard b{font:600 17px var(--cond)}.deckcard span{display:block;color:var(--muted);font-size:13px}
.kv{display:flex;flex-wrap:wrap;gap:22px;margin:14px 0}.kv div b{display:block;font:600 24px var(--mono)}.kv div span{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}
footer{border-top:1px solid var(--line);color:var(--muted);font-size:13px;padding:18px 24px;max-width:1240px;margin:0 auto}
details{margin:8px 0}summary{cursor:pointer;font:600 14px var(--cond);color:var(--accent)}
@media (max-width:700px){h1{font-size:32px}h2{font-size:23px}main{padding:18px 14px 40px}.top{padding:8px 14px;gap:10px}.top nav{gap:10px;font-size:13px}.stat b{font-size:24px}}
"""

JS = r"""
(function(){
 var b=document.getElementById('theme');
 if(b)b.onclick=function(){var r=document.documentElement,cur=r.dataset.theme||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light');
  r.dataset.theme=cur==='dark'?'light':'dark';try{localStorage.setItem('theme',r.dataset.theme)}catch(e){};document.dispatchEvent(new Event('themechange'));};
 document.querySelectorAll('table.sortable').forEach(function(t){
  t.querySelectorAll('th.sort').forEach(function(th,i){th.tabIndex=0;
   var go=function(){var idx=Array.prototype.indexOf.call(th.parentNode.children,th),body=t.tBodies[0],rows=[].slice.call(body.rows),
    asc=th.getAttribute('aria-sort')!=='ascending';t.querySelectorAll('th').forEach(function(x){x.removeAttribute('aria-sort')});
    th.setAttribute('aria-sort',asc?'ascending':'descending');
    rows.sort(function(a,b){var x=a.cells[idx].dataset.v,y=b.cells[idx].dataset.v;
     if(x===undefined){x=a.cells[idx].textContent;y=b.cells[idx].textContent;return asc?x.localeCompare(y):y.localeCompare(x)}
     return asc?(+x)-(+y):(+y)-(+x)});rows.forEach(function(r){body.appendChild(r)})};
   th.onclick=go;th.onkeydown=function(e){if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}}})});
 document.querySelectorAll('[data-seg]').forEach(function(g){var name=g.dataset.seg;
  g.querySelectorAll('button').forEach(function(btn){btn.onclick=function(){
   g.querySelectorAll('button').forEach(function(x){x.setAttribute('aria-pressed',x===btn)});
   document.querySelectorAll('[data-pane="'+name+'"]').forEach(function(p){p.hidden=p.dataset.key!==btn.dataset.key})}})});
})();
"""


def table(headers, rows, cls="sortable"):
    """headers: list of (label, kind) kind in {'t','n'}; rows: list of list of (html, sortval|None)."""
    th = "".join(f'<th class="sort {"n" if k == "n" else ""}" scope="col">{E(h)}</th>' for h, k in headers)
    body = []
    for r in rows:
        tds = []
        for (h, k), cell in zip(headers, r):
            if isinstance(cell, tuple):
                txt, v = cell[0], cell[1]
                style = cell[2] if len(cell) > 2 else ""
            else:
                txt, v, style = cell, None, ""
            dv = f' data-v="{v}"' if v is not None and not (isinstance(v, float) and math.isnan(v)) else (' data-v="-999"' if k == "n" else "")
            st = f' style="{style}"' if style else ""
            tds.append(f'<td class="{"n" if k == "n" else ""}"{dv}{st}>{txt}</td>')
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def tier_html(t):
    cls = {"Tier 1": "t1", "Tier 2": "t2", "Tier 3": "t3", "Below field": "tb", "Low data": "tl"}.get(t, "tl")
    return f'<span class="tier {cls}">{E(t)}</span>'


# ----------------------------------------------------------------- derived
MAIN = meta["main"]
MAIN_ALL = MAIN + ["other"]
deck_pages = [a for a in DT.arch if a != "other"]
recent_field = DT.set_index("arch").share_recent


def mt(a, b):
    r = MT[(MT.arch == a) & (MT.opp == b)]
    return r.iloc[0] if len(r) else None


def best_worst(a, k=2):
    x = MT[(MT.arch == a) & (MT.opp.isin([o for o in MAIN_ALL if o != a]))].sort_values("adj")
    worst = [f'<span class=nw>{E(names[o])} <b>{pct(p)}</b></span>' for o, p in zip(x.opp.head(k), x.adj.head(k))]
    best = [f'<span class=nw>{E(names[o])} <b>{pct(p)}</b></span>' for o, p in zip(x.opp.tail(k + 1)[::-1], x.adj.tail(k + 1)[::-1]) if o != "other"][:k]
    return "<br>".join(best), "<br>".join(worst)


VE["label"] = VE.unit.map(unit_label)
VER = VE[(VE.entries_recent >= 4) & (VE.unit != "other")].copy()


def vm(u, o):
    r = VM[(VM.unit == u) & (VM.opp == o)]
    return r.iloc[0] if len(r) else None


# ----------------------------------------------------------------- index
def build_index():
    top3 = VER.sort_values("ev", ascending=False)
    picks_html = []
    # 1 highest EV version, 2 safest (highest lower bound with 60+ lists), 3 most played top-EV version
    best = top3.iloc[0]
    safe = top3[top3.entries >= 60].sort_values("ev_lo", ascending=False).iloc[0]
    popular = top3[top3.share_recent >= 0.08].sort_values("ev", ascending=False)
    popular = popular[~popular.unit.isin([best.unit, safe.unit])].iloc[0]
    for rank, r, note in [("Best pick", best, "Highest expected win % vs the current field. Few lists so far, so the range is wide."),
                          ("Safest pick", safe, "Most data behind a top result. Many players win with it."),
                          ("Most played", popular, "Largest share of the current field. Beats the safest pick.")]:
        share = dict(zip(VE.unit, VE.share_recent))
        x = VM[(VM.unit == r.unit) & (VM.opp != "other")].copy()
        x["fs"] = x.opp.map(share)
        x = x.sort_values("fs", ascending=False).head(6)
        beats = "".join(f'<li><span class="mu" style="{heat(p, n)}">{pct(p)}</span> vs {E(unit_label(o))} <span class=muted>({w}-{l})</span></li>'
                        for o, p, w, l, n in zip(x.opp, x.adj, x.W, x.L, x.n))
        loses = ""
        a = r.unit.split("||")[0]
        picks_html.append(f"""<article class="pick"><div class="rank">{rank}</div>
<h3><a href="decks/{slug(a)}.html">{E(names.get(a, a))}</a></h3><div class="ver">{E(vshort(a, r.variant) if r.variant else 'Standard list')}</div>
<div class="big">{pct(r.ev)}%<small>expected win · range {pct(r.ev_lo)} to {pct(r.ev_hi)}</small></div>
<p class="small muted">{note} {int(r.entries)} lists since 2025, {int(r.pilots)} players, {pct(r.share_recent,1)}% of the field since July.</p>
<div class="small muted" style="margin-top:10px">Win % vs the most played decks (record)</div><ul class="small mus">{beats}{loses}</ul></article>""")
    avoid = VER[(VER.ev < 0.48) & (VER.entries_recent >= 8)].sort_values("ev")
    avoid_html = ", ".join(f"{E(l)} ({pct(e)}%)" for l, e in zip(avoid.label, avoid.ev))

    # tiers
    rows = []
    for _, r in DT[(DT.arch != "other")].iterrows():
        if r.entries_2026 < 3:
            continue
        b, w = best_worst(r.arch)
        rows.append([
            (tier_html(r.tier), {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3, "Below field": 4, "Low data": 5}.get(r.tier, 6)),
            (f'<a href="decks/{slug(r.arch)}.html">{E(r["name"])}</a>', None, "white-space:nowrap"),
            (pct(r.share_recent, 1), r.share_recent),
            (f"<b>{pct(r.ev_recent,1)}</b> <span class='muted small'>{pct(r.ev_lo)}–{pct(r.ev_hi)}</span>", r.ev_recent),
            (f"{pct(r.winpct_2026, 1)} <span class='muted small'>{int(r.W26)}-{int(r.L26)}</span>", r.winpct_2026),
            (f"{int(r.topcuts_2026)} / {int(r.titles_2026)}", r.topcuts_2026),
            (f"{int(r.pilots_2026)} <span class='muted small' title='{E(str(r.top_pilot_2026))}'>top {pct(r.top_pilot_share_2026)}%</span>", r.pilots_2026),
            (f"<span class=small>{b}</span>", None), (f"<span class=small>{w}</span>", None)])
    tiers = table([("Tier", "n"), ("Deck", "t"), ("Field %", "n"), ("Expected win % (range)", "n"),
                   ("2026 win % (W-L)", "n"), ("2026 top cuts / titles", "n"), ("2026 players", "n"),
                   ("Best vs", "t"), ("Worst vs", "t")], rows)

    # versions
    vrows = []
    for _, r in VER.sort_values("ev", ascending=False).iterrows():
        a = r.unit.split("||")[0]
        sig = r.variant if isinstance(r.variant, str) and r.variant else ""
        vrows.append([(f'<a href="decks/{slug(a)}.html">{E(names.get(a, a))}</a>', None),
                      (E(vshort(a, sig)) + (f'<div class="small muted">{E(vdesc(a, sig))}</div>' if sig else ""), None),
                      (int(r.entries), r.entries), (pct(r.share_recent, 1), r.share_recent),
                      (f"<b>{pct(r.ev,1)}</b>", r.ev), (f"{pct(r.ev_lo)} to {pct(r.ev_hi)}", r.ev_lo),
                      (pct(r.p_best), r.p_best), (int(r.pilots), r.pilots)])
    versions = table([("Deck", "t"), ("Version", "t"), ("Lists since 2025", "n"), ("Field % since Jul", "n"),
                      ("Expected win %", "n"), ("90% range", "n"), ("Chance it is best %", "n"), ("Players", "n")], vrows)

    # matchup matrix (archetypes)
    def matrix(units, getter, label):
        head = "".join(f'<th scope="col"><div>{E(label(u))}</div></th>' for u in units)
        body = []
        for a in units:
            tds = []
            for b in units:
                if a == b:
                    tds.append('<td class="self" aria-label="mirror"></td>')
                    continue
                p, n, tip = getter(a, b)
                if p is None:
                    tds.append("<td></td>")
                    continue
                tds.append(f'<td style="{heat(p, n)}" title="{E(tip)}"><b>{pct(p)}</b><i>{n}</i></td>')
            body.append(f'<tr><th class="row" scope="row">{E(label(a))}</th>{"".join(tds)}</tr>')
        return f'<div class="scroll"><table class="matrix"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'

    def g_adj(a, b):
        r = mt(a, b)
        if r is None:
            return None, 0, ""
        return r.adj, int(r.n), f"{names[a]} vs {names[b]}: adjusted {pct(r.adj)}% (90% range {pct(r.adj_lo)} to {pct(r.adj_hi)}), record {int(r.W)}-{int(r.L)}-{int(r['T'])}"

    def g_raw(a, b):
        r = mt(a, b)
        if r is None or r.n == 0:
            return None, 0, ""
        return r.raw, int(r.n), f"{names[a]} vs {names[b]}: raw {pct(r.raw)}% from {int(r.W)}-{int(r.L)}-{int(r['T'])}"

    def g_raw26(a, b):
        r = mt(a, b)
        if r is None or r.n_2026 == 0:
            return None, 0, ""
        return r.raw_2026, int(r.n_2026), f"{names[a]} vs {names[b]} in 2026: raw {pct(r.raw_2026)}% over {int(r.n_2026)} matches"

    lab = lambda u: names.get(u, "Other / rogue")
    m_adj = matrix(MAIN_ALL, g_adj, lab)
    m_raw = matrix(MAIN_ALL, g_raw, lab)
    m_26 = matrix(MAIN_ALL, g_raw26, lab)
    vunits = VE[(VE.entries_recent >= 8) & (VE.unit != "other")].sort_values("share_recent", ascending=False).unit.tolist()[:16]

    def g_v(a, b):
        r = vm(a, b)
        if r is None:
            return None, 0, ""
        return r.adj, int(r.n), f"{unit_label(a)} vs {unit_label(b)}: adjusted {pct(r.adj)}% (90% range {pct(r.lo)} to {pct(r.hi)}), record {int(r.W)}-{int(r.L)}"

    m_ver = matrix(vunits, g_v, unit_label)

    # meta progression
    qn = P.groupby(P.date.dt.to_period("Q").astype(str)).size()
    qs = [q for q in SQ.index if qn.get(q, 0) >= 40]
    series = []
    for a in MAIN[:10]:
        series.append(dict(label=names[a], data=[round(float(SQ.loc[q, a]) * 100, 1) if a in SQ.columns else 0 for q in qs]))
    # Bombtar build share
    bvar = pd.read_csv(os.path.join(OUT, "variants_bombtar.csv"))
    bvar["q"] = pd.to_datetime(bvar.date).dt.to_period("Q").astype(str)
    allq = P[P.date >= "2025-01-01"].groupby(P.date.dt.to_period("Q").astype(str)).size()
    bq = bvar.groupby(["q", "variant"]).size().unstack(fill_value=0)
    bqs = [q for q in bq.index if allq.get(q, 0) >= 40]
    bseries = [dict(label=vshort("bombtar", v), data=[round(float(bq.loc[q, v]) / allq[q] * 100, 1) for q in bqs]) for v in bq.columns]
    eras = ["2022-23", "2024-25", "2026 H1", "2026 H2"]
    erows = []
    for a in MAIN:
        row = [(f'<a href="decks/{slug(a)}.html">{E(names[a])}</a>', None)]
        for e in eras:
            s = SE.loc[a, e] if a in SE.index else np.nan
            row.append((pct(s, 1), s))
        for e in eras:
            try:
                w, n = WE.loc[a, ("mean", e)], WE.loc[a, ("size", e)]
            except KeyError:
                w, n = np.nan, 0
            n = 0 if (isinstance(n, float) and math.isnan(n)) else int(n)
            row.append((f"{pct(w)} <span class=muted small>({n})</span>" if n >= 10 else '<span class=muted>–</span>', w if n >= 10 else None,
                        heat(w, n) if n >= 10 else ""))
        erows.append(row)
    era_tbl = table([("Deck", "t")] + [(f"Share {e} %", "n") for e in eras] + [(f"Win {e} %", "n") for e in eras], erows)

    # players
    prow = []
    for _, r in PT[(PT.events >= 5)].head(25).iterrows():
        prow.append([(E(str(r["name"])), None), (pct(1 / (1 + math.exp(-r.skill))), r.skill), (int(r.events), r.events),
                     (int(r.events_2026), r.events_2026), (int(r.topcuts), r.topcuts), (int(r.titles), r.titles),
                     (E(str(r.decks_2026)) if isinstance(r.decks_2026, str) else '<span class=muted>none in 2026</span>', None)])
    ptab = table([("Player", "t"), ("Win % vs average player", "n"), ("Events", "n"), ("2026 events", "n"), ("Top cuts", "n"),
                  ("Titles", "n"), ("Decks in 2026", "t")], prow)

    # bombtar skill gap line
    bt = DT.set_index("arch").loc["bombtar"]
    cv = json.load(open(os.path.join(OUT, "cv.json")))

    body = f"""
<section><h1>EX Format Meta Report</h1>
<p class="lede">Every completed online EX (Ruby &amp; Sapphire to Power Keepers) event on Limitless, {meta['date_min']} to {meta['date_max']}.</p>
<div class="stats"><div class="stat"><b>{meta['tournaments']}</b><span>events</span></div><div class="stat"><b>{meta['entries']:,}</b><span>decklists</span></div>
<div class="stat"><b>{meta['matches']:,}</b><span>matches</span></div><div class="stat"><b>{meta['players']}</b><span>players</span></div>
<div class="stat"><b>{meta['recent_tournaments']}</b><span>events since July 2026</span></div></div></section>

<section id="pick"><h2>What to play</h2>
<p class="sub">Expected win % vs the decks played since July 2026, at equal player skill.</p>
<div class="picks">{''.join(picks_html)}</div>
<h3>Meta loop</h3>
<div class="cycle"><span class="chip">Rayler</span><span class="arrow">beats</span><span class="chip">Gardevoir δ, Banette, Scizor, Arcanine ex, Flygon δ</span></div>
<div class="cycle"><span class="chip">Bombtar · Pidgeot build</span><span class="arrow">beats</span><span class="chip">Rayler</span></div>
<div class="cycle"><span class="chip">Dragtrode Sneasel · Oak / Voltorb LM build</span><span class="chip">Arcanine ex</span><span class="arrow">beat</span><span class="chip">Bombtar · Pidgeot build</span></div>
<div class="cycle"><span class="chip">Rayler</span><span class="arrow">beats</span><span class="chip">Arcanine ex</span></div>
<p><b>Avoid:</b> {avoid_html}.</p>
</section>

<section id="tiers"><h2>Tier list</h2>
<p class="sub">Whole archetypes. Field % = share of decklists since July 2026. Tier 1 = expected win % of 55 or more, with the 90% range above 50.</p>
{tiers}
<p class="small muted">Raw win % can mislead. Bombtar wins {pct(bt.winpct_2026)}% of 2026 matches, but its players are the strongest in the field
(average rating {bt.avg_pilot_skill:+.2f} vs {DT[DT.arch=='rayler'].avg_pilot_skill.iloc[0]:+.2f} for Rayler), and one player made {pct(bt.top_pilot_share_2026)}% of its 2026 entries.
At equal skill it expects {pct(bt.ev_recent)}%.</p></section>

<section id="versions"><h2>Deck versions</h2>
<p class="sub">Major decks split into the list builds players actually use. Fit on 2025 to 2026 results.</p>
{versions}</section>

<section id="matchups"><h2>Matchups</h2>
<p class="sub">Row deck's match win % vs the column deck. Small number = matches played. Faded cells have under 8 matches.</p>
<div class="seg" data-seg="mx"><button data-key="adj" aria-pressed="true">Skill-adjusted</button><button data-key="raw" aria-pressed="false">Raw, all years</button><button data-key="r26" aria-pressed="false">Raw, 2026</button><button data-key="ver" aria-pressed="false">Versions</button></div>
<div data-pane="mx" data-key="adj">{m_adj}</div><div data-pane="mx" data-key="raw" hidden>{m_raw}</div>
<div data-pane="mx" data-key="r26" hidden>{m_26}</div><div data-pane="mx" data-key="ver" hidden>{m_ver}</div>
</section>

<section id="meta"><h2>Meta over time</h2>
<p class="sub">Share of decklists by quarter. Quarters with under 40 decklists are left out.</p>
<div class="chart"><canvas id="shareChart" aria-label="Share by quarter"></canvas></div>
<h3>Bombtar builds, share of all decklists</h3>
<div class="chart" style="height:300px"><canvas id="bombChart" aria-label="Bombtar builds by quarter"></canvas></div>
<h3>Share and win % by era</h3>
<p class="sub">Win % excludes mirrors. Number in brackets = matches.</p>
{era_tbl}</section>

<section id="players"><h2>Strongest players</h2>
<p class="sub">Player rating from the same model, shown as win % vs an average player with an even matchup. Five or more events.</p>
{ptab}</section>

<section id="method"><h2>Method</h2>
<p><b>Data.</b> All {meta['tournaments']} completed online EX events with pairings on Limitless, read from the public API: standings, decklists and every round's result. Byes and no-shows are dropped. {meta['bo3']} matches were best of three and count as one match result.</p>
<p><b>Deck labels.</b> Limitless names most decks. {meta['relabelled']} lists it called "Other" were matched to the closest named deck by their Pokémon, or grouped into new decks marked with *. {meta['rogue']} one-off lists stay "Other / rogue".</p>
<p><b>Skill-adjusted matchups.</b> One logistic model explains every match with player rating, deck strength and a term for each deck pair. Ratings stop strong players from inflating their deck. Ridge penalties pull small samples toward 50%, with strengths chosen by 5-fold cross validation over events (log loss {round(meta['cv'],4)} vs 0.6931 for a coin flip). Older matches count less: weight halves every year. Ranges come from {meta['n_boot']} bootstrap refits that resample whole events.</p>
<p><b>Expected win %.</b> Each deck's adjusted matchups, weighted by how often each deck was played from July to December 2026 ({meta['recent_entries']} decklists).</p>
<p><b>Versions.</b> Within each major deck, 2025 to 2026 lists are clustered by which flex cards they run. Each build then enters the model as its own deck.</p>
<p><b>Card choices.</b> For each flex card or card count, deck pages compare match results against what the model expected from both players' ratings and the matchup. Many cards are tested, so effects are shrunk toward zero, and only "strong" or "moderate" evidence should change a list.</p>
<p><b>Limits.</b> The EX community is small. Some builds are mostly one or two players, shown as "Top player share". Results are best of one, so luck is large. Tables with under 10 matches are shown faded or not at all.</p>
<p class="small muted">Downloads: <a href="data/decks.csv">decks.csv</a> · <a href="data/matchups.csv">matchups.csv</a> · <a href="data/variant_ev.csv">variant_ev.csv</a> · <a href="data/variant_matchups.csv">variant_matchups.csv</a> · <a href="data/players.csv">players.csv</a></p>
</section>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.6/dist/chart.umd.min.js"></script>
<script>
var Q={json.dumps(qs)},S={json.dumps(series)},BQ={json.dumps(bqs)},BS={json.dumps(bseries)};
var PAL=['#b5541b','#128c7e','#3d5a98','#c0912f','#8a4f9e','#d64034','#5b8c3a','#2e8bb8','#9a6b4f','#6b7280'];
var charts=[];
function draw(){{charts.forEach(function(c){{c.destroy()}});charts=[];
 var cs=getComputedStyle(document.documentElement),ink=cs.getPropertyValue('--ink'),mut=cs.getPropertyValue('--muted'),line=cs.getPropertyValue('--line');
 Chart.defaults.font.family="'IBM Plex Sans', sans-serif";Chart.defaults.color=mut;
 function mk(id,labels,ser){{return new Chart(document.getElementById(id),{{type:'line',data:{{labels:labels,datasets:ser.map(function(s,i){{return{{label:s.label,data:s.data,borderColor:PAL[i%PAL.length],backgroundColor:PAL[i%PAL.length],borderWidth:2,pointRadius:2.5,tension:.25}}}})}},
  options:{{maintainAspectRatio:false,interaction:{{mode:'index',intersect:false}},plugins:{{legend:{{position:'bottom',labels:{{boxWidth:10,color:ink}}}},tooltip:{{callbacks:{{label:function(c){{return c.dataset.label+': '+c.parsed.y+'%'}}}}}}}},
  scales:{{y:{{title:{{display:true,text:'% of decklists'}},grid:{{color:line}},beginAtZero:true}},x:{{grid:{{display:false}}}}}}}}}})}}
 charts.push(mk('shareChart',Q,S));charts.push(mk('bombChart',BQ,BS));}}
draw();document.addEventListener('themechange',draw);
</script>"""
    return page("EX Format Meta Report", body, 0)


# ----------------------------------------------------------------- deck pages
def fmt_list(lst):
    sec = collections.defaultdict(list)
    for k, v in lst.items():
        s, n = k.split("|", 1)
        sec[s].append((v, n))
    out = []
    for s, title in (("pokemon", "Pokémon"), ("trainer", "Trainers"), ("energy", "Energy")):
        items = sorted(sec.get(s, []), key=lambda x: (-x[0], x[1]))
        tot = sum(v for v, _ in items)
        out.append(f'<div><h4>{title} ({tot})</h4>' + "".join(f'<div class="c"><b>{v}</b><span>{E(n)}</span></div>' for v, n in items) + "</div>")
    return '<div class="decklist">' + "".join(out) + "</div>"


def build_deck(a):
    r = DT.set_index("arch").loc[a]
    rep = R.get(a)
    # matchups
    x = MT[(MT.arch == a) & (MT.n > 0)].copy()
    x["fs"] = x.opp.map(recent_field).fillna(0)
    x = x.sort_values("adj")
    mrows = []
    for _, m in x.iterrows():
        mrows.append([(E(names.get(m.opp, m.opp)) if m.opp == "other" else f'<a href="{slug(m.opp)}.html">{E(names.get(m.opp, m.opp))}</a>', None),
                      (verdict(m.adj), m.adj), (f"<b>{pct(m.adj)}</b>", m.adj, heat(m.adj, m.n)),
                      (f"{pct(m.adj_lo)} to {pct(m.adj_hi)}", m.adj_lo), (f"{int(m.W)}-{int(m.L)}-{int(m['T'])}", m.n),
                      (pct(m.raw), m.raw), (int(m.n_2026), m.n_2026), (pct(m.raw_2026) if m.n_2026 else "–", m.raw_2026 if m.n_2026 else None),
                      (pct(m.fs, 1), m.fs)])
    hdr = [("Opponent", "t"), ("Verdict", "n"), ("Adjusted win %", "n"), ("90% range", "n"), ("Record W-L-T", "n"),
           ("Raw win %", "n"), ("2026 matches", "n"), ("2026 raw win %", "n"), ("Opp. field % since Jul", "n")]
    keep = ((x.n >= 8) | (x.fs >= 0.01)).values
    mtab = table(hdr, [r_ for r_, k_ in zip(mrows, keep) if k_])
    rest = [r_ for r_, k_ in zip(mrows, keep) if not k_]
    if rest:
        mtab += f"<details><summary>{len(rest)} rarely met decks</summary>{table(hdr, rest)}</details>"
    ver_html = card_html = usage_html = ref_html = ""
    if rep:
        V = pd.DataFrame(rep["variants"])
        opps = rep["top_opps"]
        if len(V):
            vrows = []
            for _, v in V.iterrows():
                cells = [(f"<b>{E(vshort(a, v.variant))}</b>" + (f'<div class="small muted">{E(vdesc(a, v.variant))}</div>' if v.variant != "Stock" else ""), None),
                         (int(v.lists), v.lists), (int(v.lists_2026), v.lists_2026), (int(v.pilots), v.pilots),
                         (f"{pct(v.top_pilot_share)}% <span class=muted>{E(str(v.top_pilot))}</span>", v.top_pilot_share),
                         (int(v.matches), v.matches), (pct(v.winpct, 1), v.winpct),
                         (f"{v.above_exp*100:+.1f}", v.above_exp, heat(0.5 + v.above_exp * 2.2, v.matches)),
                         (int(v.topcuts), v.topcuts), (int(v.titles), v.titles), (E(v.last_seen), None)]
                vrows.append(cells)
            vt = table([("Version", "t"), ("Lists", "n"), ("2026 lists", "n"), ("Players", "n"), ("Top player share", "n"),
                        ("Matches", "n"), ("Win %", "n"), ("Above expected, pts", "n"), ("Top cuts", "n"), ("Titles", "n"), ("Last seen", "t")], vrows)
            # version x opponent
            hdr = [("Version", "t")] + [(names.get(o, o), "n") for o in opps]
            vo = []
            for _, v in V.iterrows():
                row = [(E(vshort(a, v.variant)), None)]
                for o in opps:
                    t = v.get(f"vs:{o}")
                    if isinstance(t, (list, tuple)) and t[1]:
                        w, n = t[0], int(t[1])
                        row.append((f"{pct(w)} <span class='muted small'>({n})</span>", w, heat(w, n)))
                    else:
                        row.append(("–", None))
                vo.append(row)
            vot = table(hdr, vo)
            # version EV from version model
            evs = VE[VE.arch == a]
            evline = ""
            if len(evs) > 1:
                evline = "<p>" + " ".join(f"{E(vshort(a, u.variant))}: <b>{pct(u.ev,1)}%</b> expected (range {pct(u.ev_lo)} to {pct(u.ev_hi)})." for _, u in evs.iterrows() if isinstance(u.variant, str)) + "</p>"
            ver_html = f"""<h2>Versions</h2><p class="sub">Lists since 2025 clustered by flex cards. "Above expected" = match points per 100 matches above what player ratings and matchups predict.</p>
{evline}{vt}<h3>Version win % by opponent</h3><p class="sub">Raw match win %, matches in brackets.</p>{vot}"""
        C = pd.DataFrame(rep["cards"])
        if len(C):
            C = C.sort_values("shrunk", ascending=False)
            show = pd.concat([C[C.shrunk > 0].head(10), C[C.shrunk < 0].tail(8)])
            crow = []
            for _, c in show.iterrows():
                ev_ = c.evidence
                crow.append([(E(c.feature), None), (int(c.lists_with), c.lists_with), (int(c.matches_with), c.matches_with),
                             (int(c.matches_without), c.matches_without), (pct(c.win_with, 1), c.win_with), (pct(c.win_without, 1), c.win_without),
                             (f"{c.shrunk*100:+.1f}", c.shrunk, heat(0.5 + c.shrunk * 2.2, 30)), (f"{c.effect*100:+.1f} ± {c.se*100:.1f}", c.effect),
                             (f'<span class="tag {"good" if ev_ in ("strong","moderate") and c.shrunk>0 else "bad" if ev_ in ("strong","moderate") else "even"}">{E(ev_)}</span>', abs(c.t))])
            ctab = table([("Card choice", "t"), ("Lists", "n"), ("Matches with", "n"), ("Matches without", "n"), ("Win % with", "n"),
                          ("Win % without", "n"), ("Effect, shrunk pts", "n"), ("Raw effect ± se", "n"), ("Evidence", "n")], crow)
            # per-opponent notes
            notes = []
            for o in opps[:6]:
                if o == "other":
                    continue
                cand = []
                for _, c in C.iterrows():
                    t = c.get(f"vs:{o}")
                    if isinstance(t, (list, tuple)) and t[1] >= 10 and t[3] >= 10:
                        cand.append((t[4], c.feature, t))
                if not cand:
                    continue
                cand.sort()
                hi, lo = cand[-1], cand[0]
                line = f"<li><b>vs {E(names.get(o, o))}:</b> "
                if hi[0] > 0.12:
                    line += f"with {E(hi[1])} {pct(hi[2][0])}% ({hi[2][1]}) vs {pct(hi[2][2])}% without ({hi[2][3]})"
                if lo[0] < -0.12:
                    line += ("; " if hi[0] > 0.12 else "") + f"with {E(lo[1])} {pct(lo[2][0])}% ({lo[2][1]}) vs {pct(lo[2][2])}% without ({lo[2][3]})"
                if hi[0] > 0.12 or lo[0] < -0.12:
                    notes.append(line + "</li>")
            card_html = f"""<h2>Card choices</h2><p class="sub">Since 2025. Effect = match points per 100 matches above expected, with vs without the choice. "3+ X" means three or more copies.</p>
{ctab}""" + (f"""<h3>By matchup</h3><p class="sub">Largest gaps with 10+ matches on each side. Small samples: treat as leads to test.</p><ul>{''.join(notes)}</ul>""" if notes else "")
        U = pd.DataFrame(rep["usage"])
        U = U[U.play_rate >= 0.1]
        urows = [[(E(u.card), None), (E(u.section.title()), None), (pct(u.play_rate), u.play_rate), (f"{u.avg_when_played:.1f}", u.avg_when_played),
                  (int(u.mode_count), u.mode_count)] for _, u in U.iterrows()]
        usage_html = f"""<details><summary>Card usage in {rep['n_lists']} lists since 2025</summary>{table([("Card","t"),("Type","t"),("Play rate %","n"),("Average copies","n"),("Usual copies","n")], urows)}</details>"""
        if rep.get("ref_list"):
            m = rep["ref_meta"]
            link = f"https://play.limitlesstcg.com/tournament/{m['tid']}/player/{P[P.entry==rep['ref_entry']].player.iloc[0]}/decklist"
            cons = pd.DataFrame(rep["consensus"])
            cons = cons[cons.in_lists >= 0.25]
            crows = [[(E(c.card), None), (pct(c.in_lists), c.in_lists), (f"{c['median']:g}", c['median']), (int(c.ref_count), c.ref_count)] for _, c in cons.iterrows()]
            ref_html = f"""<h2>List to play</h2>
<p class="sub">The most typical list among {rep['n_strong']} winning 2026 lists ({'60%+ match wins' if rep['n_strong']>=3 else 'best records'}) of the {E(vshort(a, rep['rec_variant']))}.</p>
<p>{E(m['player'])}, {E(m['tname'])} ({E(m['date'])}): place {m['placing']} of {m['n_players']}, {E(m['record'])}. <a href="{E(link)}">Open on Limitless</a></p>
{fmt_list(rep['ref_list'])}
<details><summary>Counts across those winning lists</summary>{table([("Card","t"),("In lists %","n"),("Median copies","n"),("In this list","n")], crows)}</details>"""
    title = names[a]
    body = f"""<p class="small"><a href="index.html">All decks</a></p><h1>{E(title)}</h1>
<div class="kv"><div><b>{tier_html(r.tier)}</b><span>tier</span></div><div><b>{pct(r.ev_recent,1)}%</b><span>expected win</span></div>
<div><b>{pct(r.ev_lo)} to {pct(r.ev_hi)}</b><span>90% range</span></div><div><b>{pct(r.share_recent,1)}%</b><span>field since Jul</span></div>
<div><b>{int(r.W26)}-{int(r.L26)}</b><span>2026 record</span></div><div><b>{int(r.topcuts_2026)}</b><span>2026 top cuts</span></div>
<div><b>{int(r.titles_2026)}</b><span>2026 titles</span></div><div><b>{int(r.entries)}</b><span>lists, all years</span></div></div>
<h2>Matchups</h2><p class="sub">Sorted worst to best. Adjusted = at equal player skill. Favored = 55+, unfavored = 45 or less.</p>{mtab}
{ver_html}{card_html}{ref_html}{usage_html}"""
    return page(f"{title} | EX Meta", body, 1)


def build_deck_index():
    cards = []
    for _, r in DT[(DT.arch != "other") & (DT.entries >= 12)].sort_values("ev_recent", ascending=False).iterrows():
        cards.append(f'<a class="deckcard" href="{slug(r.arch)}.html"><b>{E(r["name"])}</b><span>{tier_html(r.tier)} &nbsp;{pct(r.ev_recent,1)}% expected · {pct(r.share_recent,1)}% of field</span><span>{int(r.entries)} lists · {int(r.titles)} titles</span></a>')
    return page("Decks | EX Meta", f'<h1>Decks</h1><p class="lede">Sorted by expected win % vs the field since July 2026.</p><div class="decks">{"".join(cards)}</div>', 1)


def main():
    if os.path.exists(SITE):
        shutil.rmtree(SITE)
    os.makedirs(os.path.join(SITE, "assets"))
    os.makedirs(os.path.join(SITE, "decks"))
    os.makedirs(os.path.join(SITE, "data"))
    open(os.path.join(SITE, "assets", "style.css"), "w").write(CSS)
    open(os.path.join(SITE, "assets", "app.js"), "w").write(JS)
    open(os.path.join(SITE, ".nojekyll"), "w").write("")
    open(os.path.join(SITE, "index.html"), "w").write(build_index())
    open(os.path.join(SITE, "decks", "index.html"), "w").write(build_deck_index())
    for a in DT[(DT.arch != "other") & (DT.entries >= 12)].arch:
        open(os.path.join(SITE, "decks", f"{slug(a)}.html"), "w").write(build_deck(a))
    for f in ("decks.csv", "matchups.csv", "variant_ev.csv", "variant_matchups.csv", "players.csv"):
        shutil.copy(os.path.join(OUT, f), os.path.join(SITE, "data", f))
    print("pages", len(glob.glob(os.path.join(SITE, "**", "*.html"), recursive=True)))


if __name__ == "__main__":
    main()
