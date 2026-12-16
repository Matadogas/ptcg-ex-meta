"""Download every completed EX-format (RS-PK) PTCG tournament from the Limitless API.

Caches raw JSON under data/raw/<id>/{details,standings,pairings}.json so reruns only
fetch new tournaments.
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = "https://play.limitlesstcg.com/api"
ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "data", "raw")
UA = {"User-Agent": "ptcg-ex-meta personal analysis (python urllib)"}


def get(url, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            wait = 30 * (i + 1) if e.code == 429 else 2 ** i
            ra = e.headers.get("Retry-After") if e.headers else None
            if ra and ra.isdigit():
                wait = max(wait, int(ra))
            print(f"retry {i+1} {url}: {e} (sleep {wait}s)", file=sys.stderr)
            time.sleep(wait)
        except Exception as e:  # noqa: BLE001
            wait = 2 ** i
            print(f"retry {i+1} {url}: {e} (sleep {wait}s)", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"failed {url}")


def list_tournaments():
    out, page = [], 1
    while True:
        batch = get(f"{BASE}/tournaments?game=PTCG&format=EX&limit=100&page={page}")
        if not batch:
            break
        out.extend(batch)
        print(f"page {page}: {len(batch)} (total {len(out)})")
        if len(batch) < 100:
            break
        page += 1
        time.sleep(0.3)
    return out


def fetch_one(t):
    d = os.path.join(RAW, t["id"])
    os.makedirs(d, exist_ok=True)
    for ep in ("details", "standings", "pairings"):
        p = os.path.join(d, f"{ep}.json")
        if os.path.exists(p) and os.path.getsize(p) > 2:
            if ep == "details":
                det = json.load(open(p))
            continue
        data = get(f"{BASE}/tournaments/{t['id']}/{ep}")
        with open(p, "w") as f:
            json.dump(data, f)
        if ep == "details":
            det = data
        time.sleep(1.1)
        # only online events (matches the user's type=online filter)
        if ep == "details" and not det.get("isOnline"):
            break
    return t["id"]


def main():
    os.makedirs(RAW, exist_ok=True)
    ts = list_tournaments()
    with open(os.path.join(ROOT, "data", "tournaments.json"), "w") as f:
        json.dump(ts, f)
    # skip empty / future events
    ts = [t for t in ts if (t.get("players") or 0) >= 4]
    print(f"{len(ts)} tournaments with >=4 players")
    done = 0
    for t in ts:
        fetch_one(t)
        done += 1
        if done % 20 == 0:
            print(f"fetched {done}/{len(ts)}", flush=True)
    print("done", done)


if __name__ == "__main__":
    main()
