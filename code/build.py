"""Build derived tables from data/contests/*.json.

Outputs (data/derived/):
  problems.csv      one row per (contest, problem): division, position, official rating,
                    contestants and solves by rating group, strong-player (2100+) solve rate
                    and median solve time (own round, or the parallel Div. 1 round matched by name)
  players.csv.gz    one row per contestant-round: true rating before the round, rounds played,
                    problems solved, out-of-order solves, rank percentile
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/build.py
"""
import json, pathlib, gzip, csv, collections, statistics
R = pathlib.Path(__file__).resolve().parent.parent
C = R / "data/contests"; O = R / "data/derived"; O.mkdir(parents=True, exist_ok=True)

def division(name):
    n = name
    if "Div. 1 + Div. 2" in n or "Div. 1+2" in n or any(k in n for k in ["Global Round", "Good Bye", "Hello 20", "think-cell", "Refact.ai", "Dytechlab"]):
        return "Div1+2"
    if "Div. 1" in n: return "Div1"
    if "Div. 4" in n: return "Div4"
    if "Div. 3" in n: return "Div3"
    if "Educational" in n: return "Edu"
    return "Div2"

# New accounts: displayed rating = true rating - offset; offset after k rated rounds (Codeforces, May 2020)
BONUS_CUM = [0, 500, 850, 1100, 1250, 1350, 1400]
def offset(k):  # k = rated rounds already played
    return 1400 - BONUS_CUM[k] if k < 6 else 0

GROUPS = [("lt1400", 0, 1400), ("r1400_1899", 1400, 1900), ("r1900_2099", 1900, 2100), ("ge2100", 2100, 99999)]
def mle_d(rs, ys):
    """Difficulty d at which strong players' expected solves equal observed solves,
    under P(solve) = 1/(1+10^((d-r)/400)); half a solve and half a miss added at the mean rating."""
    import math
    if not rs: return None
    m = sum(rs) / len(rs); tot = sum(ys) + 0.5
    lo, hi = -500.0, 5000.0
    for _ in range(40):
        d = (lo + hi) / 2
        e = sum(1 / (1 + 10 ** ((d - r) / 400)) for r in rs) + 1 / (1 + 10 ** ((d - m) / 400)) * 1.0
        # expected solves (with the pseudo pair counting as one trial) minus observed
        if e > tot: lo = d
        else: hi = d
    return round((lo + hi) / 2, 1)

def group(r):
    for g, lo, hi in GROUPS:
        if lo <= r < hi: return g

ps = json.load(open(R / "data/raw/problemset.json"))["problems"]
pname = {(p["contestId"], p["index"]): p["name"] for p in ps}

START = {c["id"]: c["startTimeSeconds"] for c in json.load(open(R / "data/contest_list.json"))}
files = sorted(C.glob("*.json"), key=lambda f: (START.get(int(f.stem), 0), int(f.stem)))
print(len(files), "contests")
pf = gzip.open(O / "players.csv.gz", "wt", newline=""); pw = csv.writer(pf)
pw.writerow(["cid", "start", "div", "hid", "old", "new", "true_old", "k", "nsol", "ooo_pos", "pct", "solved", "times"])
n_players = 0

# Strong-player stats from Div. 1 and combined rounds, keyed by (start time, problem name)
strong_by_name = {}
seen = {}  # handle -> rated rounds played since first observed debut (None if debut unseen)
hid = {}
prob_rows, player_rows = [], []
for fpath in files:
    c = json.load(open(fpath))
    div = division(c["name"]); cid = c["id"]; probs = c["problems"]; npb = len(probs)
    rows = c["rows"]
    # true rating and experience
    info = []
    for h, old, new, rank, solved, tt in rows:
        if h not in seen: seen[h] = 0 if old == 0 else None
        k = seen[h]
        true = old + (offset(k) if k is not None else 0)
        info.append((h, old, new, rank, solved, tt, k, true))
    for x in info:
        if seen[x[0]] is not None: seen[x[0]] += 1
    # per-problem stats by group
    n_g = collections.Counter(); s_g = collections.defaultdict(lambda: [0] * npb)
    times = collections.defaultdict(lambda: [[] for _ in range(npb)])
    for h, old, new, rank, solved, tt, k, true in info:
        gs = [group(true)] + (["new"] if (k is not None and k < 6) else []) + (["debut"] if k == 0 else [])
        for g in gs: n_g[g] += 1
        for j in range(min(npb, len(solved))):
            if solved[j] == "1":
                for g in gs:
                    s_g[g][j] += 1
                    if tt[j] is not None: times[g][j].append(tt[j])
    strong = [(true, solved) for h, old, new, rank, solved, tt, k, true in info if true >= 2100 and (k is None or k >= 6)]
    for j, p in enumerate(probs):
        nm = pname.get((cid, p["index"]))
        rec = dict(cid=cid, start=c["start"], div=div, name_c=c["name"], idx=p["index"], pos=j, npb=npb,
                   rating=p.get("rating"), pname=nm)
        for g in ["lt1400", "r1400_1899", "r1900_2099", "ge2100", "new", "debut"]:
            rec["n_" + g] = n_g[g]; rec["s_" + g] = s_g[g][j]
            t = times[g][j]; rec["t_" + g] = statistics.median(t) if t else None
        prob_rows.append(rec)
        rec["tags"] = "|".join(sorted(p.get("tags", [])))
        rec["d_strong"] = mle_d([t for t, sv in strong], [1 if j < len(sv) and sv[j] == "1" else 0 for t, sv in strong]) if len(strong) >= 30 else None
        if div == "Div1" and n_g["ge2100"] >= 30:
            strong_by_name.setdefault(c["start"] // 3600, []).append((rec["tags"], p.get("rating"), n_g["ge2100"], s_g["ge2100"][j], rec["t_ge2100"], rec["d_strong"]))
    # rank percentile within the round (0 = best)
    N = len(info)
    for h, old, new, rank, solved, tt, k, true in info:
        if h not in hid: hid[h] = len(hid)
        sv = [solved[j] == "1" for j in range(min(npb, len(solved)))]
        nsol = sum(sv)
        # out of order by position: solved j while some earlier position i<j unsolved
        ooo = int(any(sv[j] and not all(sv[:j]) for j in range(len(sv))))
        ft = min([t for t, s in zip(tt, sv) if s and t is not None], default=None)
        n_players += 1
        pw.writerow((cid, c["start"], div, hid[h], old, new, true, -1 if k is None else k, nsol, ooo,
                            round((rank - 1) / max(N - 1, 1), 4), solved[:npb], ",".join("" if t is None else str(t) for t in tt[:npb])))

# attach strong-player yardstick: own round if >=30 strong contestants, else parallel Div. 1 round.
# In parallel rounds the last m Div. 2 problems are the first m Div. 1 problems. Problem names are
# often missing from problemset.problems, so the block is found by matching official ratings
# (a shared problem gets one rating) and requiring overlapping tags for every pair.
by_c = collections.defaultdict(list)
for r in prob_rows: by_c[r["cid"]].append(r)
for cid, rs in by_c.items():
    if rs[0]["div"] != "Div2": continue
    hr = rs[0]["start"] // 3600
    d1 = next((strong_by_name[h] for h in (hr, hr - 1, hr + 1) if h in strong_by_name), None)
    if not d1: continue
    for m in range(min(len(rs), len(d1)), 1, -1):
        tail, head = rs[-m:], d1[:m]
        both = [(r, v) for r, v in zip(tail, head) if r["rating"] is not None and v[1] is not None]
        if len(both) < m - 1: continue
        if all(r["rating"] == v[1] for r, v in both) and all(set(r["tags"].split("|")) & set(v[0].split("|")) for r, v in zip(tail, head)):
            for r, v in zip(tail, head): r["m_div1"] = v
            break
for r in prob_rows:
    r["y_src"] = None; r["y_n"] = None; r["y_s"] = None; r["y_t"] = None; r["y_d"] = None
    if r["n_ge2100"] >= 30:
        r["y_src"], r["y_n"], r["y_s"], r["y_t"], r["y_d"] = "own", r["n_ge2100"], r["s_ge2100"], r["t_ge2100"], r["d_strong"]
    elif r.get("m_div1"):
        v = r["m_div1"]; r["y_src"] = "div1"; r["y_n"], r["y_s"], r["y_t"], r["y_d"] = v[2], v[3], v[4], v[5]
    r.pop("m_div1", None)

keys = list(prob_rows[0].keys())
with open(O / "problems.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(prob_rows)
pf.close()
print("problems", len(prob_rows), "with yardstick", sum(r["y_src"] is not None for r in prob_rows), "players", n_players)
