"""Design B (docs/causal_design.md): do low-rated players' above-level solves leave the minutes
when a chat model is down during a live round?
Reads data/external/ai_incidents.csv (provider status pages, copied from the AI outages project),
data/contest_list.json, data/derived/players.csv.gz, data/derived/problems.csv.
Writes output/outage_events.csv, output/outage_results.csv, output/outage_by_event.csv.
Run: PYTHONPATH=~/economics/pilots/.pylib:code python3 code/causal_outage.py"""
import json, numpy as np, pandas as pd
from common import R, D, OUT, ts

# 1. events by the written rule
inc = pd.read_csv(R / "data/external/ai_incidents.csv")
E0 = pd.Timestamp("1970-01-01", tz="UTC")
inc["s"] = (pd.to_datetime(inc.start, utc=True) - E0) // pd.Timedelta(seconds=1)
inc["e"] = (pd.to_datetime(inc.end, utc=True) - E0) // pd.Timedelta(seconds=1)
txt = inc.title.fillna("") + " " + inc.components.fillna("")
chat = (txt.str.contains(r"ChatGPT|claude\.ai|Claude\.ai|DeepSeek|网页|APP", case=False)
        & ~inc.title.fillna("").str.contains(r"image|sign up|Apple|Microsoft|Desktop|Apps|verification|Codex|Sora|voice|login", case=False))
bad = inc.title.fillna("").str.contains(r"error|unavailable|down|degrad|stall|outage|不可用|异常|fail", case=False)
inc["qual"] = (inc.provider.isin(["openai", "anthropic", "deepseek"]) & inc.impact.isin(["major", "critical"])
               & chat & bad & (inc.e > inc.s) & ((inc.e - inc.s) <= 6 * 3600))
inc["any_big"] = inc.provider.isin(["openai", "anthropic", "deepseek"]) & inc.impact.isin(["major", "critical"])

L = pd.DataFrame(json.load(open(R / "data/contest_list.json"))).rename(columns={"startTimeSeconds": "t0", "durationSeconds": "dur"})
L["t1"] = L.t0 + L.dur
def dtype(n):
    for k, v in [("Div. 1 + Div. 2", "Comb"), ("Div. 1", "Div1"), ("Div. 2", "Div2"), ("Div. 3", "Div3"), ("Div. 4", "Div4"), ("Educational", "Edu")]:
        if k in n: return v
    return "Comb"
L["dtyp"] = L.name.map(dtype)
ev = []
for _, c in L.iterrows():
    for _, i in inc[inc.qual & (inc.s < c.t1) & (inc.e > c.t0)].iterrows():
        a, b = max(i.s, c.t0) - c.t0, min(i.e, c.t1) - c.t0
        if b - a >= 900 and c.dur - (b - a) >= 900:
            ev.append(dict(cid=c.id, name=c["name"], date=pd.to_datetime(c.t0, unit="s").date(), dtyp=c.dtyp, t0=c.t0, dur=c.dur,
                           w0=a, w1=b, provider=i.provider, impact=i.impact, title=i.title))
ev = pd.DataFrame(ev).sort_values(["cid", "w0"]).drop_duplicates("cid")   # one window per round (the first)
ev["period"] = np.where(ev.t0 >= ts("2025-01-20"), "ai", np.where((ev.t0 >= ts("2023-01-01")) & (ev.t0 < ts("2024-09-12")), "placebo", "other"))
ev = ev[ev.period != "other"]
ev.to_csv(OUT / "outage_events.csv", index=False)
print(ev[["cid", "name", "date", "provider", "impact", "w0", "w1", "dur", "period", "title"]].to_string())

# rounds touched by any big incident at all are not controls
touched = set()
for _, c in L.iterrows():
    if (inc.any_big & (inc.s < c.t1) & (inc.e > c.t0)).any(): touched.add(c.id)

# 2. solves
pr = pd.read_csv(D / "problems.csv", usecols=["cid", "pos", "rating"])
prk = {(a, b): r for a, b, r in zip(pr.cid, pr.pos, pr.rating)}
stacks = []
for _, e in ev.iterrows():
    ctr = L[(L.dtyp == e.dtyp) & (abs(L.t0 - e.t0) <= 180 * 86400) & (L.id != e.cid) & ~L.id.isin(touched) & (L.dur >= e.w1)]
    stacks.append(pd.DataFrame({"cid": [e.cid] + ctr.id.tolist(), "event": [1] + [0] * len(ctr), "stk": e.cid,
                                "w0": e.w0, "w1": e.w1, "period": e.period}))
S = pd.concat(stacks)
need = set(S.cid)
rows = []
for ch in pd.read_csv(D / "players.csv.gz", usecols=["cid", "true_old", "old", "solved", "times"], chunksize=500_000):
    ch = ch[ch.cid.isin(need)]
    for cid, old, sol, tt in zip(ch.cid, ch.true_old.fillna(ch.old), ch.solved, ch.times):
        if not isinstance(tt, str): continue
        ts_ = tt.split(",")
        for k, ch_ in enumerate(str(sol)):
            if ch_ == "1" and k < len(ts_) and ts_[k] not in ("", "None", "nan"):
                rows.append((cid, k, float(old), float(ts_[k])))
X = pd.DataFrame(rows, columns=["cid", "pos", "old", "t"])
X["prat"] = [prk.get((a, b), np.nan) for a, b in zip(X.cid, X.pos)]
X = X[X.prat.notna() & (X.old > 0)]
X["low"] = ((X.old < 1900) & (X.prat >= X.old + 200)).astype(float)
X = X.merge(S, on="cid")                       # a control round can sit in several stacks
X["inw"] = ((X.t >= X.w0) & (X.t < X.w1)).astype(float)
print("solves", len(X), "low", int(X.low.sum()))

def demean(df, cols, fes, tol=1e-10, it=2000):
    Z = df[cols].to_numpy(float).copy(); codes = [pd.factorize(df[f])[0] for f in fes]
    for _ in range(it):
        old = Z.copy()
        for g in codes:
            cnt = np.bincount(g)
            for j in range(Z.shape[1]): Z[:, j] -= (np.bincount(g, weights=Z[:, j]) / cnt)[g]
        if np.max(np.abs(Z - old)) < tol: break
    return Z
def cl(y, x, groups):
    x = x.reshape(-1, 1); b = (x[:, 0] @ y) / (x[:, 0] @ x[:, 0]); e = y - x[:, 0] * b
    g = pd.factorize(np.asarray(groups))[0]; G = g.max() + 1
    s = np.bincount(g, weights=x[:, 0] * e); v = (s @ s) / (x[:, 0] @ x[:, 0]) ** 2 * G / (G - 1)
    return b, np.sqrt(v), G
def run(df, label):
    df = df.copy(); df["x"] = df.low * df.event
    df["fr"] = df.stk.astype(str) + "_" + df.cid.astype(str)
    df["fl"] = df.stk.astype(str) + "_" + df.low.astype(str)
    df["fp"] = df.stk.astype(str) + "_" + df.pos.astype(str)
    Z = demean(df, ["inw", "x"], ["fr", "fl", "fp"])
    b, se, G = cl(Z[:, 0], Z[:, 1], df.cid)
    base = df[(df.low == 1) & (df.event == 0)].inw.mean()
    return dict(label=label, beta=b, se=se, rounds=G, events=int(df[df.event == 1].stk.nunique()), solves=len(df),
                low_solves_event=int(df[(df.event == 1)].low.sum()), share_in_window_low_controls=base)
res = [run(X[X.period == "ai"], "ai_period"), run(X[X.period == "placebo"], "placebo_2023_2024")]
# ratio version: low-rated above-level solves in the window per low-rated above-level solve overall, event vs control
by = []
for st, g in X.groupby("stk"):
    lo = g[g.low == 1]
    a = lo[lo.event == 1].inw.mean(); b = lo[lo.event == 0].inw.mean()
    o = g[g.low == 0]; c_ = o[o.event == 1].inw.mean(); d = o[o.event == 0].inw.mean()
    by.append(dict(stk=st, period=g.period.iloc[0], low_event=a, low_ctrl=b, other_event=c_, other_ctrl=d,
                   did=(a - b) - (c_ - d), n_low_event=len(lo[lo.event == 1]), n_ctrl_rounds=g[g.event == 0].cid.nunique()))
B = pd.DataFrame(by).merge(ev[["cid", "name", "provider", "w0", "w1"]], left_on="stk", right_on="cid")
B.to_csv(OUT / "outage_by_event.csv", index=False)
print(B.round(3).to_string())
# leave-one-event-out for the main estimate
for st in X[X.period == "ai"].stk.unique():
    r = run(X[(X.period == "ai") & (X.stk != st)], f"ai_drop_{st}"); res.append(r)
prod = ev[ev.title.str.contains(r"ChatGPT|claude\.ai|Claude\.ai|DeepSeek", case=True)].cid
res.append(run(X[(X.period == "ai") & X.stk.isin(prod)], "ai_title_names_chat_product"))
res.append(run(X[(X.period == "placebo") & X.stk.isin(prod)], "placebo_title_names_chat_product"))
R_ = pd.DataFrame(res); R_.to_csv(OUT / "outage_results.csv", index=False); print(R_.round(4).to_string())
