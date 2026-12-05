"""Design A (docs/causal_design.md): do low-rated players gain more on problems models solve well
than on problems of the same difficulty that models solve badly?
Reads data/derived/cells_scored.csv and problems_y.csv (tags). Writes output/tags_results.csv, output/tags_event.csv.
Run: PYTHONPATH=~/economics/pilots/.pylib:code python3 code/causal_tags.py"""
import numpy as np, pandas as pd
from common import D, OUT, POST_START, frontier, ts

STRONG = {"data structures", "trees", "graphs", "dfs and similar", "shortest paths", "dsu", "implementation",
          "two pointers", "number theory", "combinatorics", "math", "dp", "strings", "bitmasks"}
WEAK = {"games", "greedy", "constructive algorithms", "interactive"}

def fit(tags, weak=WEAK):
    t = set(str(tags).split("|")) if isinstance(tags, str) else set()
    s, w = len(t & STRONG), len(t & weak)
    return (s - w) / (s + w) if s + w else np.nan

p = pd.read_csv(D / "problems_y.csv")[["cid", "pos", "tags"]]
p["fit"] = p.tags.map(fit)
p["fit_nogreedy"] = p.tags.map(lambda x: fit(x, WEAK - {"greedy"}))
p["interactive"] = p.tags.fillna("").str.contains("interactive").astype(float)
c = pd.read_csv(D / "cells_scored.csv").merge(p, on=["cid", "pos"], how="left")
c["friendly"] = (c.fit > 0).astype(float)
c["friendly_ng"] = (c.fit_nogreedy > 0).astype(float)
c["post"] = (c.start >= POST_START).astype(float)
c["rate_fast"] = c.fast / c.n
c["hy"] = pd.to_datetime(c.start, unit="s").dt.year.astype(str) + "H" + np.where(pd.to_datetime(c.start, unit="s").dt.month <= 6, "1", "2")
F, _, _ = frontier("any")
c["inside"] = (c.d <= F(c.start)).astype(float)
c = c[(c.gap < 0)].copy()          # problems harder than the player

def demean(df, cols, fes, w, tol=1e-9, it=1000):
    Z = df[cols].to_numpy(float).copy(); codes = [pd.factorize(df[f])[0] for f in fes]
    for _ in range(it):
        old = Z.copy()
        for g in codes:
            sw = np.bincount(g, weights=w)
            for j in range(Z.shape[1]):
                Z[:, j] -= (np.bincount(g, weights=w * Z[:, j]) / sw)[g]
        if np.max(np.abs(Z - old)) < tol: break
    return Z
def wcl(y, X, w, groups):
    sw = np.sqrt(w); Xw = X * sw[:, None]; yw = y * sw
    XtXi = np.linalg.pinv(Xw.T @ Xw); b = XtXi @ Xw.T @ yw; e = yw - Xw @ b
    g = pd.factorize(np.asarray(groups))[0]; G = g.max() + 1
    S = np.zeros((G, X.shape[1])); np.add.at(S, g, Xw * e[:, None])
    V = XtXi @ (S.T @ S) @ XtXi * G / (G - 1)
    return b, np.sqrt(np.diag(V)), G

def est(df, treat="friendly", time="post", y="ex", label=""):
    df = df[df[treat].notna()].copy()
    df["x"] = df[treat] * df[time]
    df["dbin"] = (df.d // 100).astype(int)
    df["fe1"] = df.rbin.astype(str) + "_" + df.dbin.astype(str)
    df["fe2"] = df.rbin.astype(str) + "_" + df.m.astype(str)
    df["fe3"] = df.rbin.astype(str) + "_" + df[treat].round(2).astype(str)
    fes = ["fe1", "fe2", "fe3"]
    regs = ["x"]
    if time == "inside":                       # triple difference: also absorb Inside on its own
        regs = ["x", time]
    w = df.n.to_numpy(float)
    Z = demean(df, [y] + regs, fes, w)
    b, se, G = wcl(Z[:, 0], Z[:, 1:], w, df.cid)
    return dict(label=label, treat=treat, time=time, y=y, beta=b[0], se=se[0], clusters=G, cells=len(df),
                contestants=int(w.sum()), share_treated=float(np.average(df[treat] > 0, weights=w)),
                mean_y_pre=float(np.average(df[y][df.start < POST_START], weights=w[df.start < POST_START])))

G = {"lt2100": ["lt1400", "1400_1899", "1900_2099"], "lt1400": ["lt1400"], "1400_1899": ["1400_1899"],
     "1900_2099": ["1900_2099"], "new": ["new"], "ge2100_placebo": ["ge2100"]}
res = []
for lab, gs in G.items():
    sub = c[c.grp.isin(gs)]
    res.append(est(sub, "friendly", "post", "ex", lab))
    res.append(est(sub, "friendly", "post", "rate_fast", lab))
sub = c[c.grp.isin(G["lt2100"])]
res.append(est(sub, "fit", "post", "ex", "lt2100_continuous_fit"))
res.append(est(sub, "friendly_ng", "post", "ex", "lt2100_no_greedy"))
res.append(est(sub.assign(noint=1 - sub.interactive), "noint", "post", "ex", "lt2100_non_interactive_vs_interactive"))
res.append(est(sub, "friendly", "inside", "ex", "lt2100_triple_frontier"))
# placebo in time: pretend the break is 20 Jan 2023, using rounds before Sep 2024 only
pre = sub[sub.start < ts("2024-09-12")].assign(fake=lambda z: (z.start >= ts("2023-01-20")).astype(float))
res.append(est(pre, "friendly", "fake", "ex", "lt2100_placebo_2023"))
R = pd.DataFrame(res); R.to_csv(OUT / "tags_results.csv", index=False)
print(R.round(4).to_string())

# event study: Friendly x half-year, base 2024H1, players under 2100
sub = sub.copy(); hys = sorted(sub.hy.unique()); base = "2024H1"
for h in hys:
    if h != base: sub[f"e_{h}"] = sub.friendly * (sub.hy == h)
cols = [f"e_{h}" for h in hys if h != base]
sub["dbin"] = (sub.d // 100).astype(int)
sub["fe1"] = sub.rbin.astype(str) + "_" + sub.dbin.astype(str); sub["fe2"] = sub.rbin.astype(str) + "_" + sub.m.astype(str)
sub["fe3"] = sub.rbin.astype(str) + "_" + sub.friendly.astype(str)
w = sub.n.to_numpy(float)
Z = demean(sub, ["ex"] + cols, ["fe1", "fe2", "fe3"], w)
b, se, Gc = wcl(Z[:, 0], Z[:, 1:], w, sub.cid)
ev = pd.DataFrame({"hy": [h for h in hys if h != base], "beta": b, "se": se})
ev = pd.concat([ev, pd.DataFrame({"hy": [base], "beta": [0.0], "se": [0.0]})]).sort_values("hy")
ev.to_csv(OUT / "tags_event.csv", index=False); print(ev.round(4).to_string())
# raw means for a figure: excess solves by half-year and type, players under 2100
raw = sub.groupby(["hy", "friendly"]).apply(lambda z: pd.Series({"ex": np.average(z.ex, weights=z.n), "n": z.n.sum()})).reset_index()
raw.to_csv(OUT / "tags_raw.csv", index=False)
