"""Main estimates: expected-solve curve, excess solves, frontier design, event study, placebos.
Reads data/derived/cells.csv; writes output/*.csv.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/analyze.py
"""
import numpy as np, pandas as pd, statsmodels.api as sm
from common import D, OUT, CAL_END, PRE_END, POST_START, frontier, ts

c = pd.read_csv(D / "cells.csv")
c = c[c.d.notna() & ~c.d_floor].copy()          # problems whose difficulty the yardstick can place
c["r"] = c.rbin + 50
c["gap"] = c.r - c.d
c["m"] = pd.to_datetime(c.start, unit="s").dt.to_period("M")
c["q"] = pd.to_datetime(c.start, unit="s").dt.to_period("Q")
c["grp"] = pd.cut(c.r, [-1, 1400, 1900, 2100, 9999], labels=["lt1400", "1400_1899", "1900_2099", "ge2100"], right=False).astype(str)
c.loc[c.new == 1, "grp"] = "new"

# 1. Expected-solve curve, 2021-2023, established players.
#    logit P = f(gap, rating): quadratic in gap/400, linear and quadratic in rating, and their interaction.
def feats(gap, r):
    g = np.asarray(gap) / 400; q = (np.asarray(r) - 1500) / 400
    return np.column_stack([np.ones(len(g)), g, g ** 2, q, q * g, q ** 2])
cal = c[(c.start < CAL_END) & (c.new == 0)]
glm = sm.GLM(np.column_stack([cal.s, cal.n - cal.s]), feats(cal.gap, cal.r), family=sm.families.Binomial()).fit()
coef = glm.params
def P0(gap, r): return 1 / (1 + np.exp(-(feats(gap, r) @ coef)))
c["E"] = c.n * P0(c.gap, c.r)
c["ex"] = (c.s - c.E) / c.n
c["rate"] = c.s / c.n
pd.Series(coef, index=["const", "g", "g2", "q", "qg", "q2"]).to_csv(OUT / "expected_curve.csv")
# new accounts get their own curve (their displayed-to-true correction is approximate)
caln = c[(c.start < CAL_END) & (c.new == 1)]
glmn = sm.GLM(np.column_stack([caln.s, caln.n - caln.s]), feats(caln.gap, caln.r), family=sm.families.Binomial()).fit()
m = c.new == 1
c.loc[m, "E"] = c.loc[m, "n"] * (1 / (1 + np.exp(-(feats(c.loc[m, "gap"], c.loc[m, "r"]) @ glmn.params))))
c.loc[m, "ex"] = (c.loc[m, "s"] - c.loc[m, "E"]) / c.loc[m, "n"]
pd.Series(glmn.params, index=["const", "g", "g2", "q", "qg", "q2"]).to_csv(OUT / "expected_curve_new.csv")

# 2. Descriptive: solve rate and excess by group, quarter and difficulty band
c["band"] = pd.cut(c.d, [0, 1900, 2300, 2700, 5000], labels=["<1900", "1900-2299", "2300-2699", "2700+"], right=False).astype(str)
desc = c.groupby(["grp", "band", "q"]).agg(n=("n", "sum"), s=("s", "sum"), E=("E", "sum"), fast=("fast", "sum")).reset_index()
desc["rate"] = desc.s / desc.n; desc["excess"] = (desc.s - desc.E) / desc.n
desc.to_csv(OUT / "solve_by_band_quarter.csv", index=False)

# 3. Frontier design with two-way fixed effects, by alternating weighted demeaning
def demean(df, cols, fes, w, tol=1e-8, it=500):
    Z = df[cols].to_numpy(float).copy()
    codes = [pd.factorize(df[f])[0] for f in fes]
    for _ in range(it):
        old = Z.copy()
        for g in codes:
            sw = np.bincount(g, weights=w)
            for j in range(Z.shape[1]):
                mu = np.bincount(g, weights=w * Z[:, j]) / sw
                Z[:, j] -= mu[g]
        if np.max(np.abs(Z - old)) < tol: break
    return Z
def wcl(y, X, w, groups):
    sw = np.sqrt(w); Xw = X * sw[:, None]; yw = y * sw
    XtXi = np.linalg.pinv(Xw.T @ Xw); bb = XtXi @ Xw.T @ yw; e = yw - Xw @ bb
    g = pd.factorize(np.asarray(groups))[0]; G = g.max() + 1
    sums = np.zeros((G, X.shape[1])); np.add.at(sums, g, Xw * e[:, None])
    V = XtXi @ (sums.T @ sums) @ XtXi * G / (G - 1)
    return bb, np.sqrt(np.diag(V)), G

def frontier_reg(df, which="any", shift=0, outcome="ex", hard_only=True, label=""):
    F, T, _ = frontier(which, shift)
    df = df.copy()
    df["inside"] = (df.d <= F(df.start)).astype(float)
    if hard_only:   # problems harder than the player: where model help can add solves
        df = df[df.gap < 0]
    df["dbin"] = (df.d // 100).astype(int)
    df["fe1"] = df.rbin.astype(str) + "_" + df.dbin.astype(str)
    df["fe2"] = df.rbin.astype(str) + "_" + df.m.astype(str)
    w = df.n.to_numpy(float)
    Z = demean(df, [outcome, "inside"], ["fe1", "fe2"], w)
    bb, se, G = wcl(Z[:, 0], Z[:, [1]], w, df.cid)
    return dict(label=label, which=which, shift=shift, outcome=outcome, beta=bb[0], se=se[0], clusters=G,
                cells=len(df), contestants=int(w.sum()), share_inside=float(np.average(df.inside, weights=w)),
                mean_y=float(np.average(df[outcome], weights=w)))

res = []
for grp in ["lt1400", "1400_1899", "1900_2099", "ge2100", "new"]:
    sub = c[c.grp == grp]
    for which in ["any", "free"]:
        res.append(frontier_reg(sub, which, 0, "ex", True, grp))
    res.append(frontier_reg(sub, "any", -300, "ex", True, grp))
    res.append(frontier_reg(sub, "any", -500, "ex", True, grp))
# pooled across groups below 2100 (established)
est = c[c.grp.isin(["lt1400", "1400_1899", "1900_2099"])]
for which in ["any", "free"]:
    res.append(frontier_reg(est, which, 0, "ex", True, "established_lt2100"))
est = est.assign(rate=est.s / est.n)
res.append(frontier_reg(est, "any", 0, "rate", True, "established_lt2100_rawrate"))
# placebo: the same frontier moved 3 years earlier, estimated on 2021 to Aug 2024 only
pre = c[c.start < PRE_END].copy()
pre["start_real"] = pre.start; pre["start"] = pre.start + 3 * 365 * 86400   # pretend 2021 is 2024
pl = frontier_reg(pre[pre.grp.isin(["lt1400", "1400_1899", "1900_2099"])], "any", 0, "ex", True, "placebo_minus3y")
res.append(pl)
pd.DataFrame(res).to_csv(OUT / "frontier_results.csv", index=False)
print(pd.DataFrame(res).round(4).to_string())

# 4. Event study: quarters since the any-access frontier passed the problem, established < 2100
F, T, _ = frontier("any")
e = est[est.gap < 0].copy()
e["T"] = T(e.d)
e["et"] = np.where(np.isfinite(e["T"]), np.floor((e.start - e["T"]) / (91.3 * 86400)), np.nan)
e["et"] = e.et.clip(-8, 6)
e["dbin"] = (e.d // 100).astype(int)
e["fe1"] = e.rbin.astype(str) + "_" + e.dbin.astype(str)
e["fe2"] = e.rbin.astype(str) + "_" + e.m.astype(str)
ks = [k for k in range(-8, 7) if k != -1]
for k in ks: e[f"et_{k}"] = (e.et == k).astype(float)
w = e.n.to_numpy(float)
Z = demean(e, ["ex"] + [f"et_{k}" for k in ks], ["fe1", "fe2"], w)
bb, se, G = wcl(Z[:, 0], Z[:, 1:], w, e.cid)
pd.DataFrame({"k": ks, "beta": bb, "se": se}).to_csv(OUT / "event_study.csv", index=False)
print(pd.DataFrame({"k": ks, "beta": bb.round(4), "se": se.round(4)}).to_string())
c.to_csv(D / "cells_scored.csv", index=False)
