"""Design C (docs/causal_design.md): problems that models actually solved.
Treatment fixed before merging with Codeforces outcomes: a problem is model-solved if o4-mini (2025-04-16)
or Gemini 2.5 Pro solved it in LiveCodeBench Pro (data/external/lcbpro, fetched 2026-12-04; the only two
mid-2025 models the source ran on all 213 problems). Secondary: share of all models in the source that solved it.
All benchmark problems are from Dec 2024-Nov 2025, so the comparison is within that period: solves above the
2021-2023 curve on model-solved vs model-failed problems of the same yardstick difficulty.
Writes output/solved_coverage.csv, output/solved_results.csv, output/solved_implied.csv.
Run: PYTHONPATH=~/economics/pilots/.pylib:code python3 code/causal_solved.py"""
import numpy as np, pandas as pd, statsmodels.api as sm
from common import D, OUT, CAL_END

P = pd.read_csv(D / "model_solved.csv").merge(pd.read_csv(D / "problems.csv", usecols=["cid", "idx", "pos", "rating"]), on=["cid", "idx"])
# coverage: how solvability varies with official difficulty (all 213 problems)
P["rband"] = pd.cut(P.rating, [0, 1200, 1600, 2000, 2400, 4000], labels=["<=1200", "1201-1600", "1601-2000", "2001-2400", ">2400"]).astype(str)
cov = P.groupby("rband").agg(problems=("solved", "size"), solved=("solved", "sum")).reset_index()
cov.to_csv(OUT / "solved_coverage.csv", index=False); print(cov.to_string())

c = pd.read_csv(D / "cells_scored.csv").merge(P[["cid", "pos", "solved", "share_all"]], on=["cid", "pos"])
c["solved"] = c.solved.astype(float)
c = c[c.gap < 0].copy()                      # problems above the player
print("cells", len(c), "problems", c.groupby(["cid", "pos"]).ngroups, "rounds", c.cid.nunique())

def demean(df, cols, fes, w, tol=1e-9, it=2000):
    Z = df[cols].to_numpy(float).copy(); codes = [pd.factorize(df[f])[0] for f in fes]
    for _ in range(it):
        old = Z.copy()
        for g in codes:
            sw = np.bincount(g, weights=w)
            for j in range(Z.shape[1]): Z[:, j] -= (np.bincount(g, weights=w * Z[:, j]) / sw)[g]
        if np.max(np.abs(Z - old)) < tol: break
    return Z
def wcl(y, X, w, groups):
    sw = np.sqrt(w); Xw = X * sw[:, None]; yw = y * sw
    XtXi = np.linalg.pinv(Xw.T @ Xw); b = XtXi @ Xw.T @ yw; e = yw - Xw @ b
    g = pd.factorize(np.asarray(groups))[0]; G = g.max() + 1
    S = np.zeros((G, X.shape[1])); np.add.at(S, g, Xw * e[:, None])
    return b, np.sqrt(np.diag(XtXi @ (S.T @ S) @ XtXi * G / (G - 1))), G
def est(df, treat, label):
    df = df.copy(); df["dbin"] = (df.d // 200).astype(int)
    df["fe1"] = df.rbin.astype(str) + "_" + df.dbin.astype(str); df["fe2"] = df.rbin.astype(str) + "_" + df.m.astype(str)
    w = df.n.to_numpy(float)
    Z = demean(df, ["ex", treat], ["fe1", "fe2"], w)
    b, se, G = wcl(Z[:, 0], Z[:, [1]], w, df.cid)
    return dict(label=label, treat=treat, beta=b[0], se=se[0], rounds=G, problems=df.groupby(["cid", "pos"]).ngroups,
                solved_problems=int(df[df.solved == 1].groupby(["cid", "pos"]).ngroups), contestants=int(w.sum()))
G = {"lt1400": ["lt1400"], "1400_1899": ["1400_1899"], "1900_2099": ["1900_2099"], "lt2100": ["lt1400", "1400_1899", "1900_2099"],
     "new": ["new"], "ge2100_placebo": ["ge2100"]}
res = []
for lab, gs in G.items():
    sub = c[c.grp.isin(gs)]
    if sub.solved.nunique() < 2: continue
    res.append(est(sub, "solved", lab)); res.append(est(sub, "share_all", lab + "_share_all"))
R = pd.DataFrame(res); R.to_csv(OUT / "solved_results.csv", index=False); print(R.round(4).to_string())

# implied rating shift on solved vs failed problems, common 2021-2023 curve, bootstrap over rounds
coef = {k: pd.read_csv(OUT / f, index_col=0).iloc[:, 0].to_numpy() for k, f in [(0, "expected_curve.csv"), (1, "expected_curve_new.csv")]}
def feats(gap, r):
    g = np.asarray(gap) / 400; q = (np.asarray(r) - 1500) / 400
    return np.column_stack([np.ones(len(g)), g, g ** 2, q, q * g, q ** 2])
def implied(df):
    n = df.n.to_numpy(float); s = df.s.sum() + 0.5; gap = df.gap.to_numpy(float); r = df.r.to_numpy(float)
    cf = coef[int(df.new.iloc[0])]; lo, hi = -1500.0, 2500.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if (n / (1 + np.exp(-(feats(gap + mid, r) @ cf)))).sum() + 0.5 < s: lo = mid
        else: hi = mid
    return (lo + hi) / 2
rng = np.random.default_rng(11); rows = []
for lab, gs in G.items():
    for band, lo_, hi_ in [("all", 0, 9999), ("1600-2399", 1600, 2400)]:
        g = c[c.grp.isin(gs) & c.d.between(lo_, hi_ - 1e-9)]
        parts = {k: z for k, z in g.groupby("solved")}
        if len(parts) < 2 or min(z.s.sum() for z in parts.values()) < 10: continue
        pt = implied(parts[1.0]) - implied(parts[0.0])
        rounds = g.cid.unique(); by = dict(tuple(g.groupby("cid"))); dr = []
        for _ in range(200):
            z = pd.concat([by[i] for i in rng.choice(rounds, len(rounds))])
            a, b = z[z.solved == 1], z[z.solved == 0]
            if len(a) and len(b) and a.s.sum() > 0 and b.s.sum() > 0: dr.append(implied(a) - implied(b))
        rows.append(dict(grp=lab, band=band, shift_solved=implied(parts[1.0]), shift_failed=implied(parts[0.0]), diff=pt,
                         se=np.std(dr), s_solved=int(parts[1.0].s.sum()), s_failed=int(parts[0.0].s.sum())))
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(OUT / "solved_implied.csv", index=False)

# sensitivity to the width of difficulty bins (added after the first estimates: solvability tracks difficulty
# closely, so coarse bins may compare easier solved problems with harder failed ones)
rob = []
for lab in ["lt1400", "new", "1400_1899", "ge2100"]:
    sub = c[c.grp == lab]
    for width in [200, 100, 50]:
        df = sub.copy(); df["dbin"] = (df.d // width).astype(int)
        df["fe1"] = df.rbin.astype(str) + "_" + df.dbin.astype(str); df["fe2"] = df.rbin.astype(str) + "_" + df.m.astype(str)
        df["dd"] = df.d / 100; w = df.n.to_numpy(float)
        Z = demean(df, ["ex", "solved", "dd"], ["fe1", "fe2"], w)
        b, se, Gc = wcl(Z[:, 0], Z[:, 1:], w, df.cid)
        rob.append(dict(grp=lab, width=width, beta=b[0], se=se[0]))
pp = c[c.grp == "lt1400"].groupby(["cid", "pos"]).agg(d=("d", "first"), solved=("solved", "first"))
lo_, hi_ = pp[pp.solved == 1].d.min(), pp[pp.solved == 1].d.max()
rob.append(dict(grp="lt1400_overlap", width=np.nan, beta=float((pp.solved == 1).sum()), se=float(((pp.solved == 0) & pp.d.between(lo_, hi_)).sum())))
rob.append(dict(grp="lt1400_mean_d", width=np.nan, beta=pp[pp.solved == 1].d.mean(), se=pp[pp.solved == 0].d.mean()))
pd.DataFrame(rob).to_csv(OUT / "solved_robust.csv", index=False); print(pd.DataFrame(rob).round(4).to_string())
