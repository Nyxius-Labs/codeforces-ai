"""Design A, rating-point version. Added after the level estimates in causal_tags.py: a uniform
shift in skill or in the rating scale raises solve levels more where base solve rates are higher,
so the level outcome mixes drift with problem type. Here each type gets its own 2021-2023 solve
curve, and the gain is the uniform rating shift that explains post-period solves under that curve.
Drift gives the same gain on both types; model help gives more on problems models solve well.
Bootstrap over rounds. Writes output/tags_implied.csv.
Run: PYTHONPATH=~/economics/pilots/.pylib:code python3 code/causal_tags_implied.py"""
import numpy as np, pandas as pd, statsmodels.api as sm
from common import D, OUT, POST_START, CAL_END, ts

STRONG = {"data structures", "trees", "graphs", "dfs and similar", "shortest paths", "dsu", "implementation",
          "two pointers", "number theory", "combinatorics", "math", "dp", "strings", "bitmasks"}
WEAK = {"games", "greedy", "constructive algorithms", "interactive"}
def fit(tags):
    t = set(tags.split("|")) if isinstance(tags, str) else set()
    s, w = len(t & STRONG), len(t & WEAK)
    return (s - w) / (s + w) if s + w else np.nan
def feats(gap, r):
    g = np.asarray(gap) / 400; q = (np.asarray(r) - 1500) / 400
    return np.column_stack([np.ones(len(g)), g, g ** 2, q, q * g, q ** 2])

p = pd.read_csv(D / "problems_y.csv")[["cid", "pos", "tags"]]; p["fit"] = p.tags.map(fit)
c = pd.read_csv(D / "cells_scored.csv").merge(p, on=["cid", "pos"], how="left")
c = c[c.fit.notna()].copy(); c["friendly"] = (c.fit > 0).astype(int)
curves = {}
for (nw, fr), z in c[c.start < CAL_END].groupby(["new", "friendly"]):
    curves[(nw, fr)] = np.asarray(sm.GLM(np.column_stack([z.s, z.n - z.s]), feats(z.gap, z.r), family=sm.families.Binomial()).fit().params)

def implied(df):
    n = df.n.to_numpy(float); s = df.s.sum() + 0.5; gap = df.gap.to_numpy(float); r = df.r.to_numpy(float)
    cf = curves[(int(df.new.iloc[0]), int(df.friendly.iloc[0]))]; lo, hi = -1500.0, 2500.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if (n / (1 + np.exp(-(feats(gap + mid, r) @ cf)))).sum() + 0.5 < s: lo = mid
        else: hi = mid
    return (lo + hi) / 2

c["period"] = np.where(c.start < ts("2024-09-12"), "pre", np.where(c.start >= POST_START, "post", "mid"))
c["band"] = np.where(c.gap < -400, "far_above", np.where(c.gap < 0, "above", "below"))
rng = np.random.default_rng(7); B = 200
rows = []
for grp in ["lt1400", "1400_1899", "1900_2099", "new", "ge2100"]:
    for band in ["below", "above", "far_above"]:
        g = c[(c.grp == grp) & (c.band == band) & (c.period != "mid")]
        cells = {k: z for k, z in g.groupby(["period", "friendly"])}
        if len(cells) < 4 or min(z.s.sum() for z in cells.values()) < 20: continue
        def stat(sel):
            v = {k: implied(z) for k, z in sel.items()}
            a = v[("post", 1)] - v[("pre", 1)]; b = v[("post", 0)] - v[("pre", 0)]
            return a, b, a - b
        point = stat(cells)
        by = {k: dict(tuple(z.groupby("cid"))) for k, z in cells.items()}
        rid = {pe: g[g.period == pe].cid.unique() for pe in ["pre", "post"]}
        draws = []
        for _ in range(B):
            pick = {pe: rng.choice(rid[pe], len(rid[pe])) for pe in rid}
            draws.append(stat({k: pd.concat([by[k][i] for i in pick[k[0]] if i in by[k]]) for k in cells}))
        d = np.array(draws)
        rows.append(dict(grp=grp, band=band, gain_friendly=point[0], se_friendly=d[:, 0].std(),
                         gain_unfriendly=point[1], se_unfriendly=d[:, 1].std(), diff=point[2], se_diff=d[:, 2].std(),
                         n_post=int(sum(cells[("post", f)].n.sum() for f in (0, 1))),
                         s_post=int(sum(cells[("post", f)].s.sum() for f in (0, 1)))))
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
pd.DataFrame(rows).to_csv(OUT / "tags_implied.csv", index=False)

# Exploratory (not in the written design; added after seeing the group results): LiveCodeBench Pro
# puts 2025 models near 1500 on observation-heavy problems and well above 2000 on knowledge- and
# logic-heavy ones. So a type gap should appear only for problems between those levels.
# Gain by problem difficulty band, established players, problems above the player.
c["dband"] = pd.cut(c.d, [0, 1600, 2100, 2600, 5000], labels=["<1600", "1600-2099", "2100-2599", "2600+"], right=False).astype(str)
rows2 = []
for grp_lab, grps in [("lt2100", ["lt1400", "1400_1899", "1900_2099"]), ("ge2100_placebo", ["ge2100"])]:
    for db in ["<1600", "1600-2099", "2100-2599", "2600+"]:
        g = c[c.grp.isin(grps) & (c.dband == db) & (c.gap < 0) & (c.period != "mid") & (c.new == 0)]
        cells = {k: z for k, z in g.groupby(["period", "friendly"])}
        if len(cells) < 4 or min(z.s.sum() for z in cells.values()) < 20: continue
        def stat(sel):
            v = {k: implied(z) for k, z in sel.items()}
            a = v[("post", 1)] - v[("pre", 1)]; b = v[("post", 0)] - v[("pre", 0)]
            return a, b, a - b
        point = stat(cells)
        by = {k: dict(tuple(z.groupby("cid"))) for k, z in cells.items()}
        rid = {pe: g[g.period == pe].cid.unique() for pe in ["pre", "post"]}
        draws = []
        for _ in range(B):
            pick = {pe: rng.choice(rid[pe], len(rid[pe])) for pe in rid}
            draws.append(stat({k: pd.concat([by[k][i] for i in pick[k[0]] if i in by[k]]) for k in cells}))
        d = np.array(draws)
        rows2.append(dict(grp=grp_lab, dband=db, gain_friendly=point[0], se_friendly=d[:, 0].std(),
                          gain_unfriendly=point[1], se_unfriendly=d[:, 1].std(), diff=point[2], se_diff=d[:, 2].std(),
                          s_post_friendly=int(cells[("post", 1)].s.sum()), s_post_unfriendly=int(cells[("post", 0)].s.sum())))
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in rows2[-1].items()}, flush=True)
pd.DataFrame(rows2).to_csv(OUT / "tags_implied_dband.csv", index=False)
