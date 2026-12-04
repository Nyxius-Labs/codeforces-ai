"""Behavioral markers and composition, all rated rounds.

1. Out-of-order solves by position: the contestant solves a problem while an earlier problem
   (by position A, B, C...) in the same round stays unsolved. Share of contestant-rounds
   with at least one solve, by month, division and rating group.
2. Fast hard solves (yardstick rounds): solves of problems at least 400 points above the
   player's rating that come in faster than the median strong solver.
3. Persistence of performance: slope of next-round rank percentile on this-round percentile,
   same division type, next round within 60 days, established players, by half-year.
4. Composition: contestants per round by group, share of new accounts.
Outputs: output/ooo_month.csv, output/fast_hard_quarter.csv, output/persistence.csv, output/composition.csv
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/behavior.py
"""
import numpy as np, pandas as pd
from common import D, OUT, PRE_END

pl = pd.read_csv(D / "players.csv.gz", usecols=["cid", "start", "div", "hid", "old", "new", "true_old", "k", "nsol", "ooo_pos", "pct"])
pl["est"] = (pl.k < 0) | (pl.k >= 6)
pl["grp"] = pd.cut(pl.true_old, [-1, 1400, 1900, 2100, 9999], labels=["lt1400", "1400_1899", "1900_2099", "ge2100"], right=False).astype(str)
pl.loc[~pl.est, "grp"] = "new"
dt = pd.to_datetime(pl.start, unit="s")
pl["m"] = dt.dt.to_period("M"); pl["h"] = dt.dt.year.astype(str) + "H" + np.where(dt.dt.month <= 6, "1", "2")
pl["dclass"] = pl["div"].replace({"Div1+2": "Div1/2", "Div1": "Div1/2", "Div2": "Div1/2", "Edu": "Edu", "Div3": "Div3/4", "Div4": "Div3/4"})

# 1. out of order
o = pl[pl.nsol >= 1].groupby(["dclass", "grp", "m"]).agg(n=("ooo_pos", "size"), ooo=("ooo_pos", "mean")).reset_index()
o.to_csv(OUT / "ooo_month.csv", index=False)

# 4. composition
comp = pl.groupby(["cid", "start", "div"]).agg(n=("hid", "size"), new=("grp", lambda g: (g == "new").mean()),
                                               lt1400=("grp", lambda g: (g == "lt1400").mean())).reset_index()
comp.to_csv(OUT / "composition.csv", index=False)

# 3. persistence (pairs of rounds of exactly the same division, so percentiles are comparable)
pl["dclass"] = pl["div"]
pl = pl.sort_values(["hid", "dclass", "start"])
nx = pl.groupby(["hid", "dclass"]).shift(-1)
pl["pct_next"] = nx.pct; pl["gap_days"] = (nx.start - pl.start) / 86400
pp = pl[pl.est & pl.pct_next.notna() & (pl.gap_days <= 60) & (pl.dclass != "Div1/2") | (pl.est & pl.pct_next.notna() & (pl.gap_days <= 60) & (pl.dclass == "Div1/2"))]
rows = []
for (grp, dc, h), g in pp.groupby(["grp", "dclass", "h"]):
    if len(g) < 500: continue
    x = g.pct.to_numpy(); y = g.pct_next.to_numpy()
    b = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    rows.append(dict(grp=grp, dclass=dc, h=h, n=len(g), slope=b, corr=np.corrcoef(x, y)[0, 1]))
# fixed panel: players already established before 2024
first = pl.groupby("hid").start.min()
old_ids = set(first[first < 1704067200].index)
fp = pp[pp.hid.isin(old_ids)]
for (grp, dc, h), g in fp.groupby(["grp", "dclass", "h"]):
    if len(g) < 500: continue
    x = g.pct.to_numpy(); y = g.pct_next.to_numpy()
    rows.append(dict(grp=grp + "_fixed", dclass=dc, h=h, n=len(g), slope=np.cov(x, y)[0, 1] / np.var(x, ddof=1), corr=np.corrcoef(x, y)[0, 1]))
pd.DataFrame(rows).to_csv(OUT / "persistence.csv", index=False)

# 3b. reversion of large rating gains: share of a gain of 150+ lost over the next three rated rounds
r = pl[pl.est].sort_values(["hid", "start"]).copy()
r["gain"] = r["new"] - r["old"]
g3 = r.groupby("hid")["new"].shift(-3)
r["later"] = g3 - r["new"]
big = r[(r.gain >= 150) & r.later.notna() & (r.old > 0)]
rev = big.groupby(["grp", "h"]).apply(lambda z: pd.Series({"n": len(z), "gain": z.gain.mean(), "later": z.later.mean(),
                                                          "kept_share": 1 + z.later.mean() / z.gain.mean()})).reset_index()
# the same for all rounds, to separate reversion from the drift in rating changes
allr = r[r.later.notna() & (r.old > 0)].groupby(["grp", "h"]).later.mean().rename("later_all").reset_index()
rev = rev.merge(allr, on=["grp", "h"])
rev["kept_share_net"] = 1 + (rev.later - rev.later_all) / rev.gain
rev.to_csv(OUT / "reversion.csv", index=False)
print(rev[rev.grp == "lt1400"].round(3).to_string())

# 2. fast hard solves from the yardstick cells
c = pd.read_csv(D / "cells.csv")
c = c[c.d.notna() & ~c.d_floor]
c["hard"] = c.d >= c.rbin + 50 + 400
c["grp"] = pd.cut(c.rbin + 50, [-1, 1400, 1900, 2100, 9999], labels=["lt1400", "1400_1899", "1900_2099", "ge2100"], right=False).astype(str)
c.loc[c.new == 1, "grp"] = "new"
c["q"] = pd.to_datetime(c.start, unit="s").dt.to_period("Q")
f = c[c.hard].groupby(["grp", "q"]).agg(n=("n", "sum"), s=("s", "sum"), fast=("fast", "sum")).reset_index()
f["solve_rate"] = f.s / f.n; f["fast_rate"] = f.fast / f.n; f["fast_share_of_solves"] = f.fast / f.s.where(f.s > 0)
f.to_csv(OUT / "fast_hard_quarter.csv", index=False)
print(f[f.grp == "lt1400"].to_string())
print(pd.DataFrame(rows).query("dclass=='Div2'").pivot(index="h", columns="grp", values="slope").round(3).to_string())
