"""Rating shift or model help? Implied rating gain by problem difficulty.

If player ratings simply drifted down (deflation), every player would solve problems as if
they were Delta points stronger than their rating, and Delta would be the same for easy and
hard problems. If models help, the gain is larger for problems far above the player, as long
as the model can solve them.

For each group, period and gap bin (player rating minus problem difficulty), the pooled solve
rate is mapped back through the 2021-2023 solve curve to the gap that would produce it; the
implied gain is that gap minus the actual gap. Standard errors by bootstrap over rounds.
Output: output/implied_gain.csv
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/implied.py
"""
import numpy as np, pandas as pd
from common import D, OUT, PRE_END, POST_START, frontier

c = pd.read_csv(D / "cells_scored.csv")
coef = {k: pd.read_csv(OUT / f, index_col=0).iloc[:, 0].to_numpy() for k, f in [(0, "expected_curve.csv"), (1, "expected_curve_new.csv")]}
def feats(gap, r):
    g = np.asarray(gap) / 400; q = (np.asarray(r) - 1500) / 400
    return np.column_stack([np.ones(len(g)), g, g ** 2, q, q * g, q ** 2])

F, T, _ = frontier("any")
c["inside"] = c.d <= F(c.start)
c["period"] = np.where(c.start < PRE_END, "pre", np.where(c.start >= POST_START, "post", "mid"))
c["gbin"] = (np.clip(c.gap, -1599, 599) // 200) * 200 + 100
c = c[c.grp.isin(["lt1400", "1400_1899", "1900_2099", "new"]) & (c.period != "mid")]

def implied(df):
    """Uniform rating shift Delta that makes expected solves equal observed solves in df."""
    n = df.n.to_numpy(float); s = df.s.sum() + 0.5; gap = df.gap.to_numpy(float); r = df.r.to_numpy(float)
    cf = coef[int(df.new.iloc[0])]
    lo, hi = -1500.0, 2500.0
    for _ in range(30):
        mid = (lo + hi) / 2
        e = (n / (1 + np.exp(-(feats(gap + mid, r) @ cf)))).sum() + 0.5
        if e < s: lo = mid
        else: hi = mid
    return (lo + hi) / 2

rng = np.random.default_rng(1)
B = 200
rows = []
for (grp, gb), g in c.groupby(["grp", "gbin"]):
    pre = g[g.period == "pre"]; post = g[(g.period == "post") & g.inside]
    rec = dict(grp=grp, gbin=gb)
    for nm, z in [("pre", pre), ("post", post)]:
        rec[f"n_{nm}"] = int(z.n.sum()); rec[f"s_{nm}"] = int(z.s.sum()); rec[f"rounds_{nm}"] = z.cid.nunique()
    if min(rec["n_pre"], rec["n_post"]) < 2000 or min(rec["s_pre"], rec["s_post"]) < 10:
        continue
    rec["pre"] = implied(pre); rec["post"] = implied(post); rec["change"] = rec["post"] - rec["pre"]
    bp = {k: v for k, v in pre.groupby("cid")}; bq = {k: v for k, v in post.groupby("cid")}
    kp, kq = list(bp), list(bq); draws = []
    for _ in range(B):
        a = implied(pd.concat([bp[k] for k in rng.choice(kp, len(kp))]))
        b = implied(pd.concat([bq[k] for k in rng.choice(kq, len(kq))]))
        draws.append((a, b, b - a))
    d = np.array(draws)
    rec["se_pre"], rec["se_post"], rec["se_change"] = d.std(axis=0)
    rows.append(rec)
out = pd.DataFrame(rows)
out.to_csv(OUT / "implied_gain.csv", index=False)
print(out[["grp", "gbin", "n_pre", "n_post", "rounds_pre", "rounds_post", "pre", "post", "change", "se_change"]].round(1).to_string())
