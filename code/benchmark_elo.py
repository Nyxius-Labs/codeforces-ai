"""How much does the drift in Codeforces problem ratings move benchmark ratings of models?
Benchmarks such as LiveCodeBench Pro rate a model from which problems it solves, using the platform's
problem ratings as difficulty. After 2024 those ratings drifted (they are fitted from who solved each
problem). Here each model's rating is estimated twice on the same problems: with official ratings and
with the strong-player yardstick (data/derived/problems_y.csv, calibrated to official ratings before Sep 2024).
Rating: maximum likelihood theta in P(solve) = 1 / (1 + 10^((d - theta) / 400)), the Elo form.
Standard errors: bootstrap over contests. Writes output/benchmark_elo.csv and output/benchmark_elo_problems.csv.
Run: PYTHONPATH=~/economics/pilots/.pylib:code python3 code/benchmark_elo.py"""
import json, glob, os, numpy as np, pandas as pd
from common import R, D, OUT

rows = []
for f in glob.glob(str(R / "data/external/lcbpro/subs/*.json")):
    prov, name, dif = os.path.basename(f)[:-5].split("__")
    try: j = json.load(open(f))
    except Exception: continue
    if not isinstance(j, dict): continue
    for c in j.get("contests") or []:
        cid = int(c["contest_link"].rstrip("/").split("/")[-1])
        for p in c["problems"]:
            if p["verdict"] in ("unknown", "in_batch"): continue
            rows.append(dict(model=name, provider=prov, cid=cid, idx=p["problem_index"], ok=int(p["verdict"] == "accepted")))
V = pd.DataFrame(rows).drop_duplicates(["model", "cid", "idx"])
y = pd.read_csv(D / "problems_y.csv")[["cid", "idx", "start", "d", "rating", "div"]]
y = y[y.d.notna() & y.rating.notna()]
# Remove the pre-existing offset between yardstick and official ratings, so that only post-2024 drift remains:
# within 200-point yardstick bins, add the mean (official - yardstick) over problems from before Sep 2024.
y["dbin"] = (y.d // 200).clip(4, 16)
off = (y[y.start < 1726099200].assign(g=lambda z: z.rating - z.d).groupby("dbin").g.mean())
y["d_raw"] = y.d; y["d"] = y.d + y.dbin.map(off).fillna(0)
V = V[V.provider != "manual_eval"]          # unnamed entries in the source
V = V.merge(y, on=["cid", "idx"])
pd.DataFrame(V[["cid", "idx", "d", "rating", "div"]].drop_duplicates()).to_csv(OUT / "benchmark_elo_problems.csv", index=False)

def theta(ok, d):
    lo, hi = -500.0, 4500.0          # bisection on the score equation sum(ok - P) = 0
    if ok.sum() == 0 or ok.sum() == len(ok): return np.nan
    for _ in range(60):
        mid = (lo + hi) / 2
        if (ok - 1 / (1 + 10 ** ((d - mid) / 400))).sum() > 0: lo = mid
        else: hi = mid
    return (lo + hi) / 2
rng = np.random.default_rng(5); out = []
for m, g in V.groupby("model"):
    if len(g) < 40 or g.ok.sum() < 3: continue
    a = theta(g.ok.to_numpy(), g.rating.to_numpy(float)); b = theta(g.ok.to_numpy(), g.d.to_numpy(float))
    cids = g.cid.unique(); by = dict(tuple(g.groupby("cid"))); dr = []
    for _ in range(300):
        z = pd.concat([by[i] for i in rng.choice(cids, len(cids))])
        ta, tb = theta(z.ok.to_numpy(), z.rating.to_numpy(float)), theta(z.ok.to_numpy(), z.d.to_numpy(float))
        if np.isfinite(ta) and np.isfinite(tb): dr.append(tb - ta)
    out.append(dict(model=m, provider=g.provider.iloc[0], problems=len(g), solved=int(g.ok.sum()), contests=len(cids),
                    rating_official=a, rating_yardstick=b, diff=b - a, se_diff=np.std(dr),
                    mean_gap_solved=float((g.d - g.rating)[g.ok == 1].mean())))
E = pd.DataFrame(out).sort_values("rating_yardstick", ascending=False)
E.to_csv(OUT / "benchmark_elo.csv", index=False)
pd.set_option("display.width", 200); print(E.round(1).to_string())
# Joint test of compression: slope of yardstick rating on official rating across models, contests resampled jointly
keep = E.model.tolist(); W = V[V.model.isin(keep)]
def slope(Z):
    r = []
    for m, g in Z.groupby("model"):
        a, b = theta(g.ok.to_numpy(), g.rating.to_numpy(float)), theta(g.ok.to_numpy(), g.d.to_numpy(float))
        if np.isfinite(a) and np.isfinite(b): r.append((a, b))
    r = np.array(r); return np.polyfit(r[:, 0], r[:, 1], 1)[0], (r[:, 1].max() - r[:, 1].min()) - (r[:, 0].max() - r[:, 0].min())
pt = slope(W); cids = W.cid.unique(); byc = dict(tuple(W.groupby("cid"))); bs = []
for _ in range(300):
    bs.append(slope(pd.concat([byc[i].assign(cid=k) for k, i in enumerate(rng.choice(cids, len(cids)))])))
bs = np.array(bs)
pd.DataFrame([dict(slope=pt[0], slope_se=bs[:, 0].std(), spread_change=pt[1], spread_change_se=bs[:, 1].std(), models=len(keep))]).to_csv(OUT / "benchmark_elo_slope.csv", index=False)
print("slope yard on official", round(pt[0], 3), "se", round(bs[:, 0].std(), 3), "| spread change", round(pt[1], 1), "se", round(bs[:, 1].std(), 1))
P = V[["cid", "idx", "d", "rating"]].drop_duplicates()
print("problems", len(P), "mean yardstick minus official", round((P.d - P.rating).mean(), 1),
      "below 2100:", round((P.d - P.rating)[P.rating < 2100].mean(), 1), "n", int((P.rating < 2100).sum()))
