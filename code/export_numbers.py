"""Write every number quoted in the paper to output/tex/numbers.tex, and tables to output/tex/tab_*.tex.
Run after analyze.py, implied.py and behavior.py.
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/export_numbers.py
"""
import json, numpy as np, pandas as pd
from common import R, D, OUT, PRE_END, POST_START, ts

T = OUT / "tex"; T.mkdir(exist_ok=True)
N = {}
def per(x, freq):
    st = pd.PeriodIndex(x, freq=freq).start_time
    return ((st - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).astype("int64")
def put(k, v, fmt="{:,.0f}"):
    t = fmt.format(v) if not isinstance(v, str) else v
    N[k] = "$-$" + t[1:] if t.startswith("-") else t

# sample
prob = pd.read_csv(D / "problems.csv")
put("nContests", prob.cid.nunique())
put("nProblems", len(prob))
put("nYardProblems", prob.y_d.notna().sum())
comp = pd.read_csv(OUT / "composition.csv")
put("nContestantRounds", comp.n.sum())
pl_h = pd.read_csv(D / "players.csv.gz", usecols=["hid"]).hid.nunique()
put("nPlayers", pl_h)
cells = pd.read_csv(D / "cells_scored.csv")
put("nCellContestantProblems", cells.n.sum() / 1e6, "{:.1f}")

# table: sample by division
dn = {"Div1": "Division 1", "Div2": "Division 2", "Div1+2": "Combined", "Div3": "Division 3", "Div4": "Division 4", "Edu": "Educational"}
rows = []
for dv in ["Div1+2", "Div1", "Div2", "Edu", "Div3", "Div4"]:
    pr = prob[prob["div"] == dv]; cr = comp[comp["div"] == dv]
    rows.append(f"{dn[dv]} & {pr.cid.nunique():,} & {len(pr):,} & {int(pr.y_d.notna().sum()):,} & {int(cr.n.sum()):,} \\\\")
rows.append(f"\\midrule\nAll & {prob.cid.nunique():,} & {len(prob):,} & {int(prob.y_d.notna().sum()):,} & {int(comp.n.sum()):,} \\\\")
(T / "tab_sample.tex").write_text("\\begin{tabular}{lrrrr}\n\\toprule\n & Rounds & Problems & With yardstick & Contestant-rounds \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
put("nDivTwoMatched", int((prob.y_src == "div1").sum()))
put("nOwnYard", int((prob.y_src == "own").sum()))
_y = pd.read_csv(D / "problems_y.csv")
put("nCalib", int((_y.d.notna() & (_y.start < PRE_END) & _y.rating.notna() & (_y.y_d > 1500)).sum()))

# yardstick validation and drift
y = pd.read_csv(D / "problems_y.csv")
yv = y[y.d.notna() & ~y.d_floor & y.rating.notna()]
pre = yv[yv.start < PRE_END]
put("yardCorr", np.corrcoef(pre.d, pre.rating)[0, 1], "{:.2f}")
put("yardResidSD", (pre.rating - pre.d).std())
low = yv[yv.d < 2100]
dpre = (low[low.start < PRE_END].rating - low[low.start < PRE_END].d).mean()
late = low[low.start >= ts("2026-01-01")]
dlate = (late.rating - late.d).mean()
put("driftLowPre", dpre); put("driftLowLate", dlate); put("driftLowChange", dpre - dlate)
hi = yv[yv.d >= 2100]
put("driftHiPre", (hi[hi.start < PRE_END].rating - hi[hi.start < PRE_END].d).mean())
put("driftHiLate", (hi[hi.start >= ts("2026-01-01")].rating - hi[hi.start >= ts("2026-01-01")].d).mean())

# raw solve rates, players under 1400 on problems 1900-2299
s = pd.read_csv(OUT / "solve_by_band_quarter.csv")
s["t"] = per(s.q, "Q")
def rate(grp, band, lo, hi):
    z = s[(s.grp == grp) & (s.band == band) & (s.t >= lo) & (s.t < hi)]
    return z.s.sum() / z.n.sum()
a = rate("lt1400", "1900-2299", 0, PRE_END); b = rate("lt1400", "1900-2299", POST_START, 2**40)
put("hardPre", 100 * a, "{:.2f}"); put("hardPost", 100 * b, "{:.2f}"); put("hardRatio", b / a, "{:.1f}")
a2 = rate("lt1400", "2300-2699", 0, PRE_END); b2 = rate("lt1400", "2300-2699", POST_START, 2**40)
put("vhardPre", 100 * a2, "{:.3f}"); put("vhardPost", 100 * b2, "{:.3f}"); put("vhardRatio", b2 / a2, "{:.1f}")

# implied gains: change from the earlier to the later period, by gap bin
g = pd.read_csv(OUT / "implied_gain.csv")
def gain(grp, gb, col="change"):
    z = g[(g.grp == grp) & (g.gbin == gb)]
    return (z[col].iloc[0], z["se_" + col].iloc[0]) if len(z) else (np.nan, np.nan)
for nm, gb in [("Adj", -100), ("Near", -300), ("Mid", -700), ("Far", -1100), ("VFar", -1300)]:
    v, se = gain("lt1400", gb); put("gainLow" + nm, v); put("gainLow" + nm + "SE", se)
for nm, gb in [("Adj", -100), ("Near", -300), ("Mid", -500)]:
    v, se = gain("1900_2099", gb); put("gainTop" + nm, v); put("gainTop" + nm + "SE", se)
    v, se = gain("1400_1899", gb); put("gainMid" + nm, v); put("gainMid" + nm + "SE", se)
v, se = gain("1900_2099", -700); put("gainTopFar", v); put("gainTopFarSE", se)
v, se = gain("new", -500); put("gainNewMid", v)
v, se = gain("new", 300); put("gainNewEasy", v); put("gainNewEasyAbs", abs(v))
v, se = gain("new", -900); put("gainNewFar", v)
v, se = gain("1400_1899", 100); put("gainMidEasy", v)
# slope of the low-rated change across gap: far (-1300) minus near (-300), bootstrap SEs treated as independent
a1, s1 = gain("lt1400", -1300); a0, s0 = gain("lt1400", -300)
put("gainLowSlope", a1 - a0); put("gainLowSlopeSE", np.sqrt(s1**2 + s0**2))

# frontier regressions
f = pd.read_csv(OUT / "frontier_results.csv")
def fr(label, which="any", shift=0, outcome="ex"):
    z = f[(f.label == label) & (f.which == which) & (f["shift"] == shift) & (f.outcome == outcome)].iloc[0]
    return z
for lab, key in [("lt1400", "Low"), ("1400_1899", "Mid"), ("1900_2099", "Top"), ("ge2100", "Strong"), ("new", "New"), ("established_lt2100", "Pool"), ("placebo_minus3y", "Placebo")]:
    z = fr(lab); put("beta" + key, 100 * z.beta, "{:.1f}"); put("se" + key, 100 * z.se, "{:.1f}")
# table: frontier results
rows = []
for lab, name in [("lt1400", "Rated under 1400"), ("1400_1899", "Rated 1400--1899"), ("1900_2099", "Rated 1900--2099"), ("ge2100", "Rated 2100+"), ("new", "New accounts")]:
    r0 = fr(lab); r1 = fr(lab, "free"); r2 = fr(lab, "any", -300); r3 = fr(lab, "any", -500)
    rows.append(f"{name} & {100*r0.beta:.1f} & {100*r1.beta:.1f} & {100*r2.beta:.1f} & {100*r3.beta:.1f} & {int(r0.contestants):,} \\\\\n"
                f" & ({100*r0.se:.1f}) & ({100*r1.se:.1f}) & ({100*r2.se:.1f}) & ({100*r3.se:.1f}) & \\\\")
pz = fr("placebo_minus3y")
def m(x): return f"{x:.1f}".replace("-", "$-$")
tab = ("\\begin{tabular}{lccccr}\n\\toprule\n & Any access & Free access & Any, $-300$ & Any, $-500$ & Contestant-problems \\\\\n\\midrule\n"
       + "\n".join(rows) + "\n\\midrule\n"
       + f"Placebo: frontier 3 years early & {m(100*pz.beta)} & & & & {int(pz.contestants):,} \\\\\n & ({100*pz.se:.1f}) & & & & \\\\\n"
       + "\\bottomrule\n\\end{tabular}\n")
(T / "tab_frontier.tex").write_text(tab)

# table: implied gains by group and gap bin
lab = {"lt1400": "Rated under 1400", "1400_1899": "Rated 1400--1899", "1900_2099": "Rated 1900--2099", "new": "New accounts"}
lines = []
for grp in ["lt1400", "1400_1899", "1900_2099", "new"]:
    z = g[g.grp == grp].sort_values("gbin")
    lines.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{lab[grp]}}}}} \\\\")
    for r in z.itertuples():
        lo, hi = int(r.gbin - 100), int(r.gbin + 100)
        rng_ = (f"below {hi}" if r.gbin <= -1500 else f"{lo} to {hi}").replace("-", "$-$")
        lines.append(f"\\quad {rng_} & {m(r.pre)} & {m(r.post)} & {m(r.change)} & ({r.se_change:.1f}) & {r.n_pre + r.n_post:,} \\\\")
(T / "tab_implied.tex").write_text("\\begin{tabular}{lrrrrr}\n\\toprule\nGap (player minus problem) & Earlier & Later & Change & (s.e.) & Attempts \\\\\n\\midrule\n"
                                   + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

# fast hard solves
fh = pd.read_csv(OUT / "fast_hard_quarter.csv")
fh["t"] = per(fh.q, "Q")
def fast(grp, lo, hi):
    z = fh[(fh.grp == grp) & (fh.t >= lo) & (fh.t < hi)]
    return z.fast.sum() / z.n.sum() * 1e4
for grp, key in [("lt1400", "Low"), ("new", "New"), ("1400_1899", "Mid")]:
    a = fast(grp, 0, PRE_END); b = fast(grp, POST_START, 2**40)
    put("fast" + key + "Pre", a, "{:.1f}"); put("fast" + key + "Post", b, "{:.1f}"); put("fast" + key + "Ratio", b / a, "{:.1f}")

# out of order
o = pd.read_csv(OUT / "ooo_month.csv")
o["t"] = per(o.m, "M")
def ooo(dc, grp, lo, hi):
    z = o[(o.dclass == dc) & (o.grp == grp) & (o.t >= lo) & (o.t < hi)]
    return 100 * np.average(z.ooo, weights=z.n)
for grp, key in [("lt1400", "Low"), ("1900_2099", "Top"), ("new", "New")]:
    put("ooo" + key + "Pre", ooo("Div1/2", grp, 0, PRE_END), "{:.1f}"); put("ooo" + key + "Post", ooo("Div1/2", grp, POST_START, 2**40), "{:.1f}")

# persistence
p = pd.read_csv(OUT / "persistence.csv")
p = p[p.dclass == "Div2"]
p["t"] = p.h.map(lambda h: ts(f"{h[:4]}-{'01' if h.endswith('1') else '07'}-01"))
def pers(grp, lo, hi):
    z = p[(p.grp == grp) & (p.t >= lo) & (p.t < hi)]
    return np.average(z.slope, weights=z.n)
for grp, key in [("lt1400_fixed", "Low"), ("1400_1899_fixed", "Mid"), ("1900_2099_fixed", "Top")]:
    put("pers" + key + "Pre", pers(grp, 0, PRE_END), "{:.2f}"); put("pers" + key + "Post", pers(grp, POST_START, 2**40), "{:.2f}")

# reversion
rv = pd.read_csv(OUT / "reversion.csv")
rv["t"] = rv.h.map(lambda h: ts(f"{h[:4]}-{'01' if h.endswith('1') else '07'}-01"))
def kept(grp, lo, hi, col="later"):
    z = rv[(rv.grp == grp) & (rv.t >= lo) & (rv.t < hi)]
    return np.average(z[col], weights=z.n)
put("laterLowPre", kept("lt1400", 0, PRE_END)); put("laterLowPost", kept("lt1400", POST_START, 2**40))
put("laterAllLowPre", kept("lt1400", 0, PRE_END, "later_all")); put("laterAllLowPost", kept("lt1400", POST_START, 2**40, "later_all"))

# composition
comp["t"] = comp.start
c2 = comp[comp["div"].isin(["Div2", "Div1+2"])]
put("partPre", c2[c2.t < PRE_END].n.mean()); put("partPost", c2[c2.t >= POST_START].n.mean())
put("newPre", 100 * np.average(c2[c2.t < PRE_END].new, weights=c2[c2.t < PRE_END].n), "{:.1f}")
put("newPost", 100 * np.average(c2[c2.t >= POST_START].new, weights=c2[c2.t >= POST_START].n), "{:.1f}")

# frontier table (appendix)
m = pd.read_csv(R / "docs/model_frontier.csv")
lines = [f"{r.model} & {r.release_date} & {r.access} & {r.cf_rating:,} & {r.rating_setting} & {r.source_type} \\\\" for r in m.itertuples()]
(T / "tab_models.tex").write_text("\\begin{tabular}{llllll}\n\\toprule\nModel & Released & Access & Rating & Setting & Source \\\\\n\\midrule\n"
                                  + "\n".join(lines).replace("_", "\\_") + "\n\\bottomrule\n\\end{tabular}\n")

out = "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in N.items())
(T / "numbers.tex").write_text("% generated by code/export_numbers.py; do not edit\n" + out + "\n")
json.dump(N, open(OUT / "numbers.json", "w"), indent=1)
print(out)
