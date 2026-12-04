"""Figures for the paper (figures/*.png).
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/figures.py
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import D, OUT, FIG, BLUE, ORANGE, AQUA, GRAY, O1, R1, O3, AI_RULE, PRE_END

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY})
def releases(ax, ymax=None, labels=True):
    for t, lab in [(O1, "o1-mini"), (R1, "R1 (free)"), (O3, "o3, o4-mini")]:
        x = pd.to_datetime(t, unit="s")
        ax.axvline(x, color="#c2c2c2", ls=":", lw=1.2)
        if labels: ax.text(x, ax.get_ylim()[1], " " + lab, fontsize=7.5, color=GRAY, va="top", ha="left", rotation=90)
def finish(fig, ax, title, note, path):
    ax.set_title(title, loc="left", fontsize=12, color="#191919", pad=12)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8); ax.set_axisbelow(True)
    fig.text(0.01, 0.01, note, fontsize=7.5, color=GRAY)
    fig.tight_layout(rect=(0, 0.06 if "\n" in note else 0.04, 1, 1)); fig.savefig(FIG / path, dpi=200); plt.close(fig)

# Figure 1: official problem rating minus the strong-player yardstick, by half-year
y = pd.read_csv(D / "problems_y.csv")
y = y[y.d.notna() & ~y.d_floor & y.rating.notna()].copy()
dt = pd.to_datetime(y.start, unit="s")
y["h"] = dt.dt.year + np.where(dt.dt.month <= 6, 0.25, 0.75)
y["band"] = np.where(y.d < 2100, "Problems below 2100", "Problems 2100 and above")
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for band, col in [("Problems below 2100", BLUE), ("Problems 2100 and above", ORANGE)]:
    g = y[y.band == band].groupby("h").apply(lambda z: pd.Series({"m": (z.rating - z.d).mean(), "se": (z.rating - z.d).std() / np.sqrt(len(z)), "n": len(z)}))
    ax.errorbar(g.index, g.m, yerr=1.96 * g.se, color=col, marker="o", ms=5, lw=2, capsize=0, label=band)
ax.axhline(0, color="#c2c2c2", lw=1)
ax.axvline(2024 + 8.4 / 12, color="#c2c2c2", ls=":", lw=1.2)
ax.set_ylabel("Official rating minus yardstick (points)"); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
finish(fig, ax, "Official ratings of problems below 2100 fell against the yardstick",
       "Yardstick: difficulty implied by the solves of players rated 2100+, scaled to official ratings on\n2021 to Aug 2024 problems. Half-year means; bars are 95% intervals. Dotted line: o1-mini release.",
       "fig1_rating_drift.png")

# Figure 2: change in implied rating gain, later minus earlier period, by gap
g = pd.read_csv(OUT / "implied_gain.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.axhline(0, color="#c2c2c2", lw=1)
for grp, col, lab, dx in [("lt1400", BLUE, "Rated under 1400", -12), ("1400_1899", ORANGE, "Rated 1400-1899", 0), ("1900_2099", AQUA, "Rated 1900-2099", 12)]:
    z = g[(g.grp == grp) & (g.gbin > -1500)].sort_values("gbin")
    ax.errorbar(z.gbin + dx, z.change, yerr=1.96 * z.se_change, color=col, marker="o", ms=5, lw=2, capsize=0, label=lab)
ax.set_xlabel("Player rating minus problem difficulty (points; left = harder for the player)")
ax.set_ylabel("Change in implied rating gain (points)")
ax.legend(frameon=False, fontsize=8.5, loc="lower left")
finish(fig, ax, "Change in implied rating gain, by problem difficulty",
       "Implied gain: the uniform rating shift that explains solves under the 2021-2023 solve curve. Change: Feb 2025 on (problems\na public model could solve) minus Jan 2021 to Aug 2024. 95% intervals, bootstrap over rounds.",
       "fig3_gain_profile.png")

# Figure A3: observed over expected solves on problems at least 400 points above the player, by half-year
cs = pd.read_csv(D / "cells_scored.csv")
cs = cs[cs.gap <= -400]
dtt = pd.to_datetime(cs.start, unit="s")
cs["x"] = dtt.dt.year + np.where(dtt.dt.month <= 6, 0.25, 0.75)
t = cs.groupby(["grp", "x"]).agg(s=("s", "sum"), E=("E", "sum")).reset_index()
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.axhline(1, color="#c2c2c2", lw=1)
for grp, col, lab in [("lt1400", BLUE, "Rated under 1400"), ("1400_1899", ORANGE, "Rated 1400-1899"), ("1900_2099", AQUA, "Rated 1900-2099")]:
    z = t[t.grp == grp].sort_values("x")
    ax.plot(z.x, z.s / z.E, color=col, marker="o", ms=5, lw=2, label=lab)
ax.axvline(2024 + 8.4 / 12, color="#c2c2c2", ls=":", lw=1.2)
ax.set_ylabel("Observed / expected solves"); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
finish(fig, ax, "Solves of problems far above the player, relative to 2021-2023",
       "Problems at least 400 points above the player. Expected solves from the 2021-2023 solve curve. Dotted line: o1-mini release.",
       "figA3_observed_expected.png")

# Figure A1: event study, quarters since the model frontier passed the problem's difficulty
e = pd.read_csv(OUT / "event_study.csv")
e = pd.concat([e, pd.DataFrame({"k": [-1], "beta": [0.0], "se": [0.0]})]).sort_values("k")
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.axhline(0, color="#c2c2c2", lw=1); ax.axvline(-0.5, color="#c2c2c2", ls=":", lw=1.2)
ax.errorbar(e.k, e.beta * 100, yerr=1.96 * e.se * 100, color=BLUE, marker="o", ms=5, lw=2, capsize=0)
ax.set_xlabel("Quarters since a public model's published rating first exceeded the problem's difficulty")
ax.set_ylabel("Excess solve rate (percentage points)")
finish(fig, ax, "Excess solves by quarters since models could solve the problem",
       "Players rated under 2100 on problems harder than their rating. Fixed effects: rating bin x difficulty bin,\nrating bin x month. 95% intervals, clustered by round.",
       "figA1_event_study.png")

# Figure 3: fast hard solves by players under 1400 and new accounts
f = pd.read_csv(OUT / "fast_hard_quarter.csv")
f["qd"] = pd.PeriodIndex(f.q, freq="Q").to_timestamp() + pd.Timedelta(days=45)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for grp, col, lab in [("lt1400", BLUE, "Rated under 1400"), ("new", ORANGE, "New accounts (first six rounds)"), ("1400_1899", AQUA, "Rated 1400-1899")]:
    g = f[(f.grp == grp) & (f.n >= 5000)].sort_values("qd")
    ax.plot(g.qd, g.fast_rate * 1e4, color=col, marker="o", ms=4, lw=2, label=lab)
ax.set_ylabel("Fast hard solves per 10,000 attempts")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
releases(ax)
finish(fig, ax, "Hard problems solved faster than strong players",
       "A fast hard solve: a problem at least 400 points above the player's rating, solved sooner than the median solver rated 2100+.",
       "fig2_fast_hard.png")

# Figure 4: persistence of rank percentile from one round to the next
p = pd.read_csv(OUT / "persistence.csv")
p = p[p.dclass == "Div2"]
hmap = lambda h: int(h[:4]) + (0.25 if h.endswith("1") else 0.75)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for grp, col, lab in [("lt1400_fixed", BLUE, "Rated under 1400"), ("1400_1899_fixed", ORANGE, "Rated 1400-1899"), ("1900_2099_fixed", AQUA, "Rated 1900-2099")]:
    g = p[p.grp == grp].copy(); g["x"] = g.h.map(hmap); g = g.sort_values("x")
    ax.plot(g.x, g.slope, color=col, marker="o", ms=5, lw=2, label=lab)
ax.axvline(2024 + 8.4 / 12, color="#c2c2c2", ls=":", lw=1.2)
ax.set_ylabel("Slope of next-round on this-round percentile")
ax.legend(frameon=False, fontsize=8.5)
finish(fig, ax, "Round-to-round persistence of performance",
       "Pairs of consecutive Div. 2 rounds within 60 days; established players active before 2024. Dotted line: o1-mini release.",
       "fig4_persistence.png")

# Figure 6: participation and new accounts
c = pd.read_csv(OUT / "composition.csv")
c = c[c["div"].isin(["Div2", "Div1+2"])].copy()
c["q"] = pd.to_datetime(c.start, unit="s").dt.to_period("Q")
g = c.groupby("q").agg(n=("n", "mean"), new=("new", "mean")).reset_index()
g["qd"] = g.q.dt.to_timestamp() + pd.Timedelta(days=45)
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
axs[0].plot(g.qd, g.n / 1000, color=BLUE, marker="o", ms=4, lw=2); axs[0].set_ylabel("Rated contestants per round (thousands)")
axs[1].plot(g.qd, g.new * 100, color=BLUE, marker="o", ms=4, lw=2); axs[1].set_ylabel("New accounts (% of contestants)")
for ax in axs:
    ax.grid(axis="y", color="#e7e7e7", lw=0.8); ax.axvline(pd.to_datetime(O1, unit="s"), color="#c2c2c2", ls=":", lw=1.2)
    ax.tick_params(axis="x", labelsize=8)
fig.suptitle("Who enters Div. 2 and combined rounds", x=0.01, ha="left", fontsize=12, color="#191919")
fig.text(0.01, 0.01, "New accounts: within their first six rated rounds. Dotted line: o1-mini release.", fontsize=7.5, color=GRAY)
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(FIG / "figA2_composition.png", dpi=200); plt.close(fig)
print("figures written")
