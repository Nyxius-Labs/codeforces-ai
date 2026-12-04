"""Shared paths, dates and helpers."""
import pathlib, datetime as dt
import numpy as np, pandas as pd
R = pathlib.Path(__file__).resolve().parent.parent
D = R / "data/derived"; OUT = R / "output"; FIG = R / "figures"
OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
def ts(s): return int(dt.datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp())
AI_RULE = ts("2024-09-14")
O1 = ts("2024-09-12")       # o1-preview / o1-mini
R1 = ts("2025-01-20")       # DeepSeek R1, free
O3 = ts("2025-04-16")       # o3 / o4-mini
PRE_END = O1                # pre-period: before reasoning models
POST_START = R1             # post-period: free reasoning model available
CAL_END = ts("2024-01-01")  # calibration window for expected-solve curves: 2021-2023
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"

def frontier(which="any", shift=0):
    """Step function: highest published model rating available at each date (free-only or any access)."""
    m = pd.read_csv(R / "docs/model_frontier.csv")
    m["t"] = m.release_date.map(ts)
    if which == "free":
        m = m[m.access.str.startswith("free")]
    m = m.sort_values("t")
    steps = [(0, 808 + shift if which == "free" else 808 + shift)]
    best = 0
    for t, r in zip(m.t, m.cf_rating):
        if r > best: best = r; steps.append((t, r + shift))
    st = np.array([s[0] for s in steps]); rv = np.array([s[1] for s in steps])
    def F(t):
        t = np.asarray(t); i = np.searchsorted(st, t, side="right") - 1
        return rv[np.clip(i, 0, None)]
    def T(d):  # first date the frontier reaches difficulty d (inf if never)
        d = np.asarray(d, dtype=float); out = np.full(d.shape, np.inf)
        for s, r in sorted(zip(st, rv), reverse=True):
            out = np.where(r >= d, s, out)
        return out
    return F, T, steps

def month(t): return pd.to_datetime(t, unit="s").dt.to_period("M")
def clu_ols(y, X, groups):
    """OLS with standard errors clustered by group. X: 2D array including constant/FEs."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ X.T @ y; e = y - X @ b
    g = pd.factorize(np.asarray(groups))[0]; G = g.max() + 1
    S = np.zeros((X.shape[1], X.shape[1]))
    Xe = X * e[:, None]
    sums = np.zeros((G, X.shape[1])); np.add.at(sums, g, Xe)
    S = sums.T @ sums
    n, k = X.shape
    V = XtXi @ S @ XtXi * (G / (G - 1)) * ((n - 1) / (n - k))
    return b, np.sqrt(np.diag(V)), G
