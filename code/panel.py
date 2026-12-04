"""Problem x player-rating-bin cells for problems with a strong-player yardstick.

For every yardstick problem, contestants are grouped by true rating (100-point bins) and
experience (new = within first six rated rounds; established = later or debut unseen).
Each cell holds contestants, solves, and fast solves (faster than the median strong solver).
Also writes calibrated yardstick ratings for every yardstick problem.

Outputs: data/derived/cells.csv, data/derived/problems_y.csv
Run: PYTHONPATH=~/economics/pilots/.pylib python3 code/panel.py
"""
import gzip, csv, collections
import numpy as np, pandas as pd
from common import R, D, PRE_END

p = pd.read_csv(D / "problems.csv")
# Calibrate strong-player difficulty to the official scale on pre-AI problems where it is informative
y = p[p.y_d.notna()].copy()
cal = y[(y.start < PRE_END) & y.rating.notna() & (y.y_d > 1500)]
b = np.polyfit(cal.y_d, cal.rating, 1)
y["d"] = np.polyval(b, y.y_d).round(0)
y["d_floor"] = y.y_d <= 1500   # strong players solve almost all: difficulty only known to be low
print("calibration rating = %.3f * d_strong + %.1f  (n=%d, r=%.3f)" % (b[0], b[1], len(cal), np.corrcoef(cal.y_d, cal.rating)[0, 1]))
y.to_csv(D / "problems_y.csv", index=False)
key = {(r.cid, r.pos): (r.d, r.y_t) for r in y.itertuples()}
ycid = set(y.cid)

cells = collections.defaultdict(lambda: [0, 0, 0])
with gzip.open(D / "players.csv.gz", "rt") as f:
    rd = csv.reader(f); next(rd)
    for cid, start, div, hid, old, new, true, k, nsol, ooo, pct, solved, times in rd:
        cid = int(cid)
        if cid not in ycid: continue
        true = int(true); k = int(k)
        new_ = 1 if 0 <= k < 6 else 0
        rb = (true // 100) * 100
        tt = times.split(",")
        for j, ch in enumerate(solved):
            v = key.get((cid, j))
            if v is None: continue
            d, yt = v
            c = cells[(cid, j, rb, new_)]
            c[0] += 1
            if ch == "1":
                c[1] += 1
                if yt == yt and tt[j] != "" and int(tt[j]) < yt: c[2] += 1
rows = [(cid, j, rb, nw, n, s, fs) for (cid, j, rb, nw), (n, s, fs) in cells.items()]
out = pd.DataFrame(rows, columns=["cid", "pos", "rbin", "new", "n", "s", "fast"])
out = out.merge(y[["cid", "pos", "start", "div", "d", "d_floor", "y_s", "y_n", "y_t", "rating"]], on=["cid", "pos"])
out.to_csv(D / "cells.csv", index=False)
print("cells", len(out), "contestant-problems", out.n.sum())
