"""Inline SVG charts for the Nyx(ius) Labs blog post (site style: dark page, white and gray strokes).
Writes output/blog/fig_fast.svg, fig_drift.svg, fig_bench.svg.
Run: PYTHONPATH=~/economics/pilots/.pylib:code python3 code/blog_svg.py"""
import numpy as np, pandas as pd
from common import D, OUT

W, H, X0, X1, Y0, Y1 = 660, 360, 70, 640, 40, 300
GRID, LAB, FG, MID = "#2a2a2a", "#8c8c8c", "#ffffff", "#8c8c8c"
OUTD = OUT / "blog"; OUTD.mkdir(exist_ok=True)
def head(label): return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{label}" font-family="Source Serif 4, Georgia, serif">'
def sx(v, a, b): return X0 + (v - a) / (b - a) * (X1 - X0)
def sy(v, a, b): return Y1 - (v - a) / (b - a) * (Y1 - Y0)
def ygrid(ticks, a, b, fmt):
    return "".join(f'<line x1="{X0}" x2="{X1}" y1="{sy(t,a,b):.1f}" y2="{sy(t,a,b):.1f}" stroke="{GRID}" stroke-width="1"/>'
                   f'<text x="{X0-8}" y="{sy(t,a,b)+4:.1f}" font-size="12" fill="{LAB}" text-anchor="end">{fmt(t)}</text>' for t in ticks)
def vline(x, text, anchor="start"):
    dx = 4 if anchor == "start" else -4
    return (f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{Y0}" y2="{Y1}" stroke="{LAB}" stroke-dasharray="3 3"/>'
            f'<text x="{x+dx:.1f}" y="{Y0+12}" font-size="12" fill="{LAB}" text-anchor="{anchor}">{text}</text>')
def legend(items):
    s, x = "", X0
    for lab, col, dash in items:
        d = ' stroke-dasharray="5 4"' if dash else ""
        s += f'<line x1="{x}" x2="{x+24}" y1="16" y2="16" stroke="{col}" stroke-width="2"{d}/><text x="{x+30}" y="20" font-size="13" fill="{FG}">{lab}</text>'
        x += 40 + 7.2 * len(lab)
    return s
def qtime(q):  # "2025Q2" -> decimal year at quarter middle
    return int(q[:4]) + (int(q[-1]) - 1) / 4 + 0.125

# 1. fast hard solves per 10,000 attempts, players under 1400 and new accounts
f = pd.read_csv(OUT / "fast_hard_quarter.csv"); f = f[f.n >= 5000]
a, b = 2021.0, 2027.0; ya, yb = 0, 40
s = head("Fast solves of very hard problems per 10,000 attempts, by quarter") + ygrid([0, 10, 20, 30, 40], ya, yb, str)
s += "".join(f'<text x="{sx(t,a,b):.1f}" y="{Y1+20}" font-size="12" fill="{LAB}" text-anchor="middle">{t}</text>' for t in range(2021, 2027))
for t, lab, anc in [(2025 + 105 / 365, "o3, o4-mini", "end")]:
    s += vline(sx(t, a, b), lab, anc)
for grp, col, dash in [("lt1400", FG, False), ("new", MID, False)]:
    g = f[f.grp == grp]
    pts = " ".join(f"{sx(qtime(q),a,b):.1f},{sy(min(r*1e4,yb),ya,yb):.1f}" for q, r in zip(g.q, g.fast_rate))
    s += f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{pts}"/>'
s += legend([("Players under 1400", FG, False), ("New accounts", MID, False)]) + "</svg>"
(OUTD / "fig_fast.svg").write_text(s)

# 2. official problem rating minus yardstick, half-years, problems below 2100 and 2100+
y = pd.read_csv(D / "problems_y.csv"); y = y[y.d.notna() & ~y.d_floor & y.rating.notna()].copy()
dt = pd.to_datetime(y.start, unit="s"); y["h"] = dt.dt.year + np.where(dt.dt.month <= 6, 0.25, 0.75)
a, b = 2021.0, 2027.0; ya, yb = -250, 100
s = head("Official problem rating minus strong-player difficulty, by half-year") + ygrid([-200, -100, 0, 100], ya, yb, lambda t: f"{t:+d}" if t else "0")
s += "".join(f'<text x="{sx(t,a,b):.1f}" y="{Y1+20}" font-size="12" fill="{LAB}" text-anchor="middle">{t}</text>' for t in range(2021, 2027))
for cond, col, dash in [(y.d < 2100, FG, False), (y.d >= 2100, MID, True)]:
    g = y[cond].groupby("h").apply(lambda z: (z.rating - z.d).mean())
    d = ' stroke-dasharray="5 4"' if dash else ""
    pts = " ".join(f"{sx(h,a,b):.1f},{sy(max(min(v,yb),ya),ya,yb):.1f}" for h, v in g.items())
    s += f'<polyline fill="none" stroke="{col}" stroke-width="2"{d} points="{pts}"/>'
s += legend([("Problems below 2100", FG, False), ("Problems 2100 and above", MID, True)]) + "</svg>"
(OUTD / "fig_drift.svg").write_text(s)

# 3. model ratings: official difficulty (x) vs yardstick difficulty (y)
be = pd.read_csv(OUT / "benchmark_elo.csv")
nice = {"gpt-5.2-2025-12-11": "GPT-5.2", "gpt-5-2025-08-07": "GPT-5", "o4-mini-2025-04-16": "o4-mini", "gemini-2.5-pro": "Gemini 2.5 Pro",
        "claude-sonnet-4-5-20250929": "Claude Sonnet 4.5", "google_gemini-2.5-flash": "Gemini 2.5 Flash"}
a, b = 800, 2800
s = head("Model ratings using official problem ratings against ratings using strong-player difficulty")
for t in [1000, 1500, 2000, 2500]:
    s += (f'<line x1="{X0}" x2="{X1}" y1="{sy(t,a,b):.1f}" y2="{sy(t,a,b):.1f}" stroke="{GRID}"/>'
          f'<text x="{X0-8}" y="{sy(t,a,b)+4:.1f}" font-size="12" fill="{LAB}" text-anchor="end">{t:,}</text>'
          f'<text x="{sx(t,a,b):.1f}" y="{Y1+20}" font-size="12" fill="{LAB}" text-anchor="middle">{t:,}</text>')
s += f'<line x1="{sx(a,a,b):.1f}" y1="{sy(a,a,b):.1f}" x2="{sx(b,a,b):.1f}" y2="{sy(b,a,b):.1f}" stroke="{LAB}" stroke-dasharray="4 4"/>'
s += f'<text x="{sx(2250,a,b):.1f}" y="{sy(2420,a,b):.1f}" font-size="12" fill="{LAB}" text-anchor="middle">equal on both scales</text>'
for _, r in be.iterrows():
    x, yy = sx(r.rating_official, a, b), sy(r.rating_yardstick, a, b)
    e = 1.96 * r.se_diff / (b - a) * (Y1 - Y0)
    s += f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{yy-e:.1f}" y2="{yy+e:.1f}" stroke="{MID}" stroke-width="1.5"/><circle cx="{x:.1f}" cy="{yy:.1f}" r="4.5" fill="{FG}"/>'
    if r.model in nice:
        s += f'<text x="{x+9:.1f}" y="{yy+4:.1f}" font-size="12" fill="{FG}">{nice[r.model]}</text>'
s += f'<text x="{(X0+X1)/2}" y="{H-8}" font-size="12" fill="{LAB}" text-anchor="middle">Rating using Codeforces\' official problem ratings</text>'
s += f'<text x="14" y="{(Y0+Y1)/2}" font-size="12" fill="{LAB}" text-anchor="middle" transform="rotate(-90 14 {(Y0+Y1)/2})">Using strong-player difficulty</text>'
s += "</svg>"
(OUTD / "fig_bench.svg").write_text(s)
print("ok", [p.name for p in OUTD.iterdir()])
