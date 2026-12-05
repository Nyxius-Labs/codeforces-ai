"""Numbers, tables and figure for the two added causal designs (docs/causal_design.md).
Writes output/tex/numbers_causal.tex, output/tex/tab_types.tex, output/tex/tab_outage.tex, figures/fig5_types.png.
Run after causal_tags.py, causal_tags_implied.py and causal_outage.py.
Run: PYTHONPATH=~/economics/pilots/.pylib:code python3 code/export_causal.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import OUT, FIG, BLUE, ORANGE, GRAY

T = OUT / "tex"; T.mkdir(exist_ok=True); N = {}
def put(k, v, fmt="{:,.0f}"):
    t = fmt.format(v) if not isinstance(v, str) else v
    N[k] = "$-$" + t[1:] if t.startswith("-") else t

# A. problem type, rating points
im = pd.read_csv(OUT / "tags_implied.csv").set_index(["grp", "band"])
names = {"lt1400": "Low", "1400_1899": "Mid", "1900_2099": "High", "new": "New", "ge2100": "Strong"}
bands = {"below": "Below", "above": "Above", "far_above": "Far"}
for (g, b), r in im.iterrows():
    k = f"type{names[g]}{bands[b]}"
    put(k + "Diff", r["diff"]); put(k + "DiffSE", r.se_diff)
    put(k + "Fr", r.gain_friendly); put(k + "Un", r.gain_unfriendly)
db = pd.read_csv(OUT / "tags_implied_dband.csv")
dn = {"<1600": "A", "1600-2099": "B", "2100-2599": "C", "2600+": "D"}
for _, r in db.iterrows():
    k = ("typeBand" if r.grp == "lt2100" else "typeBandStrong") + dn[r.dband]
    put(k + "Diff", r["diff"]); put(k + "DiffSE", r.se_diff); put(k + "Fr", r.gain_friendly); put(k + "FrSE", r.se_friendly)
    put(k + "Un", r.gain_unfriendly); put(k + "UnSE", r.se_unfriendly)
# level version (as first written)
lv = pd.read_csv(OUT / "tags_results.csv")
def lvl(label, y="ex"): return lv[(lv.label == label) & (lv.y == y)].iloc[0]
for lab, k in [("lt2100", "All"), ("lt1400", "Low"), ("1900_2099", "High"), ("ge2100_placebo", "Strong")]:
    put(f"lev{k}", 100 * lvl(lab).beta, "{:.1f}"); put(f"lev{k}SE", 100 * lvl(lab).se, "{:.1f}")
put("levHighFast", 100 * lvl("1900_2099", "rate_fast").beta, "{:.1f}"); put("levHighFastSE", 100 * lvl("1900_2099", "rate_fast").se, "{:.1f}")
put("levPlacebo", 100 * lvl("lt2100_placebo_2023").beta, "{:.1f}"); put("levPlaceboSE", 100 * lvl("lt2100_placebo_2023").se, "{:.1f}")

rows = []
for g in ["lt1400", "1400_1899", "1900_2099", "new", "ge2100"]:
    for b in ["below", "above", "far_above"]:
        if (g, b) not in im.index: continue
        r = im.loc[(g, b)]
        lab = {"lt1400": "Under 1400", "1400_1899": "1400--1899", "1900_2099": "1900--2099", "new": "New accounts", "ge2100": "2100+ (placebo)"}[g]
        bl = {"below": "at or below", "above": "0--400 above", "far_above": "400+ above"}[b]
        rows.append(f"{lab} & {bl} & {r.gain_friendly:.0f} ({r.se_friendly:.0f}) & {r.gain_unfriendly:.0f} ({r.se_unfriendly:.0f}) & {r['diff']:.0f} ({r.se_diff:.0f}) & {int(r.s_post):,} \\\\")
    rows.append("\\addlinespace")
rows = rows[:-1]
tab = ("\\begin{tabular}{llrrrr}\n\\toprule\nPlayers & Problem vs player & Model-friendly & Model-weak & Difference & Solves after \\\\\n\\midrule\n"
       + "\n".join(rows).replace("-", "$-$").replace("$-$$-$", "--").replace("0$-$400", "0--400") + "\n\\bottomrule\n\\end{tabular}\n")
tab = tab.replace("1400$-$$-$1899", "1400--1899").replace("1900$-$$-$2099", "1900--2099")
(T / "tab_types.tex").write_text(tab)

# B. outages
o = pd.read_csv(OUT / "outage_results.csv").set_index("label")
put("outBeta", 100 * o.loc["ai_period", "beta"], "{:.1f}"); put("outSE", 100 * o.loc["ai_period", "se"], "{:.1f}")
put("outEvents", o.loc["ai_period", "events"]); put("outRounds", o.loc["ai_period", "rounds"])
put("outBase", 100 * o.loc["ai_period", "share_in_window_low_controls"])
put("outLowSolves", o.loc["ai_period", "low_solves_event"])
put("outHi", 100 * (o.loc["ai_period", "beta"] + 1.96 * o.loc["ai_period", "se"]), "{:.1f}")
put("outLo", 100 * (o.loc["ai_period", "beta"] - 1.96 * o.loc["ai_period", "se"]), "{:.1f}")
put("outProdBeta", 100 * o.loc["ai_title_names_chat_product", "beta"], "{:.1f}"); put("outProdSE", 100 * o.loc["ai_title_names_chat_product", "se"], "{:.1f}")
put("outPlBeta", 100 * o.loc["placebo_2023_2024", "beta"], "{:.1f}"); put("outPlSE", 100 * o.loc["placebo_2023_2024", "se"], "{:.1f}")
put("outPlEvents", o.loc["placebo_2023_2024", "events"])
drops = o[o.index.str.startswith("ai_drop_")].beta * 100
put("outDropMin", drops.min(), "{:.1f}"); put("outDropMax", drops.max(), "{:.1f}")
ev = pd.read_csv(OUT / "outage_by_event.csv"); ev = ev[ev.period == "ai"].dropna(subset=["did"])
ev = ev[ev.n_low_event >= 100]
er = []
for _, r in ev.sort_values("stk").iterrows():
    prov = {"openai": "ChatGPT", "anthropic": "Claude", "deepseek": "DeepSeek"}[r.provider]
    nm = str(r["name"]).replace("&", "\\&")
    nm = nm.split("(")[0].strip() if "Round" in nm else nm
    er.append(f"{nm} & {prov} & {int(r.w0 // 60)}--{int(r.w1 // 60)} & {100 * r.low_event:.0f} & {100 * r.low_ctrl:.0f} & {100 * r.did:.1f} & {int(r.n_low_event):,} \\\\")
tab = ("\\begin{tabular}{llrrrrr}\n\\toprule\nRound & Outage & Minutes & \\multicolumn{2}{c}{Low-rated above-level solves in window (\\%)} & Difference & Solves \\\\\n"
       " & & & This round & Control rounds & in differences & \\\\\n\\midrule\n" + "\n".join(er).replace("& -", "& $-$") + "\n\\bottomrule\n\\end{tabular}\n")
(T / "tab_outage.tex").write_text(tab)

# C. problems models actually solved (LiveCodeBench Pro verdicts)
cov = pd.read_csv(OUT / "solved_coverage.csv").set_index("rband")
low = cov.loc[["<=1200", "1201-1600"]]
put("solvedEasySolved", low.solved.sum()); put("solvedEasyN", low.problems.sum())
put("solvedHardSolved", cov.loc[">2400", "solved"]); put("solvedHardN", cov.loc[">2400", "problems"])
put("solvedMidSolved", cov.loc[["1601-2000", "2001-2400"], "solved"].sum()); put("solvedMidN", cov.loc[["1601-2000", "2001-2400"], "problems"].sum())
put("solvedAllN", cov.problems.sum())
sr = pd.read_csv(OUT / "solved_results.csv").set_index("label")
put("solvedRounds", sr.loc["lt2100", "rounds"]); put("solvedYardN", sr.loc["lt2100", "problems"])
rb = pd.read_csv(OUT / "solved_robust.csv")
def rbv(g, w): return rb[(rb.grp == g) & (rb.width == w)].iloc[0]
for g, k in [("lt1400", "Low"), ("new", "New"), ("1400_1899", "Mid"), ("ge2100", "Strong")]:
    for w, kw in [(200, "Two"), (100, "One"), (50, "Half")]:
        q = rbv(g, w); put(f"solved{k}{kw}", 100 * q.beta, "{:.1f}"); put(f"solved{k}{kw}SE", 100 * q.se, "{:.1f}")
ov = rb[rb.grp == "lt1400_overlap"].iloc[0]; put("solvedLowNSolved", ov.beta); put("solvedLowNFailedIn", ov.se)
md = rb[rb.grp == "lt1400_mean_d"].iloc[0]; put("solvedLowMeanDSolved", md.beta); put("solvedLowMeanDFailed", md.se)
si = pd.read_csv(OUT / "solved_implied.csv")
q = si[(si.grp == "lt1400") & (si.band == "all")].iloc[0]; put("solvedLowImp", q["diff"]); put("solvedLowImpSE", q.se)

# D. benchmark ratings of models under official vs yardstick difficulty
be = pd.read_csv(OUT / "benchmark_elo.csv"); bsl = pd.read_csv(OUT / "benchmark_elo_slope.csv").iloc[0]
put("benchModels", len(be)); put("benchProblems", pd.read_csv(OUT / "benchmark_elo_problems.csv").shape[0])
put("benchSlope", bsl.slope, "{:.2f}"); put("benchSlopeSE", bsl.slope_se, "{:.2f}")
put("benchSpread", -bsl.spread_change); put("benchSpreadSE", bsl.spread_change_se)
top = be[be.model.str.startswith("gpt-5")]; weak = be[be.rating_official < 1100]
put("benchTopDiffLo", -top["diff"].max()); put("benchTopDiffHi", -top["diff"].min())
put("benchWeakDiffLo", weak["diff"].min()); put("benchWeakDiffHi", weak["diff"].max())
def mrow(m): return be[be.model == m].iloc[0]
for m, k in [("gpt-5.2-2025-12-11", "GptFiveTwo"), ("o4-mini-2025-04-16", "OFourMini"), ("claude-sonnet-4-5-20250929", "Sonnet"), ("google_gemini-2.5-flash", "Flash"), ("gemini-2.5-pro", "GemPro")]:
    r = mrow(m); put(f"bench{k}Off", r.rating_official); put(f"bench{k}Yard", r.rating_yardstick); put(f"bench{k}Diff", r["diff"]); put(f"bench{k}DiffSE", r.se_diff)
nice = {"gpt-5.2-2025-12-11": "GPT-5.2", "gpt-5-2025-08-07": "GPT-5", "gpt-5.1-2025-11-13": "GPT-5.1", "o4-mini-2025-04-16": "o4-mini",
        "o3-2025-04-16": "o3", "qwen3-235b-a22b-thinking-2507": "Qwen3-235B (thinking)", "gemini-2.5-pro": "Gemini 2.5 Pro",
        "openai_gpt-oss-120b": "gpt-oss-120b", "openai_gpt-oss-20b": "gpt-oss-20b", "claude-sonnet-4-5-20250929": "Claude Sonnet 4.5",
        "qwen3-next-80b-a3b-thinking": "Qwen3-Next-80B (thinking)", "google_gemini-2.5-flash": "Gemini 2.5 Flash"}
br = [f"{nice.get(r.model, r.model)} & {r.problems} & {r.solved} & {r.rating_official:,.0f} & {r.rating_yardstick:,.0f} & {r['diff']:.0f} ({r.se_diff:.0f}) \\\\" for _, r in be.iterrows()]
(T / "tab_bench.tex").write_text("\\begin{tabular}{lrrrrr}\n\\toprule\nModel & Problems & Solved & Official ratings & Yardstick & Difference \\\\\n\\midrule\n"
                                 + "\n".join(br).replace("& -", "& $-$") + "\n\\bottomrule\n\\end{tabular}\n")
fig, ax = plt.subplots(figsize=(6.4, 5.2))
lo_, hi_ = 800, 2800
ax.plot([lo_, hi_], [lo_, hi_], color=GRAY, lw=1, ls="--")
ax.errorbar(be.rating_official, be.rating_yardstick, yerr=1.96 * be.se_diff, fmt="o", color=BLUE, ms=7, lw=1.5, capsize=0)
for _, r in be.iterrows():
    if r.model in ("gpt-5.2-2025-12-11", "o4-mini-2025-04-16", "gemini-2.5-pro", "claude-sonnet-4-5-20250929", "google_gemini-2.5-flash", "gpt-5-2025-08-07"):
        ax.annotate(nice[r.model], (r.rating_official, r.rating_yardstick), xytext=(8, -4), textcoords="offset points", fontsize=8.5)
ax.text(2150, 2350, "same rating\non both scales", color=GRAY, fontsize=8.5, ha="center")
ax.set_xlabel("Model rating using Codeforces' official problem ratings"); ax.set_ylabel("Model rating using difficulty from strong human solvers")
ax.set_title("Official problem ratings stretch the gaps between models", fontsize=10.5, loc="left")
ax.set_xlim(lo_, hi_); ax.set_ylim(lo_, hi_)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
fig.tight_layout(); fig.savefig(FIG / "fig6_benchmark.png", dpi=200)

(T / "numbers_causal.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in N.items()))
print(len(N), "numbers")

# figure: gain by problem difficulty, players under 2100, model-friendly vs model-weak
d = db[db.grp == "lt2100"].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(len(d))
for off, col, k, lab in [(-0.12, BLUE, "friendly", "Problem types models solve well"), (0.12, ORANGE, "unfriendly", "Problem types models solve badly")]:
    y = d[f"gain_{k}"]; e = 1.96 * d[f"se_{k}"]
    ax.errorbar(x + off, y, yerr=e, fmt="o", color=col, ms=7, lw=2, capsize=0, label=lab)
ax.axhline(0, color=GRAY, lw=1)
ax.set_xticks(x); lab = {"<1600": "Under 1600\n(2025 models solve\nboth types)", "1600-2099": "1600\u20132099", "2100-2599": "2100\u20132599\n(2025 models solve\nonly the first type)", "2600+": "2600+"}
ax.set_xticklabels([lab[b] for b in d.dband], fontsize=9)
ax.set_xlabel("Problem difficulty (strong-player yardstick)")
ax.set_ylabel("Rating-point gain, 2025\u20132026 vs 2021\u2013Aug 2024")
ax.set_title("Gain on problems above the player, by problem type and difficulty (players under 2100)", fontsize=10.5, loc="left")
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e5e5e5", lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "fig5_types.png", dpi=200)
