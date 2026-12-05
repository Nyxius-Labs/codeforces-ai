# Reasoning models and the Codeforces rating

Does a Codeforces rating still measure a player's own skill after public reasoning models? This repo has the data pipeline, estimates and figures. The paper draft lives on the `paper-draft` branch (Overleaf files only).

**Status (2026-12-04):** full draft on `paper-draft` (author line not set; not compiled locally). Results in `output/` and `figures/`; every number in the paper comes from `code/export_numbers.py`.

## Main results
(final run, 2026-12-04; exact values in `output/numbers.json`)
1. **Official problem ratings moved.** A difficulty yardstick built only from the solves of players rated 2100+ matches official ratings before Sep 2024 (r = 0.95, 893 problems). Since then, official ratings of problems below 2100 fell about 90 points against the yardstick (mean gap -69 before, -157 in 2026); problems at 2100+ barely moved. So official ratings cannot measure difficulty after 2024. (`figures/fig1_rating_drift.png`)
2. **Fast hard solves rose ~7x.** Solves of problems 400+ points above the player that arrive before the median 2100+ solver: 1.9 per 10,000 attempts for players under 1400 in 2021 to Aug 2024, 13.4 from Feb 2025. The jump is in 2025Q2, when o3/o4-mini (published ratings above 2700) came out. New accounts 5.1 to 17.0; players 1400-1899 5.9 to 16.4. (`fig2_fast_hard.png`)
3. **Drift or help?** Implied rating gain (the uniform shift that explains solves under the 2021-2023 curve), later minus earlier period. Under 1400: roughly uniform, about 130 points on problems 200-800 above them and 190-210 on problems 1,000-1,400 above (difference not significant). That fits a scale drift as well as help. Rated 1900-2099: 7 points on problems at their level, about 105 on problems 400-800 above, which a drift cannot produce. New accounts: 147 points worse on easy problems, 146 better on hard ones. (`fig3_gain_profile.png`, appendix table)
4. **Model frontier.** Problems inside the frontier (difficulty at or below the best published model rating at the date) show 4.0 pp (s.e. 1.6) more excess solves than same-difficulty problems outside it, players under 2100; 4.6 (1.8) for under 1400. Placebo with the frontier three years earlier: 1.1 (1.2). The event study is flat before and rises 4-6 quarters after. But the frontier swept from ~800 to ~2700 in seven months, so this design leans on the same period.
5. **The rating still ranks players.** Round-to-round persistence of Div. 2 rank percentile for players under 1400 is 0.47 before and after. After a 150+ point gain, low-rated players now gain 170 more points over the next three rounds against 207 before (all players: 36 vs 37). The rating absorbs help into its level; what it loses is its meaning as a measure of unaided skill.
6. **Not informative:** out-of-order solves (6.2% vs 6.6% of rounds).

### Added causal tests (2026-12-04; plan in `docs/causal_design.md`, committed before estimation)
7. **Problem types models solve well vs badly.** LiveCodeBench Pro (arXiv 2506.11928) finds 2025 models strong on knowledge- and logic-heavy topics (data structures, DP, math, graphs) and weak on observation-heavy ones (games, greedy, constructive, interactive; o4-mini-high falls to ~1500 there). A drift of the rating scale moves both types equally. In rating points (`code/causal_tags_implied.py`, own 2021-2023 curve per type, bootstrap over rounds):
   - Players 1900-2099, problems 0-400 above them: +42 on model-friendly types vs -15 on model-weak, difference **+57 (s.e. 26)**. Players 1400-1899 on problems 400+ above: +186 (78). Players 2100+ (placebo): +14 (14), +2 (32).
   - Players under 1400 and new accounts: no gap (+30 (61); -82 (64)). Expected: almost all problems above them are below ~1500, where models solve both types.
   - Exploratory, added after seeing the above: by problem difficulty, the gap is ~0 under 1600 (-5, s.e. 85) and appears at 2100-2599, the band only friendly types are within 2025 models' reach: **+267 (99)**; 2100+ players there: +11 (15). The weak-type estimate in that band is noisy (612 solves). `figures/fig5_types.png`.
   - The first-written version in solve-rate levels (`code/causal_tags.py`) is reported too but mixes drift with type, because equal skill gains raise levels more where base rates are higher; it gives +2.5 pp (0.6) for 1900-2099 and -5.8 pp (2.3) for under 1400.
8. **Model outages during live rounds: null.** 14 rounds since Jan 2025 had a major ChatGPT, Claude or DeepSeek outage starting or ending mid-round (status pages; `data/external/ai_incidents.csv`). The share of low-rated players' above-level solves that fall inside the outage minutes, relative to other solves and to the same minutes of control rounds, moves by **-0.1 pp (s.e. 1.5)** on a base of 33%; leave-one-out from -1.0 to +0.5. Players can switch models, so this rules out heavy reliance on any one provider, not AI use as such.
9. **Problems models actually solved** (`code/causal_solved.py`; LiveCodeBench Pro per-problem verdicts, o4-mini or Gemini 2.5 Pro, 213 problems Dec 2024-Nov 2025, `data/external/lcbpro`). Models solved 57 of 61 problems rated <=1600, so there is almost no same-difficulty comparison for players under 1400. Players under 1400 solve +7.8 pp (s.e. 2.8) more of the model-solved problems above them (200-pt bins), +9.8 (3.3) at 100-pt bins, but -3.0 (7.9) at 50-pt bins; rating points +174 (156). Only 9 model-solved problems above them; strong players ~0. Suggestive only.
10. **Dropped design:** players just below vs above the Div. 3/4/Educational rating lines (above = unrated, no stake). The API no longer returns unrated rows.
11. **Benchmark ratings under official vs yardstick difficulty** (`code/benchmark_elo.py`; LiveCodeBench Pro verdicts, 12 models with 40+ attempts, 111 problems with a yardstick, yardstick shifted within 200-pt bins to match official ratings before Sep 2024). Yardstick rating rises **0.84 (s.e. 0.06)** per point of official rating; the top-to-bottom spread shrinks by **216 (99)**. Weak models gain (Gemini 2.5 Flash 908 -> 1,059; Claude Sonnet 4.5 1,072 -> 1,191; s.e. 80-110), GPT-5 models lose 60-65 (GPT-5.2 2,681 -> 2,616, s.e. 22). Our own MLE ratings on common problems, not the benchmark's published numbers. `figures/fig6_benchmark.png`; blog charts from `code/blog_svg.py`.
12. **Forward test** (`docs/forward_test.md`, written before its data): the +57 topic gap for 1900-2099 should shrink once models get good at weak topics; trigger and fallback dates in the file.

Identification verdict: the yardstick fixes the endogenous-problem-rating problem from the pilot. The strongest evidence is the fast-solve mark (sharp break, does not depend on rating levels) and the rising gain profile for players at 1900-2099 and for new accounts. For players under 1400 the data cannot separate help from rating deflation. All changes happen in one period (late 2024 to 2025), so timing alone cannot carry a causal claim. The problem-type test adds variation that timing and drift cannot produce, and it points to model help for players at 1400-2099 on problems above them; the outage test finds no reliance on any single provider.

## Layout
- `code/fetch.py`: public Codeforces API, all rated Div. 1–4, Educational and combined rounds, 2021-01 to 2026-11 (about 2 s per call). `code/fetch_problemset.py`: problem names.
- `code/build.py`: `data/derived/problems.csv` (per problem: solves by rating group, strong-player yardstick) and `players.csv.gz` (per contestant-round; 87 MB, not committed).
- `code/panel.py`: yardstick calibration (`problems_y.csv`) and problem × rating-bin cells (`cells.csv`).
- `code/analyze.py`: expected-solve curve, frontier regressions, event study, placebo. `code/implied.py`: implied rating gain by difficulty. `code/behavior.py`: out-of-order and fast hard solves, persistence, reversion, composition.
- `code/figures.py`, `code/export_numbers.py`: figures and `output/tex/` (numbers.tex, tab_*.tex; not committed on main).
- `docs/design.md`: design written before the 2021–2022 data were analyzed. `docs/model_frontier.csv`: model release dates and published ratings, with sources. `docs/policy_dates.csv`.

## Reproduce
```
export PYTHONPATH=~/economics/pilots/.pylib   # pandas, numpy, statsmodels, matplotlib
make data      # ~3 h from scratch; skips rounds already on disk
make build
make results
```
`make results` alone works from the committed `cells.csv` for the yardstick parts; `behavior.py` and `export_numbers.py` need `players.csv.gz` from `make build`.

To refresh the paper: copy `output/tex/*` to the root of the `paper-draft` branch and `figures/*.png` to its `figs/`. Never merge the branches.

## Publishability
- **Variation:** the arrival of public reasoning models (Sep 2024 to Apr 2025), problem difficulty measured by a yardstick that cheating cannot move, and player rating. The core test is the shape of the gain across difficulty, which rating drift cannot produce.
- **Main threat:** all changes fall in one period (late 2024 to 2025), so the paper cannot rule out every other change at that time; it relies on the fast-solve mark, the gain profile across difficulty and the group contrasts. Rating deflation reported by the community is absorbed by treating uniform shifts as possible drift. For players under 1400, help and deflation are not separated.
- **Contribution vs the three closest papers:** Yao (2026, arXiv 2606.06253) studies AI-assisted *practice* and skill formation, linking Codeforces users to ICPC/IOI rosters, through 2025; this paper studies *rated rounds* and what the rating measures, through Nov 2026. Pan et al. (CHI 2026, arXiv 2509.15867) interview stakeholders and describe misuse; no difficulty yardstick or causal tests. CodeElo / LiveCodeBench Pro / "When Elo Lies" rate models, not humans.
- **Power:** millions of contestant-problem attempts; precision is not binding. The binding limit is identification of timing.
- **Venues:** NBER Economics of AI or Digitization meetings; then Management Science, Labour Economics, JOLE, or Information Systems Research. An AEA P&P-style short version also fits.

## X post
- **Headline:** "Codeforces players rated under 1400 now solve problems far above their level faster than most 2100+ players 7x as often as before, and the jump came the quarter o3 and o4-mini launched."
- **Post:** "We pulled every rated Codeforces round since 2021 (7M contestant-rounds). Low-rated players beating strong players' solve times on hard problems: ~2 per 10k attempts for four years, then 13+ after April 2025. Codeforces' own problem ratings drifted ~90 points easier over the same period, so you can't see it in the official numbers."
- **Figure:** `figures/fig2_fast_hard.png` (single break, easy to read). Caveat to keep in the thread: for players under 1400 we cannot separate help from rating deflation in overall solve rates.
