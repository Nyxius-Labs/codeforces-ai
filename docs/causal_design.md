# Two added causal designs

Written 2026-12-04, before either design was estimated. The existing results (`docs/design.md`, README) rest on timing: almost everything changes between late 2024 and mid 2025. These two designs use variation that a change in the rating scale, in who enters, or in problem setting cannot produce.

A third design was tried first and dropped before any estimate: comparing players just below and just above the rating line of Div. 3 (1600), Div. 4 (1400) and Educational (2100) rounds, where players above the line take part unrated. The public API no longer returns unrated rows (`contest.standings` refuses `showUnofficial` for non-admin users since 2026), so the comparison group is not observable.

## A. Problems that models solve well versus badly

**Idea.** If low-rated players gain because of model help, they should gain most on the problems models solve well, compared with problems of the same difficulty that models solve badly. A drift of the rating scale, a change in who enters, or players simply getting better moves all problem types of a given difficulty together.

**Which problems models solve well.** The classification is taken from LiveCodeBench Pro (Zheng et al. 2025, arXiv 2506.11928, Table 2 and Finding 1), which graded 2025 models on recent Codeforces problems by topic. Models do well on "knowledge-heavy" and "logic-heavy" topics and badly on "observation-heavy" ones, and o4-mini-high falls to about 1500 on interactive problems. Mapped to Codeforces tags:
- Model-strong (knowledge or logic): data structures, trees, graphs, dfs and similar, shortest paths, dsu, implementation, two pointers, number theory, combinatorics, math, dp, strings, bitmasks.
- Model-weak (observation): games, greedy, constructive algorithms, interactive.
- Not classified: everything else (binary search is listed both ways in the paper and is left out).

A problem's model fit is (strong tags − weak tags) / classified tags, between −1 and 1. Main treatment: **model-friendly** = fit > 0. Robustness: the continuous fit; dropping greedy (very common); interactive only.

**Sample and outcome.** Yardstick cells (problem × 100-point rating bin; `cells_scored.csv`), problems harder than the player (yardstick difficulty above the player's rating), established players under 2100. Outcome: excess solve rate (solves minus those predicted by the 2021–2023 curve given player rating and yardstick difficulty), and the fast-solve rate.

**Equation.** Weighted by contestants, clustered by round:

  y = β · Friendly × Post + γ · Friendly × rating bin + FE(rating bin × difficulty bin) + FE(rating bin × month) + ε

Post = rounds from 20 January 2025 (DeepSeek R1, first free reasoning model). Month × rating-bin effects absorb drift and composition for each rating level in each month. β is the extra gain on model-friendly problems. Event-study version: Friendly × half-year, base 2024H1. Second version replaces Post with the frontier (`Inside`, problem difficulty at or below the best public model at the date), giving a triple difference: Friendly × Inside.

**Prediction.** β > 0 for players under 2100, largest for under 1400 and new accounts; flat before 2024H2; about zero for players rated 2100+ (placebo group).

## B. Model outages during live rounds

**Idea.** If players use chat models during rounds, their solves of problems above their level should fall in the minutes the models are down, relative to strong players in the same round and to the same minutes of other rounds.

**Events.** From the incident list built for the AI outages paper (`~/ext/ai-reliability/monitor/data/incidents.csv`, provider status pages). Rule: OpenAI, Anthropic or DeepSeek incident, impact major or critical, title naming an error, outage or degradation, on the consumer chat product (ChatGPT, claude.ai, DeepSeek web or app), lasting at most 6 hours, that starts or ends during a rated round so that at least 15 minutes of the round are outside it and at least 15 inside it. Treated period: rounds from 20 January 2025. Placebo period: the same rule for rounds from January 2023 to August 2024, when chat models could not solve problems above most players' level.

**Unit and outcome.** Each accepted solve by a contestant in the event round or in a control round (same division type, within 180 days, no qualifying incident). y = 1 if the solve time falls inside the outage window (the same clock minutes are used in control rounds). Low = player rated under 1900 solving a problem whose official rating is at least 200 above their own; comparison = all other solves in the same round.

**Equation.** Clustered by round:

  y = β · Low × Event + FE(round) + FE(Low × stack) + FE(problem position × stack) + ε,

stacked over events (a stack is one event round with its control rounds, all using that event's window). β < 0 means low-rated players' above-level solves move out of the outage window. A second outcome counts how many above-level solves per low-rated contestant fall in the window.

**Limits written in advance.** About 8 to 12 events; players can switch to another model during an outage, which biases β toward zero; solve times are those of the accepted submission only.

## C. Problems that models actually solved (added 2026-12-04, before any per-problem model data was downloaded)

**Why.** Design A uses topic labels as a proxy for what models can do. The topic test was informative only for players rated 1400-2099 and could not test players under 1400, because below about 1500 models solve every topic. Published benchmark results that record, problem by problem, whether a model solved it give a direct measure at every difficulty, including the problems players under 1400 attempt.

**Treatment.** For each Codeforces problem p in a public benchmark, ModelSolved_p = 1 if the benchmark reports that models public by mid-2025 solved it. Rule: use the strongest models in the source that were public by mid-2025 (o3-mini, o4-mini, DeepSeek-R1, o3, Gemini 2.5 Pro or the closest available), pass@1 if given, else the source's own solved flag; a problem counts as solved if the majority of those models solve it (with two models, if either does). If a source gives only one model, use it. The exact models are fixed when the source is chosen, before merging with Codeforces outcomes, and written into the code header.

**Sample.** Problems in the benchmark that also appear in our rounds and have a yardstick or official pre-2024 rating. Benchmarks mostly cover recent problems, so the comparison is within the later period: later-period problems that models solved versus later-period problems of the same difficulty that they did not. The earlier-period counterfactual comes from the 2021-2023 solve curve, the same curve for both groups, since pre-period solvability is not observed for the same problems; the test is the difference between groups in the gain over the common curve.

**Outcome and equation.** Cells of problem x 100-point rating bin, problems above the player. Main outcome: implied rating gain (uniform shift explaining solves under the 2021-2023 curve), computed separately for ModelSolved = 1 and 0 problems; test = difference, bootstrap over rounds. Second outcome: excess solves per attempt, regressed on ModelSolved with rating-bin x difficulty-bin and rating-bin x month effects (difficulty measured by the yardstick where available, otherwise the official rating).

**Prediction.** Difference > 0 for players under 1400, 1400-1899 and 1900-2099, and for new accounts; about zero for players rated 2100+ on problems below their level. If the difference is zero for players under 1400, the paper reports that their gains are not tied to what models can solve, which favors rating deflation for that group.

**Threat.** Benchmark solvability may correlate with features that make problems easier for humans too, beyond the difficulty measure (e.g., standard techniques). Check: the same difference in the pre-period for the subset of benchmark problems from before September 2024, if the source covers them (should be about zero); and the difference among players rated 2100+.
