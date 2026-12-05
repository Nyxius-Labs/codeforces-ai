# Forward test, written 2026-12-05 before any of its data exist

**Purpose.** Every change in the paper happens between late 2024 and mid 2025, so a reader can always point to something else that changed then. This test makes a prediction about rounds that have not yet been held.

**Basis.** In 2025, models solved problems on knowledge- and logic-heavy topics much better than problems on observation-heavy topics (games, greedy, constructive, interactive) of the same difficulty (LiveCodeBench Pro, arXiv 2506.11928). Players rated 1900 to 2099 gained more on the first kind (paper, Section "Topics models solve well and badly"; `output/tags_implied.csv`: +57 rating points, s.e. 26, problems 0-400 above the player, rounds from 20 Jan 2025 to Nov 2026 against Jan 2021 to Aug 2024). If that gap comes from model help, it should shrink once models become good at the second kind of problem.

**Measuring model ability on weak topics.** Each quarter from 2026Q4, take every problem in the LiveCodeBench Pro per-problem verdicts (`code/fetch_lcbpro.py`) that (a) has a model-weak topic tag by the paper's rule and (b) has an official Codeforces rating from 1900 to 2499. W_q = share of these problems solved by the best model public at the start of quarter q (best = highest share in that quarter). Baseline: W for problems from rounds in 2025.

**Trigger.** The test runs on the first two full quarters after W_q first exceeds W_2025 + 0.25, or on 2027Q3-2027Q4 if that never happens (then it is reported as a test without a trigger).

**Outcome and estimate.** Exactly as in `code/causal_tags_implied.py`: implied rating gain on model-friendly minus model-weak problems, players rated 1900 to 2099 (established), problems 0 to 400 points above the player, each kind of problem with its own 2021-2023 solve curve, bootstrap over rounds (200 draws). Gap_test = the difference in the trigger quarters; Gap_base = +57 (the paper's estimate).

**Prediction.** Gap_test < Gap_base, one-sided test at 5% using the bootstrap distribution of Gap_test - Gap_base (both bootstraps combined in quadrature). Players rated 2100 and above: no change (two-sided, 5%).

**What would count against the paper.** Gap_test at or above Gap_base after the trigger, or an equal change among players rated 2100 and above.

**Data note.** The per-problem verdicts come from an undocumented interface. If it stops serving data, the fallback is any public per-problem source with the same fields; the source used will be stated. The Codeforces data come from `code/fetch.py` as before.
