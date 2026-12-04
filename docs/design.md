# Design: what does a Codeforces rating measure after reasoning models?

Written 2026-12-04, before the extended 2021–2022 data were analyzed. The pilot (`~/economics/pilots/ai_codeforces`) used 2023–2026 only. It showed a rise in hard-problem solves by low-rated players, but problem ratings are set from who solves the problem, so the pilot's measure could not separate AI help from rating drift.

## 1. Question
A Codeforces rating is a public signal of problem-solving skill that employers and schools read. Since September 2024, public models can solve problems that most rated humans cannot. Using them in rated rounds is banned (rule of 14 Sep 2024, blog 133941), but the ban cannot be fully enforced. The question is whether the rating still measures the same thing: do low-rated players now solve problems they could not solve before, in the places and at the times that model capability predicts, and has performance become less persistent from round to round?

## 2. Hypotheses
- **H1 (capability frontier).** Low-rated players' solve rates rise for problems that public models can solve at the contest date, and not for problems beyond the models.
- **H2 (behavioral marks).** Out-of-order solves (a hard problem solved while an easier problem in the same round is not) and fast solves of hard problems rise for low-rated and new players after reasoning models, and more after each release that moves the free frontier.
- **H3 (signal value).** Round-to-round persistence of performance falls for low-rated players, and large rating gains revert faster.
- **Null.** Any rise is shared by strong players on the same problems (problems got easier for their rating, or the rating scale moved), with no link to the frontier.

## 3. Data
Public Codeforces API, no key. All rated Div. 1, Div. 2, Div. 3, Div. 4, Educational and combined rounds, January 2021 to November 2026 (about 650 rounds). For each round: the problems and, for each solo official contestant, the rating before and after, the rank, the problems solved, and the time of the accepted submission. `problemset.problems` adds problem names, which link problems shared by parallel Div. 1 and Div. 2 rounds.

`docs/model_frontier.csv` lists release dates and published Codeforces ratings of public models, with sources and the setting used (tools or not). `docs/policy_dates.csv` lists Codeforces policy dates.

## 4. A difficulty yardstick that cheating cannot move
Codeforces problem ratings are fitted after the round from who solved the problem. If low-rated players solve a problem with AI, its rating falls. So the problem rating cannot be used to measure difficulty after 2024.

The yardstick is the solve rate of strong players (rated 2100 or more before the round) on the same problem. These players gain little from current models on problems below their level, and they are few, visible and closely watched. The yardstick exists for problems in combined Div. 1 + 2 rounds and for Div. 2 problems that also appear in the parallel Div. 1 round (matched by name).

To express the yardstick in rating points, I fit the pre-AI (2021 to August 2024) relation between a problem's official rating and the logit of the strong-player solve rate, then predict a "yardstick rating" for every problem in every period. This rating does not depend on who else solved the problem.

A second yardstick, for all rounds, is the problem's position (A, B, C, ...) within its division, with division × position fixed effects.

## 5. Outcomes
1. **Solve rate** of players in rating group g on problem p (groups: under 1400, 1400–1899, 1900–2099; plus new accounts, defined as rated for the first time in the round or within their first six rated rounds).
2. **Excess solve rate:** observed solves minus the solves predicted by a logistic model fitted to 2021–2023, given the player's rating and the yardstick rating.
3. **Out-of-order solve:** the player solves a problem while failing a problem in the same round with a higher strong-player solve rate (easier by the yardstick). Measured per contestant-round, among players who solve at least one problem.
4. **Fast hard solve:** the player solves a problem whose yardstick rating is at least 400 points above their own rating, faster than the median strong solver of that problem.
5. **Persistence:** each contestant-round gets a performance score, the ability that best explains which problems they solved given the yardstick ratings (a one-parameter Elo/Rasch fit). Persistence is the slope of next-round performance on this-round performance, within player, by period.
6. **Reversion of large gains:** the share of a rating gain of 200 or more points that is lost over the player's next three rounds.

## 6. Variation and estimating equations
**Frontier.** Let F_t be the highest published rating of a model available at date t: either free access (`F^free_t`) or any access (`F^any_t`). A problem p in a round at date t is inside the frontier if its yardstick rating d_p ≤ F_t. The frontier jumps at each release (808 → 1650 in Sep 2024, → 2029 in Jan 2025 for free use, → 2700 in Apr 2025 for paid use, → 2463 open weights in Aug 2025, and so on), so problems at different difficulties move inside at different dates. With difficulty-bin and month fixed effects:

  y_{pgt} = β · Inside_{pt} + α_{bin(d_p)} + γ_t + ε,

for each group g, clustered by round. β compares problems of the same difficulty before and after the frontier passes them, net of month-wide shifts. The event-study version replaces Inside with leads and lags of months since the frontier passed d_p.

**Same-problem difference.** To remove problem-specific shocks, the main outcome is the gap between low-rated and mid-rated (1400–1899) solve rates on the same problem, or the excess solve rate, which already conditions on difficulty.

**Behavioral markers and persistence** are measured monthly and shown as event studies around the main release dates. These are time-series results, so they rest on the absence of other breaks at those dates; the placebos below test that.

## 7. Threats and tests
| Threat | Test |
|---|---|
| Rating scale drift (community reports of deflation; changes to how new accounts start) | Yardstick ratings do not use the rating scale after 2024; define groups by rating in a fixed pre-period and by number of rounds played; show strong-player solve rates by position over time. |
| Composition: fewer participants, more new accounts | Reweight to the 2023 mix of rating and experience; results for players seen before 2024 only (a fixed panel). |
| Strong players use AI too | Strong-player solve rates by position over time; Div. 1 players on problems far above their level as a placebo for "everyone uses AI". |
| Setters make problems harder or "AI-resistant" | The yardstick moves with true difficulty, so this is absorbed; also report yardstick-rating distributions over time. |
| Caught cheaters removed from standings | Removal lowers measured AI use, so estimates are a lower bound; report participant counts against registered counts where possible. |
| Few release dates | Fake release dates in 2021–2023 as placebos; show that the effect is tied to the difficulty band the frontier crosses, not only to time. |

## 8. Power
The data hold millions of contestant-problem cells. Precision is not the binding constraint; identification is. The design has six to eight release dates, so the effective number of events is small. The frontier design gains power from the difficulty dimension: each release moves a different band of problems inside.

## 9. What would count as a result
- **H1 supported:** β > 0 for low-rated players in the same-problem gap, rising with the frontier, near zero for problems beyond the frontier, and flat placebo releases.
- **H1 rejected:** gains equal across difficulty bands regardless of the frontier, or matched by mid-rated players. Then the paper reports that the rating still sorts players, and that the raw rise is a measurement effect.
