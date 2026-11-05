# UCL 2026-27 Forecasting Model

A pre-tournament forecast of the 2026-27 UEFA Champions League from a frozen
information set: an Elo rating system with cross-league calibration, a Poisson
match model, and 50,000 Monte Carlo tournaments played through the actual UEFA
rules. Candidate improvements were evaluated by forward chaining over five
seasons against a pre-declared primary test with a cluster bootstrap. Ten
candidates were tried: six returned nulls, one was significantly worse than the
baseline, and three were accepted - a pre-season squad-value covariate, then
shot-based GAP ratings, and then a per-competition European goal scale
(candidate C), accepted on its pre-declared European **scoreline** metric under
the two-way cluster rule. Candidate C was **promoted on 2026-11-02** with the
matchday-3 update, so the published model is now `model-v3`. Matchday 3 and
everything before it was published under v2 and the record stays v2's: those
forecasts are in `live/2026-27/archive_v2/`, their scores in
`matchday_k_evaluation.csv`, and v3's score for the same matches is filed
beside them as `matchday_k_evaluation_v3.csv`.

Cutoff: **2026-09-07**, the day before Matchday 1.

**[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** is the full mathematical
specification: the Elo update and the Davidson association offsets, the Poisson
GLM and its fitted coefficients, the scoreline matrix with the Poisson-sum and
Skellam closed forms, the GAP shot ratings and the Elo-residual step, the
simulator, the evaluation metrics, the bootstrap inference, de-vigging, and the
rejected methods with their formulas. Every formula cites the function that
implements it.

Outputs, for all 36 clubs and all 144 league-phase fixtures:

- match level - home/draw/away probabilities and the scoreline distribution;
- team level - P(top 8), P(play-off, 9-24), P(eliminated, 25-36), and
  P(reach R16 / QF / SF / final / champion).

Headline numbers as published, **through matchday 3** - 54 of the 144
league-phase matches played, 50,000 iterations at the 2026-11-02 as-of date
(`live/2026-27/forecast_md3.csv`, model v3):

| club | P(top 8) | P(champion) | market |
|---|---|---|---|
| Real Madrid | 0.923 | 0.116 | 0.096 |
| Arsenal | 0.903 | 0.226 | 0.109 |
| Paris Saint-Germain | 0.888 | 0.121 | 0.127 |
| Bayern Munich | 0.688 | 0.172 | 0.109 |
| Barcelona | 0.618 | 0.114 | 0.102 |
| Manchester City | 0.493 | 0.073 | 0.090 |

The frozen pre-tournament forecast, from the 2026-09-07 information set and
before a ball was kicked, is `results/model_v3/forecast_2026-27.csv` - Arsenal
0.799 / 0.230, Bayern Munich 0.760 / 0.204, Barcelona 0.587 / 0.107. v2's own
frozen forecast stays at `results/model_v2/forecast_2026-27.csv` - Arsenal
0.786 / 0.220, Bayern Munich 0.747 / 0.200, Barcelona 0.577 / 0.104 - because
it is what v2 published, and it is what the archived candidate tests and the
pre-promotion tracking arms were scored from.

The market column is a de-vigged pre-season outright snapshot, used **only** as a
diagnostic - it never enters any objective, and it does not move with the season,
so an in-season gap mixes the model's prior with results the snapshot predates.
See [Known limitations](#known-limitations) before reading anything into it.

## Reproduce

The raw data payloads are gitignored, so the cache is rebuilt first. The three
fetch scripts under `scripts/colab/` are self-contained and were written to be
run from Google Colab, because football-data.co.uk is DNS-blocked on the
development network:

```bash
python scripts/colab/fetch_initial.py --out data/raw/football_data           # 73 files
python scripts/colab/fetch_history.py --out data/raw/football_data_history   # 55 files
python scripts/colab/fetch_current.py --season 2627 --prune-stale            # weekly refresh
```

Each writes a `manifest.json` beside the files recording source URL, UTC
timestamp, SHA-256 and size; the loaders verify those hashes on every load and
never fetch. European results, fixtures and squad values are fetched by
`scripts/fetch_data.py` and by hand from Kaggle (see
[Data sources](#data-sources-and-the-network-workarounds)).

Then:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.lock.txt -e .
.venv/bin/python -m pytest                                       # 706 tests

.venv/bin/python scripts/fit.py --season 2026-27                 # ratings + match model
.venv/bin/python scripts/simulate.py --season 2026-27 -n 50000   # the forecast, ~5 min
.venv/bin/python scripts/simulate.py --through-matchday 1        # in-season update
.venv/bin/python scripts/evaluate_matchday.py --matchday 1       # score a played matchday
```

Validation and the candidate tests (each re-runs the whole forward chain):

```bash
.venv/bin/python scripts/tune_elo.py                        # ~10 min
.venv/bin/python scripts/tune_dixon_coles.py
.venv/bin/python scripts/tune_candidate.py squad_value      # also: market, market_elo, congestion
```

Data-integrity utilities: `coverage_check.py`, `check_names.py`,
`build_fixtures.py`, `build_transfermarkt_map.py`, `validate_wikipedia.py`.

`--model elo -n 2000` reproduces the archived `elo-baseline-v0` forecast
bit-identically. Python >=3.11; numpy 2.5.2, pandas 2.3.3, scipy 1.18.1, all
pinned.

## Data sources, and the network workarounds

Two primary sources were unreachable from the development network. Neither was
worked around silently.

| source | used for | how |
|---|---|---|
| football-data.co.uk | 18 domestic leagues and closing odds | **unreachable.** Fetched from Colab by the scripts in `scripts/colab/` into three cache directories, each with its own `manifest.json`. Loaders are **cache-only**, verify every hash, and refuse a filename that appears in two caches. |
| ClubElo API | ratings at a date | **source-side outage.** Replaced by an Elo system replayed from results; `data/clubelo.py` remains as an optional cross-check. |
| openfootball (GitHub) | UCL/UEL/UECL results | reachable; Football.TXT parser, with dates resolved against each file's declared window (group-ordered files otherwise push later groups into the wrong year). |
| Wikipedia | European results openfootball lacks; 2026-27 fixtures | wikitext parser, validated against openfootball before use: **342 of 342 matches identical** on teams, date, score, a.e.t. and penalties (`scripts/validate_wikipedia.py`). |
| UEFA regulations (PDF) | Article 18 tiebreakers, Article 19 bracket rules | the PDF has no text layer in the usual sense; the text was recovered by decoding its glyph encoding (ToUnicode CMaps plus the standard glyph order). Articles 18 and 19 were read that way and are quoted in the code. **Annex B was never readable** - it is a diagram - so the bracket structure was derived from the observed 2024-25 and 2025-26 brackets, which agree exactly, and the tests assert the result is a legal draw. |
| Kaggle `davidcariboo/player-scores` | Transfermarkt squad values | manual fetch, cache-only with a manifest. Frozen: see limitations. |
| maltafootball.com | outright odds, 2026-08-18 | 27 of 36 clubs priced, overround 1.3078, de-vigged by proportional normalisation. |

Domestic coverage is 18 leagues: 11 "main" leagues with one file per division
and season, held from **2016-17** onward, and 7 "extra" leagues whose single
file per country reaches back to **2012**.

Club names across five sources are reconciled by one explicit mapping table
(`data/raw/team_names.csv`), built by **exact matching after normalisation only**
- no fuzzy or substring matching - with the remainder reviewed by hand. Three
standing checks run over it: an unmapped second spelling of a mapped club (A),
one club resolving to two ids (B), and two names merged into one id appearing on
opposite sides of the same match (C). They have caught real splits
(Bayern München / Bayern Munich, Monaco, Vaduz) that would otherwise have been
fitted as separate clubs.

## Leakage discipline

The output of the project is an out-of-sample number, so no-look-ahead is
enforced structurally rather than by care.

- There is no global cutoff read inside loaders. A frozen `SeasonConfig` per
  season carries its own `cutoff_date`, and **every loader takes the cutoff as an
  explicit argument**.
- `assert_no_lookahead` fails on a row dated **on or after** the cutoff (not
  merely after it); `filter_to_cutoff` is the only way data enters a fit.
- Association offsets are **refitted at each season's own cutoff** - reusing one
  set across folds would leak the future without touching the replay at all.
- `tests/test_leakage.py` asserts that no match on or after the cutoff reaches
  any of the three fitted stages: the offset MLE, the Elo replay, the match model.
- Squad membership is reconstructed from *appearances*, never from
  `players.csv.current_club_id`, which reflects today and would leak every
  transfer since. A test asserts an earlier as-of is unmoved by later data.

## Ratings: Elo plus association offsets

Elo is replayed over every cached domestic and European match, club by club:
K = 20 domestic / 25 European, home advantage 65 Elo points, classic World
Football Elo goal-difference weighting, and 0.90 regression toward the league
mean between seasons. The replay starts in 2012 as burn-in, though only the
seven extra leagues exist that early; the main leagues join in 2016-17. Home
advantage is applied **once**, in the Elo update: the match model carries it
separately in its own intercept, and applying it in both would count it twice.

Domestic leagues are disconnected graphs - a club only ever plays its own league
- so the ratings are league-relative and not comparable across borders. European
ties are the only edges between them, so an **association-level strength offset**
is fitted by a Davidson model (MLE in Elo points, with a draw parameter) on all
pre-cutoff European matches, and added to starting ratings. That is what makes
"Bodø/Glimt vs Barcelona" meaningful.

## Model v3

```
d       = (elo_home - elo_away) / 400
d_value = log(value_home) - log(value_away)        # 0 unless both clubs are valued
d_gap_m = Elo-residual GAP shot ratings, one per measure m
l       = the competition level: domestic, ucl_main or other_european

log(lambda_home) = a + h + b*d + b_value*d_value + sum_m b_m * d_gap_m
                     + c_l + (0 if neutral else g_l)
log(lambda_away) = a     - b*d - b_value*d_value - sum_m b_m * d_gap_m + c_l
```

`c_l` is a **goal scale**: it is added to both log-rates, so it multiplies both
by `exp(c_l)` and leaves the rating difference alone. `g_l` is extra home
advantage on European matches, added to the home side only and switched off at
a neutral venue exactly as `h` is - by construction, not by a caller
remembering. Domestic is the baseline, so `c_domestic = g_domestic = 0`.

At the 2026-09-07 cutoff, on 65,389 matches, log-likelihood -192,094.330:

| a | h | b | b_value | sot | shots off | corners |
|---|---|---|---|---|---|---|
| 0.16989 | 0.22654 | 0.69746 | +0.04005 | **+0.02308** | -0.00341 | -0.00301 |

| c_ucl_main | c_other_european | g_ucl_main | g_other_european |
|---|---|---|---|
| **+0.10404** | -0.03477 | +0.00396 | +0.09134 |

`c_ucl_main` of +0.10404 is a factor of **1.1096** on both UCL main-phase rates.
Model v2 is the same form with the four level terms absent; its coefficients
are `0.16951 / 0.23373 / 0.69818 / +0.04004 / +0.02331 / -0.00342 / -0.00319`,
and configuring v3 with them dropped reproduces `results/model_v2/` bit for
bit at 50,000 iterations, which is the gate promotion had to clear.

The shot term is the part of a club's GAP rating that Elo does not explain:
within each league the ratings are regressed on Elo and only the residual is
kept, because no cached match carries both shot data and two clubs from
different leagues, so raw shot ratings rank a club that dominates a weak league
above Manchester City. League quality therefore stays with Elo, where European
results have already calibrated it. `--model v1` and `--model elo` still
reproduce their archives bit-identically.

Poisson MLE on 65,389 pre-cutoff matches at **pre-match** ratings. Squad value is
a pre-season prior: the snapshot is 6 July of the season's starting year, the
staleness the frozen source imposes. Where either club is uncovered a covariate
is zero for that match - the convention the backtest scored, so the forecast is
never better informed than the test that accepted it. Coverage: squad value
reaches 32 of the 36 clubs and 79.2% of the 144 fixtures, the shot ratings 29
and 64.6%. Every covariate shifts the goal rates only; the Elo update inside the
simulation uses Elo alone.

## Simulator

50,000 Monte Carlo iterations, seed 20260907, byte-identical output on a re-run.
Each iteration plays the 144 fixtures with ratings updating **inside** the
iteration ("hot"), ranks the single table, draws the knockout bracket within the
UEFA constraints, and plays through to a champion. Extra time scales the rates to
30 minutes; shoot-outs are near coin flips with a small rating tilt.

All ten Article 18 tiebreakers are implemented in order. Two of them -
disciplinary points and the Annex D club coefficient - cannot be derived from
simulated scorelines, so a tie surviving the eighth criterion is **reported as
unresolved, never silently broken** (0 per iteration in the current run).
Tiebreakers and bracket were test-covered before the simulator was trusted.

## Validation protocol

Five seasons, 2021-22 to 2025-26, by **forward chaining**: each fold tunes on the
seasons strictly before its test season - including the choice between model
variants - and scores that season **once**. 19,188 matches, of which 1,832 are
European.

The primary test was **pre-declared** for every experiment and is the only thing
that decides acceptance: x3-weighted pooled log-loss (European matches weighted
up), frozen mode, with a **cluster bootstrap over (season, home club)**. A
mis-rated club biases all of its matches the same way, so per-match resampling
understates uncertainty; the per-match interval is reported beside it as a
sensitivity. Walk-forward mode, pure-European scoring and domestic-only scoring
are sensitivities too. **A change is accepted only if the pooled 95% CI excludes
zero.**

Two implementation defects were found *after* a test had returned a null. Both
times the fix was treated as a defect rather than a new specification, and the
re-run was declared **binding in advance** - accept if the CI excludes zero,
otherwise closed for good - with the baseline side of the comparison verified
bit-identical to the original run, so that only the covariate could have moved.

## Everything that was tried

| # | change | primary test | pooled delta log-loss | cluster 95% CI | decision |
|---|---|---|---|---|---|
| - | Elo parameters (K, K_eur, GD exponent, carryover) | weighted pooled | -0.00040 | [-0.00126, +0.00049] | **null** - defaults kept |
| - | Dixon-Coles (tau, ridge att/def, time decay) | weighted pooled | +0.00030 | [-0.00086, +0.00140] | **null** |
| 1 | market-implied ratings, standardised per league | European only | **+0.00232** | **[+0.00022, +0.00448]** | **rejected - significantly worse** |
| 1b | market-implied ratings mapped into Elo units (post hoc) | European only | +0.00031 | [-0.00172, +0.00235] | **null** |
| 4 | fixture congestion (rest days, short-rest flag) | weighted pooled | +0.00005 | [-0.00001, +0.00010] | **null** |
| 2 | squad market value, 22-25% coverage | weighted pooled | -0.00031 | [-0.00069, +0.00008] | **null** |
| 2' | squad market value, ~50% coverage (binding re-run) | weighted pooled | **-0.00099** | **[-0.00187, -0.00008]** | **accepted -> v1** |
| A | GAP shot ratings, as the Elo residual | weighted pooled | **-0.00042** | **[-0.00076, -0.00008]** | **accepted -> v2** |
| B | minutes-weighted squad value | weighted pooled | -0.00001 | [-0.00047, +0.00044] | **null** |
| C | European goal scale + home advantage, per competition | European **scoreline**, two-way | **-0.00961** | **two-way [-0.01892, -0.00087]** | **accepted -> v3** |

Negative is better. Each row is archived under `results/` with its folds, paired
losses, decision JSON and a README - including the rejections. Candidates A, B
and C were measured against the accepted model of the day (v1, then v1+A, then
v2), not against Elo: pairing a candidate that already contains an accepted term
against Elo would credit it with that term's gain as well as its own.

**Candidate C's row is not comparable with the others' deltas.** It is the only
one measured on the exact Poisson scoreline loss rather than 1X2 log-loss, and
on European matches alone, so its magnitude reflects a different and much less
compressed metric. It is also the first judged by the **two-way** interval that
has been the declared rule since milestone 8 but had no code path until this
run. On the 1X2 metric, which the other rows use, candidate C is -0.00240 on the
same matches with a two-way interval of [-0.00622, +0.00138] that does **not**
clear zero - which is why the scoreline metric was declared as the primary
before the run rather than chosen afterwards.

### How strong are the two acceptances? Not as strong as those intervals suggest

The intervals above are **one-way** cluster bootstraps over (season, home
club), the rule that was pre-declared and under which both acceptances were
made. A later analysis (`results/significance/`) re-exported the per-match
out-of-sample losses - reproducing every archived delta exactly - and resampled
them clustering on the **away** club as well. The one-way scheme treats a
club's away matches as independent of its home matches, which the frozen
ratings make false: the same rating error travels with the club at both ends of
a fixture.

| comparison | weekly blocks | one-way clusters | **two-way clusters** |
|---|---|---|---|
| v1 - elo | [-0.00178, -0.00018] yes | [-0.00188, -0.00009] yes | **[-0.00239, +0.00046] no** |
| v2 - v1 | [-0.00074, -0.00012] yes | [-0.00077, -0.00009] yes | **[-0.00101, +0.00016] no** |
| B - v2 | [-0.00045, +0.00041] no | [-0.00046, +0.00045] no | [-0.00076, +0.00074] no |

**Under two-way clustering neither acceptance excludes zero.** The point
estimates do not change, and both favour the newer model in **all four folds**
(a one-sided sign test p of 1/16 = 0.0625). A Diebold-Mariano test on daily
means does not reject either, though it tests a smaller quantity with much less
precision.

The honest claim for both v1 and v2 is therefore: **a small improvement,
consistent in sign across every fold, not robustly significant.** Neither
decision has been revisited - the rule was fixed before the result was seen,
and reversing it afterwards would be choosing the rule to suit the answer - and
v2 stays published because the point estimates favour it and the cost of being
wrong either way is small. **Two-way clustering is the acceptance rule for any
future candidate.**

One lead is left open and deliberately unpromoted: a variant using only shots
on target, dropping the two measures whose coefficients are small and negative,
beats full v2 by 0.00047 and clears zero under all three schemes. It was chosen
after inspecting those coefficients, so it is post hoc and would need a fresh
holdout. A single extra season cannot provide one - its two-way standard error
is about 0.00059, roughly 1.4 times the effect in question, and about eight
comparable seasons would be needed.

Three things in that table are worth more than the accepted row:

- **Candidate 1 is significantly *worse*.** Standardising market-implied strength
  within each league removes league quality from the covariate, which then
  actively misinforms cross-league matches.
- **Candidate 1b's all-matches number was -0.00081 [-0.00152, -0.00011]**, which
  excludes zero. Its pre-declared primary was European-only, where it is a null,
  so it stays a null. Pre-declaration only means something when it costs
  something.
- **Pure European log-loss is a bad objective**: tuning on it is significantly
  worse out of sample (+0.00285, [+0.00150, +0.00430]). ~500 European matches a
  season is too thin; the domestic sample carries the statistical power.

Candidate 2 reached acceptance only after two defects in the *feature* were
fixed, both found by printing the covariate and inspecting it rather than the
test statistic: a club-name mapping that matched 110 of 796 Transfermarkt clubs
(now 439, by deterministic routes, with checks A/B/C), and national-team
appearances counted as club membership - the 2026 World Cup ended eight days
before the 2026-27 as-of, so 16.3% of players had been assigned to their country,
leaving PSG at EUR 406m instead of EUR 1,362m. A null from a covariate is only
evidence once the covariate itself has been looked at.

## Weekly update

```bash
python scripts/colab/fetch_current.py --season 2627 --prune-stale   # from Colab
.venv/bin/python scripts/weekly_update.py                           # everything else
```

`weekly_update.py` is the whole cycle in one command: it checks the caches,
refreshes the league-phase page once, detects the last **complete** matchday,
re-forecasts through it, scores what was played, scores every candidate model
on the played matches, and publishes to `live/<season>/`, which is the only
directory the app reads. Beside the forecast it publishes the position matrix,
the knockout pairings, the current Elo and every remaining fixture's 1X2. The
matchday-0 copies of those are seeded from `results/model_v3/`, because the
weekly run forecasts through the latest *complete* matchday and so can never
produce a matchday-0 artefact again. It refuses rather
than guesses - mid-round, on a skipped round, on a cache collision (unless
`--prune-stale`), on a cache folder whose name is a near miss, when a main
league has no current-season results or the domestic cache ends more than 10
days before the as-of date (unless `--allow-stale`), or when a verification
check fails - and it does no work at all when the inputs are unchanged.

Those last two guards exist because a run on 2026-10-20 published a
50,000-iteration forecast whose domestic results stopped on 2026-05-24. The
refresh had unzipped into `football_data_current ` - one trailing space, from
the zip's own file name - so the loader read that cache as absent, which is a
legitimate state for it, and the previous day's prune had already moved the
2026-27 files out of the main cache. Every other check passed and the only sign
was the word "absent" in the integrity listing.

The information set is an **as-of date**, not a hard-coded cutoff: all cached
matches before it are applied, played UCL matches are fixed at their actual
scores, and every forecast prints what each source actually knew:

```
source                         status                  cached_to    used_to
domestic/football_data         present                 2026-09-21   2026-09-21
european/wikipedia             present                 2026-09-10   2026-09-10
squad_value/transfermarkt      frozen (source paused)  2026-06-28   2026-07-06
```

v1, v2 and v3 are all scored prospectively on this season's matches from the
same frozen cutoff information set (`live/<season>/model_tracking.csv`, shown on
the app's Played matches page) as **monitoring, not a gate**: the paired
standard error is 0.004 after matchday 1 and will be roughly 0.0014 over all 144
league-phase matches, still about three times the effect the backtest resolved.
This season cannot choose between them. Through matchday 3, over 54 matches, v3
leads v2 by 0.0121 in log-loss with a standard error of 0.0043. That is the
right sign and about the right size, but candidate C was motivated partly by
**this season's** goal rates, so it is not independent evidence - it is the
in-sample reading of the thing the term was built to fix.

Results refresh weekly (UCL from the Wikipedia league-phase page; domestic
through the Colab fetch). **Squad value cannot be refreshed** - its `used_to`
stays at 2026-07-06 while the others advance, visibly, in every run.

## Local app

A single-user Streamlit app over the published forecasts, built mobile-first.
Nine pages behind a top tab bar: the state of the season, the title race, the
projected table, the next matchday's 1X2 probabilities, paths to the final,
movement across matchdays, the played matches scored against a uniform
baseline, the information set with the update button, and a page per club.

Tapping a club anywhere opens its page - a link to `club?club=ARS`, since
Streamlit cannot set a widget from inside injected HTML. That is a full page
load, which empties the session, so the pinned club travels in the address
beside it; a pinned club shows at the top of the home screen, and saving the
page to a phone's home screen is what makes the pin outlive the browser
session. Nothing is written and there are no accounts.

Three pages are built on artefacts the simulator always computed and threw
away. The **projected table** is P(finishing position) for all 36 clubs: the
counter behind `mean_position`, which was averaged and discarded 50,000 times a
run. **Paths to the final** is P(club A meets club B in round R), recorded from
the pairings `run_knockout` used to flatten into a list of names. It is
deliberately not a filled-in bracket: the draw is re-made inside the Article 19
constraints in every iteration, so "the most likely club in bracket slot 3"
would be a number with no referent. The seeding ladder shown beneath it is the
regulation rather than a simulation, which is the part the real draw will slot
into. Both artefacts are tested against the forecast they ship beside - summing
the position matrix over 1-8, 9-24 and 25-36 reproduces the three published
band probabilities, and summing a club's opponents in a round reproduces its
published stage probability, both exactly.

Probabilities are drawn as cards with horizontal stacked bars rather than wide
tables, because a table is the one Streamlit layout that does not reflow on a
phone. Each fixture card also carries the expected goals, P(over 2.5) and the
favourite's chance of winning by three or more: the modal scoreline is 1-0, 1-1
or 2-0 for most fixtures however lopsided they are, so on its own it hides the
difference between a close game and a rout. Those three come from closed forms
on the same Poisson rates - the sum of two Poissons for the total, the Skellam
law for the margin - and are tested against sums over the scoreline matrix.
Tapping a fixture opens the whole scoreline distribution as a grid. It runs 0-4
goals each way with a fifth band gathering five or more, whose mass is the
exact Poisson survival function: a bare 0-4 grid holds only 85% of the mass on
a one-sided fixture, and a grid of percentages that visibly does not add up
would be worse than one extra band.

Clubs are identified by three-letter codes on badges in their own kit
colours - no crests or logos. Every badge is checked to WCAG AA (4.5:1) by test,
and because a dozen of these clubs play in near-identical reds and yellows, two
badges in one card switch the away side to an outline whenever the colours are
too close to tell apart.

```bash
python3 -m venv .venv-app
.venv-app/bin/python -m pip install -r requirements.app.lock.txt -e .
scripts/run_app.sh            # http://localhost:8501
scripts/run_app.sh --lan      # also reachable from a phone on the same Wi-Fi
```

Streamlit lives in its own `.venv-app` so `requirements.lock.txt` stays exactly
the model's environment; `weekly_update.py` always runs the pipeline with
`.venv/bin/python` whichever interpreter serves the UI. The app only reads
`live/` and `results/model_v3/`, and a test asserts that running any page
changes no file under `live/`, `results/` or `outputs/`.

Page switches re-read the published CSVs rather than caching them: the whole of
`live/` is 72KB and all eight loaders together take 3.3ms, so a cache would
save nothing measurable and would add a way to serve a stale forecast after an
update.

The theme is dark, set in `.streamlit/config.toml`, which overrides the
viewer's own light/dark preference by design. Those colours mirror
`src/ucl/webapp/palette.py`, and a test asserts the two agree so the chrome and
the hand-drawn cards cannot drift apart.

The suite runs in both environments: `.venv` covers everything but the Altair
and AppTest modules, which skip there and run under
`.venv-app/bin/python -m pytest` - 791 tests in all (740 of them in `.venv`).

**`--lan` serves the app unauthenticated to every device on the network.** The
pages give nothing away, but the update button starts a five-minute job
and, with its prune box ticked, deletes cached raw data. Put an `update_token`
in `.streamlit/secrets.toml` (gitignored) and the button goes behind it; omit
`--lan` and the app is localhost-only.

## Known limitations

1. **The model sits above the market on four clubs, for two different
   reasons.** Sporting CP (2.49x the bookmaker's de-vigged P(champion)) and
   Porto (1.96x) fit a known Elo pathology: a club that dominates a weak league
   accumulates rating against weak opposition, and the association offset
   corrects the league's level but not the within-league inflation. Arsenal and
   Bayern Munich do **not** fit that explanation - both play strong domestic
   leagues - and the cause there **is not established**, though part of it was
   the benchmark: see (2).
2. **Favourite-longshot bias in the benchmark is now measured, not assumed.** A
   second market - Kalshi prices observed 2026-08-13, read from a public article
   (`scripts/compare_markets.py`) - lets the two be compared where both quote a
   club. They agree within a few percent on the favourites (PSG 0.99, Real
   Madrid 1.00, Manchester City 0.98 as a ratio of raw implied probabilities)
   and diverge sharply on the longshots, where the bookmaker's raw prices are
   roughly twice the exchange's (Aston Villa 0.51, Napoli 0.51, Dortmund 0.61).
   The bookmaker's 30.8% margin is concentrated in the longshots, so
   **proportional de-vigging - which assumes it is spread evenly - removes too
   little from the favourites.** Against raw prices rather than de-vigged ones,
   Arsenal reads 1.83x the exchange and 1.61x the bookmaker, not 2.10x. Some of
   gap (1) was the de-vig method.
   The exchange is **too thin to replace the benchmark**: of 29 clubs listed, 16
   are quoted only as "under 1 cent" and 7 of the 36 are absent, leaving 13
   usable prices against a pre-declared minimum of 15. The maltafootball
   snapshot stays the headline benchmark, with its 9 unpriced clubs holding ~1%
   of model probability, so every de-vigged number there reads ~1% high.
3. **Squad values are frozen at 2026-07-06** and cannot be refreshed while the
   source is paused. For 2026-27 the feature describes end-of-2025-26 squads: it
   knows nothing about the summer window.
4. **The accepted covariate covers about half the data.** 48-57% of European
   matches in the backtest had both clubs valued (79.2% of the 144 league-phase
   fixtures, 32 of 36 clubs). The rest fall back to Elo, so the measured effect is
   diluted, and the acceptance should be read as "at half coverage". LASK and
   Viking have no appearances in the membership window; Sabah and Slovan
   Bratislava are absent from the source entirely.
5. **The accepted effect is small and the interval is tight to zero** (upper
   bound -0.00008). It is stable across bootstrap draws and seeds, but it is one
   covariate clearing one pre-declared bar, not a large improvement.
6. **Two Article 18 criteria are not simulatable** (cards, Annex D coefficient),
   so a surviving tie is reported rather than resolved.
7. **Rest days are computed from the matches held in the cache** - 18 leagues
   plus European competition. A club playing an uncached domestic cup tie looks
   rested, which biases the congestion covariate toward zero and makes that null
   weaker evidence than the others.
8. **No xG.** No maintained free source covers the backtest window;
   football-data has begun shipping xG columns, but only 353 matches carry them
   at the cutoff.
9. **The goal scale is domestic, and the draw rate is too high.** Only 9.8% of
   the 65,389 fitted matches are European, so the intercept is set by domestic
   football at 2.775 goals a match. The 36-team UCL league phase scored **3.32**
   over the 288 matches of 2024-25 and 2025-26, with 64.6% over 2.5 and 14.9%
   draws, against the model's 2.82, 53.5% and 22.6%. This is not only a
   scoreline-display issue: the simulator draws from these rates, so excess
   draws compress points and goal difference and that feeds P(top 8) and the
   play-off band. A single 1.165 scale would fix goals and over-2.5 and close
   about a third of the draw gap; the rest is the independent-Poisson form, and
   the Dixon-Coles null that would have caught it was measured on the pooled
   sample, never on European matches alone. See `docs/METHODOLOGY.md` §3.
   **Candidate C addresses this limitation and was promoted to v3 on
   2026-11-02**, so the numbers published above carry a reduced version of it
   rather than the full one. The fitted UCL main-phase scale is 1.110, not the
   1.165 that would land goals on target, and it moves the European draw rate
   only 0.2326 -> 0.2251 against 0.1943 observed. On the matchday-4 fixtures
   the switch raises mean goals 2.810 -> 3.140 and over-2.5 0.531 -> 0.605,
   and lowers P(draw) by 0.0169 in every one of the 18 matches - so the goals
   and over-2.5 gaps are largely closed and roughly a quarter of the draw gap
   is. **The rest of the draw excess is the independent-Poisson form and is
   still there**, which is why this stays on the list. See
   `results/candidate_euro_scale/` and the open lead on a European-specific
   slope in `docs/METHODOLOGY.md` §3.
10. **Through 72 matches this season the gaps in (9) are wider than the
   history that motivated the fix, and the 1X2 forecast is under-confident.**
   An in-season observation, recorded here as monitoring. **Nothing in the
   model was changed for it.** Over matchdays 1-4, scored from the frozen
   2026-09-07 information set so that only the model differs:

   | | observed | v2 | v3 | v3 closes |
   |---|---|---|---|---|
   | draw rate | 0.097 (7 of 72) | 0.226 | 0.210 | 12.1% of v2's gap |
   | goals per match | 4.042 | 2.827 | 3.132 | 25.1% |
   | over 2.5 | 0.750 (54 of 72) | 0.535 | 0.603 | 31.8% |
   | home win rate | 0.556 (40 of 72) | 0.452 | 0.461 | 9.4% |

   So v3 moves every one of them the right way, in about the ratio candidate C
   predicted - most of the over-2.5 gap, a quarter of the goals gap, little of
   the draw gap, because a symmetric scale disperses the Skellam difference
   only weakly. But the season is running beyond even v3: goals per match is
   **3.8 SE** above v3's mean rate (SE 0.239), 7 draws in 72 is binomial
   p = 9.3e-03 against v3, and 54 over-2.5 in 72 is p = 6.5e-03. Landing goals
   on 4.042 would take a **1.290** scale on top of v3, against the **1.110**
   that was fitted. The home-win shortfall is the same sign as the backtest's,
   and it is where nearly all of the surplus draw mass belongs: of v3's 0.113
   of over-predicted draws, 0.094 is home wins and only 0.019 away wins.

   The 1X2 calibration says the same thing from the other side. Binned over
   all 216 published probabilities, the [0.20, 0.35) band - which is where
   almost every `p_draw` sits - came in at 0.149 observed against 0.256
   predicted, and both bands above 0.35 came in high. Split by outcome: draws
   7 against 15.8 expected, home wins 40 against 32.6, away wins 25 against
   23.6. The picks are the clearest symptom: **55 of 72 correct against 39.9
   expected** (Monte Carlo P(>=55) = 0.00015). The model's *ordering* of the
   fixtures is much better than its *confidence* in them, which is what an
   excess draw mass does to a 1X2 triple.

   Four reasons this is not evidence for a model change. It is 72 matches of
   one season, and three results (Lens 1-9 Como, LASK 3-6 Liverpool, PSG 6-1
   Slovan Bratislava) carry a visible share of the goal total. The three
   outcomes of a match are mutually exclusive rather than independent trials,
   so the per-outcome figures are indicative, not tests. It points the same way
   candidate C was motivated by - and candidate C was motivated partly by this
   season's rates - so it confirms a prior rather than testing one. And the
   standing acceptance rule is a two-way clustered interval on the backtest,
   which this is not. **Model development is closed**; the open lead on a
   European-specific slope `b`, which would lower P(draw) and raise P(home) for
   the stronger side at once, remains where it is in `docs/METHODOLOGY.md` §3,
   post hoc and needing a holdout that played no part in generating it.

## Layout

```
src/ucl/
  config.py          SeasonConfig, cutoffs, Elo constants, seed
  data/              cache-only loaders, name mapping, cutoff guards, manifests
  models/            elo.py, poisson.py, covariates.py (v1), dixon_coles.py, market.py
  sim/               league_phase.py, tiebreakers.py, bracket.py, knockout.py
  backtest.py        forward chaining, paired losses, cluster bootstrap
  evaluate.py        log-loss, RPS, Brier, calibration
  webapp/            logic behind the local app: palette, clubs, cards, charts,
                     nav (URLs), opponents (knockout pairings)
                     (no Streamlit imports but one)
scripts/             17 entry points: fetch, fit, simulate, backtest, tune_*, build_*,
                     check_*, export_club_inputs, weekly_update
scripts/colab/       the three football-data fetch scripts, run outside this network
app/                 Streamlit entry point and its nine views
tests/               791 tests (740 in .venv, all of them in .venv-app)
results/             one archived folder per experiment, accepted or rejected
live/<season>/       what the weekly update publishes, and all the app reads
data/raw/            hand-fetched caches with manifests (payloads gitignored)
```

Tags: `elo-baseline-v0` (the Elo-only reference), `model-v1`, `model-v2`,
`model-v3` (current).

## How this was built

Specification, design decisions, data decisions and review by **Cem Erhun
Günay**, with Claude Code as the implementation agent. The validation protocol,
the pre-declared tests and the binding re-runs were set by the author; the
milestone-by-milestone working rules are in `CLAUDE.md`.
