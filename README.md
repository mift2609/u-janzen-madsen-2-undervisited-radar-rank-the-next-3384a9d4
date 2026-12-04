# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout". `main.py` (Python 3.13, pure stdlib, offline) reads a snapshot
of game records from `/input/<id>.in` and writes a ranked shortlist of at
most 10 game ids to `/output/<id>.out` — the games under 25,000 total
visits most likely to pass 100,000 total visits within the next 30 days.

## Approach

A logistic-regression model fitted on the 12 public practice snapshots
(2,300+ eligible games, 68 known breakouts) scores every eligible game.
Features per game: current scale (log visits, recent daily levels),
momentum (log recent-vs-previous ratios, least-squares and robust
3-day-mean slopes of log daily visits), staying power (favorites ratio,
average session length), age, spike shape (peak share, days since peak),
the growth multiple still needed to reach 100k, a damped geometric
30-day projection, and two platform-wide features (median daily drift
and level) that identify quiet vs viral weeks.

Picks are the games scoring >= 0.15, surest first; the list length adapts
to the expected number of breakouts (sum of probabilities, +2, capped at
10). A confidence gate returns an empty list when no game clears 0.15 —
weeks where nothing breaks out pass only with an empty answer.

Leave-one-snapshot-out validation on the practice set: 10 of 12 weeks at
or above the 0.4 pass bar (all 3 no-breakout weeks answered empty), and
the bundled example is matched exactly. Runtime is ~0.01 s per snapshot,
fully deterministic.
