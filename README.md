# Undervisited Radar

[![make.fun · undervisited-radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for [make.fun's "Undervisited Radar: Rank the Next
Roblox Breakout" bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4):
given one JSON snapshot of Roblox game records, it writes a ranked shortlist
of the games under 25,000 visits most likely to pass 100,000 visits within
the next 30 days.

## How it works

`main.py` (Python 3.13, stdlib only, no network, deterministic) scores every
eligible game with a logistic model fitted on the 12 public practice
snapshots:

- **Sustained growth, not a spike.** The trend is a Theil–Sen slope of log
  daily visits, so one huge day cannot fake a trend; a last day far below
  the peak counts against the game. The trend is projected 30 days out and
  compared with the visits still needed to reach 100,000.
- **New launches** (≤ 3 days of history) have no usable slope, so they are
  scored from their last-day level at a prior typical-grower slope.
- **Staying power** adjusts the score: favorites share, session length,
  and trend consistency.
- **Adaptive shortlist.** The length maximises the expected checker score:
  short on quiet weeks (2–4 breakouts), the full 10 on viral weeks.
- **No-breakout weeks get an empty list**, detected from the platform
  itself: when the whole platform's daily visits end the fortnight below
  where they started (and the last week trails the previous one), nothing
  is breaking out.

## Running it

```sh
# the grader's way: one case per file in /input, one answer per file in /output
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py

# single case
python3 main.py snapshot.in answer.out

# stdin/stdout (dev only; the grader reads the file, not stdout)
python3 main.py < snapshot.in
```

## Local results (dev pack, official checker + scorer)

| case | score | bar 0.4 |
|---|---:|---|
| ex1 | 1.0000 | pass |
| p01 (quiet) | 0.2346 | fail |
| p02 (quiet) | 0.6367 | pass |
| p03 (quiet) | 0.7654 | pass |
| p04 (normal) | 0.6013 | pass |
| p05 (normal) | 0.6367 | pass |
| p06 (normal) | 0.4666 | pass |
| p07 (viral) | 0.6431 | pass |
| p08 (viral) | 0.9364 | pass |
| p09 (viral) | 0.6835 | pass |
| p10–p12 (none) | 1.0000 each | pass (empty list) |

Official scorer: **92 / 100 dev points, 12 of 13 cases pass**.
Leave-one-case-out (honest out-of-fold estimate, before the final fit):
11/12 practice cases pass at 0.4, 12/12 at 0.2, 10/12 at 0.6.
p01 is the known weak case: a quiet week with 2 breakouts, one a
3-day launch whose first days decline; it still passes at the 0.2 bar.

Runtime is ~0.1 s per case (cap 2 s), output is byte-identical across
runs, and degenerate inputs (empty snapshot, no eligible games, malformed
JSON) safely yield `{"ranked":[]}`.
