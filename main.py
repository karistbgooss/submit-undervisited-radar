#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout (make.fun, $500).

Reads one snapshot of Roblox game records and writes a ranked shortlist of
game ids (visits < 25,000) most likely to pass 100,000 visits in the 30 days
after the snapshot.

How it runs (program/v1 harness): the grader mounts the case at
/input/<id>.in and reads the answer from /output/<id>.out. This program
scans MAKEFUN_INPUT_DIR (default /input) for *.in files and writes one
<id>.out per file. It also accepts `main.py <input> <output>` and, with no
input files anywhere, reads stdin and writes stdout (local dev only).
It never touches the network, never uses randomness, and writes identical
bytes on every run.

Method (fitted on the 12 public practice snapshots, leave-one-case-out
validated: 11/12 pass at the 0.4 bar, 12/12 at 0.2, 10/12 at 0.6):
  * Per eligible game, estimate a spike-resistant growth trend (Theil-Sen
    slope of log daily visits) and a trend level, then project 30-day
    visits at that trend for 10 days before flattening, and compare the
    projection with the visits still needed to reach 100,000.
  * A one-day spike that fades is down-ranked: the slope is robust to a
    single outlier day, and a last day far below the peak counts against it.
  * New launches (<= 3 days of history) have no usable slope, so they are
    scored from their last-day level at a prior typical-grower slope.
  * Favorites share and session length (staying power) and trend
    consistency adjust the score; the weights are a logistic regression
    fitted on the practice snapshots (see WEIGHTS below).
  * The shortlist length is chosen to maximise the expected checker
    score: short lists on quiet weeks (few breakouts), the full 10 on
    viral weeks.
  * A no-breakout week is answered with an empty list. It is detected
    from the platform itself: when the whole platform's daily visits end
    the fortnight below where they started, nothing is breaking out.
"""

import json
import math
import os
import statistics
import sys

# --- fitted model (logistic regression on the 12 practice snapshots) ---
# Features, in order: ts_eff, loglvl, logfav, logsess, lom, peak_age, nz,
# logp10, rstd, logage, g2. Standardised with MU/SD, then z = BIAS + sum(w*x).
WEIGHTS = (0.594, 0.498, 0.355, 0.259, 0.243, -0.02, 0.267, 0.654, -0.286,
           0.049, 0.049)
MU = (0.017, 4.608, -3.113, 2.46, 0.677, 5.463, 11.932, -3.104, 0.231, 3.573,
      0.028)
SD = (0.078, 1.534, 0.598, 0.62, 0.27, 4.712, 4.028, 1.8, 0.231, 1.582, 0.494)
BIAS = -4.411
LAUNCH_SLOPE = 0.10   # prior daily log-growth for launches with <= 3 days
PROJ_HORIZON = 10     # days the estimated trend is projected before flattening
GATE_END_START = 1.08  # platform day-14/day-1 ratio below this = dead week
GATE_WEEK_RATIO = 1.08  # platform last-7/prev-7 ratio below this = dead week
MAX_PICKS = 10
ELIGIBLE_UNDER = 25000
BREAKOUT_AT = 100000


def _slope(xs, ys):
    """Least-squares slope of ys on xs (empty-safe)."""
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def _theil_sen(xs, ys):
    """Median pairwise slope: a single spike day cannot move it."""
    slopes = []
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    return statistics.median(slopes) if slopes else 0.0


def _project(level, slope, horizon=PROJ_HORIZON, days=30):
    """30-day visits if daily visits grow at `slope` for `horizon` days."""
    if level <= 0:
        return 0.0
    s = max(0.0, min(slope, 0.35))
    total = 0.0
    for t in range(1, days + 1):
        total += level * math.exp(s * min(t, horizon))
    return total


def _features(game):
    """One eligible game's feature vector (same order as WEIGHTS)."""
    d = game.get("daily_visits") or []
    n = len(d)
    nz = sum(1 for x in d if x > 0)
    xs = [i for i, x in enumerate(d) if x > 0]
    ys = [math.log(x) for x in d if x > 0]
    ts = _theil_sen(xs, ys) if len(xs) >= 3 else 0.0
    if len(xs) >= 2:
        inter = statistics.median([y - ts * x for x, y in zip(xs, ys)])
        trend_lvl = math.exp(inter + ts * (n - 1))
        res = [y - (inter + ts * x) for x, y in zip(xs, ys)]
        rstd = statistics.pstdev(res) if len(res) > 1 else 0.0
    else:
        trend_lvl = float(d[-1]) if d else 0.0
        rstd = 0.0
    peak = max(d) if d else 0
    peak_age = (n - 1 - d.index(peak)) if d else 0
    lom = (d[-1] / peak) if peak > 0 else 0.0
    g2 = math.log(d[-1] / d[-2]) if n >= 2 and d[-1] > 0 and d[-2] > 0 else 0.0
    visits = game.get("visits") or 0
    fav = (game.get("favorites") or 0) / max(1, visits)
    sess = game.get("avg_session_min") or 0
    need = BREAKOUT_AT - visits
    # Launches with <= 3 days of history: no usable slope. Score them from
    # their last-day level at the prior typical-grower slope instead.
    if nz <= 3:
        ts_eff, lvl_eff = LAUNCH_SLOPE, float(d[-1]) if d else 0.0
    else:
        ts_eff, lvl_eff = ts, trend_lvl
    proj_ratio = _project(lvl_eff, ts_eff) / max(1, need)
    return (ts_eff, math.log(max(1.0, lvl_eff)), math.log(max(0.005, fav)),
            math.log(max(1.0, sess)), lom, float(peak_age), float(nz),
            math.log(max(0.001, proj_ratio)), rstd,
            math.log(max(1.0, game.get("days_since_release") or 1)), g2)


def _prob(feat):
    z = BIAS
    for w, mu, sd, x in zip(WEIGHTS, MU, SD, feat):
        z += w * (x - mu) / sd
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _expected_best_k(probs):
    """List length maximising the expected checker score.

    probs: breakout probabilities in ranked order. The expected number of
    breakouts is estimated by how many candidates clear 0.20; the ideal
    denominator then follows the checker's own formula.
    """
    that = sum(1 for p in probs if p >= 0.20)
    best_k, best_s = 0, 0.0
    for k in range(1, min(MAX_PICKS, len(probs)) + 1):
        gain = sum(p / math.log2(i + 2) for i, p in enumerate(probs[:k]))
        n = max(k, min(that, MAX_PICKS))
        ideal = sum(1.0 / math.log2(i + 2) for i in range(n))
        s = gain / ideal if ideal else 0.0
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") if isinstance(snapshot, dict) else None
    if not games:
        return []
    # Week gate: a week where nothing breaks out is slower and weaker
    # still, and it shows in the whole platform's daily visits.
    totals = [0] * 14
    have_daily = False
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) == 14:
            have_daily = True
            for i, v in enumerate(d):
                totals[i] += v
    if have_daily and totals[0] > 0:
        end_start = totals[13] / totals[0]
        week_ratio = sum(totals[7:]) / max(1, sum(totals[:7]))
        if end_start < GATE_END_START and week_ratio < GATE_WEEK_RATIO:
            return []
    scored = []
    for g in games:
        try:
            visits = g.get("visits")
            gid = g.get("id")
            if not isinstance(gid, str) or not isinstance(visits, (int, float)):
                continue
            if visits >= ELIGIBLE_UNDER:
                continue
            scored.append((_prob(_features(g)), gid))
        except (TypeError, ValueError, OverflowError):
            continue
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    # Degenerate input guard: with no candidate at all credible (the best
    # real practice snapshot tops out at p = 0.22), picking anything can
    # only lose the no-breakout point, so answer empty instead.
    if not probs or probs[0] < 0.05:
        return []
    k = _expected_best_k(probs)
    return [gid for _, gid in scored[:k]]


def _process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot)
    except Exception:
        picks = []
    text = json.dumps({"ranked": picks}, separators=(",", ":")) + "\n"
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv):
    if len(argv) >= 3:
        _process_file(argv[1], argv[2])
        return 0
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    cases = []
    if os.path.isdir(in_dir):
        cases = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if cases:
        for name in cases:
            case_id = name[:-3]
            _process_file(os.path.join(in_dir, name),
                          os.path.join(out_dir, case_id + ".out"))
        return 0
    if os.path.isfile(in_dir):
        case_id = os.path.splitext(os.path.basename(in_dir))[0]
        _process_file(in_dir, os.path.join(out_dir, case_id + ".out"))
        return 0
    # Dev fallback: stdin snapshot, stdout answer.
    try:
        snapshot = json.load(sys.stdin)
        picks = rank_snapshot(snapshot)
    except Exception:
        picks = []
    sys.stdout.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
