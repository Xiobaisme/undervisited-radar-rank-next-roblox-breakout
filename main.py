"""Undervisited Radar: which quiet Roblox games are about to pass 100k visits.

The read on a week comes from the established games (25k visits or more):
take the median log growth of their last three days against their first
three. Viral weeks sit near +0.29, quiet and normal weeks near -0.12..+0.02,
and weeks where nothing breaks out sink near -0.25. When the drift is at or
below -0.18 the platform is too cold for any pick to score, so the answer
is an empty list.

Otherwise every eligible game (under 25k visits) gets a breakout
probability from a small logistic model. The features are named, grouped by
what they describe, and listed in FEATURE_ORDER; the fitted parameters live
in PARAMS as (mean, sd, weight) per feature name, so the model reads as a
table instead of a positional list:

* launch — how high the recent level sits and how hard the last day jumps,
  with a fade penalty once a launch is already running above ~1,500 a day.
* steady — the winsorized log-slope of the last seven days, the tail slope,
  the last-three vs previous-three growth, the share of up-days, and level
  ratios against the start of the window and the last week.
* spike — a one-day jump on an old flat game, an isolated maximum followed
  by a halving, and a peak far above the game's own median.
* staying — favorites share and session length, interacting with the slope.
* context — the game's age, the log of the visits still needed to reach
  100k, and the week drift interacting with the level and the slope.

The parameters were fitted on the kit's twelve public practice snapshots
(leave-one-snapshot-out mean checker score 0.51; 6/12 practice weeks pass
at the 0.4 bar; the three no-breakout weeks score 1.0). The list length
follows the expected number of breakouts for the week type:
k = clamp(round(6 + 30 * drift), 4, 10). Short lists score far better on
quiet weeks, because the score divides by max(picks, breakouts); viral
weeks always take all ten.

Pure standard library, deterministic, offline. Reads one snapshot JSON from
/input/<id>.in (or argv[1]) and writes {"ranked": [...]} to /output/<id>.out
(or argv[2]).
"""

import json
import math
import os
import sys

VISITS_CAP = 25000        # eligible while total visits stay below this
TARGET_VISITS = 100000    # a breakout reaches this within 30 days
COLD_DRIFT = -0.18        # at or below this drift, answer with an empty list
BIAS = -4.5992            # logistic intercept, kept apart from the table

# Canonical feature order: the model sums in this order, and the groups
# below fill it in by name.
FEATURE_ORDER = (
    "drift", "is_launch", "log_level", "log_last", "growth3",
    "w_slope", "t_slope", "spike_last", "isolated", "log_spike",
    "fav", "sess", "log_age", "log_need",
    "drift_x_log_last", "drift_x_pos_slope", "pos_slope", "slope_sq",
    "ups", "g14", "slope_x_fav", "slope_x_sess", "level_x_fav",
    "slope_gap", "over_launch", "peak_ratio", "l3l7",
)

# Fitted logistic model: feature name -> (feature mean, feature sd, weight).
PARAMS = {
    "drift": (-0.0153, 0.2039, 0.2264),
    "is_launch": (0.1574, 0.3642, 0.0795),
    "log_level": (4.5684, 1.6632, 0.212),
    "log_last": (4.7275, 1.571, 0.4046),
    "growth3": (0.6565, 1.8814, 0.053),
    "w_slope": (0.0104, 0.0877, 0.1125),
    "t_slope": (0.0125, 0.1954, -0.0391),
    "spike_last": (0.0589, 0.2355, -0.1276),
    "isolated": (0.0624, 0.2418, -0.0814),
    "log_spike": (1.6207, 2.0903, -0.0136),
    "fav": (0.0525, 0.0298, 0.1297),
    "sess": (0.6949, 0.3874, 0.1496),
    "log_age": (3.5728, 1.5817, -0.2106),
    "log_need": (11.447, 0.0715, 0.006),
    "drift_x_log_last": (-0.0694, 1.0173, 0.3384),
    "drift_x_pos_slope": (0.0023, 0.0152, 0.0802),
    "pos_slope": (0.0353, 0.0617, 0.0981),
    "slope_sq": (0.0078, 0.0147, -0.0258),
    "ups": (0.4346, 0.1897, 0.3429),
    "g14": (1.4755, 2.4219, 0.0943),
    "slope_x_fav": (0.0056, 0.0517, 0.1611),
    "slope_x_sess": (0.0077, 0.0707, 0.0737),
    "level_x_fav": (2.4053, 1.6933, 0.2021),
    "slope_gap": (0.0022, 0.1618, -0.1082),
    "over_launch": (0.0023, 0.0304, -0.117),
    "peak_ratio": (0.1591, 0.9546, 0.2964),
    "l3l7": (0.0874, 0.3996, 0.1297),
}


def _mid(values):
    """Median of a list of numbers; 0.0 for an empty list."""
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 0.0
    half = count // 2
    if count % 2:
        return float(ordered[half])
    return (ordered[half - 1] + ordered[half]) / 2.0


def _trend(values):
    """Slope of a log-linear fit of values against 0..len-1.

    Values are clamped to at least 1 before taking the log, so flat zeros
    contribute a flat line rather than an error.
    """
    m = len(values)
    if m < 2:
        return 0.0
    logs = [math.log(v if v > 1 else 1) for v in values]
    x_bar = (m - 1) / 2.0
    y_bar = sum(logs) / m
    denom = sum((x - x_bar) ** 2 for x in range(m))
    if denom == 0:
        return 0.0
    return sum((x - x_bar) * (y - y_bar) for x, y in zip(range(m), logs)) / denom


class Series:
    """Precomputed quantities of one game's 14-day daily series.

    Everything the feature groups need, computed once: the nonzero-day
    count and tail, the overall median and its 3x winsor cap, the medians
    of the last three days, the four days before them, and all but the
    last day, plus the maximum and where it first occurs.
    """

    __slots__ = ("values", "n", "nz", "tail", "med_all", "winsor",
                 "last3med", "prevmed", "med_prev", "mx", "imx", "last")

    def __init__(self, daily):
        self.values = daily
        self.n = len(daily)
        self.nz = sum(1 for v in daily if v > 0)
        self.tail = [v for v in daily if v > 0]
        self.med_all = _mid(daily)
        cap = max(1.0, 3.0 * self.med_all)
        self.winsor = [v if v < cap else cap for v in daily]
        self.last3med = _mid(daily[-3:])
        prev = daily[-7:-3] if self.n >= 7 else daily[:-3]
        self.prevmed = _mid(prev) if prev else 0.0
        self.med_prev = _mid(daily[:-1]) if self.n > 1 else 0.0
        self.mx = max(daily)
        self.imx = daily.index(self.mx)
        self.last = daily[-1]


def _week_drift(games):
    """Median log growth of the established games, last 3 days vs first 3."""
    growths = []
    for game in games:
        if game["visits"] < VISITS_CAP:
            continue
        daily = game["daily_visits"]
        first = sum(daily[:3]) / 3.0
        last = sum(daily[-3:]) / 3.0
        if first > 0:
            growths.append(math.log(last / first))
    return _mid(growths) if growths else 0.0


def _launch(game, s, drift):
    """Launch signals: recent level, last-day jump, fade past ~1,500/day."""
    is_launch = 1.0 if s.nz <= 6 else 0.0
    log_level = math.log(s.last3med + 1.0)
    log_last = math.log(s.last + 1.0)
    over_launch = (max(0.0, math.log(max(s.last, 1) / 1500.0))
                   if is_launch else 0.0)
    peak_ratio = math.log((s.last + 1.0) / (s.last3med + 1.0))
    return {
        "drift": drift,
        "is_launch": is_launch,
        "log_level": log_level,
        "log_last": log_last,
        "over_launch": over_launch,
        "peak_ratio": peak_ratio,
    }


def _steady(game, s):
    """Steady-growth signals: slopes, up-days, and level ratios."""
    daily = s.values
    w_slope = _trend(s.winsor[-7:])
    t_slope = _trend(s.tail[-5:])
    growth3 = math.log((s.last3med + 1.0) / (s.prevmed + 1.0))
    last7 = daily[-7:]
    ups = (sum(1 for i in range(1, len(last7)) if last7[i] > last7[i - 1])
           / max(1, len(last7) - 1))
    g14 = math.log((sum(daily[-3:]) / 3.0 + 1.0) / (sum(daily[:3]) / 3.0 + 1.0))
    level3 = sum(daily[-3:]) / 3.0
    level7 = sum(daily[-7:]) / 7.0
    l3l7 = math.log((level3 + 1.0) / (level7 + 1.0))
    return {
        "growth3": growth3,
        "w_slope": w_slope,
        "t_slope": t_slope,
        "ups": ups,
        "g14": g14,
        "l3l7": l3l7,
        "pos_slope": max(0.0, w_slope),
        "slope_sq": w_slope * w_slope,
        "slope_gap": t_slope - w_slope,
    }


def _spike(game, s):
    """Spike rejections: one-day jumps, isolated maxima, outsized peaks."""
    spike_last = (1.0 if (s.nz >= 8 and s.last > 4.0 * max(1.0, s.med_prev))
                  else 0.0)
    isolated = (1.0 if (s.imx <= s.n - 2
                        and s.values[s.imx + 1] < 0.5 * s.mx) else 0.0)
    log_spike = math.log(s.mx / max(1.0, s.med_all))
    return {
        "spike_last": spike_last,
        "isolated": isolated,
        "log_spike": log_spike,
    }


def _staying(game, s, w_slope, log_level):
    """Staying power: favorites, session length, age, and need."""
    fav = game["favorites"] / max(1, game["visits"])
    sess = game["avg_session_min"] / 20.0
    return {
        "fav": fav,
        "sess": sess,
        "log_age": math.log(game["days_since_release"]),
        "log_need": math.log(TARGET_VISITS - game["visits"]),
        "slope_x_fav": w_slope * fav * 10.0,
        "slope_x_sess": w_slope * sess,
        "level_x_fav": log_level * fav * 10.0,
    }


def _features(game, drift):
    """All 27 named features for one game, in FEATURE_ORDER."""
    s = Series(game["daily_visits"])
    feats = {}
    feats.update(_launch(game, s, drift))
    steady = _steady(game, s)
    feats.update(steady)
    feats.update(_spike(game, s))
    feats.update(_staying(game, s, steady["w_slope"],
                          feats["log_level"]))
    feats["drift_x_log_last"] = drift * feats["log_last"]
    feats["drift_x_pos_slope"] = drift * max(0.0, steady["w_slope"])
    return [feats[name] for name in FEATURE_ORDER]


def _probability(feats):
    """Logistic score of a feature vector under the fitted model."""
    z = BIAS
    for name, x in zip(FEATURE_ORDER, feats):
        mu, sd, w = PARAMS[name]
        z += w * (x - mu) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _rank(snap):
    """Rank the eligible games of one snapshot, likeliest breakout first."""
    games = snap["games"]
    drift = _week_drift(games)
    if drift <= COLD_DRIFT:
        return []
    scored = []
    for game in games:
        if game["visits"] >= VISITS_CAP:
            continue
        p = _probability(_features(game, drift))
        scored.append((-p, game["id"]))
    scored.sort()
    k = int(round(6 + 30 * drift))
    k = max(4, min(10, k))
    return [gid for _, gid in scored[:k]]


def _paths():
    """Return (input_path, output_path) for this run."""
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        return sys.argv[1], None
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    except OSError:
        names = []
    if names:
        case = names[0][:-3]
        return os.path.join(in_dir, names[0]), os.path.join(out_dir, case + ".out")
    return None, None  # fall back to stdin/stdout


def main():
    in_path, out_path = _paths()
    if in_path is None:
        raw = sys.stdin.read()
    else:
        with open(in_path, "r", encoding="utf-8") as fh:
            raw = fh.read()
    snap = json.loads(raw)
    ranked = _rank(snap)
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
