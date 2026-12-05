"""Undervisited Radar: rank the Roblox games most likely to break 100k visits.

The forecaster is a momentum model. It reads one snapshot, works out what
kind of week the platform is having from the established games, scores
every eligible game with a small logistic model fitted on the kit's twelve
public practice snapshots, and returns the likeliest breakouts first.

How the week type is read
--------------------------
Established games (>= 25,000 visits) set the tone: the median of their log
growth, last three days against first three days. Viral weeks sit near
+0.29, quiet or normal weeks near -0.12..+0.02, and weeks where nothing
broke out near -0.25. At or below -0.18 the answer is an empty list,
because on such a week no pick can score.

What each game is scored on
----------------------------
* Launches, with only a few nonzero days: how high the recent level sits
  and how steeply the last day jumps over the recent median. A launch
  already running above ~1,500 visits a day fades instead of growing.
* Steady growers: the winsorized log-slope of the last seven days (a
  single spike cannot bend it), the share of up-days, and staying power --
  the favorites share and the session length -- interacting with the slope.
* Spike rejection: a one-day jump on an old flat game, an isolated
  maximum, and a last day far above the recent median are all penalised.

How long the list is
--------------------
The expected number of breakouts for the week type sets the length:
k = clamp(round(6 + 30 * drift), 4, 10). Short lists score far better on
quiet weeks, because the score divides by max(picks, breakouts); viral
weeks always take all ten.

The program is pure standard library, deterministic, offline. It reads
one snapshot JSON from /input/<id>.in (or argv[1]) and writes
{"ranked": [...]} to /output/<id>.out (or argv[2]).

Fitted on the 12 public practice snapshots: leave-one-snapshot-out mean
checker score 0.51, 6/12 practice weeks passed at the 0.4 bar; the three
no-breakout weeks score 1.0.
"""

import json
import math
import os
import sys

ELIGIBLE_CAP = 25000      # a game is eligible while its visits stay below this
BREAKOUT_TARGET = 100000  # the visits total a breakout has to reach
EMPTY_DRIFT = -0.18       # at or below this drift, nothing breaks out: answer []

# Fitted logistic model, one row per feature in the order
# _extract_features returns them: (mean, standard deviation, weight).
# The intercept is kept apart from the rows.
INTERCEPT = -4.5992
MODEL = [
    (-0.0153, 0.2039, 0.2264),
    (0.1574, 0.3642, 0.0795),
    (4.5684, 1.6632, 0.212),
    (4.7275, 1.571, 0.4046),
    (0.6565, 1.8814, 0.053),
    (0.0104, 0.0877, 0.1125),
    (0.0125, 0.1954, -0.0391),
    (0.0589, 0.2355, -0.1276),
    (0.0624, 0.2418, -0.0814),
    (1.6207, 2.0903, -0.0136),
    (0.0525, 0.0298, 0.1297),
    (0.6949, 0.3874, 0.1496),
    (3.5728, 1.5817, -0.2106),
    (11.447, 0.0715, 0.006),
    (-0.0694, 1.0173, 0.3384),
    (0.0023, 0.0152, 0.0802),
    (0.0353, 0.0617, 0.0981),
    (0.0078, 0.0147, -0.0258),
    (0.4346, 0.1897, 0.3429),
    (1.4755, 2.4219, 0.0943),
    (0.0056, 0.0517, 0.1611),
    (0.0077, 0.0707, 0.0737),
    (2.4053, 1.6933, 0.2021),
    (0.0022, 0.1618, -0.1082),
    (0.0023, 0.0304, -0.117),
    (0.1591, 0.9546, 0.2964),
    (0.0874, 0.3996, 0.1297),
]


def _median(values):
    s = sorted(values)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return (s[mid - 1] + s[mid]) / 2.0


def _log_slope(values):
    """Slope of a log-linear fit of values against 0..len-1."""
    m = len(values)
    if m < 2:
        return 0.0
    ys = [math.log(v if v > 1 else 1) for v in values]
    mx = (m - 1) / 2.0
    my = sum(ys) / m
    den = sum((x - mx) ** 2 for x in range(m))
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(range(m), ys)) / den


def _platform_drift(games):
    """Median log growth of established games (last 3 days vs first 3)."""
    growths = []
    for g in games:
        if g["visits"] < ELIGIBLE_CAP:
            continue
        dv = g["daily_visits"]
        first = sum(dv[:3]) / 3.0
        last = sum(dv[-3:]) / 3.0
        if first > 0:
            growths.append(math.log(last / first))
    return _median(growths) if growths else 0.0


def _launch_block(dv, nz, last3med):
    """Signals that describe a new launch: level, last-day jump, fade.

    A launch is a game with only a few nonzero days. What matters is how
    high its recent level sits and how steeply the last day jumps over the
    recent median; a launch already running above ~1,500 visits a day
    fades instead of growing, which over_launch captures.
    """
    launch = 1.0 if nz <= 6 else 0.0
    loglast = math.log(dv[-1] + 1.0)
    loglevel = math.log(last3med + 1.0)
    over_launch = max(0.0, math.log(max(dv[-1], 1) / 1500.0)) if launch else 0.0
    peak_ratio = math.log((dv[-1] + 1.0) / (last3med + 1.0))
    return launch, loglast, loglevel, over_launch, peak_ratio


def _growth_block(dv, tail, winsor, last3med, prevmed):
    """Signals that describe steady growth: slopes, up-days, momentum.

    The winsorized log-slope of the last seven days is spike-proof; the
    tail slope over the nonzero days shows the recent trend; growth3
    compares the last three days with the week before; ups is the share
    of up-days in the last week; g14 and l3l7 compare the recent level
    with the start of the window and the last week.
    """
    wslope = _log_slope(winsor[-7:])
    tslope = _log_slope(tail[-5:])
    growth3 = math.log((last3med + 1.0) / (prevmed + 1.0))
    last7 = dv[-7:]
    ups = (sum(1 for i in range(1, len(last7)) if last7[i] > last7[i - 1])
           / max(1, len(last7) - 1))
    g14 = math.log((sum(dv[-3:]) / 3.0 + 1.0) / (sum(dv[:3]) / 3.0 + 1.0))
    l3 = sum(dv[-3:]) / 3.0
    l7 = sum(dv[-7:]) / 7.0
    l3l7 = math.log((l3 + 1.0) / (l7 + 1.0))
    return wslope, tslope, growth3, ups, g14, l3l7


def _stability_block(dv, nz, med_all, med_prev, mx, imx, n):
    """Signals that reject spikes: one-day jumps, isolated maxima.

    A one-day jump on an old flat game, a maximum followed by a halving
    the next day, and a peak far above the game's own median are all
    signs of a spike that fades within days, not a breakout.
    """
    spike_last = 1.0 if (nz >= 8 and dv[-1] > 4.0 * max(1.0, med_prev)) else 0.0
    iso = 1.0 if (imx <= n - 2 and dv[imx + 1] < 0.5 * mx) else 0.0
    logspike = math.log(mx / max(1.0, med_all))
    return spike_last, iso, logspike


def _extract_features(g, drift):
    dv = g["daily_visits"]
    n = len(dv)
    nz = sum(1 for v in dv if v > 0)
    tail = [v for v in dv if v > 0]
    med_all = _median(dv)
    cap = max(1.0, 3.0 * med_all)
    winsor = [v if v < cap else cap for v in dv]
    last3med = _median(dv[-3:])
    prev = dv[-7:-3] if n >= 7 else dv[:-3]
    prevmed = _median(prev) if prev else 0.0
    med_prev = _median(dv[:-1]) if n > 1 else 0.0
    mx = max(dv)
    imx = dv.index(mx)
    launch, loglast, loglevel, over_launch, peak_ratio = _launch_block(
        dv, nz, last3med)
    wslope, tslope, growth3, ups, g14, l3l7 = _growth_block(
        dv, tail, winsor, last3med, prevmed)
    spike_last, iso, logspike = _stability_block(
        dv, nz, med_all, med_prev, mx, imx, n)
    fav = g["favorites"] / max(1, g["visits"])
    sess = g["avg_session_min"] / 20.0
    return [
        drift,                                  # D
        launch,                                 # launch
        loglevel,                               # loglevel
        loglast,                                # loglast
        growth3,                                # growth3
        wslope,                                 # wslope
        tslope,                                 # tslope
        spike_last,                             # spike_last
        iso,                                    # iso
        logspike,                               # logspike
        fav,                                    # fav
        sess,                                   # sess
        math.log(g["days_since_release"]),      # logage
        math.log(BREAKOUT_TARGET - g["visits"]),  # logneed
        drift * loglast,                        # Dloglast
        drift * max(0.0, wslope),              # Dwslope
        max(0.0, wslope),                      # wslope_pos
        wslope * wslope,                        # wslope_sq
        ups,                                    # ups
        g14,                                    # g14
        wslope * fav * 10.0,                    # wslope_fav
        wslope * sess,                          # wslope_sess
        loglevel * fav * 10.0,                  # loglevel_fav
        tslope - wslope,                        # accel
        over_launch,                            # over_launch
        peak_ratio,                             # peak_ratio
        l3l7,                                   # l3l7
    ]


def _breakout_probability(feats):
    z = INTERCEPT
    for (mu, sd, w), x in zip(MODEL, feats):
        z += w * (x - mu) / sd
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _rank_snapshot(snap):
    games = snap["games"]
    drift = _platform_drift(games)
    if drift <= EMPTY_DRIFT:
        return []
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_CAP:
            continue
        p = _breakout_probability(_extract_features(g, drift))
        scored.append((-p, g["id"]))
    scored.sort()
    k = int(round(6 + 30 * drift))
    k = max(4, min(10, k))
    return [gid for _, gid in scored[:k]]


def _resolve_case():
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
    in_path, out_path = _resolve_case()
    if in_path is None:
        raw = sys.stdin.read()
    else:
        with open(in_path, "r", encoding="utf-8") as fh:
            raw = fh.read()
    snap = json.loads(raw)
    ranked = _rank_snapshot(snap)
    text = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
    if out_path is None:
        sys.stdout.write(text)
    else:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
