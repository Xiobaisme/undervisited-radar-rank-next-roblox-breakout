# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Xiobaisme/undervisited-radar-rank-next-roblox-breakout/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/Xiobaisme/undervisited-radar-rank-next-roblox-breakout/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)


A deterministic, offline momentum forecaster. It reads one Roblox game
snapshot (`/input/<id>.in`) and writes a ranked shortlist of at most 10
eligible game ids (`/output/<id>.out`) predicted to pass 100,000 visits
within 30 days. Pure Python standard library, no network, no randomness —
two runs produce byte-identical output. Runs in ~0.04 s per snapshot
(2 s cap).

## How it works

Each eligible game (under 25,000 visits) is scored by a small logistic
model fitted on the kit's 12 public practice snapshots
(leave-one-snapshot-out mean checker score 0.51; the three no-breakout
weeks score 1.0).

1. **Week type first.** The median log growth of the established games
   (>= 25,000 visits, last 3 days vs first 3) separates the week kinds:
   viral weeks sit near +0.29, quiet/normal weeks near -0.12..+0.02,
   no-breakout weeks near -0.25. At drift <= -0.18 the answer is an
   empty list — any pick scores 0 on a week where nothing broke out.
2. **New launches** (few nonzero days): recent level plus how steeply the
   last day jumps over the recent median. Launches starting above ~1,500
   visits/day fade instead of growing.
3. **Steady growers:** a winsorized (spike-proof) log-slope over the last
   7 days, the share of up-days, and staying power — favorites share and
   session length interacted with the slope.
4. **Spike rejection:** one-day jumps on an old flat game, isolated
   maxima, and a last day far above the recent median are penalised.
5. **List length** follows the expected breakout count for the week:
   `k = clamp(round(6 + 30 * drift), 4, 10)`. Short lists score far
   better on quiet weeks (the score divides by max(picks, breakouts));
   viral weeks always take 10.

## Files

- `main.py` — the whole program (entrypoint).
- `README.md` — this file.
- `LICENSE` — MIT (written by the kit's init).

## Local check

```sh
python3 -S main.py <snapshot.in> <answer.out>
node <kit>/examples/reference/checker/pack/main.ts <snapshot.in> <reference.out> <answer.out>
```

Dev results on the 13 public examples (checker): ex1 1.00, p05 0.57,
p06 0.55, p08 0.85, p09 0.43, p10–p12 1.00 — 7/13 pass at the dev bar
(68/100 dev points); near misses p03 0.39, p02 0.34, p04 0.32, p07 0.29;
p01 0.00 (its two breakouts are a near-cap steady grower and a quiet-week
launch, both ranked just outside the shortlist).
