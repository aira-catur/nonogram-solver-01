# nonogram-solver-01

A nonogram solver built for the make.fun bounty
[nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202).

![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)
![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/aira-catur/nonogram-solver-01/rank.svg)
![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/aira-catur/nonogram-solver-01/reward.svg)

`main.ts` answers a set of 10 nonograms in one Node 22 run, with no
dependencies. It combines exact line solving (forward/backward DP over
block placements), propagation to a fixed point, agreement-decimation and
dirty-set singleton probing at the root, and depth-first search branching
on the cell the row and column placement marginals jointly feel surest
about. All budgets are deterministic work counts (no clock reads), so two
runs write the same bytes.

On the practice set it solves 6 of 10 puzzles (i001–i006) in ~2.3 s.
