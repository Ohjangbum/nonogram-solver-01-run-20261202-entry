# Nonogram Solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Ohjangbum/nonogram-solver-01-run-20261202-entry/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Ohjangbum/nonogram-solver-01-run-20261202-entry/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A nonogram (paint-by-numbers) solver for the [make.fun bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202). It solves a whole set of puzzles in one run with an exact line DP (forward/backward), propagation to a fixed point, full probing at the root for small and mid-size puzzles, and an iterative depth-first search that branches on the line with the fewest consistent placements (or the most-decided cell by marginals). Work is budgeted by line solves, never by the clock, so two runs produce byte-identical output.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is a single file at the repository root, Node 22, no install, no network. It reads `MAKEFUN_INPUT_DIR/<id>/puzzle.txt` for every puzzle id and writes `MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`#` filled, `.` empty, one line per row).
