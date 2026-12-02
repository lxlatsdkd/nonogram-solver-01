[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/lxlatsdkd/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/lxlatsdkd/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram Solver

A solver for the [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty: one program answers a whole set of 10 nonogram puzzles in a single run.

## How it works

- **Exact line solving** by dynamic programming over block placements: for each
  row and column, every placement consistent with the known cells is considered,
  and cells filled (or empty) in all of them are forced.
- **Constraint propagation** to a fixed point across rows and columns, driven by
  a worklist.
- **Deterministic depth-first search** for what line solving cannot finish:
  lines with few consistent placements are branched over whole placements,
  otherwise the search branches on the unknown cell whose combined row/column
  marginal is most biased (exact per-line placement counts from a
  forward–backward DP, combined in log-odds), trying its likely value first.
- **Deterministic work budgets** (counted in line solves and marginal sweeps,
  never in wall-clock time), so two executions write identical bytes. The whole
  set finishes well inside the 60-second wall.

## Run

```sh
node main.ts
```

It reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` (default `/input`) and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (default `/output`), one `#` / `.` grid
per puzzle. Plain JavaScript in a `.ts` file; Node 22 runs it as-is, no
dependencies, no network.

## Practice set

Scores 500,000 of 1,000,000 on the kit's practice set (solves i001, i002, i003,
i004 and i006 exactly; the remaining four are the 60–70-a-side random puzzles,
where line solving determines almost nothing and the search budget is spent).
The house baseline (line-guess 1.0.0) scores 200,000 on the same set.

## License

MIT
