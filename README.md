[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/vienridehcm-art/makefun-nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/vienridehcm-art/makefun-nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

Built for [make.fun — nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202). Referral: https://make.fun/r/vckb6aay

# Nonogram solver

One program, `main.ts`, that solves a set of 10 nonogram puzzles in a single
run. It reads each puzzle from `/input/<id>/puzzle.txt` (or
`$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or
`$MAKEFUN_OUTPUT_DIR`). Plain Node 22, erasable TypeScript only, standard
library only, no network, no packages, no clock reads, no randomness — two
runs on the same set write byte-identical output.

## How it works

1. **Exact line solving.** For each row and column, a forward/backward
   dynamic program over the block placements decides which cells are the
   same in *every* placement consistent with the cells already known; those
   cells are forced. Rows and columns are propagated to a fixed point with
   a work queue (a line is re-solved only when a cell in it changes).
2. **Belief propagation.** Loopy belief propagation on the row/column
   factor graph: each line factor sends a message to each of its cells,
   computed by a weighted placement-counting DP (the same DP shape as the
   line solver, but each placement is weighted by the product of the
   cells' incoming probabilities), with the cell's own incoming message
   divided out in log-odds so a factor never echoes a cell's own belief
   back to it. The prior is the puzzle's exact fill density — the total
   filled cells are fixed by the clues. Messages are damped and the loop
   stops early when they stop moving. This is the step that cracks the
   big puzzles: plain line solving leaves 1,874 of 1,892 cells unknown
   on i005, and the one-step combined row/column marginals are too weak
   to branch on, but a few rounds of message passing sharpen the beliefs
   enough that most cells become near-certain.
3. **Decimation with rollback.** Fix every cell whose belief is at least
   0.9999 (filled) or at most 0.0001 (empty), re-propagate, repeat. A fix
   is only a belief, so it can be wrong without contradicting — on i005
   the 0.99 threshold fixes a wrong cell and the decimated grid has no
   solution at all. So the grid is always restored to the
   post-propagation state between attempts, and a threshold whose
   remainder the search proves unsatisfiable is abandoned for a safer one
   (0.99999, 0.999999), while a threshold whose remainder is too big for
   the search is followed by a more aggressive one (0.99).
4. **Backtracking with a proof.** When propagation stalls, the search
   branches on the unknown cell the row and column marginals most agree
   on (exact per-line placement marginals from a forward/backward
   counting DP, cached by a hash of the line's known cells), most likely
   value first, propagating after every decision. The search returns
   1 (solved), 0 (exhausted — a proof that the branch holds no solution,
   which is what lets step 3 abandon a bad decimation), or -1 (budget
   spent). If a puzzle is still unsolved when its budget is spent, the
   best partial grid seen is written (unknown cells as `.`) — still a
   valid answer file.
5. **Work budgeting.** All budgets are counted in work (line-solve
   calls; a weighted DP counts 3), never in wall-clock time, so the
   search is deterministic. Puzzles are solved smallest first, and each
   puzzle's work cap is 60% of the budget still left (the last puzzle
   takes everything left), so one hard puzzle cannot starve the ones
   after it. Total budget 900,000 work units: at the slowest rate
   measured here (~27,000 units/s on one CPU) that bounds the whole run
   at ~33 s, inside the 60 s wall.

Both the line solver and the marginals were verified against brute force on
3,000 random small lines (forced cells and marginals exact, 0 mismatches).

## Practice score

Scored with the kit's scorer on the practice set
(`practice/input` vs `practice/reference`), final `main.ts`, one CPU
(`taskset -c 0`):

| instance | size | result | work units |
|----------|------|--------|-----------|
| i001 | 22×17 | solved | 1,385 |
| i002 | 23×20 | solved | 1,557 |
| i003 | 30×24 | solved | 1,029 |
| i004 | 26×21 | solved | 854 |
| i005 | 44×43 | solved | 19,737 |
| i006 | 49×40 | solved | 6,132 |
| i007 | 61×66 | solved | 20,795 |
| i008 | 60×67 | solved | 258,412 |
| i009 | 65×69 | solved | 26,695 |
| i010 | 65×68 | solved | 30,367 |

**Practice score: 1,000,000** (10 of 10 instances solved). The house
baseline, make.fun's own line-guess 1.0.0, scores **200,000** on the same
practice set (solves only i001 and i003, verified by running it here), so
this entry beats it by 800,000.

Runtime on the practice set: **12.2 s on one CPU** (`taskset -c 0`), inside
the 60 s wall for the whole set (366,963 of the 900,000 work units used).
Two runs produce byte-identical output trees (verified with `diff -r`).

## Honest limits

The practice set is 10/10, but the scored set is a fresh random draw, so
a hidden puzzle could still be harder than anything in practice: i008
already needs 258,412 work units (8,494 search nodes) for its remainder
after decimation, and a hidden puzzle with a much harder remainder could
exceed its work cap. The safeguards are the per-puzzle caps (no puzzle can
eat the whole budget), the decimation-threshold retries (a wrong batch of
fixes is abandoned instead of trusted), and the best-partial-grid fallback
(an unsolved puzzle still answers in format). What was tried and did not
help enough on the way here: probing every cell of the most-constrained
line (fixes ~0 cells at the root), whole-line branching over placements
(the big lines have 100k–700k placements at the root, so the tree is
astronomical), and marginal-guided cell branching alone (it solves i006 in
~2,157 work units but wanders on i005: 3,000,000 work units without
solving). Belief propagation is what changed the picture — but only as
proper loopy BP with the cavity message divided out, used for decimation
with rollback; the one-step combined marginals and greedy decimation
without rollback both fail on i005.

## Run it locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Then score `out` with the kit's scorer (`program/scorer/score.ts`) against
`practice/reference`.

## License

MIT — see `LICENSE`.
