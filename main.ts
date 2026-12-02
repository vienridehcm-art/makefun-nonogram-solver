// Nonogram solver, written from first principles for the make.fun bounty.
// Method, in order:
//  1. Exact line solving by forward/backward dynamic programming over
//     block placements (a cell is forced when it has the same value in
//     every placement consistent with the known cells), constraint
//     propagation to a fixed point with a work queue.
//  2. Loopy belief propagation on the row/column factor graph: each
//     line factor sends a message to each of its cells, computed by a
//     weighted placement-counting DP, with the cell's own incoming
//     message divided out in log-odds. The prior is the puzzle's exact
//     fill density (the total filled cells are fixed by the clues).
//  3. Decimation: fix every cell whose belief is at least 0.9999
//     (filled) or at most 0.0001 (empty), re-propagate, repeat. A fix
//     is only a belief, so it can be wrong without contradicting: the
//     grid is restored to the post-propagation state between attempts,
//     and a threshold whose remainder the search proves unsatisfiable
//     is abandoned for a safer one (0.99999, 0.999999), while a
//     threshold whose remainder is too big for the search is followed
//     by a more aggressive one (0.99).
//  4. Depth-first backtracking on the remainder, branching on the
//     unknown cell the row and column marginals most agree on
//     (forward/backward counting DP, cached by a hash of the line's
//     known cells), most likely value first, propagating after every
//     decision. The search returns a proof when it exhausts a branch,
//     which is what lets step 3 abandon a bad decimation.
// All budgets are counted in work (line solves; a weighted DP counts
// 3), never in wall-clock time, so two runs are byte-identical. The
// work budget is split between the puzzles still to solve, smallest
// first, so one hard puzzle cannot starve the rest. Standard library
// only, no network, no randomness, no clock reads.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Global work budget: counted in line-solve calls across the whole set.
// The driver splits it fairly between the puzzles still to solve
// (workLimit, below), so one hard puzzle cannot starve the rest: the
// practice set showed a single 44x43 puzzle can burn a whole global
// budget in fruitless backtracking while a 49x40 sibling solves in ~2k
// work, so per-puzzle caps are what bank the easy wins.
// (Tuned on the practice set; see README for the measured work counts.)
let WORK_BUDGET = 900000;
const BP_ROUNDS = 10;
const BP_DAMP = 0.5;
let workLimit = WORK_BUDGET;
let work = 0;

// ---------------------------------------------------------------- line DP
// known: Int8Array length n, 0 unknown, 1 filled, -1 empty.
// out: Int8Array length n, forced values (1 / -1 / 0 unknown) for every cell.
// Returns true when at least one placement exists, false on contradiction.
// Scratch buffers are reused (line solving is never re-entrant).
const MAXN = 128;
const MAXM = 128;
const A = new Uint8Array((MAXM + 1) * (MAXN + 1));
const C = new Uint8Array((MAXM + 1) * (MAXN + 1));
const prefEmpty = new Int32Array(MAXN + 1);
const validStart = new Uint8Array(MAXM * MAXN);
const filledPoss = new Uint8Array(MAXN);
const emptyPoss = new Uint8Array(MAXN);
// Counting-DP scratch for per-line placement marginals (float64 counts).
const F64 = new Float64Array((MAXM + 1) * (MAXN + 1));
const G64 = new Float64Array((MAXM + 1) * (MAXN + 1));
const margOut = new Float64Array(MAXN);
const margDiff = new Float64Array(MAXN + 1);

function solveLine(clues: number[], known: Int8Array, n: number, out: Int8Array): boolean {
  work++;
  const m = clues.length;
  if (m === 0) {
    for (let j = 0; j < n; j++) {
      if (known[j] === 1) return false;
      out[j] = -1;
    }
    return true;
  }
  const stride = n + 1;
  // A[b][i]: first b blocks fit inside the first i cells.
  A[0] = 1;
  for (let i = 1; i <= n; i++) A[i] = (A[i - 1] === 1 && known[i - 1] !== 1) ? 1 : 0;
  for (let b = 1; b <= m; b++) {
    const base = b * stride;
    const prev = (b - 1) * stride;
    const len = clues[b - 1]!;
    A[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (A[base + i - 1] === 1 && known[i - 1] !== 1) v = 1;
      else {
        const s = i - len;
        if (s >= 0 && (s === 0 || known[s - 1] !== 1) && A[prev + (s === 0 ? 0 : s - 1)] === 1) {
          let ok = 1;
          for (let k = s; k < i; k++) if (known[k] === -1) { ok = 0; break; }
          if (ok === 1) v = 1;
        }
      }
      A[base + i] = v;
    }
  }
  if (A[m * stride + n] !== 1) return false;
  // C[b][i]: blocks b..m-1 fit inside cells i..n-1.
  const mBase = m * stride;
  C[mBase + n] = 1;
  for (let i = n - 1; i >= 0; i--) C[mBase + i] = (C[mBase + i + 1] === 1 && known[i] !== 1) ? 1 : 0;
  for (let b = m - 1; b >= 0; b--) {
    const base = b * stride;
    const next = (b + 1) * stride;
    const len = clues[b]!;
    C[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (known[i] !== 1 && C[base + i + 1] === 1) v = 1;
      else {
        const e = i + len;
        if (e <= n && (e === n || known[e] !== 1) && C[next + (e === n ? n : e + 1)] === 1) {
          let ok = 1;
          for (let k = i; k < e; k++) if (known[k] === -1) { ok = 0; break; }
          if (ok === 1) v = 1;
        }
      }
      C[base + i] = v;
    }
  }
  // Prefix sums of known-empty cells, for O(1) block-fit tests.
  prefEmpty[0] = 0;
  for (let j = 0; j < n; j++) prefEmpty[j + 1] = prefEmpty[j] + (known[j] === -1 ? 1 : 0);
  // Valid start positions for each block.
  for (let b = 0; b < m; b++) validStart.fill(0, b * n, b * n + n);
  for (let b = 0; b < m; b++) {
    const len = clues[b]!;
    const base = b * stride;
    const next = (b + 1) * stride;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len - 1;
      if (prefEmpty[s + len] - prefEmpty[s] !== 0) continue;
      const pre = s === 0 ? b === 0 : (A[base + (s - 1)] === 1 && known[s - 1] !== 1);
      if (!pre) continue;
      const suf = e === n - 1 ? b === m - 1 : (known[e + 1] !== 1 && C[next + (e + 2)] === 1);
      if (!suf) continue;
      validStart[b * n + s] = 1;
    }
  }
  for (let j = 0; j < n; j++) { filledPoss[j] = 0; emptyPoss[j] = 0; }
  for (let b = 0; b < m; b++) {
    const len = clues[b]!;
    for (let s = 0; s + len <= n; s++) {
      if (validStart[b * n + s] !== 1) continue;
      for (let k = s; k < s + len; k++) filledPoss[k] = 1;
    }
  }
  for (let j = 0; j < n; j++) {
    if (known[j] === 1) { emptyPoss[j] = 0; continue; }
    for (let b = 0; b <= m; b++) {
      if (A[b * stride + j] === 1 && C[b * stride + (j + 1)] === 1) { emptyPoss[j] = 1; break; }
    }
  }
  for (let j = 0; j < n; j++) {
    if (known[j] !== 0) { out[j] = known[j]; continue; }
    const f = filledPoss[j] === 1;
    const e = emptyPoss[j] === 1;
    if (f && !e) out[j] = 1;
    else if (e && !f) out[j] = -1;
    else out[j] = 0;
  }
  return true;
}

// Exact per-cell placement marginals for one line, by forward/backward
// counting DP (float64 counts; placement totals here are far below 2^53
// relative precision limits for the marginals we need). out[j] is the
// fraction of the line's placements (consistent with known) in which cell
// j is filled. Returns the total placement count (0 = contradiction).
// The counts are the same DP shape as solveLine, but counting instead of
// intersecting: the two branches (last cell empty / last block ends here)
// are disjoint, so their counts add.
function lineMarginals(clues: number[], known: Int8Array, n: number, out: Float64Array): number {
  work++;
  const m = clues.length;
  if (m === 0) {
    for (let j = 0; j < n; j++) {
      if (known[j] === 1) return 0;
      out[j] = 0;
    }
    return 1;
  }
  const stride = n + 1;
  prefEmpty[0] = 0;
  for (let j = 0; j < n; j++) prefEmpty[j + 1] = prefEmpty[j] + (known[j] === -1 ? 1 : 0);
  const blockOk = (s: number, len: number): boolean => prefEmpty[s + len]! - prefEmpty[s]! === 0;
  F64[0] = 1;
  for (let i = 1; i <= n; i++) F64[i] = known[i - 1] !== 1 ? F64[i - 1]! : 0;
  for (let b = 1; b <= m; b++) {
    const base = b * stride; const prev = (b - 1) * stride; const len = clues[b - 1]!;
    F64[base] = 0; // no blocks fit in zero cells when b >= 1
    for (let i = 1; i <= n; i++) {
      let v = known[i - 1] !== 1 ? F64[base + i - 1]! : 0;
      const s = i - len;
      if (s >= 0 && (s === 0 || known[s - 1] !== 1) && blockOk(s, len)) v += F64[prev + (s === 0 ? 0 : s - 1)]!;
      F64[base + i] = v;
    }
  }
  const total = F64[m * stride + n]!;
  if (total === 0) return 0;
  const mBase = m * stride;
  G64[mBase + n] = 1;
  for (let i = n - 1; i >= 0; i--) G64[mBase + i] = known[i] !== 1 ? G64[mBase + i + 1]! : 0;
  for (let b = m - 1; b >= 0; b--) {
    const base = b * stride; const next = (b + 1) * stride; const len = clues[b]!;
    G64[base + n] = 0; // blocks remain but no cells left
    for (let i = n - 1; i >= 0; i--) {
      let v = known[i] !== 1 ? G64[base + i + 1]! : 0;
      const e = i + len;
      if (e <= n && (e === n || known[e] !== 1) && blockOk(i, len)) v += G64[next + (e === n ? n : e + 1)]!;
      G64[base + i] = v;
    }
  }
  for (let j = 0; j < n; j++) {
    if (known[j] === 1) { out[j] = 1; continue; }
    if (known[j] === -1) { out[j] = 0; continue; }
    out[j] = 0;
  }
  // Filled-count per cell, accumulated over valid block starts with a
  // difference array (one add per valid start instead of one per cell
  // covered): diff[s] += pre*suf, diff[s+len] -= pre*suf, prefix-sum.
  margDiff.fill(0, 0, n + 1);
  for (let b = 0; b < m; b++) {
    const len = clues[b]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len - 1;
      if (!blockOk(s, len)) continue;
      const pre = s === 0 ? (b === 0 ? 1 : 0) : (known[s - 1] !== 1 ? F64[b * stride + (s - 1)]! : 0);
      if (pre === 0) continue;
      const suf = e === n - 1 ? (b === m - 1 ? 1 : 0) : (known[e + 1] !== 1 ? G64[(b + 1) * stride + (e + 2)]! : 0);
      if (suf === 0) continue;
      const val = pre * suf;
      margDiff[s]! += val;
      margDiff[s + len]! -= val;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += margDiff[j]!;
    if (known[j] === 0) out[j] = run / total;
  }
  return total;
}

// Weighted per-cell placement marginals for one line: the same
// forward/backward counting DP as lineMarginals, but each placement is
// weighted by the product over its cells of the incoming probability
// (weights[j] = probability cell j is filled, from the other direction's
// messages; 0/1 for cells already known). out[j] is the weighted
// fraction of placements in which cell j is filled. Returns the total
// weight (0 = contradiction). Weights are clamped by the caller to
// [1e-3, 1-1e-3] for unknown cells, so no product can underflow: a
// placement's weight is at least 1e-3^70 > 0.
function weightedMarginals(clues: number[], n: number, weights: Float64Array, out: Float64Array): number {
  work += 3;
  const m = clues.length;
  if (m === 0) {
    for (let j = 0; j < n; j++) out[j] = 0;
    return 1;
  }
  const stride = n + 1;
  // Block products: prod[s][len] via direct multiplication (blocks short).
  F64[0] = 1;
  for (let i = 1; i <= n; i++) F64[i] = F64[i - 1]! * (1 - weights[i - 1]!);
  for (let b = 1; b <= m; b++) {
    const base = b * stride; const prev = (b - 1) * stride; const len = clues[b - 1]!;
    F64[base] = 0;
    for (let i = 1; i <= n; i++) {
      let v = F64[base + i - 1]! * (1 - weights[i - 1]!);
      const s = i - len;
      if (s >= 0) {
        let bp = 1;
        for (let k = s; k < i; k++) bp *= weights[k]!;
        if (bp > 0) {
          const pre = s === 0 ? F64[prev]! : F64[prev + (s - 1)]! * (1 - weights[s - 1]!);
          v += pre * bp;
        }
      }
      F64[base + i] = v;
    }
  }
  const total = F64[m * stride + n]!;
  if (total === 0) return 0;
  const mBase = m * stride;
  G64[mBase + n] = 1;
  for (let i = n - 1; i >= 0; i--) G64[mBase + i] = G64[mBase + i + 1]! * (1 - weights[i]!);
  for (let b = m - 1; b >= 0; b--) {
    const base = b * stride; const next = (b + 1) * stride; const len = clues[b]!;
    G64[base + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let v = G64[base + i + 1]! * (1 - weights[i]!);
      const e = i + len;
      if (e <= n) {
        let bp = 1;
        for (let k = i; k < e; k++) bp *= weights[k]!;
        if (bp > 0) {
          const suf = e === n ? G64[next + n]! : G64[next + (e + 1)]! * (1 - weights[e]!);
          v += suf * bp;
        }
      }
      G64[base + i] = v;
    }
  }
  margDiff.fill(0, 0, n + 1);
  for (let b = 0; b < m; b++) {
    const len = clues[b]!;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len - 1;
      let bp = 1;
      for (let k = s; k <= e; k++) bp *= weights[k]!;
      if (bp === 0) continue;
      const pre = s === 0 ? (b === 0 ? 1 : 0) : F64[b * stride + (s - 1)]! * (1 - weights[s - 1]!);
      if (pre === 0) continue;
      const suf = e === n - 1 ? (b === m - 1 ? 1 : 0) : G64[(b + 1) * stride + (e + 2)]! * (1 - weights[e + 1]!);
      if (suf === 0) continue;
      const val = pre * bp * suf;
      margDiff[s]! += val;
      margDiff[s + len]! -= val;
    }
  }
  let run = 0;
  for (let j = 0; j < n; j++) {
    run += margDiff[j]!;
    out[j] = run / total;
  }
  return total;
}

function logit(p: number): number {
  const q = Math.min(0.999999, Math.max(0.000001, p));
  return Math.log(q / (1 - q));
}
function sigmoid(x: number): number {
  if (x > 30) return 0.999999;
  if (x < -30) return 0.000001;
  return 1 / (1 + Math.exp(-x));
}

const bpW = new Float64Array(MAXN);


// ---------------------------------------------------------------- puzzle
type Clues = number[][];

interface Puzzle {
  id: string;
  w: number;
  h: number;
  rows: Clues;
  cols: Clues;
}

const rowKnown = new Int8Array(MAXN);
const colKnown = new Int8Array(MAXN);
const lineOut = new Int8Array(MAXN);

class Solver {
  w: number; h: number; rows: Clues; cols: Clues;
  grid: Int8Array;
  queue: Int32Array;
  inQueue: Uint8Array;
  qHead = 0; qTail = 0; qSize = 0;
  budgetHit = false;
  bestGrid: Int8Array | null = null;
  bestUnknown = 1e9;
  rowProb: Float64Array;
  colProb: Float64Array;
  probs: Float64Array;
  rowMargCache: Float64Array;
  colMargCache: Float64Array;
  rowHash: Float64Array;
  colHash: Float64Array;
  rowMsg: Float64Array;
  colMsg: Float64Array;
  density: number;

  constructor(p: Puzzle) {
    this.w = p.w; this.h = p.h; this.rows = p.rows; this.cols = p.cols;
    this.grid = new Int8Array(p.w * p.h);
    this.queue = new Int32Array(p.w + p.h);
    this.inQueue = new Uint8Array(p.w + p.h);
    this.rowProb = new Float64Array(p.w * p.h);
    this.colProb = new Float64Array(p.w * p.h);
    this.probs = new Float64Array(p.w * p.h);
    this.rowMargCache = new Float64Array(p.w * p.h);
    this.colMargCache = new Float64Array(p.w * p.h);
    this.rowHash = new Float64Array(p.h).fill(-1);
    this.colHash = new Float64Array(p.w).fill(-1);
    this.rowMsg = new Float64Array(p.w * p.h).fill(0.5);
    this.colMsg = new Float64Array(p.w * p.h).fill(0.5);
    let filled = 0;
    for (const cl of p.rows) for (const b of cl) filled += b;
    this.density = Math.min(0.95, Math.max(0.05, filled / (p.w * p.h)));
  }

  enqueue(line: number): void {
    if (this.inQueue[line] === 0) {
      this.inQueue[line] = 1;
      this.queue[this.qTail++] = line;
      if (this.qTail === this.queue.length) this.qTail = 0;
      this.qSize++;
    }
  }

  // Propagate from the queued lines until a fixed point.
  // grid is mutated in place. Returns 1 solved, 0 stalled, -1 contradiction, -2 budget.
  propagate(grid: Int8Array, seedAll: boolean, seedLines: number[] | null): number {
    this.qHead = 0; this.qTail = 0; this.qSize = 0;
    this.inQueue.fill(0);
    if (seedAll) {
      for (let i = 0; i < this.h + this.w; i++) this.enqueue(i);
    } else if (seedLines) {
      for (const l of seedLines) this.enqueue(l);
    }
    while (this.qSize > 0) {
      const line = this.queue[this.qHead++];
      if (this.qHead === this.queue.length) this.qHead = 0;
      this.qSize--;
      this.inQueue[line] = 0;
      if (work >= workLimit) { this.budgetHit = true; return -2; }
      if (line < this.h) {
        const r = line;
        for (let c = 0; c < this.w; c++) rowKnown[c] = grid[r * this.w + c];
        if (!solveLine(this.rows[r]!, rowKnown, this.w, lineOut)) return -1;
        for (let c = 0; c < this.w; c++) {
          const v = lineOut[c]!;
          if (v !== 0 && grid[r * this.w + c] === 0) {
            grid[r * this.w + c] = v;
            this.enqueue(this.h + c);
          }
        }
      } else {
        const c = line - this.h;
        for (let r = 0; r < this.h; r++) colKnown[r] = grid[r * this.w + c];
        if (!solveLine(this.cols[c]!, colKnown, this.h, lineOut)) return -1;
        for (let r = 0; r < this.h; r++) {
          const v = lineOut[r]!;
          if (v !== 0 && grid[r * this.w + c] === 0) {
            grid[r * this.w + c] = v;
            this.enqueue(r);
          }
        }
      }
    }
    return this.isSolved(grid) ? 1 : 0;
  }

  isSolved(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return false;
    return true;
  }

  countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === 0) n++;
    return n;
  }

  // Combined row/column fill probability for every unknown cell.
  // A line's marginal is exact for that line alone; row and column
  // marginals are combined as if independent (they are not, so the
  // result is a heuristic, not a true probability -- but on the practice
  // set a combined value above 0.9 is right ~99% of the time). Fills
  // this.probs; returns false on a line contradiction.
  // Per-line marginals are cached by a hash of the line's known cells:
  // a line's marginals depend only on its own known cells, so between
  // search nodes most lines are unchanged and reuse their cached map.
  combinedProbs(grid: Int8Array): boolean {
    const { w, h } = this;
    for (let r = 0; r < h; r++) {
      for (let c = 0; c < w; c++) rowKnown[c] = grid[r * w + c];
      let hh = 0;
      for (let c = 0; c < w; c++) hh = (hh * 31 + (rowKnown[c]! + 2)) % 4294967291;
      const base = r * w;
      if (this.rowHash[r] === hh) {
        for (let c = 0; c < w; c++) this.rowProb[base + c] = this.rowMargCache[base + c]!;
      } else {
        if (lineMarginals(this.rows[r]!, rowKnown, w, margOut) === 0) return false;
        for (let c = 0; c < w; c++) {
          this.rowProb[base + c] = margOut[c]!;
          this.rowMargCache[base + c] = margOut[c]!;
        }
        this.rowHash[r] = hh;
      }
    }
    for (let c = 0; c < w; c++) {
      for (let r = 0; r < h; r++) colKnown[r] = grid[r * w + c];
      let hh = 0;
      for (let r = 0; r < h; r++) hh = (hh * 31 + (colKnown[r]! + 2)) % 4294967291;
      if (this.colHash[c] === hh) {
        for (let r = 0; r < h; r++) this.colProb[r * w + c] = this.colMargCache[r * w + c]!;
      } else {
        if (lineMarginals(this.cols[c]!, colKnown, h, margOut) === 0) return false;
        for (let r = 0; r < h; r++) {
          this.colProb[r * w + c] = margOut[r]!;
          this.colMargCache[r * w + c] = margOut[r]!;
        }
        this.colHash[c] = hh;
      }
    }
    for (let i = 0; i < w * h; i++) {
      if (grid[i] !== 0) { this.probs[i] = grid[i] === 1 ? 1 : 0; continue; }
      const pr = Math.min(0.999999, Math.max(0.000001, this.rowProb[i]!));
      const pc = Math.min(0.999999, Math.max(0.000001, this.colProb[i]!));
      this.probs[i] = (pr * pc) / (pr * pc + (1 - pr) * (1 - pc));
    }
    return true;
  }

  // Depth-first search with propagation at every node, branching on the
  // unknown cell whose combined probability is most extreme (the
  // decimation choice: the cell the two directions most agree on), most
  // likely value first. grid is mutated on success (holds the solution).
  // Returns 1 solved, 0 exhausted (this branch holds no solution --
  // a proof, used by solve() to abandon a bad decimation), -1 budget
  // or depth limit (unknown, not a proof).
  dfs(grid: Int8Array, depth: number): number {
    if (this.budgetHit || work >= workLimit) { this.budgetHit = true; return -1; }
    if (depth > 3000) return -1;
    if (!this.combinedProbs(grid)) return 0;
    let idx = -1; let best = -1; let bestP = 0.5; let unknown = 0;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== 0) continue;
      unknown++;
      const p = this.probs[i]!;
      const cert = p >= 0.5 ? p : 1 - p;
      if (cert > best) { best = cert; idx = i; bestP = p; }
    }
    if (unknown < this.bestUnknown) {
      this.bestUnknown = unknown;
      this.bestGrid = new Int8Array(grid);
    }
    if (idx < 0) return 1; // solved
    const r = Math.floor(idx / this.w);
    const c = idx % this.w;
    const first = bestP >= 0.5 ? 1 : -1;
    for (let t = 0; t < 2; t++) {
      const v = t === 0 ? first : -first;
      const g = new Int8Array(grid);
      g[idx] = v;
      const st = this.propagate(g, false, [r, this.h + c]);
      if (st === 1) { grid.set(g); return 1; }
      if (st === -2) return -1;
      if (st === 0) {
        const dr = this.dfs(g, depth + 1);
        if (dr === 1) { grid.set(g); return 1; }
        if (dr === -1) return -1;
      }
      if (this.budgetHit) return -1;
    }
    return 0;
  }

  // Loopy belief propagation on the row/column factor graph. Each row
  // (column) factor sends a message to each of its cells: the weighted
  // line marginal, with the cell's own incoming message divided out in
  // log-odds, so a factor never echoes a cell's own belief back to it.
  // The prior is the puzzle's exact fill density (the total filled cells
  // are fixed by the clues). Messages are damped; the loop stops early
  // when they stop moving. Fills this.probs with the beliefs. Returns
  // false on a line contradiction.
  bp(rounds: number, damp: number): boolean {
    const { w, h } = this;
    const grid = this.grid;
    const dLogit = logit(this.density);
    for (let it = 0; it < rounds; it++) {
      let maxChange = 0;
      for (let r = 0; r < h; r++) {
        for (let c = 0; c < w; c++) {
          const g = grid[r * w + c];
          if (g === 1) bpW[c] = 1;
          else if (g === -1) bpW[c] = 0;
          else bpW[c] = Math.min(0.999, Math.max(0.001, sigmoid(dLogit + logit(this.colMsg[r * w + c]!))));
        }
        if (weightedMarginals(this.rows[r]!, w, bpW, margOut) === 0) return false;
        for (let c = 0; c < w; c++) {
          if (grid[r * w + c] !== 0) continue;
          const a = bpW[c]!;
          const newLogit = logit(margOut[c]!) - logit(a);
          const upd = (1 - damp) * logit(this.rowMsg[r * w + c]!) + damp * newLogit;
          const nv = Math.min(0.999, Math.max(0.001, sigmoid(upd)));
          const ch = Math.abs(nv - this.rowMsg[r * w + c]!);
          if (ch > maxChange) maxChange = ch;
          this.rowMsg[r * w + c] = nv;
        }
      }
      for (let c = 0; c < w; c++) {
        for (let r = 0; r < h; r++) {
          const g = grid[r * w + c];
          if (g === 1) bpW[r] = 1;
          else if (g === -1) bpW[r] = 0;
          else bpW[r] = Math.min(0.999, Math.max(0.001, sigmoid(dLogit + logit(this.rowMsg[r * w + c]!))));
        }
        if (weightedMarginals(this.cols[c]!, h, bpW, margOut) === 0) return false;
        for (let r = 0; r < h; r++) {
          if (grid[r * w + c] !== 0) continue;
          const a = bpW[r]!;
          const newLogit = logit(margOut[r]!) - logit(a);
          const upd = (1 - damp) * logit(this.colMsg[r * w + c]!) + damp * newLogit;
          const nv = Math.min(0.999, Math.max(0.001, sigmoid(upd)));
          const ch = Math.abs(nv - this.colMsg[r * w + c]!);
          if (ch > maxChange) maxChange = ch;
          this.colMsg[r * w + c] = nv;
        }
      }
      if (maxChange < 0.001) break;
    }
    for (let i = 0; i < w * h; i++) {
      const g = grid[i];
      if (g === 1) { this.probs[i] = 1; continue; }
      if (g === -1) { this.probs[i] = 0; continue; }
      this.probs[i] = sigmoid(dLogit + logit(this.rowMsg[i]!) + logit(this.colMsg[i]!));
    }
    return true;
  }

  // Decimation: propagate, run belief propagation, fix every unknown
  // cell whose belief is at least threshold (filled) or at most
  // 1-threshold (empty), repeat. Returns 1 solved, 0 stalled,
  // -1 contradiction, -2 budget.
  decimateLoop(threshold: number): number {
    const grid = this.grid;
    for (let round = 0; round < 200; round++) {
      const st = this.propagate(grid, true, null);
      if (st !== 0) return st;
      if (!this.bp(BP_ROUNDS, BP_DAMP)) return -1;
      let fixed = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== 0) continue;
        const p = this.probs[i]!;
        if (p >= threshold) { grid[i] = 1; fixed++; }
        else if (p <= 1 - threshold) { grid[i] = -1; fixed++; }
      }
      if (fixed === 0) return 0;
      const u = this.countUnknown(grid);
      if (u < this.bestUnknown) {
        this.bestUnknown = u;
        this.bestGrid = new Int8Array(grid);
      }
    }
    return 0;
  }

  solve(): Int8Array {
    const grid = this.grid;
    const puzzleCap = workLimit;
    let st = this.propagate(grid, true, null);
    if (st === 1) return grid;
    this.bestUnknown = this.countUnknown(grid);
    this.bestGrid = new Int8Array(grid);
    if (st === 0) {
      // Belief-propagation decimation, then search of the remainder.
      // Decimation fixes cells on belief alone, so a fix can be wrong
      // without contradicting: the search is what proves it. A
      // threshold whose remainder the search proves unsatisfiable is
      // abandoned for a safer one; a threshold whose remainder is too
      // big for the search is followed by a more aggressive one. The
      // first attempt keeps a third of the puzzle's budget in reserve
      // for such a retry. The grid is always restored to the
      // post-propagation state between attempts, so a wrong batch of
      // fixes can never poison the search.
      const rootGrid = new Int8Array(grid);
      let t = 0.9999;
      const tried = new Set<number>();
      for (let a = 0; a < 3 && work < puzzleCap; a++) {
        tried.add(t);
        grid.set(rootGrid);
        this.rowMsg.fill(0.5);
        this.colMsg.fill(0.5);
        workLimit = puzzleCap;
        const r = this.decimateLoop(t);
        if (r === 1) return grid;
        if (r === -2) break;
        let dr = -1;
        if (r === 0) {
          const remaining = puzzleCap - work;
          if (remaining <= 0) break;
          const dfsCap = a === 0 ? Math.floor(remaining * 2 / 3) : remaining;
          workLimit = work + dfsCap;
          this.budgetHit = false;
          dr = this.dfs(grid, 0);
          if (dr === 1 || this.isSolved(grid)) return grid;
          if (work >= puzzleCap) break;
        }
        if (r === -1 || dr === 0) {
          // Decimation contradicted, or the search proved the
          // remainder unsatisfiable: go safer.
          if (t === 0.9999) t = 0.99999;
          else if (t === 0.99999) t = 0.999999;
          else if (t === 0.99) t = 0.99999;
          else break;
        } else {
          // Search hit its attempt cap: the remainder is too big, so
          // go more aggressive (if not tried), else safer.
          if (!tried.has(0.99)) t = 0.99;
          else if (t === 0.9999) t = 0.99999;
          else if (t === 0.99) t = 0.99999;
          else break;
        }
        if (tried.has(t)) break;
      }
      // Fallback: search the undecimated grid with what is left.
      grid.set(rootGrid);
      if (work < puzzleCap) {
        workLimit = puzzleCap;
        this.budgetHit = false;
        this.dfs(grid, 0);
      }
    }
    // Solved (dfs copied the solution into grid), otherwise the best
    // partial grid seen (unknown cells render as '.'), still a valid
    // answer file, worth 0 points but "answered".
    if (this.isSolved(grid)) return grid;
    return this.bestGrid ?? grid;
  }
}

// ---------------------------------------------------------------- driver
function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.split('\n');
  const [w, h] = lines[0]!.trim().split(/\s+/).map(Number);
  const parseClue = (s: string | undefined): number[] => {
    if (s === undefined) return [];
    const t = s.trim();
    if (t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clues = [];
  for (let r = 0; r < h!; r++) rows.push(parseClue(lines[1 + r]));
  const cols: Clues = [];
  for (let c = 0; c < w!; c++) cols.push(parseClue(lines[1 + h! + c]));
  return { id, w: w!, h: h!, rows, cols };
}

function render(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let r = 0; r < p.h; r++) {
    let s = '';
    for (let c = 0; c < p.w; c++) s += grid[r * p.w + c] === 1 ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const ids = readdirSync(INPUT_DIR).sort().filter((d) => /^i\d{3}$/.test(d));
const puzzles: Puzzle[] = [];
for (const id of ids) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  puzzles.push(parsePuzzle(id, text));
}
// Smallest first, so the small puzzles are banked early and the remaining
// work budget goes to the big ones. Each puzzle's work cap is 60% of the
// budget still left (unused budget rolls forward), so a puzzle that
// thrashes cannot starve the ones after it; the last (largest) puzzle
// takes everything that is left.
puzzles.sort((a, b) => a.w * a.h - b.w * b.h);
for (let k = 0; k < puzzles.length; k++) {
  const p = puzzles[k]!;
  workLimit = k === puzzles.length - 1
    ? WORK_BUDGET
    : work + Math.floor((WORK_BUDGET - work) * 3 / 5);
  const solver = new Solver(p);
  const grid = solver.solve();
  mkdirSync(join(OUTPUT_DIR, p.id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, p.id, 'solution.txt'), render(p, grid));
}
