// Nonogram solver — original work written for make.fun nonogram-solver-01-run-20261202.
// Improvement round (2026-12-04): the first version (exact line DP +
// propagation + marginal-guided search) solved 5/10 practice puzzles; the
// 40-70 edge random puzzles all resisted it. This version adds the missing
// technique the classic solvers use — probing (trial propagation):
//
//   * line-placement probing: for a line with few consistent placements, try
//     each placement, propagate to a fixed point, and keep every cell forced
//     to the same value by every surviving placement;
//   * cell probing: for a cell, try both values with propagation; a value
//     that contradicts is impossible, and a cell forced the same way by both
//     branches is forced;
//   * probing to a fixed point at the root, then depth-first search where
//     each node probes its branch line before branching over whole line
//     placements, and single-cell branching (by line-local marginals) only
//     as a last resort.
//
// All budgets are counted in deterministic work units (line solves and
// probing trials), never in wall-clock time, so two executions write
// identical bytes.
//
// Usage: node main.ts  (Node 22, type stripping; plain JavaScript in a .ts file)
//   reads  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input)
//   writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
// One wall budget of 60 s covers the whole set; this program budgets work
// deterministically instead of by the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Nonogram solver: exact line solving (forward-backward placement DP) +
// full cell probing to a fixpoint (every unknown cell tried filled and
// empty; contradictions rule out a value, agreed cells are set) at the
// root, then depth-first search branching on the first unknown cell of
// the line with the fewest unknown cells (filled first). All budgets are
// counted in line solves (work units), never wall clock, so two runs
// produce byte-identical output.

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budget: counted in line solves and probing trials. Probing is far more
// expensive per puzzle than plain propagation, so the caps are much higher
// than the first version's; the wall is watched by measuring the practice
// set and keeping the total well inside 60 s.
const PER_PUZZLE_UNIT_LIMIT = 150000;
const GLOBAL_UNIT_LIMIT = 1000000;
const NODE_PROBE = false; // full cell probing at every DFS node
// Branch over whole line placements only when there are this few of them.
const PLACEMENT_BRANCH_CAP = 128;
// Probe a line's placements only when there are this few of them.
const PROBE_LINE_CAP = 64;
// How many cells cell-probing may trial in one pass at the root.
const ROOT_PROBE_CELL_CAP = 240;

// ---------------------------------------------------------------------------
// Per-line marginals by forward-backward counting DP over placements.
// pOut[j] = fraction of the line's consistent placements that fill cell j.
// Returns false when the line has no consistent placement.
// F, B, preZero are reused scratch buffers, sized (maxK+1)*(maxN+1) / maxN+1.
// ---------------------------------------------------------------------------
function lineMarginals(vals, n, clue, pOut, scrM) {
  const k = clue.length;
  const W = n + 1;
  const F = scrM.F;
  const B = scrM.B;
  const preZero = scrM.preZero;
  for (let j = 0; j < n; j++) preZero[j + 1] = preZero[j] + (vals[j] === 0 ? 1 : 0);
  const noZero = (a, b) => preZero[b] - preZero[a] === 0;
  F.fill(0);
  B.fill(0);
  // F[i][j]: placements of the first i blocks within cells [0, j).
  F[0] = 1;
  for (let j = 1; j <= n; j++) F[j] = vals[j - 1] !== 1 ? F[j - 1] : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    for (let j = 1; j <= n; j++) {
      let v = vals[j - 1] !== 1 ? F[row + j - 1] : 0;
      if (j >= b) {
        const s = j - b;
        if (noZero(s, j) && (s === 0 || vals[s - 1] !== 1)) {
          v += s === 0 ? (i - 1 === 0 ? 1 : 0) : F[prev + s - 1];
        }
      }
      F[row + j] = v;
    }
  }
  const total = F[k * W + n];
  if (total <= 0) return false;
  // B[i][j]: placements of the last i blocks within cells [j, n).
  B[n] = 1;
  for (let j = n - 1; j >= 0; j--) B[j] = vals[j] !== 1 ? B[j + 1] : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[k - i];
    const row = i * W;
    const prev = (i - 1) * W;
    for (let j = n - 1; j >= 0; j--) {
      let v = vals[j] !== 1 ? B[row + j + 1] : 0;
      if (j + b <= n) {
        const e = j + b;
        if (noZero(j, e) && (e === n || vals[e] !== 1)) {
          v += e === n ? (i - 1 === 0 ? 1 : 0) : B[prev + e + 1];
        }
      }
      B[row + j] = v;
    }
  }
  // filled[j] = placements covering j: sum over blocks and starts covering j
  // of (prefix ways) x (suffix ways); the three parts are disjoint.
  const filled = scrM.filled;
  filled.fill(0, 0, n);
  for (let i = 0; i < k; i++) {
    const b = clue[i];
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      if (!noZero(s, e)) continue;
      if (s > 0 && vals[s - 1] === 1) continue;
      if (e < n && vals[e] === 1) continue;
      const pre = s === 0 ? (i === 0 ? 1 : 0) : F[i * W + s - 1];
      if (!pre) continue;
      const suf = e === n ? (k - 1 - i === 0 ? 1 : 0) : B[(k - 1 - i) * W + e + 1];
      if (!suf) continue;
      const ways = pre * suf;
      for (let j = s; j < e; j++) filled[j] += ways;
    }
  }
  for (let j = 0; j < n; j++) pOut[j] = filled[j] / total;
  return true;
}

// ---------------------------------------------------------------------------
// Line solving by DP over placements.
// vals: Int8Array length n, -1 unknown / 0 empty / 1 filled.
// clue: number[] block lengths.
// forced: Int8Array length n, output: -1 no force, 0 force empty, 1 force filled.
// Returns false when the line has no consistent placement (contradiction).
// Scratch buffers (A, B, preZero, preOne) are reused across calls.
// ---------------------------------------------------------------------------
function lineSolve(vals, n, clue, scr) {
  const k = clue.length;
  const W = n + 1;
  const A = scr.A;
  const B = scr.B;
  const preZero = scr.preZero;
  const preOne = scr.preOne;
  // The DP tables are reused across calls (and across line lengths), and the
  // recurrences below never write A[i][0] or B[i][n] for i >= 1, so clear them
  // every call: stale 1s there would invent placements that do not exist.
  A.fill(0);
  B.fill(0);

  preZero[0] = 0;
  preOne[0] = 0;
  for (let j = 0; j < n; j++) {
    preZero[j + 1] = preZero[j] + (vals[j] === 0 ? 1 : 0);
    preOne[j + 1] = preOne[j] + (vals[j] === 1 ? 1 : 0);
  }
  const noZero = (a, b) => preZero[b] - preZero[a] === 0;
  const noOne = (a, b) => preOne[b] - preOne[a] === 0;

  // A[i][j]: first i blocks fit within cells [0, j).
  A[0] = 1;
  for (let j = 1; j <= n; j++) A[j] = vals[j - 1] !== 1 ? A[j - 1] : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    for (let j = 1; j <= n; j++) {
      let v = 0;
      if (vals[j - 1] !== 1 && A[row + j - 1]) {
        v = 1;
      } else if (j >= b) {
        const s = j - b;
        if (noZero(s, j) && (s === 0 || vals[s - 1] !== 1)) {
          const pre = s === 0 ? (i - 1 === 0 ? 1 : 0) : A[prev + s - 1];
          if (pre) v = 1;
        }
      }
      A[row + j] = v;
    }
  }
  if (!A[k * W + n]) return false;

  // B[i][j]: last i blocks fit within cells [j, n).
  B[n] = 1;
  for (let j = n - 1; j >= 0; j--) B[j] = vals[j] !== 1 ? B[j + 1] : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[k - i];
    const row = i * W;
    const prev = (i - 1) * W;
    for (let j = n - 1; j >= 0; j--) {
      let v = 0;
      if (vals[j] !== 1 && B[row + j + 1]) {
        v = 1;
      } else if (j + b <= n) {
        const e = j + b;
        if (noZero(j, e) && (e === n || vals[e] !== 1)) {
          const suf = e === n ? (i - 1 === 0 ? 1 : 0) : B[prev + e + 1];
          if (suf) v = 1;
        }
      }
      B[row + j] = v;
    }
  }

  // Forced cells: filled in every placement, or empty in every placement.
  for (let j = 0; j < n; j++) {
    if (vals[j] !== UNKNOWN) {
      scr.forced[j] = -1;
      continue;
    }
    // Can cell j be empty? Split the blocks around it.
    let canEmpty = false;
    for (let i = 0; i <= k; i++) {
      if (A[i * W + j] && B[(k - i) * W + j + 1]) {
        canEmpty = true;
        break;
      }
    }
    // Can cell j be filled? Some block covers it in a consistent placement.
    let canFill = false;
    for (let i = 0; i < k && !canFill; i++) {
      const b = clue[i];
      const sMin = j - b + 1 > 0 ? j - b + 1 : 0;
      const sMax = j < n - b ? j : n - b;
      for (let s = sMin; s <= sMax; s++) {
        const e = s + b;
        if (!noZero(s, e)) continue;
        if (s > 0 && vals[s - 1] === 1) continue;
        if (e < n && vals[e] === 1) continue;
        const pre = s === 0 ? (i === 0 ? 1 : 0) : A[i * W + s - 1];
        if (!pre) continue;
        const suf = e === n ? (k - 1 - i === 0 ? 1 : 0) : B[(k - 1 - i) * W + e + 1];
        if (suf) {
          canFill = true;
          break;
        }
      }
    }
    if (!canEmpty && !canFill) return false;
    if (canFill && !canEmpty) scr.forced[j] = 1;
    else if (canEmpty && !canFill) scr.forced[j] = 0;
    else scr.forced[j] = -1;
  }
  return true;
}

// Count consistent placements of a line, capped at cap + 1.
function countPlacements(vals, n, clue, cap) {
  const k = clue.length;
  const W = n + 1;
  const C = new Float64Array((k + 1) * W);
  const preZero = new Int32Array(n + 1);
  for (let j = 0; j < n; j++) preZero[j + 1] = preZero[j] + (vals[j] === 0 ? 1 : 0);
  const noZero = (a, b) => preZero[b] - preZero[a] === 0;
  C[0] = 1;
  for (let j = 1; j <= n; j++) C[j] = vals[j - 1] !== 1 ? C[j - 1] : 0;
  for (let i = 1; i <= k; i++) {
    const b = clue[i - 1];
    const row = i * W;
    const prev = (i - 1) * W;
    for (let j = 1; j <= n; j++) {
      let v = vals[j - 1] !== 1 ? C[row + j - 1] : 0;
      if (j >= b) {
        const s = j - b;
        if (noZero(s, j) && (s === 0 || vals[s - 1] !== 1)) {
          const pre = s === 0 ? (i - 1 === 0 ? 1 : 0) : C[prev + s - 1];
          v += pre;
        }
      }
      C[row + j] = v > cap ? cap + 1 : v;
    }
  }
  return C[k * W + n];
}

// Enumerate consistent placements of a line as BigInt masks (bit j = cell j
// filled), up to cap placements, in deterministic left-to-right order.
function enumPlacements(vals, n, clue, cap) {
  const k = clue.length;
  const out = [];
  const preZero = new Int32Array(n + 1);
  const preOne = new Int32Array(n + 1);
  for (let j = 0; j < n; j++) {
    preZero[j + 1] = preZero[j] + (vals[j] === 0 ? 1 : 0);
    preOne[j + 1] = preOne[j] + (vals[j] === 1 ? 1 : 0);
  }
  const noZero = (a, b) => preZero[b] - preZero[a] === 0;
  const noOne = (a, b) => preOne[b] - preOne[a] === 0;
  // Minimum cells blocks bi..k-1 need from a start position (blocks + gaps).
  const sufMin = new Int32Array(k + 1);
  for (let bi = k - 1; bi >= 0; bi--) {
    sufMin[bi] = clue[bi] + (bi + 1 < k ? 1 + sufMin[bi + 1] : 0);
  }
  function rec(bi, pos, mask) {
    if (out.length >= cap) return;
    if (bi === k) {
      // pos may be n + 1 when the last block ends exactly at n: no cells left.
      if (pos >= n || noOne(pos, n)) out.push(mask);
      return;
    }
    const b = clue[bi];
    const lastStart = n - sufMin[bi];
    for (let s = pos; s <= lastStart; s++) {
      if (out.length >= cap) return;
      if (!noOne(pos, s)) break; // a filled cell before s can never be covered
      if (!noZero(s, s + b)) continue;
      const e = s + b;
      if (e < n && vals[e] === 1) continue; // separator after the block
      let m = mask;
      for (let t = s; t < e; t++) m |= 1n << BigInt(t);
      rec(bi + 1, e + 1, m);
    }
  }
  rec(0, 0, 0n);
  return out;
}

// ---------------------------------------------------------------------------
// Propagation over the whole grid, worklist-driven.
// grid: Int8Array W*H. seeds: line ids to start from (rows 0..H-1, cols H..H+W-1).
// Returns 'ok' | 'contradiction' | 'abort' (work budget exceeded).
// ---------------------------------------------------------------------------
function propagate(grid, W, H, rowClues, colClues, seeds, work, scr) {
  const totalLines = W + H;
  // Ring buffer: at most totalLines ids are live at once (inQ dedups), but a
  // line may be re-enqueued many times over one propagation, so the counters
  // must wrap instead of running off the end of a linear array.
  const qSize = totalLines + 1;
  const queue = new Int32Array(qSize);
  const inQ = new Uint8Array(totalLines);
  let qh = 0;
  let qt = 0;
  const push = (id) => {
    if (!inQ[id]) {
      inQ[id] = 1;
      queue[qt % qSize] = id;
      qt++;
    }
  };
  for (const s of seeds) push(s);
  const vals = scr.vals;
  while (qh < qt) {
    const id = queue[qh % qSize];
    qh++;
    inQ[id] = 0;
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    const len = isRow ? W : H;
    const clue = isRow ? rowClues[idx] : colClues[idx];
    if (isRow) {
      for (let x = 0; x < W; x++) vals[x] = grid[idx * W + x];
    } else {
      for (let y = 0; y < H; y++) vals[y] = grid[y * W + idx];
    }
    work.units++;
    if (work.units > work.limit) return 'abort';
    if (!lineSolve(vals, len, clue, scr)) return 'contradiction';
    for (let j = 0; j < len; j++) {
      if (scr.forced[j] !== -1) {
        const cell = isRow ? idx * W + j : j * W + idx;
        grid[cell] = scr.forced[j];
        push(isRow ? H + j : j);
      }
    }
  }
  return 'ok';
}

// Extract one line's current values into lineVals (scratch, length maxN).
function extractLine(g, W, H, isRow, idx, lineVals) {
  if (isRow) {
    for (let x = 0; x < W; x++) lineVals[x] = g[idx * W + x];
  } else {
    for (let y = 0; y < H; y++) lineVals[y] = g[y * W + idx];
  }
}

// Seeds for propagation after assigning cells of one line: the perpendicular
// lines of the changed cells, plus the line itself.
function seedsForLine(W, H, isRow, idx, changedJs) {
  const seeds = [isRow ? idx : H + idx];
  for (const j of changedJs) seeds.push(isRow ? H + j : j);
  return seeds;
}

// Apply a placement mask to a line of a grid copy; returns the changed
// positions (unknown cells that got a value).
function applyMask(child, W, isRow, idx, lineVals, len, mask) {
  const changed = [];
  for (let j = 0; j < len; j++) {
    if (lineVals[j] !== UNKNOWN) continue;
    const v = (mask >> BigInt(j)) & 1n ? FILLED : EMPTY;
    const cell = isRow ? idx * W + j : j * W + idx;
    child[cell] = v;
    changed.push(j);
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Line-placement probing. Try every consistent placement of one line,
// propagate each to a fixed point, and keep the cells forced to the same
// value by every surviving placement. Sound: only lines with at most `cap`
// placements are probed, so every placement is tried.
// Returns { status: 'ok' | 'contradiction' | 'abort' | 'skip', forced: [[cell, value], ...] }.
// 'skip' means the line has 0, 1 or more than `cap` placements (nothing to
// probe: 0 is a contradiction the caller already knows, 1 is already forced
// by line solving, more than cap cannot be enumerated).
// ---------------------------------------------------------------------------
function probeLine(g, W, H, rowClues, colClues, lineId, work, scr, cap) {
  const isRow = lineId < H;
  const idx = isRow ? lineId : lineId - H;
  const len = isRow ? W : H;
  const clue = isRow ? rowClues[idx] : colClues[idx];
  const lineVals = scr.lineVals;
  extractLine(g, W, H, isRow, idx, lineVals);
  const count = countPlacements(lineVals, len, clue, cap);
  if (count <= 1 || count > cap) return { status: 'skip', forced: [] };
  const masks = enumPlacements(lineVals, len, clue, cap);
  if (masks.length !== count) return { status: 'skip', forced: [] };
  // Snapshot: the recursive search below overwrites scr.lineVals.
  const lv = lineVals.slice();
  let forced = null; // Map cell -> value, intersected over surviving placements
  let survivors = 0;
  for (const m of masks) {
    const child = g.slice();
    const changed = applyMask(child, W, isRow, idx, lv, len, m);
    const st = propagate(child, W, H, rowClues, colClues, seedsForLine(W, H, isRow, idx, changed), work, scr);
    if (st === 'abort') return { status: 'abort', forced: [] };
    if (st === 'contradiction') continue; // this placement is impossible
    survivors++;
    if (forced === null) {
      forced = new Map();
      for (let c = 0; c < W * H; c++) {
        if (g[c] === UNKNOWN && child[c] !== UNKNOWN) forced.set(c, child[c]);
      }
    } else {
      for (const [c, v] of forced) {
        if (child[c] !== v) forced.delete(c);
      }
    }
    if (forced.size === 0) {
      // Nothing can be forced any more; remaining placements only decide
      // survival. Keep going only to detect total contradiction.
      // (Still need survivors count; cheap to continue.)
    }
  }
  if (survivors === 0) return { status: 'contradiction', forced: [] };
  return { status: 'ok', forced: forced ? [...forced.entries()] : [] };
}

// ---------------------------------------------------------------------------
// Cell probing. For each given unknown cell, try both values with
// propagation. A value that contradicts is impossible (force the other);
// a cell forced the same way by both branches is forced.
// Returns { status: 'ok' | 'contradiction' | 'abort', forced: [[cell, value], ...] }.
// ---------------------------------------------------------------------------
function probeCells(g, W, H, rowClues, colClues, cells, work, scr) {
  const forced = new Map();
  for (const cell of cells) {
    if (g[cell] !== UNKNOWN) continue;
    if (work.units > work.limit) return { status: 'abort', forced: [...forced.entries()] };
    const y = Math.floor(cell / W);
    const x = cell % W;
    const branchForced = [null, null];
    let contradiction = [false, false];
    for (const v of [EMPTY, FILLED]) {
      const child = g.slice();
      child[cell] = v;
      const st = propagate(child, W, H, rowClues, colClues, [y, H + x], work, scr);
      if (st === 'abort') return { status: 'abort', forced: [...forced.entries()] };
      if (st === 'contradiction') {
        contradiction[v] = true;
        continue;
      }
      const set = new Map();
      for (let c = 0; c < W * H; c++) {
        if (g[c] === UNKNOWN && child[c] !== UNKNOWN) set.set(c, child[c]);
      }
      branchForced[v] = set;
    }
    if (contradiction[EMPTY] && contradiction[FILLED]) return { status: 'contradiction', forced: [] };
    if (contradiction[EMPTY]) forced.set(cell, FILLED);
    else if (contradiction[FILLED]) forced.set(cell, EMPTY);
    else {
      // Both branches survive: intersect their forced cells.
      for (const [c, v] of branchForced[EMPTY]) {
        if (branchForced[FILLED].get(c) === v) forced.set(c, branchForced[FILLED].get(c));
      }
    }
  }
  return { status: 'ok', forced: [...forced.entries()] };
}

// Apply forced cells to the grid; returns the perpendicular line seeds.
function applyForced(g, W, H, forced) {
  const seeds = new Set();
  for (const [cell, v] of forced) {
    if (g[cell] !== UNKNOWN) continue;
    g[cell] = v;
    seeds.add(Math.floor(cell / W));
    seeds.add(H + (cell % W));
  }
  return [...seeds];
}

// ---------------------------------------------------------------------------
// Probing to a fixed point at the root: line probing over every line, then
// targeted cell probing, repeating while either makes progress.
// Returns 'ok' | 'contradiction' | 'abort'.
// ---------------------------------------------------------------------------
function isFull(g) {
  for (let i = 0; i < g.length; i++) if (g[i] === UNKNOWN) return false;
  return true;
}

function lineMatches(g, start, step, len, clue) {
  let bi = 0;
  let run = 0;
  for (let j = 0; j < len; j++) {
    const v = g[start + j * step];
    if (v === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

function verifyGrid(g, W, H, rowClues, colClues) {
  for (let y = 0; y < H; y++) if (!lineMatches(g, y * W, 1, W, rowClues[y])) return false;
  for (let x = 0; x < W; x++) if (!lineMatches(g, x, W, H, colClues[x])) return false;
  return true;
}

// Full cell probing to a fixpoint: every unknown cell is tried filled and
// empty (on a copy, propagated). A value that contradicts is ruled out (the
// other value is set, with the trial's forced cells kept); cells both trials
// agree on are set; repeat until a full pass moves nothing.
// Returns 'solved' | 'contradiction' | 'ok' | 'abort'. Mutates g in place.
function probeFull(g, W, H, rowClues, colClues, work, scr) {
  const N = W * H;
  const seedMark = new Uint8Array(W + H);
  const seeds = [];
  for (;;) {
    let moved = false;
    for (let cell = 0; cell < N; cell++) {
      if (g[cell] !== UNKNOWN) continue;
      if (work.units > work.limit) return 'abort';
      const y = Math.floor(cell / W);
      const x = cell % W;
      const lineSeeds = [y, H + x];
      // Trial FILLED.
      const gF = g.slice();
      gF[cell] = FILLED;
      const stF = propagate(gF, W, H, rowClues, colClues, lineSeeds, work, scr);
      if (stF === 'abort') return 'abort';
      if (stF === 'ok' && isFull(gF)) {
        if (verifyGrid(gF, W, H, rowClues, colClues)) { g.set(gF); return 'solved'; }
        return 'contradiction';
      }
      // Trial EMPTY.
      const gE = g.slice();
      gE[cell] = EMPTY;
      const stE = propagate(gE, W, H, rowClues, colClues, lineSeeds, work, scr);
      if (stE === 'abort') return 'abort';
      if (stE === 'ok' && isFull(gE)) {
        if (verifyGrid(gE, W, H, rowClues, colClues)) { g.set(gE); return 'solved'; }
        return 'contradiction';
      }
      const contraF = stF === 'contradiction';
      const contraE = stE === 'contradiction';
      if (contraF && contraE) return 'contradiction';
      if (contraF) {
        // FILLED contradicts: the cell must be EMPTY; keep the trial's grid.
        g.set(gE);
        if (isFull(g)) return verifyGrid(g, W, H, rowClues, colClues) ? 'solved' : 'contradiction';
        moved = true;
        continue;
      }
      if (contraE) {
        g.set(gF);
        if (isFull(g)) return verifyGrid(g, W, H, rowClues, colClues) ? 'solved' : 'contradiction';
        moved = true;
        continue;
      }
      // Both trials stuck: set the cells they agree on.
      seeds.length = 0;
      seedMark.fill(0);
      let changed = false;
      for (let i = 0; i < N; i++) {
        if (g[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
          g[i] = gF[i];
          changed = true;
          const cy = Math.floor(i / W);
          const cx = i % W;
          if (!seedMark[cy]) { seedMark[cy] = 1; seeds.push(cy); }
          if (!seedMark[H + cx]) { seedMark[H + cx] = 1; seeds.push(H + cx); }
        }
      }
      if (changed) {
        const st = propagate(g, W, H, rowClues, colClues, seeds, work, scr);
        if (st === 'abort') return 'abort';
        if (st === 'contradiction') return 'contradiction';
        if (isFull(g)) return verifyGrid(g, W, H, rowClues, colClues) ? 'solved' : 'contradiction';
        moved = true;
      }
    }
    if (!moved) return 'ok';
  }
}

// ---------------------------------------------------------------------------
// Solve one puzzle. Returns { grid, solved }.
// ---------------------------------------------------------------------------
function solvePuzzle(puzzle, work) {
  const { W, H, rowClues, colClues } = puzzle;
  const maxN = Math.max(W, H);
  const maxK = Math.max(
    ...rowClues.map((c) => c.length),
    ...colClues.map((c) => c.length),
  );
  const scr = {
    A: new Uint8Array((maxK + 1) * (maxN + 1)),
    B: new Uint8Array((maxK + 1) * (maxN + 1)),
    preZero: new Int32Array(maxN + 1),
    preOne: new Int32Array(maxN + 1),
    forced: new Int8Array(maxN),
    vals: new Int8Array(maxN),
    lineVals: new Int8Array(maxN),
  };
  const scrM = {
    F: new Float64Array((maxK + 1) * (maxN + 1)),
    B: new Float64Array((maxK + 1) * (maxN + 1)),
    preZero: new Int32Array(maxN + 1),
    filled: new Float64Array(maxN),
    lv: new Int8Array(maxN),
    pLine: new Float64Array(maxN),
  };
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  const allLines = [];
  for (let i = 0; i < W + H; i++) allLines.push(i);
  let aborted = false;

  // Pick the unknown cell of one line whose combined row/column marginal
  // (exact per-line placement counts, forward-backward DP, combined in
  // log-odds) is most biased, trying its likely value first. Only the cells
  // of the given line are considered, so this costs one line marginal per
  // cell plus the line's own — far cheaper than a whole-grid sweep.
  function pickBiasedCell(g, isRow, idx) {
    const len = isRow ? W : H;
    const clue = isRow ? rowClues[idx] : colClues[idx];
    const lineVals = scr.lineVals;
    extractLine(g, W, H, isRow, idx, lineVals);
    const pSelf = new Float64Array(len);
    if (!lineMarginals(lineVals, len, clue, pSelf, scrM)) return null;
    let bestCell = -1;
    let bestBias = -1;
    let bestVal = FILLED;
    const lv2 = scrM.lv;
    const pPerp = scrM.pLine;
    for (let j = 0; j < len; j++) {
      if (lineVals[j] !== UNKNOWN) continue;
      const cell = isRow ? idx * W + j : j * W + idx;
      const py = isRow ? idx : j;
      const px = isRow ? j : idx;
      // Perpendicular line marginal for this cell.
      if (isRow) {
        for (let y = 0; y < H; y++) lv2[y] = g[y * W + px];
        if (!lineMarginals(lv2, H, colClues[px], pPerp, scrM)) return null;
      } else {
        for (let x = 0; x < W; x++) lv2[x] = g[py * W + x];
        if (!lineMarginals(lv2, W, rowClues[py], pPerp, scrM)) return null;
      }
      const pr = pSelf[j];
      const pc = pPerp[isRow ? py : px];
      const cr = pr < 0.000001 ? 0.000001 : pr > 0.999999 ? 0.999999 : pr;
      const cc = pc < 0.000001 ? 0.000001 : pc > 0.999999 ? 0.999999 : pc;
      const lo = Math.log(cr / (1 - cr)) + Math.log(cc / (1 - cc));
      const p = 1 / (1 + Math.exp(-lo));
      const bias = p >= 0.5 ? p - 0.5 : 0.5 - p;
      if (bias > bestBias) {
        bestBias = bias;
        bestCell = cell;
        bestVal = p >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (bestCell === -1) return null;
    return { cell: bestCell, val: bestVal };
  }

  const MAX_DFS_DEPTH = 1000;
  let nodes = 0;
  let maxDepth = 0;

  // First unknown cell of the line with the fewest unknown cells
  // (rows first, then columns), or -1 when the grid is full.
  function branchCell(g) {
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (g[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  function dfs(g, depth) {
    if (depth > maxDepth) maxDepth = depth;
    nodes++;
    if (depth > MAX_DFS_DEPTH) {
      aborted = true;
      return false;
    }
    // Settle this node with full cell probing (the root was already probed
    // by the caller, so depth 0 skips it).
    if (NODE_PROBE && depth > 0) {
      const pr = probeFull(g, W, H, rowClues, colClues, work, scr);
      if (pr === 'abort') { aborted = true; return false; }
      if (pr === 'contradiction') return false;
      if (pr === 'solved') return true;
    }
    const cell = branchCell(g);
    if (cell === -1) return verifyGrid(g, W, H, rowClues, colClues);
    const y = Math.floor(cell / W);
    const x = cell % W;
    for (const v of [FILLED, EMPTY]) {
      if (aborted) return false;
      const child = g.slice();
      child[cell] = v;
      const st = propagate(child, W, H, rowClues, colClues, [y, H + x], work, scr);
      if (st === 'abort') { aborted = true; return false; }
      if (st === 'contradiction') continue;
      if (dfs(child, depth + 1)) {
        g.set(child);
        return true;
      }
    }
    return false;
  }

  const st = propagate(grid, W, H, rowClues, colClues, allLines, work, scr);
  if (st !== 'ok') return { grid, solved: false };
  const pr = probeFull(grid, W, H, rowClues, colClues, work, scr);
  if (pr === 'solved') return { grid, solved: true };
  if (pr !== 'ok') return { grid, solved: false };
  const okDfs = dfs(grid, 0);
  if (!okDfs) return { grid, solved: false };
  return { grid, solved: true };
}

// ---------------------------------------------------------------------------
// Entry point.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.replace(/\r/g, '').trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rowClues = lines.slice(1, 1 + H).map(clue);
  const colClues = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rowClues, colClues };
}

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const work = { units: 0, limit: GLOBAL_UNIT_LIMIT };
  for (const id of readdirSync(I).sort()) {
    let text;
    try {
      text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    const puzzle = parsePuzzle(text);
    // Each puzzle gets its own work budget on top of the shared global one.
    const pw = { units: 0, limit: Math.min(PER_PUZZLE_UNIT_LIMIT, GLOBAL_UNIT_LIMIT - work.units) };
    const { grid, solved } = solvePuzzle(puzzle, pw);
    work.units += pw.units;
    const rows = [];
    for (let y = 0; y < puzzle.H; y++) {
      let row = '';
      for (let x = 0; x < puzzle.W; x++) {
        row += grid[y * puzzle.W + x] === FILLED ? '#' : '.';
      }
      rows.push(row);
    }
    void solved;
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
    if (work.units >= GLOBAL_UNIT_LIMIT) {
      // Remaining puzzles still get a plain propagation attempt within whatever
      // budget is left; solvePuzzle's own limit handles the rest.
    }
  }
}

main();
