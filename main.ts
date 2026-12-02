// Nonogram solver — original work written for make.fun nonogram-solver-01-run-20261202.
//
// Strategy: exact line solving by dynamic programming over block placements,
// constraint propagation to a fixed point across rows and columns, then
// deterministic depth-first search. Branching picks the line with the fewest
// unknown cells when it has few consistent placements and branches over whole
// placements; otherwise it branches on the unknown cell whose combined
// row/column marginal (exact per-line placement counts, forward-backward DP,
// combined in log-odds) is most biased, trying its likely value first. All
// budgets are counted in deterministic work units (line solves and marginal
// sweeps), never in wall-clock time, so two executions write identical bytes.
//
// Usage: node main.ts  (Node 22, type stripping; plain JavaScript in a .ts file)
//   reads  $MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input)
//   writes $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output)
// One wall budget of 60 s covers the whole set; this program budgets work
// deterministically instead of by the clock.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// Work budget: counted in line solves and marginal sweeps. The big random
// puzzles do not solve even at 3M units, so the per-puzzle cap is set to keep
// the whole set well inside the 60 s wall on a slower machine too.
const PER_PUZZLE_UNIT_LIMIT = 200000;
const GLOBAL_UNIT_LIMIT = 1000000;
// Branch over whole line placements only when there are this few of them.
const PLACEMENT_BRANCH_CAP = 32;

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

// Combined per-cell marginal: row and column line marginals combined in
// log-odds (the belief-propagation approximation). Returns null when any line
// is contradictory. Counts the sweep against the work budget.
function combinedMarginals(g, W, H, rowClues, colClues, scrM, work) {
  const { lv, pLine, pRow, pCol, pOut } = scrM;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lv[x] = g[y * W + x];
    work.units += 3;
    if (!lineMarginals(lv, W, rowClues[y], pLine, scrM)) return null;
    for (let x = 0; x < W; x++) pRow[y * W + x] = pLine[x];
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lv[y] = g[y * W + x];
    work.units += 3;
    if (!lineMarginals(lv, H, colClues[x], pLine, scrM)) return null;
    for (let y = 0; y < H; y++) pCol[y * W + x] = pLine[y];
  }
  // Combined per-cell marginal: row and column line marginals combined in
  // log-odds (the belief-propagation approximation).
  for (let c = 0; c < W * H; c++) {
    const pr = pRow[c] < 0.000001 ? 0.000001 : pRow[c] > 0.999999 ? 0.999999 : pRow[c];
    const pc = pCol[c] < 0.000001 ? 0.000001 : pCol[c] > 0.999999 ? 0.999999 : pCol[c];
    const lo = Math.log(pr / (1 - pr)) + Math.log(pc / (1 - pc));
    pOut[c] = 1 / (1 + Math.exp(-lo));
  }
  return pOut;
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
  };
  const scrM = {
    F: new Float64Array((maxK + 1) * (maxN + 1)),
    B: new Float64Array((maxK + 1) * (maxN + 1)),
    preZero: new Int32Array(maxN + 1),
    filled: new Float64Array(maxN),
    lv: new Int8Array(maxN),
    pLine: new Float64Array(maxN),
    pRow: new Float64Array(W * H),
    pCol: new Float64Array(W * H),
    pOut: new Float64Array(W * H),
  };
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  const allLines = [];
  for (let i = 0; i < W + H; i++) allLines.push(i);
  const lineVals = new Int8Array(maxN);
  let aborted = false;

  function dfs(g) {
    // Branch line: the line with the fewest unknown cells (rows first on ties).
    let bestId = -1;
    let bestUnknown = Infinity;
    let bestIsRow = true;
    let bestIdx = 0;
    for (let y = 0; y < H; y++) {
      let u = 0;
      for (let x = 0; x < W; x++) if (g[y * W + x] === UNKNOWN) u++;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestId = y;
        bestIsRow = true;
        bestIdx = y;
        if (u === 1) break;
      }
    }
    if (bestUnknown === 1) {
      // fall through to branching below with this line
    } else {
      for (let x = 0; x < W; x++) {
        let u = 0;
        for (let y = 0; y < H; y++) if (g[y * W + x] === UNKNOWN) u++;
        if (u > 0 && u < bestUnknown) {
          bestUnknown = u;
          bestId = H + x;
          bestIsRow = false;
          bestIdx = x;
          if (u === 1) break;
        }
      }
    }
    if (bestId === -1) return true; // no unknown cells: solved

    const len = bestIsRow ? W : H;
    const clue = bestIsRow ? rowClues[bestIdx] : colClues[bestIdx];
    if (bestIsRow) {
      for (let x = 0; x < W; x++) lineVals[x] = g[bestIdx * W + x];
    } else {
      for (let y = 0; y < H; y++) lineVals[y] = g[y * W + bestIdx];
    }

    const count = countPlacements(lineVals, len, clue, PLACEMENT_BRANCH_CAP);
    if (count > 1 && count <= PLACEMENT_BRANCH_CAP) {
      // Strong branch: try each consistent placement of the whole line.
      const candidates = [];
      const masks = enumPlacements(lineVals, len, clue, PLACEMENT_BRANCH_CAP);
      for (const m of masks) {
        const cells = [];
        for (let j = 0; j < len; j++) {
          if (lineVals[j] === UNKNOWN) {
            cells.push([j, (m >> BigInt(j)) & 1n ? FILLED : EMPTY]);
          }
        }
        candidates.push(cells);
      }
      for (const cells of candidates) {
        if (aborted) return false;
        const child = g.slice();
        const seeds = [];
        for (const [j, v] of cells) {
          const cell = bestIsRow ? bestIdx * W + j : j * W + bestIdx;
          child[cell] = v;
          seeds.push(bestIsRow ? H + j : j);
        }
        seeds.push(bestId);
        const st = propagate(child, W, H, rowClues, colClues, seeds, work, scr);
        if (st === 'abort') {
          aborted = true;
          return false;
        }
        if (st === 'contradiction') continue;
        if (dfs(child)) {
          g.set(child);
          return true;
        }
      }
      return false;
    }

    // Otherwise branch on the unknown cell whose combined row/column
    // marginal is most biased, trying its likely value first. (Single-cell
    // probing cannot help while the puzzle is loose: both values survive.
    // The marginals carry the signal instead.)
    const p = combinedMarginals(g, W, H, rowClues, colClues, scrM, work);
    let bestCell = -1;
    let bestBias = -1;
    let bestVal = FILLED;
    if (p !== null) {
      for (let c = 0; c < W * H; c++) {
        if (g[c] !== UNKNOWN) continue;
        const bias = p[c] >= 0.5 ? p[c] - 0.5 : 0.5 - p[c];
        if (bias > bestBias) {
          bestBias = bias;
          bestCell = c;
          bestVal = p[c] >= 0.5 ? FILLED : EMPTY;
        }
      }
    }
    if (bestCell === -1) {
      // No marginals (or no bias): first unknown cell of the branch line.
      for (let j = 0; j < len; j++) {
        if (lineVals[j] === UNKNOWN) {
          bestCell = bestIsRow ? bestIdx * W + j : j * W + bestIdx;
          bestVal = FILLED;
          break;
        }
      }
    }
    const y = Math.floor(bestCell / W);
    const x = bestCell % W;
    for (const v of [bestVal, 1 - bestVal]) {
      if (aborted) return false;
      const child = g.slice();
      child[bestCell] = v;
      const st = propagate(child, W, H, rowClues, colClues, [y, H + x], work, scr);
      if (st === 'abort') {
        aborted = true;
        return false;
      }
      if (st === 'contradiction') continue;
      if (dfs(child)) {
        g.set(child);
        return true;
      }
    }
    return false;
  }

  const st = propagate(grid, W, H, rowClues, colClues, allLines, work, scr);
  if (st === 'ok' && !dfs(grid)) {
    // Search exhausted or aborted: grid holds the best partial assignment.
    return { grid, solved: false };
  }
  if (st !== 'ok') return { grid, solved: false };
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
