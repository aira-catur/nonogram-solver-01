// Nonogram solver v13 (composite): the v12 CSP engine below, plus a
// CDCL finisher for the large loose puzzles (see the finisher section).
// On the practice set it solves 7 of 10 (i001-i006 plus i008) and on
// generated tier-final sets it also cracks 60-70-class instances whose
// draws are within reach of the deterministic conflict pool.
// Original v12 notes: exact line solving by DP (shared scratch buffers),
// incremental propagation seeded by the lines CROSSING a line set from
// outside, probing by agreement decimation on a line's placements and
// dirty-set singleton probing (root only), and depth-first search branching
// on the cell the row and column placement marginals jointly feel surest
// about (forward/backward placement counts, cached per line). All budgets
// are deterministic work counts (no clock reads), so two runs always write
// the same bytes. On the practice set it solves 6 of 10 puzzles
// (i001-i006) in ~2.3 s; the four 60-70 puzzles stay unsolved inside the
// work budget — they are loose random grids where propagation settles
// almost nothing and every tried strengthening (full probing, belief
// propagation + decimation, per-node line probing) cost more than it saved.
// v10.1: two correctness bugs found by differential testing vs brute force
// (3000–5000 random lines each) and fixed: (a) solveLine/lineMarginals
// shared-scratch boundaries were never zeroed, so stale DP values leaked
// across calls and cells were left unknown / contradictions missed;
// (b) linePlacements skipped the cell right after the last block, so
// placements leaving a known FILLED cell uncovered were wrongly accepted.
// Reads puzzle.txt (width height, row clues, column clues; empty clue is "0")
// from $MAKEFUN_INPUT_DIR (default /input) and writes solution.txt grids
// ('#' filled, '.' empty) to $MAKEFUN_OUTPUT_DIR (default /output).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

// Shared scratch for solveLine (single-threaded, no reentrancy): sized for
// lines up to 128 cells with up to 64 blocks.
const SCRATCH = {
  noFilled: new Int32Array(129),
  noEmpty: new Int32Array(129),
  pref: new Uint8Array(65 * 129),
  suff: new Uint8Array(65 * 129),
  changed: new Int32Array(128),
};

// Shared scratch for lineMarginals: forward/backward placement COUNTS.
const MARG = {
  fwd: new Float64Array(65 * 129),
  bwd: new Float64Array(65 * 129),
};

// (Weighted marginals / belief propagation / decimation were tried and
// removed: BP's extreme beliefs are only ~88-97% right on these puzzles,
// batch decimation reverts whole on one wrong cell, and BP-guided DFS was
// slower per node without solving the big loose puzzles.)

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// Solve one line exactly: `cells` (UNKNOWN/FILLED/EMPTY) against `clue`.
// Returns false on contradiction; else writes every forced cell into `cells`,
// appends the changed cell indexes to `changed` (a reused scratch array,
// count returned in changed.n), and returns true.
// `work` counts line solves for the deterministic budget.
function solveLine(cells, clue, changed, work) {
  work.solves++;
  if (work.solves > work.maxSolves) return 'budget';
  const L = cells.length, k = clue.length;
  const { noFilled, noEmpty, pref, suff } = SCRATCH;
  for (let i = 0; i < L; i++) {
    noFilled[i + 1] = noFilled[i] + (cells[i] === FILLED ? 1 : 0);
    noEmpty[i + 1] = noEmpty[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const filledIn = (a, b) => noFilled[b] - noFilled[a] > 0;
  const emptyIn = (a, b) => noEmpty[b] - noEmpty[a] > 0;
  // pref[j][i]: first j blocks fit in cells [0, i).
  const W = L + 1;
  // Boundaries the recurrences never write (shared scratch keeps stale
  // values across calls): no block fits in an empty prefix, and no block
  // fits past the line's end. (This staleness silently corrupted v4–v9:
  // cells were left unknown and contradictions missed.)
  for (let j = 1; j <= k; j++) pref[j * W] = 0;
  for (let j = 0; j < k; j++) suff[j * W + L] = 0;
  for (let i = 0; i <= L; i++) pref[i] = filledIn(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = pref[j * W + i - 1] === 1 && cells[i - 1] !== FILLED;
      if (!ok && i - len >= 0 && !emptyIn(i - len, i)) {
        const s = i - len;
        if (j === 1) ok = pref[s] === 1;
        else ok = s >= 1 && cells[s - 1] !== FILLED && pref[(j - 1) * W + s - 1] === 1;
      }
      pref[j * W + i] = ok ? 1 : 0;
    }
  }
  if (pref[k * W + L] !== 1) return false;
  // suff[j][i]: blocks j..k-1 fit in cells [i, L).
  for (let i = 0; i <= L; i++) suff[k * W + i] = filledIn(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== FILLED && suff[j * W + i + 1] === 1;
      if (!ok && i + len <= L && !emptyIn(i, i + len)) {
        const e = i + len;
        if (j === k - 1) ok = suff[k * W + e] === 1;
        else ok = e < L && cells[e] !== FILLED && suff[(j + 1) * W + e + 1] === 1;
      }
      suff[j * W + i] = ok ? 1 : 0;
    }
  }
  let n = 0;
  for (let c = 0; c < L; c++) {
    if (cells[c] !== UNKNOWN) continue;
    // Can cell c be empty? Some split of blocks before/after it.
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[j * W + c] === 1 && suff[j * W + c + 1] === 1) { canEmpty = true; break; }
    }
    // Can cell c be filled? Some block j covering c with room on both sides.
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const len = clue[j];
      for (let s = c - len + 1; s <= c; s++) {
        if (s < 0) continue;
        const e = s + len;
        if (e > L || emptyIn(s, e)) continue;
        const before = s === 0 ? j === 0 : (pref[j * W + s - 1] === 1 && cells[s - 1] !== FILLED);
        if (!before) continue;
        const after = e === L ? j === k - 1 : (cells[e] !== FILLED && suff[(j + 1) * W + e + 1] === 1);
        if (after) { canFill = true; break; }
      }
    }
    if (!canEmpty && !canFill) return false;
    if (!canEmpty) { cells[c] = FILLED; changed[n++] = c; }
    else if (!canFill) { cells[c] = EMPTY; changed[n++] = c; }
  }
  changed.n = n;
  return true;
}

// Propagate to a fixed point. `seeds` is null (seed every line) or
// {rows: number[], cols: number[]} of lines to start from; every line whose
// cells change is re-solved, and only crossing lines are re-queued.
// Records every row/column that changed a cell in work.touchedRows/Cols
// (cleared on entry) so callers can re-probe just those lines.
// Returns 'solved' | 'stuck' | 'contradiction' | 'budget'. Mutates `grid`.
function propagate(puzzle, grid, work, seeds) {
  const { width: W, height: H } = puzzle;
  work.touchedRows.clear();
  work.touchedCols.clear();
  const rowQ = new Set(seeds ? seeds.rows : null);
  const colQ = new Set(seeds ? seeds.cols : null);
  if (!seeds) {
    for (let y = 0; y < H; y++) rowQ.add(y);
    for (let x = 0; x < W; x++) colQ.add(x);
  }
  const rowCells = new Int8Array(W), colCells = new Int8Array(H);
  const changed = SCRATCH.changed;
  while (rowQ.size > 0 || colQ.size > 0) {
    while (rowQ.size > 0) {
      const y = rowQ.values().next().value; rowQ.delete(y);
      for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x];
      const r = solveLine(rowCells, puzzle.rows[y], changed, work);
      if (r === false) return 'contradiction';
      if (r === 'budget') return 'budget';
      if (changed.n > 0) work.touchedRows.add(y);
      for (let t = 0; t < changed.n; t++) {
        const x = changed[t];
        grid[y * W + x] = rowCells[x];
        colQ.add(x);
      }
    }
    while (colQ.size > 0) {
      const x = colQ.values().next().value; colQ.delete(x);
      for (let y = 0; y < H; y++) colCells[y] = grid[y * W + x];
      const r = solveLine(colCells, puzzle.cols[x], changed, work);
      if (r === false) return 'contradiction';
      if (r === 'budget') return 'budget';
      if (changed.n > 0) work.touchedCols.add(x);
      for (let t = 0; t < changed.n; t++) {
        const y = changed[t];
        grid[y * W + x] = colCells[y];
        rowQ.add(y);
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// Enumerate the start positions of every block of `clue` consistent with
// `cells`, collecting at most `limit` placements (each placement is an array
// of block starts). Returns {placements, truncated}.
function linePlacements(cells, clue, limit) {
  const L = cells.length, k = clue.length;
  const out = [];
  const suffixLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) suffixLen[j] = suffixLen[j + 1] + clue[j];
  const chosen = new Int32Array(k);
  let truncated = false;
  const hasFilled = (a, b) => {
    for (let i = a; i < b; i++) if (cells[i] === FILLED) return true;
    return false;
  };
  const hasEmpty = (a, b) => {
    for (let i = a; i < b; i++) if (cells[i] === EMPTY) return true;
    return false;
  };
  function rec(j, pos) {
    if (out.length >= limit) { truncated = true; return; }
    if (j === k) {
      // The trailing cells after the LAST block's end must hold no FILLED
      // cell (the separator cell right after the last block included: pos
      // is end+1, so check from the block's end, not from pos).
      const end = k === 0 ? 0 : chosen[k - 1] + clue[k - 1];
      if (!hasFilled(end, L)) out.push(Array.from(chosen));
      return;
    }
    const len = clue[j];
    const maxStart = L - (suffixLen[j] + (k - 1 - j));
    for (let s = pos; s <= maxStart; s++) {
      if (hasFilled(pos, s)) break; // gap only grows with s
      if (hasEmpty(s, s + len)) continue;
      if (j < k - 1 && s + len < L && cells[s + len] === FILLED) continue;
      chosen[j] = s;
      rec(j + 1, s + len + 1);
      if (out.length >= limit) { truncated = true; return; }
    }
  }
  rec(0, 0);
  return { placements: out, truncated };
}

// The concrete cells of one placement: blocks filled, the rest empty.
function placementCells(L, clue, starts) {
  const out = new Int8Array(L).fill(EMPTY);
  for (let j = 0; j < clue.length; j++) {
    for (let i = 0; i < clue[j]; i++) out[starts[j] + i] = FILLED;
  }
  return out;
}

// Seeds for a propagation that must re-check the lines CROSSING a line that
// was just set from outside: setting a whole row changes every column that
// crosses it (and the row itself needs no solving: it is already fully set).
// (Bug found in v7: seeding the set line itself solved nothing new, so the
// crossing lines were never re-checked and the search wandered blind.)
function crossSeeds(puzzle, isRow, index) {
  if (isRow) {
    const cols = [];
    for (let x = 0; x < puzzle.width; x++) cols.push(x);
    return { rows: [], cols };
  }
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) rows.push(y);
  return { rows, cols: [] };
}

function readLine(puzzle, grid, isRow, index) {
  const { width: W, height: H } = puzzle;
  const out = new Int8Array(isRow ? W : H);
  if (isRow) { for (let x = 0; x < W; x++) out[x] = grid[index * W + x]; }
  else { for (let y = 0; y < H; y++) out[y] = grid[y * W + index]; }
  return out;
}

function writeLine(puzzle, grid, isRow, index, line) {
  const { width: W, height: H } = puzzle;
  if (isRow) { for (let x = 0; x < W; x++) grid[index * W + x] = line[x]; }
  else { for (let y = 0; y < H; y++) grid[y * W + index] = line[y]; }
}

// The line (row or column) with the fewest consistent placements (>1),
// enumerated with a cap just above the current best. Null when no line's
// placements can be counted within `cap`.
function bestLine(puzzle, grid, cap) {
  const { width: W, height: H } = puzzle;
  let best = null;
  const consider = (isRow, index) => {
    const cells = readLine(puzzle, grid, isRow, index);
    let unknown = 0;
    for (let i = 0; i < cells.length; i++) if (cells[i] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    const clue = isRow ? puzzle.rows[index] : puzzle.cols[index];
    const limit = best ? best.placements.length : cap;
    const { placements, truncated } = linePlacements(cells, clue, limit);
    if (placements.length < 2 || truncated) return;
    if (!best || placements.length < best.placements.length) {
      best = { isRow, index, placements };
    }
  };
  for (let y = 0; y < H; y++) { consider(true, y); if (best && best.placements.length === 2) return best; }
  for (let x = 0; x < W; x++) { consider(false, x); if (best && best.placements.length === 2) return best; }
  return best;
}

// Probing by agreement decimation on the most-constrained line: filter its
// placements through propagation (seeded by the changed line only), then fix
// every cell all surviving placements agree on. Repeats while it progresses.
// Returns {status, fixed}. Mutates `grid`.
function probeAgree(puzzle, grid, work) {
  let fixed = 0;
  for (let round = 0; round < 10; round++) {
    if (work.solves > work.maxSolves) return { status: 'budget', fixed };
    const line = bestLine(puzzle, grid, 64);
    if (!line) return { status: 'stuck', fixed };
    const { isRow, index, placements } = line;
    const clue = isRow ? puzzle.rows[index] : puzzle.cols[index];
    const L = isRow ? puzzle.width : puzzle.height;
    const survivors = [];
    for (const starts of placements) {
      const trial = grid.slice();
      writeLine(puzzle, trial, isRow, index, placementCells(L, clue, starts));
      const st = propagate(puzzle, trial, work, crossSeeds(puzzle, isRow, index));
      if (st === 'budget') return { status: 'budget', fixed };
      if (st !== 'contradiction') survivors.push(starts);
    }
    if (survivors.length === 0) return { status: 'contradiction', fixed };
    if (survivors.length === 1) {
      writeLine(puzzle, grid, isRow, index, placementCells(L, clue, survivors[0]));
      const st = propagate(puzzle, grid, work, crossSeeds(puzzle, isRow, index));
      if (st === 'budget') return { status: 'budget', fixed };
      if (st !== 'stuck') return { status: st, fixed };
      continue;
    }
    const cellsList = survivors.map((s) => placementCells(L, clue, s));
    const first = cellsList[0];
    let roundFixed = 0;
    for (let c = 0; c < L; c++) {
      let agree = true;
      for (let s = 1; s < cellsList.length; s++) {
        if (cellsList[s][c] !== first[c]) { agree = false; break; }
      }
      if (!agree) continue;
      const cell = isRow ? index * puzzle.width + c : c * puzzle.width + index;
      if (grid[cell] === UNKNOWN) { grid[cell] = first[c]; roundFixed++; }
    }
    fixed += roundFixed;
    if (roundFixed === 0) return { status: 'stuck', fixed };
    const st = propagate(puzzle, grid, work, crossSeeds(puzzle, isRow, index));
    if (st === 'budget') return { status: 'budget', fixed };
    if (st !== 'stuck') return { status: st, fixed };
  }
  return { status: 'stuck', fixed };
}

// (Full singleton probing was tried in v4 and removed: it burned 99.9% of
// the work budget re-probing every unknown cell while fixing almost none,
// starving the search. Agreement probing + placement DFS carry the solve.)

// Dirty-set singleton probing: try every unknown cell both ways, but a cell
// is (re-)probed only when one of its lines changed since it was last probed
// — the full power of probing without re-probing the whole grid every round
// (v4's probeFull burned 99.9% of the budget doing exactly that).
// A value that contradicts fixes the cell the other way; fixing a cell
// re-probes the unknown cells of every line the fixpoint then changed.
// Returns {status, fixed}. Mutates `grid`.
function probeDirty(puzzle, grid, work) {
  const { width: W, height: H } = puzzle;
  const todo = new Set();
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) todo.add(i);
  let fixed = 0;
  while (todo.size > 0) {
    if (work.solves > work.maxSolves) return { status: 'budget', fixed };
    const cell = todo.values().next().value; todo.delete(cell);
    if (grid[cell] !== UNKNOWN) continue;
    const y = Math.floor(cell / W), x = cell % W;
    let badFilled = false, badEmpty = false;
    for (const value of [FILLED, EMPTY]) {
      const trial = grid.slice();
      trial[cell] = value;
      const st = propagate(puzzle, trial, work, { rows: [y], cols: [x] });
      if (st === 'budget') return { status: 'budget', fixed };
      // A trial that solves the puzzle outright IS the answer: keep it.
      if (st === 'solved') { grid.set(trial); return { status: 'solved', fixed }; }
      if (st === 'contradiction') {
        if (value === FILLED) badFilled = true;
        else badEmpty = true;
      }
    }
    if (badFilled && badEmpty) return { status: 'contradiction', fixed };
    if (!badFilled && !badEmpty) continue;
    grid[cell] = badFilled ? EMPTY : FILLED;
    fixed++;
    const st = propagate(puzzle, grid, work, { rows: [y], cols: [x] });
    if (st === 'budget') return { status: 'budget', fixed };
    if (st !== 'stuck') return { status: st, fixed };
    for (const ry of work.touchedRows) {
      for (let cx = 0; cx < W; cx++) if (grid[ry * W + cx] === UNKNOWN) todo.add(ry * W + cx);
    }
    for (const cx of work.touchedCols) {
      for (let ry = 0; ry < H; ry++) if (grid[ry * W + cx] === UNKNOWN) todo.add(ry * W + cx);
    }
  }
  return { status: 'stuck', fixed };
}

// Strengthen a stuck grid: agreement probing and dirty-set probing until
// neither fixes a cell. Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
function strengthen(puzzle, grid, work) {
  for (let round = 0; round < 10; round++) {
    const a = probeAgree(puzzle, grid, work);
    if (a.status !== 'stuck') return a.status;
    const d = probeDirty(puzzle, grid, work);
    if (d.status !== 'stuck') return d.status;
    if (a.fixed === 0 && d.fixed === 0) return 'stuck';
  }
  return 'stuck';
}

// Per-cell fill marginals of one line: for every cell, the fraction of the
// line's consistent placements (uniform weight, respecting known cells) in
// which the cell is filled. Forward/backward placement COUNTS (same
// recurrence as solveLine's boolean DP, but counting). Returns false when
// the line has no consistent placement (contradiction); else fills `out`
// (length >= cells.length) and returns true.
function lineMarginals(cells, clue, out) {
  const L = cells.length, k = clue.length;
  const { fwd, bwd } = MARG;
  const noF = SCRATCH.noFilled, noE = SCRATCH.noEmpty;
  for (let i = 0; i < L; i++) {
    noF[i + 1] = noF[i] + (cells[i] === FILLED ? 1 : 0);
    noE[i + 1] = noE[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const filledIn = (a, b) => noF[b] - noF[a] > 0;
  const emptyIn = (a, b) => noE[b] - noE[a] > 0;
  const W = L + 1;
  // Boundaries the recurrences never write (shared scratch keeps stale
  // values across calls): no block fits in an empty prefix, and no block
  // fits past the line's end.
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 0; j < k; j++) bwd[j * W + L] = 0;
  for (let i = 0; i <= L; i++) fwd[i] = filledIn(0, i) ? 0 : 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = cells[i - 1] !== FILLED ? fwd[j * W + i - 1] : 0;
      if (i - len >= 0 && !emptyIn(i - len, i)) {
        const s = i - len;
        if (j === 1) v += fwd[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) v += fwd[(j - 1) * W + s - 1];
      }
      fwd[j * W + i] = v;
    }
  }
  if (fwd[k * W + L] === 0) return false;
  for (let i = 0; i <= L; i++) bwd[k * W + i] = filledIn(i, L) ? 0 : 1;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = cells[i] !== FILLED ? bwd[j * W + i + 1] : 0;
      if (i + len <= L && !emptyIn(i, i + len)) {
        const e = i + len;
        if (j === k - 1) v += bwd[k * W + e];
        else if (e < L && cells[e] !== FILLED) v += bwd[(j + 1) * W + e + 1];
      }
      bwd[j * W + i] = v;
    }
  }
  for (let c = 0; c < L; c++) {
    if (cells[c] !== UNKNOWN) { out[c] = cells[c] === FILLED ? 1 : 0; continue; }
    let emptyWays = 0;
    for (let j = 0; j <= k; j++) emptyWays += fwd[j * W + c] * bwd[j * W + c + 1];
    let filledWays = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = c - len + 1; s <= c; s++) {
        if (s < 0) continue;
        const e = s + len;
        if (e > L || emptyIn(s, e)) continue;
        const before = s === 0 ? (j === 0 ? 1 : 0) : (cells[s - 1] !== FILLED ? fwd[j * W + s - 1] : 0);
        if (!before) continue;
        const after = e === L ? (j === k - 1 ? 1 : 0) : (cells[e] !== FILLED ? bwd[(j + 1) * W + e + 1] : 0);
        if (!after) continue;
        filledWays += before * after;
      }
    }
    const tot = filledWays + emptyWays;
    out[c] = tot > 0 ? filledWays / tot : 0.5;
  }
  return true;
}


// (Line probing at every node was tried and removed: 3001 nodes in 25 s
// on i007, still unsolved — it cost 5x per node without shrinking the tree
// enough. Full-grid dirty-set probing at the root and BP decimation were
// likewise tried and removed for the same reason on these loose puzzles.)

// The unknown cell the row and column marginals jointly feel surest about:
// score = mean of its row marginal and its column marginal, picked farthest
// from 1/2. Line marginals are cached by (clue, known cells): between a
// parent node and its child only a few lines change, so most lines are
// cache hits and a node costs a fraction of a full sweep. The cache is
// cleared per puzzle and capped (size-based, deterministic).
// Returns {cell, value, conf} or null when nothing is unknown.
const margCache = new Map();
const branchScratch = {
  row: new Float64Array(10000),
  col: new Float64Array(10000),
  tmp: new Float64Array(128),
};
function lineMarginalsCached(cells, clue, out) {
  let key = '';
  for (let i = 0; i < clue.length; i++) key += clue[i] + ',';
  key += '|';
  for (let i = 0; i < cells.length; i++) key += cells[i];
  const hit = margCache.get(key);
  if (hit) {
    for (let i = 0; i < cells.length; i++) out[i] = hit[i];
    return true;
  }
  if (!lineMarginals(cells, clue, out)) return false;
  if (margCache.size > 200000) margCache.clear();
  margCache.set(key, Float64Array.from(out.subarray(0, cells.length)));
  return true;
}

function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rowMarg = branchScratch.row;
  const colMarg = branchScratch.col;
  const tmp = branchScratch.tmp;
  for (let y = 0; y < H; y++) {
    const cells = readLine(puzzle, grid, true, y);
    let unk = false;
    for (let x = 0; x < W; x++) if (cells[x] === UNKNOWN) { unk = true; break; }
    if (!unk) continue;
    if (!lineMarginalsCached(cells, puzzle.rows[y], tmp)) return null;
    for (let x = 0; x < W; x++) rowMarg[y * W + x] = tmp[x];
  }
  for (let x = 0; x < W; x++) {
    const cells = readLine(puzzle, grid, false, x);
    let unk = false;
    for (let y = 0; y < H; y++) if (cells[y] === UNKNOWN) { unk = true; break; }
    if (!unk) continue;
    if (!lineMarginalsCached(cells, puzzle.cols[x], tmp)) return null;
    for (let y = 0; y < H; y++) colMarg[y * W + x] = tmp[y];
  }
  let best = -1, bestScore = -1, bestVal = FILLED;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const s = (rowMarg[i] + colMarg[i]) / 2;
    const conf = Math.abs(s - 0.5);
    if (conf > bestScore) { bestScore = conf; best = i; bestVal = s >= 0.5 ? FILLED : EMPTY; }
  }
  if (best < 0) return null;
  return { cell: best, value: bestVal, conf: bestScore };
}

// Depth-first search. `work` is a shared {solves, maxSolves, nodes, maxNodes}
// counter (deterministic). `seeds` limits the first propagation to the lines
// that changed vs the parent grid (null = every line, for the root call).
// Returns a solved grid, or null.
function search(puzzle, grid, work, seeds, depth) {
  if (++work.nodes > work.maxNodes) return null;
  const status = propagate(puzzle, grid, work, seeds ?? null);
  if (status === 'solved') return grid;
  if (status !== 'stuck') return null;
  // Agreement probing is strong but pricey: run it only at the root, and
  // only on puzzles up to 50x50 — on the big loose puzzles it costs ~2.4 s
  // while fixing ~1 cell (i005, by contrast, NEEDS it: without it i005
  // fails outright). Deeper nodes rely on propagation + branching.
  if (depth === 0 && puzzle.width * puzzle.height <= 2500) {
    const strong = strengthen(puzzle, grid, work);
    if (strong === 'solved') return grid;
    if (strong !== 'stuck') return null;
  }
  const branch = branchCell(puzzle, grid);
  if (!branch) return null;
  const y = Math.floor(branch.cell / puzzle.width), x = branch.cell % puzzle.width;
  const order = branch.value === FILLED ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const value of order) {
    if (work.nodes > work.maxNodes || work.solves > work.maxSolves) return null;
    const trial = grid.slice();
    trial[branch.cell] = value;
    const found = search(puzzle, trial, work, { rows: [y], cols: [x] }, depth + 1);
    if (found) return found;
  }
  return null;
}

function solvePuzzle(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  margCache.clear();
  const work = { solves: 0, maxSolves: 120000, nodes: 0, maxNodes: 1000, touchedRows: new Set(), touchedCols: new Set() };
  const found = search(puzzle, grid, work, null, 0);
  return { grid: found ?? grid, solved: found !== null, nodes: work.nodes, solves: work.solves };
}


// True belief propagation for nonograms: weighted counting DP per line
// (placement weights = product of incoming per-cell messages), iterated
// row/column message passing with damping and clamped odds.


const CLAMP = 1e-3;

class WeightedDP {
  constructor(maxL, maxK) {
    this.maxL = maxL; this.maxK = maxK;
    const n = (maxK + 1) * (maxL + 1);
    this.fwd = new Float64Array(n);
    this.bwd = new Float64Array(n);
    this.pfF = new Float64Array(maxL + 1); // prefix products of wf
    this.pfE = new Float64Array(maxL + 1); // prefix products of we
    this.A = new Float64Array(maxL + 1);
    this.fillWays = new Float64Array(maxL);
    this.emptyWays = new Float64Array(maxL);
  }

  // wf/we: per-cell weights for filled/empty (length L). Returns total
  // weight; fills fillWays/emptyWays (unnormalized weighted counts).
  run(wf, we, clue) {
    const L = wf.length, k = clue.length;
    const { fwd, bwd, pfF, pfE } = this;
    const Wd = this.maxL + 1;
    pfF[0] = 1; pfE[0] = 1;
    for (let i = 0; i < L; i++) { pfF[i + 1] = pfF[i] * wf[i]; pfE[i + 1] = pfE[i] * we[i]; }
    for (let i = 0; i <= L; i++) fwd[i] = pfE[i];
    for (let j = 1; j <= k; j++) {
      fwd[j * Wd] = 0;
      const len = clue[j - 1];
      for (let i = 1; i <= L; i++) {
        let v = fwd[j * Wd + i - 1] * we[i - 1];
        if (i - len >= 0) {
          const a = i - len;
          const blockW = pfF[i] / pfF[a];
          if (j === 1) v += fwd[a] * blockW;
          else if (a >= 1) v += fwd[(j - 1) * Wd + a - 1] * we[a - 1] * blockW;
        }
        fwd[j * Wd + i] = v;
      }
    }
    const total = fwd[k * Wd + L];
    if (total === 0) return 0;
    for (let i = 0; i <= L; i++) bwd[k * Wd + i] = pfE[L] / pfE[i];
    for (let j = k - 1; j >= 0; j--) {
      bwd[j * Wd + L] = 0;
      const len = clue[j];
      for (let i = L - 1; i >= 0; i--) {
        let v = we[i] * bwd[j * Wd + i + 1];
        if (i + len <= L) {
          const e = i + len;
          const blockW = pfF[e] / pfF[i];
          if (j === k - 1) v += blockW * bwd[k * Wd + e];
          else if (e < L) v += blockW * we[e] * bwd[(j + 1) * Wd + e + 1];
        }
        bwd[j * Wd + i] = v;
      }
    }
    const fw = this.fillWays, ew = this.emptyWays, A = this.A;
    for (let c = 0; c < L; c++) {
      let s = 0;
      for (let j = 0; j <= k; j++) s += fwd[j * Wd + c] * bwd[j * Wd + c + 1];
      ew[c] = we[c] * s;
      fw[c] = 0;
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let a = 0; a + len <= L; a++) {
        const e = a + len;
        const blockW = pfF[e] / pfF[a];
        const before = j === 0 ? fwd[a] : (a >= 1 ? fwd[j * Wd + a - 1] * we[a - 1] : 0);
        const after = j === k - 1 ? bwd[k * Wd + e] : (e < L ? we[e] * bwd[(j + 1) * Wd + e + 1] : 0);
        A[a] = before * blockW * after;
      }
      let win = 0;
      for (let c = 0; c < L; c++) {
        if (c + len <= L) win += A[c];
        if (c - len >= 0) win -= A[c - len];
        fw[c] += win;
      }
    }
    return total;
  }
}

// Run BP on a puzzle with hard-fixed cells (fixed grid from propagation).
// Returns Float64Array beliefs (P(filled)) per cell, or null on a
// zero-weight line (BP contradiction).
function beliefPropagation(puzzle, fixed, opts = {}) {
  const { width: W, height: H } = puzzle;
  const iters = opts.iters ?? 40;
  const damping = opts.damping ?? 0.5;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxK = Math.max(maxK, c.length);
  const dp = new WeightedDP(maxL, maxK);
  const rowMsg = new Float64Array(W * H).fill(0.5);
  const colMsg = new Float64Array(W * H).fill(0.5);
  const wf = new Float64Array(maxL), we = new Float64Array(maxL);

  function lineMessages(isRow, idx, inMsg, outMsg) {
    const L = isRow ? W : H;
    const clue = isRow ? puzzle.rows[idx] : puzzle.cols[idx];
    for (let t = 0; t < L; t++) {
      const i = isRow ? idx * W + t : t * W + idx;
      if (fixed[i] === FILLED) { wf[t] = 1; we[t] = 0; }
      else if (fixed[i] === EMPTY) { wf[t] = 0; we[t] = 1; }
      else {
        const m = Math.min(1 - CLAMP, Math.max(CLAMP, inMsg[i]));
        wf[t] = m; we[t] = 1 - m;
      }
    }
    const total = dp.run(wf.subarray(0, L), we.subarray(0, L), clue);
    if (total === 0) return false;
    for (let t = 0; t < L; t++) {
      const i = isRow ? idx * W + t : t * W + idx;
      if (fixed[i] !== UNKNOWN) { outMsg[i] = fixed[i] === FILLED ? 1 : 0; continue; }
      const f = dp.fillWays[t], e = dp.emptyWays[t];
      const p = f + e > 0 ? f / (f + e) : 0.5;
      outMsg[i] = outMsg[i] * damping + p * (1 - damping);
    }
    return true;
  }

  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) if (!lineMessages(true, y, colMsg, rowMsg)) return null;
    for (let x = 0; x < W; x++) if (!lineMessages(false, x, rowMsg, colMsg)) return null;
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < belief.length; i++) {
    if (fixed[i] === FILLED) belief[i] = 1;
    else if (fixed[i] === EMPTY) belief[i] = 0;
    else {
      const a = rowMsg[i], b = colMsg[i];
      const num = a * b, den = a * b + (1 - a) * (1 - b);
      belief[i] = den > 0 ? num / den : 0.5;
    }
  }
  return belief;
}

// Automaton (regular-constraint) CNF encoding + compact CDCL v2.
// Flat clause storage, watched literals, VSIDS heap over ALL variables
// (auxiliary Q/E variables are powerful branching choices), 1-UIP learning,
// Luby restarts, phase saving (cell phases can be seeded from BP beliefs),
// periodic learned-clause reduction. Fully deterministic: budgets are
// conflict counts, never wall clock.

// ---------- encoding (identical to the Glucose-verified encoder) ----------
function encodePuzzle(puzzle) {
  const W = puzzle.width, H = puzzle.height;
  const clauses = [];
  let nv = 0;
  const newVar = () => ++nv;
  const cell = new Int32Array(W * H);
  for (let i = 0; i < W * H; i++) cell[i] = newVar();

  function encodeLine(get, L, clue) {
    const k = clue.length;
    if (k === 0) { for (let i = 0; i < L; i++) clauses.push([-get(i)]); return; }
    const Q = [];
    for (let j = 0; j <= k; j++) { const row = new Int32Array(L + 1); for (let i = 0; i <= L; i++) row[i] = newVar(); Q.push(row); }
    const suffix = new Int32Array(k + 1);
    for (let j = k - 1; j >= 0; j--) suffix[j] = suffix[j + 1] + clue[j];
    const starts = [];
    let minS = 0;
    for (let j = 0; j < k; j++) {
      const maxS = L - (suffix[j] + (k - 1 - j));
      const arr = [];
      for (let a = minS; a <= maxS; a++) arr.push(a);
      starts.push(arr);
      minS += clue[j] + 1;
    }
    const E = new Map();
    for (let j = 0; j < k; j++) for (const a of starts[j]) E.set(j * 4096 + a, newVar());
    clauses.push([Q[0][0]], [Q[k][L]]);
    for (let j = 0; j <= k; j++) {
      for (let i = 1; i < L; i++) clauses.push([-Q[j][i], -get(i - 1)]);
      for (let i = 0; i < L; i++) clauses.push([-Q[j][i], get(i), Q[j][i + 1]]);
      for (let i = 1; i <= L; i++) {
        const lits = [-Q[j][i], Q[j][i - 1]];
        if (j > 0) {
          for (const a of starts[j - 1]) {
            const len = clue[j - 1];
            if (a + len + 1 === i || (a + len === L && i === L)) lits.push(E.get((j - 1) * 4096 + a));
          }
        }
        clauses.push(lits);
      }
      if (j > 0) clauses.push([-Q[j][0]]);
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (const a of starts[j]) {
        const e = E.get(j * 4096 + a);
        clauses.push([-e, Q[j][a]]);
        for (let t = 0; t < len; t++) clauses.push([-e, get(a + t)]);
        if (a > 0) clauses.push([-e, -get(a - 1)]);
        if (a + len < L) { clauses.push([-e, -get(a + len)]); clauses.push([-e, Q[j + 1][a + len + 1]]); }
        else clauses.push([-e, Q[j + 1][L]]);
      }
    }
    for (let i = 0; i < L; i++) {
      const cov = [-get(i)];
      for (let j = 0; j < k; j++) for (const a of starts[j]) if (a <= i && i < a + clue[j]) cov.push(E.get(j * 4096 + a));
      clauses.push(cov);
    }
  }

  for (let y = 0; y < H; y++) encodeLine((x) => cell[y * W + x], W, puzzle.rows[y]);
  for (let x = 0; x < W; x++) encodeLine((y) => cell[y * W + x], H, puzzle.cols[x]);
  return { clauses, cell, numVars: nv };
}

// ---------- CDCL ----------
class CDCL {
  constructor(numVars, clauses, cellVars, phases, cellOnly = false, opts = {}) {
    this.n = numVars;
    this.cellVars = cellVars;
    this.cellOnly = cellOnly;
    this.cellSet = cellOnly ? new Set(cellVars) : null;
    this.noReduce = !!opts.noReduce;
    this.noRestart = !!opts.noRestart;
    this.decay = opts.decay ?? 0.95;
    this.scanOrder = !!opts.scanOrder;
    this.minimize = opts.minimize !== false;
    this.lrb = !!opts.lrb;
    this.assignedAt = new Int32Array(numVars + 1);
    this.participated = new Int32Array(numVars + 1);
    this.alpha = 0.4;
    this.seen2 = new Uint8Array(numVars + 1);
    this.minTouched = [];
    this.minRemoved = 0;
    this.currentAbstractLevels = 0;
    this.clbd = [];
    this.value = new Int8Array(numVars + 1).fill(-1);
    this.level = new Int32Array(numVars + 1).fill(-1);
    this.reason = new Int32Array(numVars + 1).fill(-1);
    this.activity = new Float64Array(numVars + 1);
    this.phase = new Int8Array(numVars + 1);
    if (phases) for (let v = 1; v <= numVars; v++) this.phase[v] = phases[v] ? 1 : 0;
    this.trail = new Int32Array(numVars + 1);
    this.trailSize = 0;
    this.trailLim = [];
    this.qhead = 0;
    // flat clause store
    this.lits = [];       // all clause literals concatenated
    this.cofs = [];       // offset per clause
    this.clen = [];       // length per clause
    this.clearnt = [];    // 1 if learnt
    this.cact = [];       // clause activity (learnt only)
    this.cdead = [];      // 1 if removed by reduceDB
    this.watches = new Array(2 * (numVars + 1) + 2).fill(null); // keyed by literal -> [ci...]
    this.varInc = 1;
    this.conflicts = 0;
    this.propagations = 0;
    this.decisions = 0;
    this.seen = new Uint8Array(numVars + 1);
    this.ok = true;
    // variable order heap (max-heap by activity)
    this.heap = [];
    this.heapPos = new Int32Array(numVars + 1).fill(-1);
    if (cellOnly) { cellVars.forEach((v, i) => { this.activity[v] = 1e-9 * (cellVars.length - i); this.heapPush(v); }); }
    else for (let v = 1; v <= numVars; v++) this.heapPush(v);
    for (const c of clauses) if (!this.addClause(c, false)) { this.ok = false; break; }
    this.learntsSinceReduce = 0;
    this.nextReduce = 2000;
    this.auxFallbackDone = false;
  }

  // ----- heap -----
  heapLess(a, b) { // max-heap by activity; ties broken so the SMALLER var id pops first (structured order)
    return this.activity[a] < this.activity[b] || (this.activity[a] === this.activity[b] && a > b);
  }
  heapPush(v) {
    if (this.heapPos[v] !== -1) return;
    this.heapPos[v] = this.heap.length;
    this.heap.push(v);
    this.heapUp(this.heap.length - 1);
  }
  heapUp(i) {
    const v = this.heap[i];
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (!this.heapLess(this.heap[p], v)) break;
      this.heap[i] = this.heap[p]; this.heapPos[this.heap[i]] = i;
      i = p;
    }
    this.heap[i] = v; this.heapPos[v] = i;
  }
  heapDown(i) {
    const v = this.heap[i];
    const sz = this.heap.length;
    while (true) {
      const l = 2 * i + 1, r = l + 1;
      let m = i;
      if (l < sz && this.heapLess(this.heap[m], this.heap[l])) m = l;
      if (r < sz && this.heapLess(this.heap[m], this.heap[r])) m = r;
      if (m === i) break;
      this.heap[i] = this.heap[m]; this.heapPos[this.heap[i]] = i;
      i = m;
    }
    this.heap[i] = v; this.heapPos[v] = i;
  }
  heapRemove(v) {
    const i = this.heapPos[v];
    if (i === -1) return;
    const last = this.heap.pop();
    this.heapPos[v] = -1;
    if (i < this.heap.length) {
      this.heap[i] = last; this.heapPos[last] = i;
      this.heapUp(i); this.heapDown(i);
    }
  }
  heapPopMax() {
    const top = this.heap[0];
    this.heapRemove(top);
    return top;
  }

  wIdx(lit) { return lit > 0 ? 2 * lit : -2 * lit + 1; }
  attach(ci, lit) {
    const idx = this.wIdx(lit);
    let w = this.watches[idx];
    if (!w) { w = []; this.watches[idx] = w; }
    w.push(ci);
  }
  detach(ci, lit) {
    const w = this.watches[this.wIdx(lit)];
    if (!w) return;
    const i = w.indexOf(ci);
    if (i !== -1) { w[i] = w[w.length - 1]; w.pop(); }
  }

  litValue(lit) {
    const v = this.value[Math.abs(lit)];
    if (v === -1) return -1;
    return (lit > 0 ? v : 1 - v) === 1 ? 1 : 0;
  }

  enqueue(lit, reasonC = -1) {
    const v = Math.abs(lit);
    const val = lit > 0 ? 1 : 0;
    if (this.value[v] !== -1) return this.value[v] === val;
    this.value[v] = val;
    this.phase[v] = val;
    this.level[v] = this.trailLim.length;
    this.reason[v] = reasonC;
    this.trail[this.trailSize++] = lit;
    if (this.lrb) this.assignedAt[v] = this.conflicts;
    // lazy heap: assigned vars are discarded when popped in solve(); cancelUntil reinserts them
    return true;
  }

  cancelUntil(lvl) {
    if (this.trailLim.length <= lvl) return;
    const target = this.trailLim[lvl];
    for (let i = this.trailSize - 1; i >= target; i--) {
      const v = Math.abs(this.trail[i]);
      this.value[v] = -1;
      this.reason[v] = -1;
      this.level[v] = -1;
      if (this.lrb) {
        const interval = this.conflicts - this.assignedAt[v];
        if (interval > 0) {
          const lr = this.participated[v] / interval;
          this.activity[v] = (1 - this.alpha) * this.activity[v] + this.alpha * lr;
        }
        this.participated[v] = 0;
        const pos = this.heapPos[v];
        if (pos !== -1) { this.heapUp(pos); continue; }
      }
      this.heapPush(v);
    }
    this.trailSize = target;
    this.trailLim.length = lvl;
    if (this.qhead > this.trailSize) this.qhead = this.trailSize;
  }

  addClause(litsIn, learnt, lbd = 0) {
    if (!learnt && litsIn.length === 1) {
      if (!this.enqueue(litsIn[0])) return false;
      return true;
    }
    const ci = this.cofs.length;
    this.cofs.push(this.lits.length);
    this.clen.push(litsIn.length);
    this.clearnt.push(learnt ? 1 : 0);
    this.cact.push(0);
    this.cdead.push(0);
    this.clbd.push(lbd);
    for (const l of litsIn) this.lits.push(l);
    const o = this.cofs[ci];
    this.attach(ci, this.lits[o]);
    this.attach(ci, this.lits[o + 1]);
    return true;
  }

  propagate() {
    const lits = this.lits, cofs = this.cofs, clen = this.clen;
    while (this.qhead < this.trailSize) {
      const p = this.trail[this.qhead++];
      const falseLit = -p;
      const ws = this.watches[this.wIdx(falseLit)];
      if (!ws) continue;
      let i = 0, j = 0;
      while (i < ws.length) {
        const ci = ws[i];
        const o = cofs[ci], len = clen[ci];
        if (lits[o] === falseLit) { const t = lits[o]; lits[o] = lits[o + 1]; lits[o + 1] = t; }
        const firstVal = this.litValue(lits[o]);
        if (firstVal === 1) { ws[j++] = ci; i++; continue; }
        let found = false;
        for (let k = 2; k < len; k++) {
          if (this.litValue(lits[o + k]) !== 0) {
            const t = lits[o + 1]; lits[o + 1] = lits[o + k]; lits[o + k] = t;
            this.attach(ci, lits[o + 1]);
            found = true;
            break;
          }
        }
        if (found) { i++; continue; }
        ws[j++] = ci; i++;
        if (firstVal === 0) {
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          return ci;
        }
        if (!this.enqueue(lits[o], ci)) {
          while (i < ws.length) ws[j++] = ws[i++];
          ws.length = j;
          return ci;
        }
        this.propagations++;
      }
      ws.length = j;
    }
    return -1;
  }

  bumpVar(v) {
    this.activity[v] += this.varInc;
    if (this.activity[v] > 1e100) {
      for (let i = 1; i <= this.n; i++) this.activity[i] *= 1e-100;
      this.varInc *= 1e-100;
    }
    const pos = this.heapPos[v];
    if (pos !== -1) this.heapUp(pos);
  }

  analyze(conflCi) {
    const learnt = [0];
    let backtrackLevel = 0;
    let pathC = 0;
    let idx = this.trailSize - 1;
    let ci = conflCi;
    const seen = this.seen;
    const dl = this.trailLim.length;
    let p = 0;
    do {
      const o = this.cofs[ci], len = this.clen[ci];
      if (this.clearnt[ci]) this.cact[ci] += 1; // clause activity bump (cheap proxy)
      const start = (p === 0) ? 0 : 1;
      for (let j = start; j < len; j++) {
        const q = this.lits[o + j];
        const v = Math.abs(q);
        if (!seen[v] && this.level[v] > 0) {
          seen[v] = 1;
          if (this.lrb) this.participated[v]++;
          else this.bumpVar(v);
          if (this.level[v] >= dl) pathC++;
          else {
            learnt.push(q);
            if (this.level[v] > backtrackLevel) backtrackLevel = this.level[v];
          }
        }
      }
      while (!seen[Math.abs(this.trail[idx--])]) { /* skip */ }
      p = this.trail[idx + 1];
      seen[Math.abs(p)] = 0;
      pathC--;
      ci = this.reason[Math.abs(p)];
    } while (pathC > 0);
    learnt[0] = -p;
    for (const q of learnt) seen[Math.abs(q)] = 0;
    // LBD: number of distinct decision levels among learnt[1..]
    const lvlSeen = new Set();
    for (let j = 1; j < learnt.length; j++) lvlSeen.add(this.level[Math.abs(learnt[j])]);
    const lbd = learnt.length > 1 ? lvlSeen.size + 1 : 1;
    // Self-subsuming minimization (MiniSat): drop learnt literals whose
    // negation is implied by the remaining learnt literals via reason clauses.
    if (this.minimize && learnt.length > 2) {
      let abstractLevels = 0;
      for (let j = 1; j < learnt.length; j++) {
        const v = Math.abs(learnt[j]);
        abstractLevels |= this.abstractLevel(v);
        this.seen2[v] = 1;
        this.minTouched.push(v);
      }
      this.currentAbstractLevels = abstractLevels;
      const keep = [learnt[0]];
      for (let j = 1; j < learnt.length; j++) {
        const q = learnt[j];
        if (this.reason[Math.abs(q)] === -1 || !this.litRedundant(q)) keep.push(q);
        else this.minRemoved++;
      }
      for (const v of this.minTouched) this.seen2[v] = 0;
      this.minTouched.length = 0;
      // backtrackLevel may need recomputation if the max-level literal was dropped
      let bt = 0;
      for (let j = 1; j < keep.length; j++) bt = Math.max(bt, this.level[Math.abs(keep[j])]);
      return { learnt: keep, backtrackLevel: keep.length > 1 ? bt : 0, lbd };
    }
    return { learnt, backtrackLevel, lbd };
  }

  // MiniSat litRedundant: can literal p (a learnt-clause literal) be derived
  // from the other learnt literals through reason clauses? seen2 is pre-marked
  // with all learnt-clause variables by the caller.
  litRedundant(p) {
    const seen2 = this.seen2;
    const stack = [p];
    const top = this.minTouched.length;
    while (stack.length) {
      const lit = stack.pop();
      const ci = this.reason[Math.abs(lit)];
      if (ci === -1) { // should not happen for pre-checked literals
        for (let t = top; t < this.minTouched.length; t++) seen2[this.minTouched[t]] = 0;
        this.minTouched.length = top;
        return false;
      }
      const o = this.cofs[ci], len = this.clen[ci];
      for (let j = 1; j < len; j++) {
        const q = this.lits[o + j];
        const v = Math.abs(q);
        if (!seen2[v] && this.level[v] > 0) {
          if (this.reason[v] !== -1 && (this.abstractLevel(v) & this.currentAbstractLevels) !== 0) {
            seen2[v] = 1;
            this.minTouched.push(v);
            stack.push(q);
          } else {
            for (let t = top; t < this.minTouched.length; t++) seen2[this.minTouched[t]] = 0;
            this.minTouched.length = top;
            return false;
          }
        }
      }
    }
    return true;
  }

  abstractLevel(v) { return 1 << (this.level[v] & 31); }

  lockedClause(ci) {
    const o = this.cofs[ci];
    const v = Math.abs(this.lits[o]);
    return this.value[v] !== -1 && this.reason[v] === ci;
  }

  reduceDB() {
    // Remove the worst half of learnt clauses (longest first), keep locked ones.
    const cand = [];
    for (let ci = 0; ci < this.cofs.length; ci++) {
      if (this.clearnt[ci] && !this.cdead[ci] && this.clen[ci] > 2 && !this.lockedClause(ci)) cand.push(ci);
    }
    cand.sort((a, b) => (this.clen[b] - this.clen[a]) || (this.cact[a] - this.cact[b]));
    const kill = cand.length >> 1;
    for (let t = 0; t < kill; t++) {
      const ci = cand[t];
      const o = this.cofs[ci];
      this.detach(ci, this.lits[o]);
      this.detach(ci, this.lits[o + 1]);
      this.cdead[ci] = 1;
    }
  }

  solve(conflictBudget, onAllDecided) {
    if (!this.ok) return 'unsat';
    let confl = this.propagate();
    if (confl !== -1) return 'unsat';
    const luby = (n0) => {
      const n = n0 + 1;
      let m = 1;
      while (2 * m - 1 < n) m *= 2;
      if (n === 2 * m - 1) return m;
      return luby(n - m);
    };
    let restartsDone = 0;
    let conflictsAtRestart = 0;
    while (true) {
      confl = this.propagate();
      if (confl !== -1) {
        this.conflicts++;
        if (this.conflicts > conflictBudget) return 'budget';
        if (this.trailLim.length === 0) return 'unsat';
        const { learnt, backtrackLevel, lbd } = this.analyze(confl);
        this.cancelUntil(backtrackLevel);
        if (learnt.length === 1) { if (!this.enqueue(learnt[0])) return 'unsat'; }
        else {
          const ci = this.cofs.length;
          this.addClause(learnt, true, lbd);
          this.enqueue(learnt[0], ci);
        }
        this.varInc *= 1 / this.decay;
        if (this.lrb) this.alpha = Math.max(0.06, this.alpha * 0.99995);
        this.learntsSinceReduce++;
        if (!this.noReduce && this.learntsSinceReduce >= this.nextReduce) {
          this.reduceDB();
          this.learntsSinceReduce = 0;
          this.nextReduce = Math.min(20000, this.nextReduce + 1000);
        }
        if (!this.noRestart && this.conflicts - conflictsAtRestart >= 100 * luby(restartsDone)) {
          this.cancelUntil(0);
          restartsDone++;
          conflictsAtRestart = this.conflicts;
        }
      } else {
        let allCells = true;
        for (let t = 0; t < this.cellVars.length; t++) if (this.value[this.cellVars[t]] === -1) { allCells = false; break; }
        if (allCells && onAllDecided && onAllDecided(this)) return 'sat';
        let v = -1;
        if (this.scanOrder) {
          let bestAct = -1;
          for (const cv of this.cellVars) {
            if (this.value[cv] === -1 && this.activity[cv] > bestAct) { bestAct = this.activity[cv]; v = cv; }
          }
          if (v === -1 && !allCells) {
            for (let vv = 1; vv <= this.n; vv++) if (this.value[vv] === -1) { v = vv; break; }
          }
        } else {
          while (this.heap.length > 0) {
            const cand = this.heapPopMax();
            if (this.value[cand] === -1) { v = cand; break; }
          }
        }
        if (v === -1 && this.cellOnly && !this.auxFallbackDone) {
          // all cells decided but the grid did not verify: open up aux decisions
          this.auxFallbackDone = true;
          for (let vv = 1; vv <= this.n; vv++) if (!this.cellSet.has(vv)) this.heapPush(vv);
          continue;
        }
        if (v === -1) return allCells ? 'sat' : 'unsat';
        this.trailLim.push(this.trailSize);
        this.enqueue(this.phase[v] === 1 ? v : -v);
        this.decisions++;
      }
    }
  }
}

function solveWithSAT(puzzle, conflictBudget, phases, verifyFn, cellOnly = false, opts = {}) {
  const { clauses, cell, numVars } = encodePuzzle(puzzle);
  const solver = new CDCL(numVars, clauses, cell, phases, cellOnly, opts);
  const res = solver.solve(conflictBudget, verifyFn ? (s) => verifyFn(s, cell) : null);
  return { res, solver, cell };
}


// ---------- Composite finisher for large loose puzzles ----------
// Exact verifier (rows and columns) for a completed grid.
function verifyGrid(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const check = (cells, clue) => {
    let ci = 0, run = 0;
    for (let i = 0; i <= cells.length; i++) {
      const f = i < cells.length && cells[i] === FILLED;
      if (f) run++;
      else if (run > 0) { if (clue[ci] !== run) return false; ci++; run = 0; }
    }
    return ci === clue.length;
  };
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) { for (let x = 0; x < W; x++) line[x] = grid[y * W + x]; if (!check(line.subarray(0, W), puzzle.rows[y])) return false; }
  for (let x = 0; x < W; x++) { for (let y = 0; y < H; y++) line[y] = grid[y * W + x]; if (!check(line.subarray(0, H), puzzle.cols[x])) return false; }
  return true;
}

// Dirty-set singleton probing on the v12 engine: probe an unknown cell both
// ways with propagation; a value that contradicts is impossible, so the
// cell is fixed to the other value (sound). A cell is re-probed only when
// one of its lines changed since its last probe. Work-bounded by line
// solves (deterministic). Mutates grid; returns status string.
function probeDirtyV12(puzzle, grid, work) {
  const { width: W, height: H } = puzzle;
  const todo = new Set();
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) todo.add(i);
  while (todo.size > 0) {
    if (work.solves > work.maxSolves) return 'budget';
    const cell = todo.values().next().value;
    todo.delete(cell);
    if (grid[cell] !== UNKNOWN) continue;
    const y = Math.floor(cell / W), x = cell % W;
    let badF = false, badE = false;
    for (const v of [FILLED, EMPTY]) {
      const trial = grid.slice();
      trial[cell] = v;
      const tw = { solves: work.solves, maxSolves: work.maxSolves, nodes: 0, maxNodes: 0, touchedRows: new Set(), touchedCols: new Set() };
      const st = propagate(puzzle, trial, tw, { rows: [y], cols: [x] });
      work.solves = tw.solves;
      if (work.solves > work.maxSolves) return 'budget';
      if (st === 'solved') { grid.set(trial); return 'solved'; }
      if (st === 'contradiction') { if (v === FILLED) badF = true; else badE = true; }
    }
    if (badF && badE) return 'contradiction';
    if (!badF && !badE) continue;
    grid[cell] = badF ? EMPTY : FILLED;
    work.touchedRows.clear(); work.touchedCols.clear();
    const st = propagate(puzzle, grid, work, { rows: [y], cols: [x] });
    if (st !== 'stuck') return st;
    for (const ry of work.touchedRows) for (let cx = 0; cx < W; cx++) if (grid[ry * W + cx] === UNKNOWN) todo.add(ry * W + cx);
    for (const cx of work.touchedCols) for (let ry = 0; ry < H; ry++) if (grid[ry * W + cx] === UNKNOWN) todo.add(ry * W + cx);
  }
  return 'stuck';
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// Phase A for one big puzzle: propagation + probing. Returns the probed
// grid and how many cells remain unknown.
function phaseA(puzzle) {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const work = { solves: 0, maxSolves: 700000, nodes: 0, maxNodes: 0, touchedRows: new Set(), touchedCols: new Set() };
  let st = propagate(puzzle, grid, work, null);
  if (st === 'solved') return { grid, unknowns: 0, solved: true };
  if (st === 'contradiction') return { grid, unknowns: -1, solved: false };
  work.solves = 0;
  st = probeDirtyV12(puzzle, grid, work);
  if (st === 'solved') return { grid, unknowns: 0, solved: true };
  if (st === 'contradiction') return { grid, unknowns: -1, solved: false };
  return { grid, unknowns: countUnknown(grid), solved: false };
}

// CDCL attack on one big puzzle, seeded with the probed grid: probed cells
// become unit clauses (they are logical consequences), BP(2) beliefs on the
// probed grid seed the phases. Budget is a deterministic conflict count.
function cdclAttack(puzzle, probed, conflictBudget) {
  const W = puzzle.width, H = puzzle.height;
  const enc = encodePuzzle(puzzle);
  for (let i = 0; i < probed.length; i++) {
    if (probed[i] === FILLED) enc.clauses.push([enc.cell[i]]);
    else if (probed[i] === EMPTY) enc.clauses.push([-enc.cell[i]]);
  }
  let phases = null;
  const bel = beliefPropagation(puzzle, probed, { iters: 2 });
  if (bel) {
    phases = new Int8Array(enc.numVars + 1);
    for (let i = 0; i < enc.cell.length; i++) phases[enc.cell[i]] = bel[i] >= 0.5 ? 1 : 0;
  }
  const solver = new CDCL(enc.numVars, enc.clauses, enc.cell, phases, true, { lrb: true, minimize: true });
  const res = solver.solve(conflictBudget, (s) => {
    const g = new Int8Array(W * H);
    for (let i = 0; i < g.length; i++) g[i] = s.value[enc.cell[i]] === 1 ? FILLED : EMPTY;
    return verifyGrid(puzzle, g);
  });
  if (res !== 'sat') return { grid: null, conflicts: solver.conflicts };
  const grid = new Int8Array(W * H);
  for (let i = 0; i < grid.length; i++) grid[i] = solver.value[enc.cell[i]] === 1 ? FILLED : EMPTY;
  if (!verifyGrid(puzzle, grid)) return { grid: null, conflicts: solver.conflicts };
  return { grid, conflicts: solver.conflicts };
}


const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
function writeSolution(id, puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
const bigPending = [];
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const res = solvePuzzle(puzzle);
  if (res.solved) { writeSolution(id, puzzle, res.grid); continue; }
  bigPending.push({ id, puzzle, fallback: res.grid });
}
// Finisher: easiest residue first (fewest unknowns after Phase A). CDCL
// passes: big puzzles first (cap 38k conflicts each — that is where the
// class barrier was), then small ones (cap 20k), then bigs again with any
// leftover. One shared deterministic pool of 48,000 conflicts.
const staged = [];
for (const item of bigPending) {
  const a = phaseA(item.puzzle);
  if (a.solved) { writeSolution(item.id, item.puzzle, a.grid); continue; }
  if (a.unknowns < 0) { writeSolution(item.id, item.puzzle, item.fallback); continue; }
  staged.push({ ...item, probed: a.grid, unknowns: a.unknowns, done: false });
}
staged.sort((x, y) => x.unknowns - y.unknowns);
let cdclPool = 48000;
function finisherPass(items, cap) {
  for (const item of items) {
    if (item.done) continue;
    let grid = null;
    if (item.unknowns <= 300) {
      const work = { solves: 0, maxSolves: 3000000, nodes: 0, maxNodes: 50000, touchedRows: new Set(), touchedCols: new Set() };
      margCache.clear();
      const found = search(item.puzzle, item.probed.slice(), work, null, 0);
      if (found) grid = found;
    }
    if (!grid && cdclPool > 0) {
      const t = cdclAttack(item.puzzle, item.probed, Math.min(cdclPool, cap));
      cdclPool -= t.conflicts;
      if (t.grid) grid = t.grid;
    }
    if (grid) { item.done = true; writeSolution(item.id, item.puzzle, grid); }
  }
}
const bigs = staged.filter((s) => s.puzzle.width * s.puzzle.height > 2500);
const smalls = staged.filter((s) => s.puzzle.width * s.puzzle.height <= 2500);
finisherPass(bigs.slice(0, 1), 38000);
finisherPass(smalls, 6000);
finisherPass(smalls, 20000);
finisherPass(bigs, 38000);
for (const item of staged) if (!item.done) writeSolution(item.id, item.puzzle, item.fallback);
