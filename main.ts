// Nonogram solver v12: exact line solving by DP (shared scratch buffers),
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

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}
