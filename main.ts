// Nonogram solver — make.fun "Build the best nonogram solver, 2 December 2026".
// Design: exact line DP (forward/backward) with reused scratch buffers ->
// propagation to a fixed point (dirty lines only) -> root full probing on
// small/mid puzzles -> iterative DFS over lines (fewest placements first,
// else most-decided cell by marginals). Work is budgeted in line-solve units,
// never by the clock and never from the environment, so two runs are
// byte-identical. No network, no install, Node 22 erasable TypeScript.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Scratch buffers, reused by every DP call (single-threaded, no reentrancy).
// Lines are at most 70 long; a clue has at most 35 blocks.
const MAXL = 80;
const MAXK = 40;
const _emptyBefore = new Int32Array(MAXL + 1);
const _filledBefore = new Int32Array(MAXL + 1);
const _fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const _bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const _canEmpty = new Uint8Array(MAXL);
const _fillMark = new Int32Array(MAXL + 1);
const _cnt = new Float64Array((MAXK + 1) * (MAXL + 1));

// ---------- exact line solving (forward/backward DP) ----------
// solveLine(line, clue, out): every placement of clue's blocks consistent with
// line's known cells is weighed; out[c] becomes FILLED/EMPTY when all placements
// agree, UNKNOWN when they disagree. Returns false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => a >= b || emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => a >= b || filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const fwd = _fwd;
  // Scratch is reused across calls: zero the regions this call reads, including
  // the slots the DP never writes (fwd[j][0], bwd[j][L]) which the reads below
  // rely on being 0.
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = _bwd;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = _canEmpty;
  const fillMark = _fillMark;
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count consistent placements of clue on line, capped at cap+1 ("many" reads cap+1).
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const filledBefore = _filledBefore;
  const emptyBefore = _emptyBefore;
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => a >= b || emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => a >= b || filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const f = _cnt;
  f.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) f[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (f[j * W1 + i - 1] > 0 && line[i - 1] !== FILLED) v += f[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += f[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += f[(j - 1) * W1 + s - 1];
      }
      f[j * W1 + i] = v > cap ? cap + 1 : v;
    }
  }
  const total = f[k * W1 + L];
  return total > cap ? cap + 1 : total;
}

// Enumerate every placement of clue consistent with line, as [start, end) block lists.
// Stops after `limit` placements (truncated=true then).
function enumeratePlacements(line, clue, limit) {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = _emptyBefore;
  const filledBefore = _filledBefore;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  // Guards: a >= b is an empty range (true); indices are clamped to [0, L].
  const noEmpty = (a, b) => a >= b || emptyBefore[Math.min(b, L)] - emptyBefore[Math.min(a, L)] === 0;
  const noFilled = (a, b) => a >= b || filledBefore[Math.min(b, L)] - filledBefore[Math.min(a, L)] === 0;
  const out = [];
  const cur = [];
  let truncated = false;
  const rec = (j, pos) => {
    if (truncated) return;
    if (out.length >= limit) { truncated = true; return; }
    if (j === k) {
      if (noFilled(pos, L)) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    let minTail = 0;
    for (let t = j + 1; t < k; t++) minTail += clue[t] + 1;
    for (let s = pos; s + len + minTail <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      if (!noFilled(pos, s)) break; // a FILLED in [pos, s) blocks this and every later start
      if (j > 0 && line[s - 1] === FILLED) continue;
      cur.push([s, s + len]);
      rec(j + 1, s + len + 1);
      cur.pop();
      if (truncated) return;
    }
  };
  rec(0, 0);
  return { placements: out, truncated };
}

// Slack of a clue on a line of length L: free cells beyond the blocks + separators.
// Placements grow roughly like C(slack + k, k), so slack ranks lines cheaply.
function slackOf(clue, L) {
  let sum = 0;
  for (const b of clue) sum += b;
  return L - sum - (clue.length > 0 ? clue.length - 1 : 0);
}

// ---------- propagation ----------
// Line solving to a fixed point on grid (changed in place). Returns
// {status: 'solved'|'stuck'|'contradiction', work} (work = solveLine calls).
// dirtyRows/dirtyCols restrict the first pass; null = all lines dirty.
function propagate(puzzle, grid, budget, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const lineClue = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// ---------- marginals (for branching) ----------
// Scratch for the counting DP (Float64; counts are capped at 1e15, ratios stay right).
const _cfwd = new Float64Array((MAXK + 1) * (MAXL + 1));
const _cbwd = new Float64Array((MAXK + 1) * (MAXL + 2));

// lineMarginals(line, clue, out): out[c] = the share of consistent placements
// that fill cell c (0..1). Computed from the counting forward/backward DP:
// P(c filled) = sum over blocks j and starts s covering c of
// (ways to place blocks before j) x (ways to place blocks after j) / total.
function lineMarginals(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const filledBefore = _filledBefore;
  const emptyBefore = _emptyBefore;
  for (let i = 0; i < L; i++) {
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => a >= b || emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => a >= b || filledBefore[b] - filledBefore[a] === 0;
  const CAP = 1e15;
  const W1 = L + 1;
  const fwd = _cfwd;
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (fwd[j * W1 + i - 1] > 0 && line[i - 1] !== FILLED) v += fwd[j * W1 + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[(j - 1) * W1 + s - 1];
      }
      fwd[j * W1 + i] = v > CAP ? CAP : v;
    }
  }
  const total = fwd[k * W1 + L];
  const W2 = L + 2;
  const bwd = _cbwd;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED && bwd[j * W2 + i + 1] > 0) v += bwd[j * W2 + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[(j + 1) * W2 + e + 1];
      }
      bwd[j * W2 + i] = v > CAP ? CAP : v;
    }
  }
  for (let c = 0; c < L; c++) out[c] = 0;
  if (total <= 0) return; // contradiction: no placement; caller handles it
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = fwd[s];
      else if (s >= 1 && line[s - 1] !== FILLED) left = fwd[j * W1 + s - 1];
      else continue;
      if (left <= 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = bwd[k * W2 + e];
      else if (e < L && line[e] !== FILLED) right = bwd[(j + 1) * W2 + e + 1];
      else continue;
      if (right <= 0) continue;
      const w = (left * right) / total;
      for (let c = s; c < e; c++) out[c] += w;
    }
  }
}

// Trial: set cell to value on a copy and propagate with dirty lines only.
// Returns {grid, status, work}.
function trial(puzzle, grid, cell, value, budget) {
  const { width: W, height: H } = puzzle;
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = propagate(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// ---------- full probing (root only) ----------
// Full probing on grid (changed in place): repeat passes over every unknown
// cell, trying it filled and empty (dirty-line trials); a contradiction fixes
// the other value, cells both trials agree on are fixed. Stops when a pass
// moves nothing, the puzzle is solved/contradicted, or the work budget runs
// out. Returns the propagate-style status. Work counted into state.work.
function fullProbe(puzzle, grid, state, maxPasses = 8) {
  const r0 = propagate(puzzle, grid, state.budget - state.work);
  state.work += r0.work;
  if (r0.status !== 'stuck') return r0.status;
  for (let pass = 0; pass < maxPasses; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (state.work > state.budget) return 'stuck';
      const a = trial(puzzle, grid, cell, FILLED, state.budget - state.work);
      state.work += a.work;
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(puzzle, grid, cell, EMPTY, state.budget - state.work);
      state.work += b.work;
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid[cell] = EMPTY; moved = true; continue; }
      if (b.status === 'contradiction') { grid[cell] = FILLED; moved = true; continue; }
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          moved = true;
        }
      }
      if (state.work > state.budget) return 'stuck';
    }
    if (!moved) break;
    const r = propagate(puzzle, grid, state.budget - state.work);
    state.work += r.work;
    if (r.status !== 'stuck') return r.status;
  }
  return 'stuck';
}

// ---------- search ----------
// Pick the line with the fewest consistent placements. Candidates are ranked by
// slack (cheap) and only the top few get an exact count. Returns
// {kind, index, count, unk} or null when no line has unknowns.
function bestLine(puzzle, grid, countCap, maxCandidates) {
  const { width: W, height: H, rows, cols } = puzzle;
  const cands = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ kind: 'row', index: y, unk, slack: slackOf(rows[y], W) });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ kind: 'col', index: x, unk, slack: slackOf(cols[x], H) });
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a.slack - b.slack || a.unk - b.unk);
  const buf = new Int8Array(Math.max(W, H));
  let best = null;
  const n = Math.min(maxCandidates, cands.length);
  for (let i = 0; i < n; i++) {
    const c = cands[i];
    const L = c.kind === 'row' ? W : H;
    const clue = c.kind === 'row' ? rows[c.index] : cols[c.index];
    if (c.kind === 'row') for (let x = 0; x < W; x++) buf[x] = grid[c.index * W + x];
    else for (let y = 0; y < H; y++) buf[y] = grid[y * W + c.index];
    const count = countPlacements(buf.subarray(0, L), clue, countCap);
    if (count >= 2 && (!best || count < best.count)) {
      best = { kind: c.kind, index: c.index, count, unk: c.unk };
      if (count === 2) break;
    }
  }
  // If no candidate had a countable placement (all counts 0/1, which should not
  // happen after propagation), fall back to the lowest-slack line.
  if (!best) {
    const c = cands[0];
    return { kind: c.kind, index: c.index, count: countCap + 1, unk: c.unk };
  }
  return best;
}

// The unknown cell whose fill marginal is furthest from 1/2 (most decided),
// among the top few lines by slack only: computing marginals for every line
// at every node costs more wall time than the search itself (the work budget
// counts line solves, not this DP), so the marginals are restricted to the
// lines most likely to be constrained. Returns {cell, value}, value the likelier one.
function bestMarginalCell(puzzle, grid, maxLines = 3) {
  const { width: W, height: H, rows, cols } = puzzle;
  const cands = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ kind: 'row', index: y, unk, slack: slackOf(rows[y], W) });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ kind: 'col', index: x, unk, slack: slackOf(cols[x], H) });
  }
  if (cands.length === 0) return null;
  cands.sort((a, b) => a.slack - b.slack || a.unk - b.unk);
  const line = new Int8Array(Math.max(W, H));
  const mout = new Float64Array(Math.max(W, H));
  let bestCell = -1;
  let bestScore = -1;
  let bestValue = FILLED;
  const n = Math.min(maxLines, cands.length);
  for (let i = 0; i < n; i++) {
    const c = cands[i];
    const L = c.kind === 'row' ? W : H;
    const clue = c.kind === 'row' ? rows[c.index] : cols[c.index];
    if (c.kind === 'row') for (let x = 0; x < W; x++) line[x] = grid[c.index * W + x];
    else for (let y = 0; y < H; y++) line[y] = grid[y * W + c.index];
    lineMarginals(line.subarray(0, L), clue, mout);
    for (let j = 0; j < L; j++) {
      const cell = c.kind === 'row' ? c.index * W + j : j * W + c.index;
      if (grid[cell] !== UNKNOWN) continue;
      const m = mout[j];
      const score = Math.abs(m - 0.5);
      if (score > bestScore) {
        bestScore = score;
        bestCell = cell;
        bestValue = m > 0.5 ? FILLED : EMPTY;
      }
    }
  }
  if (bestCell < 0) return null;
  return { cell: bestCell, value: bestValue };
}

// Depth-first search for one solution. Iterative (explicit stack): recursion
// depth equals search depth, which can be hundreds of frames, and the grader
// runs node with no flags, so the stack cannot be raised. Returns
// {grid|null, work, nodes, complete}.
function search(puzzle, budget, opts = {}) {
  const state = { budget, work: 0 };
  const BRANCH_CAP = 64;    // branch over a line's placements only when count <= 64
  const COUNT_CAP = 65;
  let nodes = 0;
  const grid0 = new Int8Array(puzzle.width * puzzle.height);
  // Small/mid puzzles: full probing at the root nearly solves them (practice
  // i005/i006 collapse to ~25 unknowns). Big ones: probing finds nothing and
  // only burns work, so skip it there. The probe gets its own sub-budget:
  // an uncapped probe can eat the whole puzzle budget, so the DFS always
  // keeps a share.
  const rootProbeCells = opts.rootProbeCells ?? 2600;
  if (puzzle.width * puzzle.height <= rootProbeCells) {
    const probeBudget = Math.min(150000, Math.floor(budget * 0.6));
    const probeState = { budget: probeBudget, work: 0 };
    const pr = fullProbe(puzzle, grid0, probeState);
    state.work = probeState.work;
    if (pr === 'solved') return { grid: grid0, solved: true, work: state.work, nodes, complete: true };
    if (pr === 'contradiction') return { grid: grid0, solved: false, work: state.work, nodes, complete: true };
  }

  // A frame holds a grid whose children are being tried. children is null until
  // the frame has been propagated and a branching choice made:
  //   {kind:'line', line, placements, i}  — try placements[i++] in turn
  //   {kind:'cell', cell, tried}          — try FILLED then EMPTY
  // dirtyRows/dirtyCols are the lines the parent changed for this frame: the
  // parent was already at a fixed point, so only those lines (and what they
  // cascade into) need re-solving. This is the main speed lever: a full
  // re-solve every node costs ~10x more.
  const stack = [{
    grid: grid0,
    children: null,
    dirtyRows: null,
    dirtyCols: null,
  }];
  while (stack.length > 0) {
    if (state.work > state.budget) break;
    const frame = stack[stack.length - 1];
    if (frame.children === null) {
      // First visit to this frame: propagate (dirty lines only), then choose how to branch.
      nodes++;
      const r = propagate(puzzle, frame.grid, state.budget - state.work, frame.dirtyRows, frame.dirtyCols);
      state.work += r.work;
      if (state.work > state.budget) break;
      if (r.status === 'solved') return { grid: frame.grid, solved: true, work: state.work, nodes, complete: true };
      if (r.status === 'contradiction') { stack.pop(); continue; }
      // Stuck: branch. A line with few placements is branched over whole;
      // otherwise branch on the single most-decided cell (marginals), likelier
      // value first — single-cell probing finds nothing on the big loose
      // puzzles, so it is not used here.
      let branched = false;
      for (;;) {
        const line = bestLine(puzzle, frame.grid, COUNT_CAP, 10);
        if (!line) { stack.pop(); break; }
        if (line.count <= BRANCH_CAP) {
          const { width: W, height: H } = puzzle;
          const L = line.kind === 'row' ? W : H;
          const buf = new Int8Array(L);
          if (line.kind === 'row') for (let x = 0; x < W; x++) buf[x] = frame.grid[line.index * W + x];
          else for (let y = 0; y < H; y++) buf[y] = frame.grid[y * W + line.index];
          const clue = line.kind === 'row' ? puzzle.rows[line.index] : puzzle.cols[line.index];
          const { placements } = enumeratePlacements(buf, clue, BRANCH_CAP + 1);
          frame.children = { kind: 'line', line, placements, i: 0 };
          branched = true;
          break;
        }
        const mc = bestMarginalCell(puzzle, frame.grid);
        if (!mc) { stack.pop(); break; }
        frame.children = { kind: 'cell', cell: mc.cell, first: mc.value, tried: 0 };
        branched = true;
        break;
      }
      if (!branched) continue; // frame popped inside the loop; move on
    }
    // Resume this frame's children.
    const ch = frame.children;
    if (ch.kind === 'line') {
      if (ch.i >= ch.placements.length) { stack.pop(); continue; }
      const pl = ch.placements[ch.i++];
      const { width: W, height: H } = puzzle;
      const L = ch.line.kind === 'row' ? W : H;
      const g = frame.grid.slice();
      const inBlock = new Uint8Array(L);
      for (const [s, e] of pl) for (let i = s; i < e; i++) inBlock[i] = 1;
      for (let i = 0; i < L; i++) {
        if (ch.line.kind === 'row') g[ch.line.index * W + i] = inBlock[i] ? FILLED : EMPTY;
        else g[i * W + ch.line.index] = inBlock[i] ? FILLED : EMPTY;
      }
      // Only the branch line and the lines crossing it can change.
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      if (ch.line.kind === 'row') { dr[ch.line.index] = 1; dc.fill(1); }
      else { dc[ch.line.index] = 1; dr.fill(1); }
      stack.push({ grid: g, children: null, dirtyRows: dr, dirtyCols: dc });
    } else {
      if (ch.tried >= 2) { stack.pop(); continue; }
      const v = ch.tried++ === 0 ? ch.first : (ch.first === FILLED ? EMPTY : FILLED);
      const g = frame.grid.slice();
      g[ch.cell] = v;
      const { width: W, height: H } = puzzle;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[(ch.cell / W) | 0] = 1;
      dc[ch.cell % W] = 1;
      stack.push({ grid: g, children: null, dirtyRows: dr, dirtyCols: dc });
    }
  }
  return { grid: grid0, solved: false, work: state.work, nodes, complete: state.work <= state.budget };
}

// ---------- entry driver ----------
// Reads MAKEFUN_INPUT_DIR/<id>/puzzle.txt, writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt for every id. Puzzles are solved
// smallest-first so the cheap ones finish before the big ones spend work.
// Every puzzle gets an answer (a solved grid, or the best partial grid with
// unknowns as '.'), always in the stated format. No clock, no randomness:
// the same input always writes the same bytes.
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work cap per puzzle by size tier (work = line solves; deterministic, never time).
// Small puzzles need ~1k; mid ones ~50-250k (root probing does the heavy lifting,
// and a fresh set's mid puzzle needed 251k, so the cap is 500k as tail insurance
// against a final-set mid puzzle needing more than 300k); big ones have never
// solved even at 500k, so their cap only bounds the waste (kept at 50k: raising
// it buys nothing and only eats the margin against the 60 s wall).
function workCap(puzzle) {
  const cells = puzzle.width * puzzle.height;
  // Sanity clamp: the tiers above are all >= 5000, but a cap of 0 or less
  // would make search() return immediately with an all-unknown grid, so
  // never let a cap (however it is derived) drop below 1 line-solve.
  const cap = cells <= 900 ? 5000 : cells <= 2600 ? 500000 : 50000;
  return Math.max(1, cap);
}

// Runtime guard: a puzzle is only worth solving when its shape is sane.
// Dimensions must be positive integers within the scratch-buffer limits, the
// clue lists must have exactly one entry per line, and every clue must fit
// its line (blocks + mandatory separators <= line length) with positive block
// lengths. Anything else is answered with an all-empty grid of the declared
// size (or skipped entirely when even the size is unusable), so a malformed
// input can never crash the run or produce an invalid-format answer.
function validatePuzzle(puzzle) {
  const { width, height, rows, cols } = puzzle;
  if (!Number.isInteger(width) || !Number.isInteger(height)) return false;
  if (width <= 0 || height <= 0 || width > MAXL || height > MAXL) return false;
  if (!Array.isArray(rows) || rows.length !== height) return false;
  if (!Array.isArray(cols) || cols.length !== width) return false;
  const clueFits = (clue, L) => {
    if (!Array.isArray(clue)) return false;
    let sum = 0;
    for (const b of clue) {
      if (!Number.isInteger(b) || b <= 0 || b > L) return false;
      sum += b;
    }
    return sum + (clue.length > 0 ? clue.length - 1 : 0) <= L;
  };
  for (let y = 0; y < height; y++) if (!clueFits(rows[y], width)) return false;
  for (let x = 0; x < width; x++) if (!clueFits(cols[x], height)) return false;
  return true;
}

const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => (a.puzzle.width * a.puzzle.height) - (b.puzzle.width * b.puzzle.height));
for (const { id, puzzle } of puzzles) {
  mkdirSync(join(O, id), { recursive: true });
  if (!validatePuzzle(puzzle)) {
    // Malformed puzzle: still answer in valid format (all-empty grid) when a
    // size is known, so the entry never leaves an instance unanswered.
    const w = Number.isInteger(puzzle.width) && puzzle.width > 0 && puzzle.width <= MAXL ? puzzle.width : 0;
    const h = Number.isInteger(puzzle.height) && puzzle.height > 0 && puzzle.height <= MAXL ? puzzle.height : 0;
    const rows = Array.from({ length: h }, () => '.'.repeat(w));
    writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + (h > 0 ? '\n' : ''));
    continue;
  }
  const r = search(puzzle, workCap(puzzle));
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, r.grid));
}
