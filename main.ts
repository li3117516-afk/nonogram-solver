// Nonogram solver: exact line dynamic programming for propagation, plus depth-first search
// with probing at every node (each unknown cell tried both ways; a value that contradicts
// is ruled out, and cells both trials agree on are kept) and placement-count branching.
//
// Determinism: the program never reads the clock or any random source. All iteration orders
// are fixed, and every search limit is a work counter (line-solve units and node counts), so
// two executions on the same input write byte-identical outputs on any machine.
//
// Method outline:
//  - Each row/column ("line") is solved exactly by a forward/backward DP over block
//    placements: for every cell it decides whether the cell can be filled and whether it can
//    be empty over all placements consistent with the cells already known. A cell that can
//    only be one value is forced; a cell that can be neither is a contradiction.
//  - Propagation applies the line solver to a fixpoint over a queue of dirty lines.
//  - Search branches on the unknown cell of the line with the fewest remaining placements
//    (placement counts come from a counting version of the same DP), choosing the cell whose
//    filled/empty placement split is most balanced.
//  - At the root, single-cell probing (try a value, propagate, keep what a contradiction
//    forces) runs before the search proper.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** puzzle.txt's contents (see the kit generator's header): width, height, row clues, column clues. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const head = lines[0].split(' ');
  const W = Number(head[0]);
  const H = Number(head[1]);
  const clue = (s) => {
    const t = s.trim();
    return t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

const CAP = 1e12; // placement counts are capped; only their ordering matters

function capMul(a, b) {
  if (a === 0 || b === 0) return 0;
  if (a >= 1e6 && b >= 1e6) return CAP;
  const p = a * b;
  return p >= CAP ? CAP : p;
}

// Scratch space for one line solver, sized once per puzzle. All arrays are reused across
// calls; the line solver is never re-entered, so sharing is safe.
class LineDP {
  constructor(maxN, maxK) {
    this.maxN = maxN;
    this.stride = maxN + 1;
    const SN = this.stride;
    this.cells = new Int8Array(maxN);
    this.nf = new Int32Array(SN); // prefix counts of known-filled cells
    this.ne = new Int32Array(SN); // prefix counts of known-empty cells
    this.nfPos = new Int32Array(SN); // first known-filled index >= i, else n
    this.pfPos = new Int32Array(SN); // last known-filled index < i, plus one
    this.P = new Uint8Array((maxK + 1) * SN); // P[j][i]: blocks 0..j-1 fit in cells [0, i)
    this.S = new Uint8Array((maxK + 1) * SN); // S[j][i]: blocks j..k-1 fit in cells [i, n)
    this.diff = new Int32Array(maxN + 3);
    this.fdiff = new Float64Array(maxN + 3);
    this.canF = new Uint8Array(maxN);
    this.canE = new Uint8Array(maxN);
    this.changedIdx = new Int32Array(maxN);
    this.before = new Float64Array(Math.max(1, maxK) * SN); // placements of earlier blocks
    this.after = new Float64Array(Math.max(1, maxK) * SN); // placements of later blocks
    this.fillCnt = new Float64Array(maxN); // placements covering each cell
  }

  // Copy the line in and build the prefix tables the DP passes share.
  prep(cellsIn, n) {
    const cells = this.cells;
    const nf = this.nf;
    const ne = this.ne;
    for (let i = 0; i < n; i++) cells[i] = cellsIn[i];
    nf[0] = 0;
    ne[0] = 0;
    for (let i = 0; i < n; i++) {
      nf[i + 1] = nf[i] + (cells[i] === FILLED ? 1 : 0);
      ne[i + 1] = ne[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    const nfPos = this.nfPos;
    const pfPos = this.pfPos;
    nfPos[n] = n;
    for (let i = n - 1; i >= 0; i--) nfPos[i] = cells[i] === FILLED ? i : nfPos[i + 1];
    pfPos[0] = 0;
    for (let i = 1; i <= n; i++) pfPos[i] = cells[i - 1] === FILLED ? i : pfPos[i - 1];
  }

  // Build the forward/backward feasibility tables for the line most recently prepped.
  // Returns false when no placement of the blocks fits the known cells at all.
  tables(n, blocks) {
    const k = blocks.length;
    const SN = this.stride;
    const cells = this.cells;
    const nf = this.nf;
    const ne = this.ne;
    const nfPos = this.nfPos;
    const pfPos = this.pfPos;
    const P = this.P;
    const S = this.S;
    const diff = this.diff;

    // Forward pass: P[j][i] — the first j blocks fit inside [0, i), covering every
    // known-filled cell there and no known-empty one.
    for (let i = 0; i <= n; i++) P[i] = nf[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const L = blocks[j - 1];
      diff.fill(0, 0, n + 2);
      for (let e = L; e <= n; e++) {
        const s = e - L;
        if (ne[e] - ne[s] !== 0) continue; // a known-empty cell inside the block
        let ok;
        if (j === 1) {
          ok = nf[s] === 0; // nothing before the first block but empty cells
        } else {
          if (s === 0) continue; // no room for the separator before this block
          ok = P[(j - 1) * SN + (s - 1)] === 1 && cells[s - 1] !== FILLED;
        }
        if (!ok) continue;
        // The block ending at e leaves [e, i) empty, so i may reach the next known-filled.
        diff[e]++;
        diff[nfPos[e] + 1]--;
      }
      let run = 0;
      const base = j * SN;
      for (let i = 0; i <= n; i++) {
        run += diff[i];
        P[base + i] = run > 0 ? 1 : 0;
      }
    }

    // Backward pass: S[j][i] — blocks j..k-1 fit inside [i, n), same covering conditions.
    const baseK = k * SN;
    for (let i = 0; i <= n; i++) S[baseK + i] = nf[n] - nf[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const L = blocks[j];
      diff.fill(0, 0, n + 2);
      for (let s = 0; s + L <= n; s++) {
        const e = s + L;
        if (ne[e] - ne[s] !== 0) continue;
        let ok;
        if (e === n) ok = j === k - 1;
        else ok = cells[e] !== FILLED && S[(j + 1) * SN + (e + 1)] === 1;
        if (!ok) continue;
        // The gap before this block, [i, s), must hold no known-filled cell.
        diff[pfPos[s]]++;
        diff[s + 1]--;
      }
      let run = 0;
      const base = j * SN;
      for (let i = 0; i <= n; i++) {
        run += diff[i];
        S[base + i] = run > 0 ? 1 : 0;
      }
    }

    return P[k * SN + n] === 1;
  }

  // Exact line solve. Returns -1 on contradiction, else the number of cells whose value
  // was forced (their positions are in this.changedIdx and cellsIn is updated in place).
  solve(cellsIn, n, blocks) {
    const k = blocks.length;
    const SN = this.stride;
    const cells = this.cells;
    const nf = this.nf;
    const ne = this.ne;
    const P = this.P;
    const S = this.S;
    const diff = this.diff;
    this.prep(cellsIn, n);
    if (!this.tables(n, blocks)) return -1; // no placement at all: contradiction

    // Which cells can be filled: union over every block placement that survives both passes.
    const canF = this.canF;
    const canE = this.canE;
    diff.fill(0, 0, n + 2);
    for (let j = 0; j < k; j++) {
      const L = blocks[j];
      for (let s = 0; s + L <= n; s++) {
        const e = s + L;
        if (ne[e] - ne[s] !== 0) continue;
        let ok;
        if (j === 0) ok = nf[s] === 0;
        else ok = s >= 1 && P[j * SN + (s - 1)] === 1 && cells[s - 1] !== FILLED;
        if (!ok) continue;
        if (e === n) {
          if (j !== k - 1) continue;
        } else if (cells[e] === FILLED || S[(j + 1) * SN + (e + 1)] === 0) continue;
        diff[s]++;
        diff[e]--;
      }
    }
    let run = 0;
    for (let i = 0; i < n; i++) {
      run += diff[i];
      canF[i] = run > 0 ? 1 : 0;
    }
    // Which cells can be empty: a split of the blocks either side of the cell.
    for (let i = 0; i < n; i++) {
      let e = 0;
      if (cells[i] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (P[j * SN + i] === 1 && S[j * SN + (i + 1)] === 1) {
            e = 1;
            break;
          }
        }
      }
      canE[i] = e;
    }

    let changed = 0;
    for (let i = 0; i < n; i++) {
      const f = canF[i] === 1;
      const e = canE[i] === 1;
      if (!f && !e) return -1;
      if (!f && cells[i] !== EMPTY) {
        cellsIn[i] = EMPTY;
        this.changedIdx[changed++] = i;
      } else if (!e && cells[i] !== FILLED) {
        cellsIn[i] = FILLED;
        this.changedIdx[changed++] = i;
      }
    }
    return changed;
  }

  // Enumerate up to `limit` placements of the line consistent with its known cells, as
  // arrays of block start positions, in lexicographic order of the starts. The DP
  // tables prune every branch that cannot complete.
  enumerate(cellsIn, n, blocks, limit) {
    const k = blocks.length;
    const SN = this.stride;
    const cells = this.cells;
    const nf = this.nf;
    const ne = this.ne;
    const S = this.S;
    this.prep(cellsIn, n);
    if (!this.tables(n, blocks)) return [];
    if (k === 0) return [new Int32Array(0)];
    const out = [];
    const starts = new Int32Array(k);
    const rec = (j, prevEnd) => {
      if (out.length >= limit) return;
      if (j === k) {
        out.push(Int32Array.from(starts));
        return;
      }
      const L = blocks[j];
      const first = prevEnd < 0 ? 0 : prevEnd + 1;
      for (let s = first; s + L <= n; s++) {
        if (ne[s + L] - ne[s] !== 0) continue; // known-empty inside the block
        if (j === 0) {
          if (nf[s] !== 0) continue; // a known-filled cell before the first block
        } else if (nf[s] - nf[prevEnd] !== 0) continue; // known-filled in the gap
        const e = s + L;
        if (e === n) {
          if (j !== k - 1) continue;
        } else if (cells[e] === FILLED || S[(j + 1) * SN + (e + 1)] === 0) continue;
        starts[j] = s;
        rec(j + 1, e);
        if (out.length >= limit) return;
      }
    };
    rec(0, -1);
    return out;
  }

  // Placement counting on the same DP skeleton: total placements of the line (capped) and,
  // per cell, how many placements cover it. Assumes the line is feasible.
  count(cellsIn, n, blocks) {
    const k = blocks.length;
    const SN = this.stride;
    const nf = this.nf;
    const ne = this.ne;
    const nfPos = this.nfPos;
    const pfPos = this.pfPos;
    const before = this.before;
    const after = this.after;
    const fdiff = this.fdiff;
    const fillCnt = this.fillCnt;
    this.prep(cellsIn, n);
    fillCnt.fill(0, 0, n);
    if (k === 0) return nf[n] === 0 ? 1 : 0;

    const fits = (j, s) => ne[s + blocks[j]] - ne[s] === 0;

    // before[j][s]: ways to place blocks 0..j-1 before a block j starting at s.
    for (let j = 0; j < k; j++) {
      const L = blocks[j];
      const base = j * SN;
      if (j === 0) {
        for (let s = 0; s + L <= n; s++) before[base + s] = nf[s] === 0 ? 1 : 0;
        continue;
      }
      const Lp = blocks[j - 1];
      const baseP = (j - 1) * SN;
      fdiff.fill(0, 0, n + 2);
      for (let sp = 0; sp + Lp <= n; sp++) {
        if (!fits(j - 1, sp)) continue;
        const u = before[baseP + sp];
        if (u === 0) continue;
        const t = sp + Lp; // end of the previous block; the gap [t, s) must stay clear
        fdiff[t + 1] += u;
        fdiff[nfPos[t] + 1] -= u;
      }
      let run = 0;
      for (let s = 0; s <= n; s++) {
        run += fdiff[s];
        before[base + s] = run >= CAP ? CAP : run;
      }
    }

    // after[j][s]: ways to place blocks j+1..k-1 after a block j starting at s.
    for (let j = k - 1; j >= 0; j--) {
      const L = blocks[j];
      const base = j * SN;
      if (j === k - 1) {
        for (let s = 0; s + L <= n; s++) after[base + s] = nf[n] - nf[s + L] === 0 ? 1 : 0;
        continue;
      }
      const Ln = blocks[j + 1];
      const baseN = (j + 1) * SN;
      fdiff.fill(0, 0, n + 2);
      for (let sn = 0; sn + Ln <= n; sn++) {
        if (!fits(j + 1, sn)) continue;
        const v = after[baseN + sn];
        if (v === 0) continue;
        // Block j must end (plus its separator) by sn, with the gap [s+L, sn) clear.
        let lo = pfPos[sn] - L;
        if (lo < 0) lo = 0;
        const hi = sn - L - 1;
        if (hi < lo) continue;
        fdiff[lo] += v;
        fdiff[hi + 1] -= v;
      }
      let run = 0;
      for (let s = 0; s <= n; s++) {
        run += fdiff[s];
        after[base + s] = run >= CAP ? CAP : run;
      }
    }

    // Placements through each block start, then per-cell coverage by range adds.
    let total = 0;
    for (let j = 0; j < k; j++) {
      const L = blocks[j];
      const base = j * SN;
      fdiff.fill(0, 0, n + 2);
      for (let s = 0; s + L <= n; s++) {
        if (!fits(j, s)) continue;
        const th = capMul(before[base + s], after[base + s]);
        if (th === 0) continue;
        if (j === 0) {
          total += th;
          if (total >= CAP) total = CAP;
        }
        fdiff[s] += th;
        fdiff[s + L] -= th;
      }
      let run = 0;
      for (let i = 0; i < n; i++) {
        run += fdiff[i];
        const v = fillCnt[i] + run;
        fillCnt[i] = v >= CAP ? CAP : v;
      }
    }
    return total;
  }
}

// One puzzle: its lines, propagation, search. Work is metered in line-solve units; the
// per-instance caps are functions of the puzzle's area only, so outcomes never depend on
// the machine's speed.
class Solver {
  constructor(puzzle) {
    this.W = puzzle.W;
    this.H = puzzle.H;
    const maxN = Math.max(this.W, this.H);
    let maxK = 1;
    this.lines = [];
    for (let y = 0; y < this.H; y++) {
      const idx = new Int32Array(this.W);
      for (let x = 0; x < this.W; x++) idx[x] = y * this.W + x;
      this.lines.push({ idx, blocks: puzzle.rows[y], n: this.W, cross: y, isRow: true });
      if (puzzle.rows[y].length > maxK) maxK = puzzle.rows[y].length;
    }
    for (let x = 0; x < this.W; x++) {
      const idx = new Int32Array(this.H);
      for (let y = 0; y < this.H; y++) idx[y] = y * this.W + x;
      this.lines.push({ idx, blocks: puzzle.cols[x], n: this.H, cross: x, isRow: false });
      if (puzzle.cols[x].length > maxK) maxK = puzzle.cols[x].length;
    }
    this.dp = new LineDP(maxN, maxK);
    this.lineCells = new Int8Array(maxN);
    this.cover = new Uint8Array(maxN);
    // Queue bound: every line once at the start, then at most one enqueue per cell
    // change, and a cell changes at most once per propagation.
    this.queue = new Int32Array(this.lines.length + this.W * this.H + 1);
    this.inQ = new Uint8Array(this.lines.length);
    this.work = 0;
    this.nodes = 0;
    this.outOfBudget = false;
    this.softLimit = Infinity; // trials stop here instead of at the hard cap
    this.softHit = false;
    this.subLimit = Infinity; // a placement child's work slice; dfs sets it per child
    this.subHit = false;
    const area = this.W * this.H;
    // Work caps, scaled by area: generous multiples of what propagation-heavy solving
    // needs, yet bounded so a pathological set cannot eat the shared wall budget.
    this.workCap = 60000000 + area * 40000;
    this.nodeCap = 100000 + area * 1000;
    // Probing budgets: one trial's propagation may spend trialAllow work before it is
    // given up as inconclusive, and one search node's probing may spend nodeProbeAllow.
    // The gate is the real guard: probing that spends probeGate work without forcing a
    // single cell is not igniting on this grid and stops, whatever the allowance says.
    this.trialAllow = 5000000;
    this.nodeProbeAllow = 20000000 + area * 5000;
    this.probeGate = 4000000;
    // Placement branching: lines with at most placeCap placements are branched on
    // whole placements, best first; each placement child gets a work slice.
    this.placeCap = 150000;
    this.childSlice = 35000000;
    this.nodePlaceBudget = 40000000; // one node's placement loop may spend this much
  }

  // Line-solve every dirty line to a fixpoint. seedCells is null to dirty every line
  // (a fresh grid), or the cells whose two lines are dirty (a fixpoint grid plus the
  // one cell a caller just set). Returns 0 contradiction, 1 solved, 2 stuck; on
  // success this.unknowns is the number of cells still unknown.
  propagate(grid, unknowns, seedCells) {
    const lines = this.lines;
    const queue = this.queue;
    const inQ = this.inQ;
    const dp = this.dp;
    const buf = this.lineCells;
    let qh = 0;
    let qt = 0;
    if (seedCells === null) {
      for (let li = 0; li < lines.length; li++) {
        queue[qt++] = li;
        inQ[li] = 1;
      }
    } else {
      for (let s = 0; s < seedCells.length; s++) {
        const cell = seedCells[s];
        const rowLine = (cell / this.W) | 0;
        const colLine = this.H + (cell % this.W);
        if (!inQ[rowLine]) {
          queue[qt++] = rowLine;
          inQ[rowLine] = 1;
        }
        if (!inQ[colLine]) {
          queue[qt++] = colLine;
          inQ[colLine] = 1;
        }
      }
    }
    // On an early exit (contradiction or budget), lines still queued must have their
    // inQ flags cleared: the flags live on the solver, shared with the next call, and
    // a stale flag would make a later propagation skip a line it must solve.
    const bail = (code) => {
      for (let q = qh; q < qt; q++) inQ[queue[q]] = 0;
      return code;
    };
    while (qh < qt) {
      const li = queue[qh++];
      inQ[li] = 0;
      const line = lines[li];
      const idx = line.idx;
      const n = line.n;
      for (let p = 0; p < n; p++) buf[p] = grid[idx[p]];
      this.work += (line.blocks.length + 1) * (n + 1);
      if (this.work > this.workCap) {
        this.outOfBudget = true;
        return bail(0);
      }
      if (this.work > this.subLimit) {
        this.subHit = true;
        return bail(3); // stopped early by a work slice: inconclusive
      }
      if (this.work > this.softLimit) {
        this.softHit = true;
        return bail(3); // stopped early by a trial's soft limit: inconclusive
      }
      const changed = dp.solve(buf, n, line.blocks);
      if (changed < 0) return bail(0);
      for (let c = 0; c < changed; c++) {
        const p = dp.changedIdx[c];
        grid[idx[p]] = buf[p];
        unknowns--;
        const cross = line.isRow ? this.H + p : p;
        if (!inQ[cross]) {
          queue[qt++] = cross;
          inQ[cross] = 1;
        }
      }
    }
    this.unknowns = unknowns;
    return unknowns === 0 ? 1 : 2;
  }

  // Cheap placement estimate for a line from its slack alone: placements of k blocks
  // in a line with s spare cells number C(s + k, k); its logarithm ranks lines well
  // enough to shortlist which ones deserve an exact count.
  proxy(line, grid) {
    const blocks = line.blocks;
    const k = blocks.length;
    if (k === 0) return 0;
    let sum = 0;
    let unknowns = 0;
    for (let j = 0; j < k; j++) sum += blocks[j];
    const idx = line.idx;
    for (let p = 0; p < line.n; p++) if (grid[idx[p]] === UNKNOWN) unknowns++;
    if (unknowns === 0) return -1;
    const slack = line.n - (sum + k - 1);
    let log = 0;
    for (let i = 1; i <= k; i++) log += Math.log((slack + i) / i);
    return log;
  }

  // The branching choice at a stuck grid: shortlist the lines with the smallest
  // placement estimates, count those exactly, take the line with the fewest placements
  // left, and inside it the unknown cell whose filled/empty split of those placements
  // is most balanced. Deterministic: first best wins every tie.
  pickBranch(grid) {
    const dp = this.dp;
    const buf = this.lineCells;
    const cand = [];
    for (let li = 0; li < this.lines.length; li++) {
      const line = this.lines[li];
      const est = this.proxy(line, grid);
      if (est >= 0) cand.push([est, li]);
    }
    cand.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let best = null;
    const limit = Math.min(cand.length, 8);
    for (let c = 0; c < limit; c++) {
      const line = this.lines[cand[c][1]];
      const idx = line.idx;
      const n = line.n;
      for (let p = 0; p < n; p++) buf[p] = grid[idx[p]];
      const total = dp.count(buf, n, line.blocks);
      this.work += (line.blocks.length + 1) * (n + 1) * 2;
      if (total < 2) continue; // a unique placement would already have been forced
      if (best !== null && total >= best.total) continue;
      let cellPos = -1;
      let cellScore = -1;
      let cellFill = 0;
      for (let p = 0; p < n; p++) {
        if (buf[p] !== UNKNOWN) continue;
        const f = dp.fillCnt[p];
        const rest = total - f;
        const score = f < rest ? f : rest;
        if (score > cellScore) {
          cellScore = score;
          cellPos = p;
          cellFill = f;
        }
      }
      if (cellPos < 0) continue;
      best = { total, li: cand[c][1], cell: idx[cellPos], fill: cellFill };
    }
    return best;
  }

  // One trial on a copy: set cell to value, propagate under a soft work allowance.
  // st: -1 the hard cap was hit, 0 contradiction, 1 solved, 2 stuck. A soft stop also
  // reads 2: the copy then holds only cells the line solver entailed before it stopped,
  // so merging it stays sound, just weaker.
  trial(grid, unknowns, cell, value) {
    const copy = grid.slice();
    copy[cell] = value;
    const saved = this.unknowns;
    this.softLimit = this.work + this.trialAllow;
    const st = this.propagate(copy, unknowns - 1, [cell]);
    this.softLimit = Infinity;
    this.softHit = false;
    this.unknowns = saved;
    if (this.subHit) return { grid: copy, st: -2 };
    if (this.outOfBudget) return { grid: copy, st: -1 };
    if (st === 0) return { grid: copy, st: 0 };
    if (st === 1) return { grid: copy, st: 1 };
    return { grid: copy, st: 2 };
  }

  // Candidate cells for probing, most constrained first: a cell's key is the smaller
  // placement estimate (see proxy) of its row and its column. Deterministic order.
  probeOrder(grid) {
    const keys = new Float64Array(this.lines.length);
    for (let li = 0; li < this.lines.length; li++) keys[li] = this.proxy(this.lines[li], grid);
    const cand = [];
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const kr = keys[(cell / this.W) | 0];
      const kc = keys[this.H + (cell % this.W)];
      const a = kr < 0 ? Infinity : kr;
      const b = kc < 0 ? Infinity : kc;
      cand.push([a < b ? a : b, cell]);
    }
    cand.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    return cand.map((e) => e[1]);
  }

  // Probing to a fixpoint: every unknown cell is tried both ways on copies. A value
  // whose trial contradicts is ruled out (the surviving trial's grid is adopted); a
  // trial that solves the puzzle is adopted; cells both trials set to the same value
  // are kept. Passes repeat until a full pass changes nothing, or this.work reaches
  // budgetWork (an absolute ceiling). Returns 0 contradiction, 1 solved, 2 still
  // stuck; mutates grid and refreshes this.unknowns. The grid must be at a
  // propagation fixpoint on entry.
  probeAll(grid, unknowns, budgetWork) {
    let cur = unknowns;
    let progress = true;
    let lastProgress = this.work;
    while (progress) {
      progress = false;
      const cand = this.probeOrder(grid);
      for (let ci = 0; ci < cand.length; ci++) {
        const cell = cand[ci];
        if (grid[cell] !== UNKNOWN) continue;
        if (
          this.work >= budgetWork ||
          this.outOfBudget ||
          this.subHit ||
          this.work - lastProgress > this.probeGate
        ) {
          this.unknowns = cur;
          return 2;
        }
        const a = this.trial(grid, cur, cell, FILLED);
        if (a.st === -1 || a.st === -2) {
          this.unknowns = cur;
          return 2;
        }
        if (a.st === 1) {
          grid.set(a.grid);
          this.unknowns = 0;
          return 1;
        }
        const b = this.trial(grid, cur, cell, EMPTY);
        if (b.st === -1 || b.st === -2) {
          this.unknowns = cur;
          return 2;
        }
        if (b.st === 1) {
          grid.set(b.grid);
          this.unknowns = 0;
          return 1;
        }
        if (a.st === 0 && b.st === 0) return 0;
        if (a.st === 0 || b.st === 0) {
          // One value contradicts: adopt the surviving trial wholesale, then bring
          // it back to a fixpoint (its propagation may have stopped early).
          const win = a.st === 0 ? b.grid : a.grid;
          const diff = [];
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && win[i] !== UNKNOWN) diff.push(i);
          }
          grid.set(win);
          cur = 0;
          for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cur++;
          const st = this.propagate(grid, cur, diff);
          if (st === 0) return 0;
          cur = this.unknowns;
          if (st === 1) return 1;
          if (this.outOfBudget) {
            this.unknowns = cur;
            return 2;
          }
          progress = true;
          lastProgress = this.work;
          continue;
        }
        // Both trials stuck: keep every cell they agree on.
        let merged = null;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            if (merged === null) merged = [];
            merged.push(i);
          }
        }
        if (merged !== null) {
          const st = this.propagate(grid, cur - merged.length, merged);
          if (st === 0) return 0;
          cur = this.unknowns;
          if (st === 1) return 1;
          if (this.outOfBudget) {
            this.unknowns = cur;
            return 2;
          }
          progress = true;
          lastProgress = this.work;
        }
      }
    }
    this.unknowns = cur;
    return 2;
  }

  // Root line selection by sampled sharpness: for each line whose placements fit
  // under placeCap, score its placements and test a few of them (ranks 1, 10, 50)
  // by committing one on a copy and propagating. On a sharp line the wrong
  // placements contradict at once, so a full loop over its placements is cheap;
  // on a blunt line they all survive and each needs deep probing to refute. The
  // sharpest line (most sampled contradictions, then cheapest) is returned with
  // its scored placements and the refuted ones marked, or {solved} when a sample
  // already solves the puzzle. Deterministic: fixed sample ranks and tie-breaks.
  sharpLine(grid) {
    const dp = this.dp;
    const buf = this.lineCells;
    const cands = [];
    for (let li = 0; li < this.lines.length; li++) {
      const line = this.lines[li];
      const idx = line.idx;
      const n = line.n;
      for (let p = 0; p < n; p++) buf[p] = grid[idx[p]];
      const total = dp.count(buf, n, line.blocks);
      this.work += (line.blocks.length + 1) * (n + 1) * 2;
      if (total < 2 || total > this.placeCap) continue;
      let cellPos = -1;
      let cellScore = -1;
      let cellFill = 0;
      for (let p = 0; p < n; p++) {
        if (buf[p] !== UNKNOWN) continue;
        const f = dp.fillCnt[p];
        const rest = total - f;
        const score = f < rest ? f : rest;
        if (score > cellScore) {
          cellScore = score;
          cellPos = p;
          cellFill = f;
        }
      }
      if (cellPos < 0) continue;
      cands.push({ total, li, cell: idx[cellPos], fill: cellFill });
    }
    if (cands.length === 0) return null;
    // Sample a spread: the tightest and the loosest candidates.
    const byTotal = cands.slice().sort((a, b) => a.total - b.total || a.li - b.li);
    const sampleSet = new Map();
    for (const c of byTotal.slice(0, 4)) sampleSet.set(c.li, c);
    for (const c of byTotal.slice(-4)) sampleSet.set(c.li, c);
    let unknowns = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknowns++;
    let best = null;
    for (const cand of sampleSet.values()) {
      const line = this.lines[cand.li];
      const idx = line.idx;
      const n = line.n;
      // Score the line's placements from its crossing lines' marginals.
      const frac = new Float64Array(n);
      let bad = false;
      for (let p = 0; p < n; p++) {
        const cross = this.lines[line.isRow ? this.H + p : p];
        const cidx = cross.idx;
        for (let q = 0; q < cross.n; q++) buf[q] = grid[cidx[q]];
        const total = dp.count(buf, cross.n, cross.blocks);
        this.work += (cross.blocks.length + 1) * (cross.n + 1) * 2;
        if (total === 0) {
          bad = true;
          break;
        }
        frac[p] = dp.fillCnt[line.cross] / total;
      }
      if (bad) continue;
      const preF = new Float64Array(n + 1);
      const preE = new Float64Array(n + 1);
      for (let p = 0; p < n; p++) {
        const f = frac[p] < 1e-6 ? 1e-6 : frac[p] > 1 - 1e-6 ? 1 - 1e-6 : frac[p];
        preF[p + 1] = preF[p] + Math.log(f);
        preE[p + 1] = preE[p] + Math.log(1 - f);
      }
      for (let p = 0; p < n; p++) buf[p] = grid[idx[p]];
      const placements = dp.enumerate(buf, n, line.blocks, this.placeCap + 1);
      this.work += (line.blocks.length + 1) * (n + 1) * 2;
      if (placements.length === 0 || placements.length > this.placeCap) continue;
      const scored = placements.map((starts) => {
        let sc = 0;
        for (let j = 0; j < starts.length; j++) {
          const s = starts[j];
          const e = s + line.blocks[j];
          sc += preF[e] - preF[s] - (preE[e] - preE[s]);
        }
        return { starts, sc };
      });
      scored.sort((a, b) => b.sc - a.sc);
      // Sample-test a few placements by propagation on copies.
      const cover = this.cover;
      const refuted = new Set();
      let contra = 0;
      let sampleWork = 0;
      for (const rank of [1, 10, 50]) {
        if (rank >= scored.length) break;
        const starts = scored[rank].starts;
        cover.fill(0, 0, n);
        for (let j = 0; j < starts.length; j++) {
          const L = line.blocks[j];
          for (let p = starts[j]; p < starts[j] + L; p++) cover[p] = 1;
        }
        const g = grid.slice();
        let setCount = 0;
        for (let p = 0; p < n; p++) {
          const cell = idx[p];
          if (g[cell] === UNKNOWN) setCount++;
          g[cell] = cover[p] === 1 ? FILLED : EMPTY;
        }
        const w0 = this.work;
        const st = this.propagate(g, unknowns - setCount, idx);
        sampleWork += this.work - w0;
        if (st === 1) return { solved: g };
        if (st === 0) {
          contra++;
          refuted.add(starts.join(','));
        }
        if (this.outOfBudget) return null;
      }
      const entry = { br: cand, scored, refuted, contra, sampleWork };
      if (
        best === null ||
        contra > best.contra ||
        (contra === best.contra && sampleWork < best.sampleWork) ||
        (contra === best.contra && sampleWork === best.sampleWork && cand.li < best.br.li)
      ) {
        best = entry;
      }
    }
    return best;
  }

  // Extra lines worth a placement loop at the root: the loosest lines whose
  // placements still fit under placeCap, counted exactly over every line. A loose
  // line's wrong placements are mostly refuted by propagation alone, and its true
  // placement ranks high under the marginal score, so a loop over it is cheap —
  // the opposite of a tight line, whose few placements all survive propagation
  // and each need deep probing to refute. Root only: counting every line is not
  // free. Returns branch descriptors like pickBranch's.
  pickLooseLines(grid, excludeLi) {
    const dp = this.dp;
    const buf = this.lineCells;
    const found = [];
    for (let li = 0; li < this.lines.length; li++) {
      if (li === excludeLi) continue;
      const line = this.lines[li];
      const idx = line.idx;
      const n = line.n;
      for (let p = 0; p < n; p++) buf[p] = grid[idx[p]];
      const total = dp.count(buf, n, line.blocks);
      this.work += (line.blocks.length + 1) * (n + 1) * 2;
      if (total < 2 || total > this.placeCap) continue;
      let cellPos = -1;
      let cellScore = -1;
      let cellFill = 0;
      for (let p = 0; p < n; p++) {
        if (buf[p] !== UNKNOWN) continue;
        const f = dp.fillCnt[p];
        const rest = total - f;
        const score = f < rest ? f : rest;
        if (score > cellScore) {
          cellScore = score;
          cellPos = p;
          cellFill = f;
        }
      }
      if (cellPos < 0) continue;
      found.push({ total, li, cell: idx[cellPos], fill: cellFill });
    }
    found.sort((a, b) => b.total - a.total || a.li - b.li);
    return found.slice(0, 2);
  }

  // One line's placement loop: try its placements best-score-first, each child
  // with a work slice, all under a loop budget. Returns {kind:'solved', grid},
  // {kind:'dead'} when every placement was conclusively refuted (this subtree
  // then has no solution), or {kind:'open'} when the budget ran out first.
  placementSearch(grid, myUnknowns, br, depth, pre = null) {
    const line = this.lines[br.li];
    const idx = line.idx;
    const n = line.n;
    const dp = this.dp;
    const buf = this.lineCells;
    if (pre !== null) return this.placementLoop(grid, myUnknowns, br, depth, pre.scored, pre.refuted);
    // Marginal fill fraction of each cell of the line, from its crossing line's
    // placements at the current grid.
    const frac = new Float64Array(n);
    for (let p = 0; p < n; p++) {
      const cross = this.lines[line.isRow ? this.H + p : p];
      const cidx = cross.idx;
      for (let q = 0; q < cross.n; q++) buf[q] = grid[cidx[q]];
      const total = dp.count(buf, cross.n, cross.blocks);
      this.work += (cross.blocks.length + 1) * (cross.n + 1) * 2;
      if (total === 0) return { kind: 'dead' };
      frac[p] = dp.fillCnt[line.cross] / total;
      if (this.work > this.subLimit) {
        this.subHit = true;
        return { kind: 'open' };
      }
      if (this.outOfBudget) return { kind: 'open' };
    }
    const preF = new Float64Array(n + 1);
    const preE = new Float64Array(n + 1);
    for (let p = 0; p < n; p++) {
      const f = frac[p] < 1e-6 ? 1e-6 : frac[p] > 1 - 1e-6 ? 1 - 1e-6 : frac[p];
      preF[p + 1] = preF[p] + Math.log(f);
      preE[p + 1] = preE[p] + Math.log(1 - f);
    }
    for (let p = 0; p < n; p++) buf[p] = grid[idx[p]];
    const placements = dp.enumerate(buf, n, line.blocks, this.placeCap + 1);
    this.work += (line.blocks.length + 1) * (n + 1) * 2;
    if (placements.length === 0) return { kind: 'dead' };
    if (placements.length > this.placeCap) return { kind: 'open' };
    const scored = placements.map((starts) => {
      let sc = 0;
      for (let j = 0; j < starts.length; j++) {
        const s = starts[j];
        const e = s + line.blocks[j];
        sc += preF[e] - preF[s] - (preE[e] - preE[s]);
      }
      return { starts, sc };
    });
    scored.sort((a, b) => b.sc - a.sc); // stable: ties keep enumeration order
    return this.placementLoop(grid, myUnknowns, br, depth, scored, null);
  }

  // The loop half of placementSearch, with the scored placements in hand.
  placementLoop(grid, myUnknowns, br, depth, scored, refuted) {
    const line = this.lines[br.li];
    const idx = line.idx;
    const n = line.n;
    const cover = this.cover;
    const tryPlacement = (starts, slice) => {
      cover.fill(0, 0, n);
      for (let j = 0; j < starts.length; j++) {
        const L = line.blocks[j];
        for (let p = starts[j]; p < starts[j] + L; p++) cover[p] = 1;
      }
      const child = grid.slice();
      let setCount = 0;
      for (let p = 0; p < n; p++) {
        const cell = idx[p];
        if (child[cell] === UNKNOWN) setCount++;
        child[cell] = cover[p] === 1 ? FILLED : EMPTY;
      }
      const prevLimit = this.subLimit;
      this.subLimit = Math.min(prevLimit, this.workCap, this.work + slice);
      const r = this.dfs(child, myUnknowns - setCount, idx, false, depth + 1);
      const hit = this.subHit;
      this.subHit = false;
      this.subLimit = prevLimit;
      return { r, hit, left: this.unknowns };
    };
    // Try the best-scored placements, but keep a reserve of the budget for
    // retrying the most promising cut-off child with everything that is left.
    const reserve = Math.min(50000000, this.workCap * 0.35);
    const abortedList = [];
    const maxTried = Math.min(scored.length, 512);
    const loopStart = this.work;
    let tried = 0;
    for (let pi = 0; pi < maxTried; pi++) {
      if (pi > 0 && this.work > this.workCap - reserve) break;
      if (pi > 0 && this.work - loopStart > this.nodePlaceBudget) break;
      tried++;
      if (refuted !== null && refuted.has(scored[pi].starts.join(','))) continue;
      const { r, hit, left } = tryPlacement(scored[pi].starts, this.childSlice);
      if (r !== null) return { kind: 'solved', grid: r };
      if (this.outOfBudget) return { kind: 'open' };
      if (hit) abortedList.push({ pi, left });
    }
    if (abortedList.length === 0) {
      return tried >= scored.length ? { kind: 'dead' } : { kind: 'open' };
    }
    abortedList.sort((a, b) => a.left - b.left || a.pi - b.pi);
    const best = abortedList[0];
    const { r } = tryPlacement(scored[best.pi].starts, this.workCap);
    if (r !== null) return { kind: 'solved', grid: r };
    if (this.outOfBudget) return { kind: 'open' };
    if (abortedList.length === 1 && tried >= scored.length) return { kind: 'dead' };
    return { kind: 'open' };
  }

  // Depth-first search with propagation and probing at every node. seeds are the
  // cells the caller set on this (otherwise fixpoint) grid — empty at the root.
  // Branching assigns a whole line at a time when that line has few enough
  // placements left: the placements are ordered by a marginal score (each cell of
  // the line weighed by how often its crossing line's placements fill it), because
  // committing one good line is what makes probing ignite on these loose puzzles.
  // At the root, the loosest lines under the cap get a loop too (see
  // pickLooseLines). When no placement loop concludes, branching falls back to
  // the single most balanced cell of the most constrained line.
  dfs(grid, unknowns, seeds, probed = false, depth = 0) {
    this.nodes++;
    if (this.nodes > this.nodeCap) {
      this.outOfBudget = true;
      return null;
    }
    if (this.work > this.subLimit) {
      this.subHit = true;
      return null;
    }
    const st = this.propagate(grid, unknowns, seeds);
    if (st === 0) return null;
    if (st === 1) return grid;
    if (this.outOfBudget || this.subHit) return null;
    if (!probed) {
      const pst = this.probeAll(
        grid,
        this.unknowns,
        Math.min(this.work + this.nodeProbeAllow, this.workCap),
      );
      if (pst === 0) return null;
      if (pst === 1) return grid;
      if (this.outOfBudget || this.subHit) return null;
    }
    const myUnknowns = this.unknowns;
    const br = this.pickBranch(grid);
    if (br === null) return null;
    if (br.total <= this.placeCap) {
      const linesToTry = [br];
      let sharpPre = null;
      if (depth === 0) {
        const sharp = this.sharpLine(grid);
        if (sharp !== null && sharp.solved) return sharp.solved;
        if (this.outOfBudget || this.subHit) return null;
        if (sharp !== null && sharp.contra >= 1 && sharp.br.li !== br.li) {
          linesToTry.unshift(sharp.br);
          sharpPre = sharp;
        }
        for (const extra of this.pickLooseLines(grid, br.li)) {
          if (linesToTry.length >= 3) break;
          if (extra.li !== (sharpPre ? sharpPre.br.li : -1)) linesToTry.push(extra);
        }
      }
      const seenLines = new Set();
      for (const b of linesToTry) {
        if (seenLines.has(b.li)) continue;
        seenLines.add(b.li);
        const pre = sharpPre !== null && b.li === sharpPre.br.li ? sharpPre : null;
        const res = this.placementSearch(grid, myUnknowns, b, depth, pre);
        if (res.kind === 'solved') return res.grid;
        if (res.kind === 'dead') return null; // one refuted line kills the subtree
        if (this.outOfBudget || this.subHit) return null;
      }
    }
    const order = br.fill * 2 >= br.total ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (let t = 0; t < 2; t++) {
      const child = grid.slice();
      child[br.cell] = order[t];
      const r = this.dfs(child, myUnknowns - 1, [br.cell], false, depth + 1);
      if (r !== null) return r;
      if (this.outOfBudget || this.subHit) return null;
    }
    return null;
  }

  // Solve one puzzle; always returns a complete grid (unknowns left as UNKNOWN only when
  // the work budget ran out before the search could finish).
  solve() {
    const grid = new Int8Array(this.W * this.H);
    const st = this.propagate(grid, this.W * this.H, null);
    if (st === 1) return grid;
    if (st === 0 && !this.outOfBudget) return grid; // no solution exists (cannot happen)
    const fallback = grid.slice();
    let unknowns = this.unknowns;
    if (!this.outOfBudget) {
      const pst = this.probeAll(
        grid,
        unknowns,
        Math.min(this.work + 10000000 + this.W * this.H * 1500, this.workCap),
      );
      if (pst === 1) return grid;
      if (pst === 0) return fallback; // probing contradiction: keep the partial grid
      unknowns = this.unknowns;
    }
    if (!this.outOfBudget) {
      const r = this.dfs(grid, unknowns, [], true);
      if (r !== null) return r;
    }
    return fallback;
  }
}

function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.H; y++) {
    let row = '';
    for (let x = 0; x < puzzle.W; x++) row += grid[y * puzzle.W + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main() {
  let ids;
  try {
    ids = readdirSync(INPUT_DIR).sort();
  } catch {
    return; // no input mounted: nothing to answer
  }
  // One shared work budget across all instances (a deterministic counter, never the
  // clock), so a single hard instance cannot starve the ones after it. Each instance
  // is also capped at an equal share of what is left, so the last instances keep a
  // real budget even when the earlier ones run long.
  let workLeft = 500000000;
  let remaining = ids.length;
  for (const id of ids) {
    remaining--;
    let puzzle;
    try {
      puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    } catch {
      continue; // not an instance directory
    }
    let grid;
    try {
      const solver = new Solver(puzzle);
      const share = Math.ceil(Math.max(workLeft, 0) / (remaining + 1));
      if (solver.workCap > share) solver.workCap = share;
      grid = solver.solve();
      workLeft -= solver.work;
    } catch {
      grid = new Int8Array(puzzle.W * puzzle.H); // never leave an instance unanswered
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
