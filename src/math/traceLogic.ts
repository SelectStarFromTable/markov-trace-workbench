import { LuDecomposition, Matrix } from 'ml-matrix';
import Graph from 'graphology';
import louvain from 'graphology-communities-louvain';

export interface TrajectoryRow {
  step: number;
  seriesId: string;
  state: string;
}

export interface EdgeProbabilityRow {
  fromState: string;
  toState: string;
  probability: number;
}

export interface MarkovModel {
  states: string[];
  matrix: number[][];
  visitCounts: Record<string, number>;
}

export interface BuildMatrixOptions {
  smoothingAlpha?: number;
  states?: string[];
}

export interface SchurTraceOptions {
  singularityTolerance?: number;
}

export interface CommunityDetectionOptions {
  resolution?: number;
  minEdgeWeight?: number;
  seed?: number;
}

export interface SeriesResidenceMetrics {
  seriesId: string;
  visibleStepCount: number;
  communityResidence: Record<number, number>;
  terminalBasin: number | null;
}

export class AbsorbingHiddenClassError extends Error {
  public readonly hiddenStates: string[];

  constructor(hiddenStates: string[]) {
    super(
      `Cannot hide states [${hiddenStates.join(', ')}]: they form a closed or near-absorbing hidden class.`
    );
    this.name = 'AbsorbingHiddenClassError';
    this.hiddenStates = hiddenStates;
  }
}

function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function discretizeNumericSeries(
  rows: ReadonlyArray<{ step: number; seriesId: string; value: number }>,
  binCount = 5
): TrajectoryRow[] {
  if (binCount < 2) {
    throw new Error('binCount must be at least 2.');
  }
  if (rows.length === 0) {
    return [];
  }

  let minVal = Infinity;
  let maxVal = -Infinity;
  for (const row of rows) {
    if (!Number.isFinite(row.value)) {
      throw new Error(`Non-finite numeric value encountered in series "${row.seriesId}".`);
    }
    if (row.value < minVal) minVal = row.value;
    if (row.value > maxVal) maxVal = row.value;
  }

  const span = maxVal - minVal;
  return rows.map((row) => {
    if (span === 0) {
      return { step: row.step, seriesId: row.seriesId, state: 'Band_0' };
    }
    const normalized = (row.value - minVal) / span;
    const binIdx = Math.min(binCount - 1, Math.floor(normalized * binCount));
    return {
      step: row.step,
      seriesId: row.seriesId,
      state: `Band_${binIdx}`,
    };
  });
}

export function buildEmpiricalMarkovModel(
  rows: ReadonlyArray<TrajectoryRow>,
  options: BuildMatrixOptions = {}
): MarkovModel {
  const alpha = options.smoothingAlpha ?? 0;
  if (alpha < 0) {
    throw new Error('smoothingAlpha must be >= 0.');
  }

  const stateSet = new Set<string>(options.states ?? []);
  const visitCounts: Record<string, number> = {};
  const bySeries = new Map<string, TrajectoryRow[]>();

  for (const row of rows) {
    stateSet.add(row.state);
    visitCounts[row.state] = (visitCounts[row.state] ?? 0) + 1;
    const list = bySeries.get(row.seriesId);
    if (list) {
      list.push(row);
    } else {
      bySeries.set(row.seriesId, [row]);
    }
  }

  const states = options.states ? [...options.states] : Array.from(stateSet).sort();
  const n = states.length;
  const indexMap = new Map<string, number>(states.map((s, idx) => [s, idx]));

  for (const s of states) {
    if (visitCounts[s] === undefined) {
      visitCounts[s] = 0;
    }
  }

  const counts: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));

  for (const seriesRows of bySeries.values()) {
    const sorted = [...seriesRows].sort((a, b) => a.step - b.step);
    for (let t = 0; t < sorted.length - 1; t++) {
      const fromIdx = indexMap.get(sorted[t].state);
      const toIdx = indexMap.get(sorted[t + 1].state);
      if (fromIdx !== undefined && toIdx !== undefined) {
        counts[fromIdx][toIdx] += 1;
      }
    }
  }

  const matrix: number[][] = Array.from({ length: n }, (_, i) => {
    const rawRowSum = counts[i].reduce((acc, c) => acc + c, 0);
    if (rawRowSum === 0 && alpha === 0) {
      const fallbackRow = new Array<number>(n).fill(0);
      fallbackRow[i] = 1;
      return fallbackRow;
    }
    const denom = rawRowSum + alpha * n;
    return counts[i].map((c) => (c + alpha) / denom);
  });

  return { states, matrix, visitCounts };
}

export function buildMarkovModelFromEdges(
  edges: ReadonlyArray<EdgeProbabilityRow>,
  explicitStates?: string[]
): MarkovModel {
  const stateSet = new Set<string>(explicitStates ?? []);
  for (const edge of edges) {
    if (edge.probability < 0) {
      throw new Error(`Negative probability (${edge.probability}) on ${edge.fromState} -> ${edge.toState}.`);
    }
    stateSet.add(edge.fromState);
    stateSet.add(edge.toState);
  }

  const states = explicitStates ? [...explicitStates] : Array.from(stateSet).sort();
  const n = states.length;
  const indexMap = new Map<string, number>(states.map((s, idx) => [s, idx]));
  const rawMatrix: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));

  for (const edge of edges) {
    const i = indexMap.get(edge.fromState);
    const j = indexMap.get(edge.toState);
    if (i !== undefined && j !== undefined) {
      rawMatrix[i][j] += edge.probability;
    }
  }

  const matrix = rawMatrix.map((row, i) => {
    const sum = row.reduce((acc, val) => acc + val, 0);
    if (sum === 0) {
      const selfLoop = new Array<number>(n).fill(0);
      selfLoop[i] = 1;
      return selfLoop;
    }
    return row.map((val) => val / sum);
  });

  const visitCounts: Record<string, number> = Object.fromEntries(states.map((s) => [s, 0]));
  return { states, matrix, visitCounts };
}

function sliceSubmatrix(
  source: ReadonlyArray<ReadonlyArray<number>>,
  rowIndices: ReadonlyArray<number>,
  colIndices: ReadonlyArray<number>
): Matrix {
  const data = rowIndices.map((r) => colIndices.map((c) => source[r][c]));
  return new Matrix(data);
}

export function computeSchurTrace(
  model: MarkovModel,
  visibleStates: ReadonlyArray<string>,
  options: SchurTraceOptions = {}
): MarkovModel {
  const tol = options.singularityTolerance ?? 1e-10;
  const stateIndexMap = new Map<string, number>(model.states.map((s, idx) => [s, idx]));

  const orderedVisible: string[] = [];
  const visibleSet = new Set<string>();
  for (const s of visibleStates) {
    if (!stateIndexMap.has(s)) {
      throw new Error(`Visible state "${s}" does not exist in MarkovModel.`);
    }
    if (!visibleSet.has(s)) {
      visibleSet.add(s);
      orderedVisible.push(s);
    }
  }

  if (orderedVisible.length === 0) {
    throw new Error('At least one state must remain visible.');
  }

  const hiddenStates = model.states.filter((s) => !visibleSet.has(s));

  if (hiddenStates.length === 0) {
    const vIdx = orderedVisible.map((s) => stateIndexMap.get(s)!);
    const matrix = sliceSubmatrix(model.matrix, vIdx, vIdx).to2DArray();
    const visitCounts: Record<string, number> = {};
    for (const s of orderedVisible) {
      visitCounts[s] = model.visitCounts[s] ?? 0;
    }
    return { states: orderedVisible, matrix, visitCounts };
  }

  const vIndices = orderedVisible.map((s) => stateIndexMap.get(s)!);
  const hIndices = hiddenStates.map((s) => stateIndexMap.get(s)!);

  const pVV = sliceSubmatrix(model.matrix, vIndices, vIndices);
  const pVH = sliceSubmatrix(model.matrix, vIndices, hIndices);
  const pHV = sliceSubmatrix(model.matrix, hIndices, vIndices);
  const pHH = sliceSubmatrix(model.matrix, hIndices, hIndices);

  const hSize = hIndices.length;
  const eyeH = Matrix.eye(hSize, hSize);
  const iMinusPhh = eyeH.sub(pHH);

  const lu = new LuDecomposition(iMinusPhh);
  if (lu.isSingular()) {
    throw new AbsorbingHiddenClassError(hiddenStates);
  }

  const uMat = lu.upperTriangularMatrix;
  for (let d = 0; d < hSize; d++) {
    if (Math.abs(uMat.get(d, d)) < tol) {
      throw new AbsorbingHiddenClassError(hiddenStates);
    }
  }

  const xMat = lu.solve(pHV);
  const excursionTerm = pVH.mmul(xMat);
  const pVMat = pVV.add(excursionTerm);

  const projectedMatrix = pVMat.to2DArray().map((row) => {
    const clamped = row.map((val) => (val < 0 && val > -1e-12 ? 0 : val));
    const sum = clamped.reduce((acc, v) => acc + v, 0);
    if (sum <= 0 || !Number.isFinite(sum) || Math.abs(sum - 1) > 1e-6) {
      throw new AbsorbingHiddenClassError(hiddenStates);
    }
    return clamped.map((v) => v / sum);
  });

  const visitCounts: Record<string, number> = {};
  for (const s of orderedVisible) {
    visitCounts[s] = model.visitCounts[s] ?? 0;
  }

  return {
    states: orderedVisible,
    matrix: projectedMatrix,
    visitCounts,
  };
}

export function detectMarkovCommunities(
  model: MarkovModel,
  options: CommunityDetectionOptions = {}
): Record<string, number> {
  const resolution = options.resolution ?? 1.0;
  const minWeight = options.minEdgeWeight ?? 0;
  const seed = options.seed ?? 42;

  const n = model.states.length;
  if (n === 0) return {};
  if (n === 1) return { [model.states[0]]: 0 };

  const graph = new Graph({ type: 'undirected', multi: false, allowSelfLoops: true });
  for (const state of model.states) {
    graph.addNode(state);
  }

  let hasPositiveEdge = false;
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      const symWeight =
        i === j
          ? 0.5 * model.matrix[i][i]
          : 0.5 * (model.matrix[i][j] + model.matrix[j][i]);

      if (symWeight > minWeight && symWeight > 0) {
        graph.addEdge(model.states[i], model.states[j], { weight: symWeight });
        hasPositiveEdge = true;
      }
    }
  }

  if (!hasPositiveEdge) {
    return Object.fromEntries(model.states.map((s, idx) => [s, idx]));
  }

  const rawAssignments = louvain(graph, {
    resolution,
    rng: createSeededRng(seed),
  });

  const remap = new Map<number, number>();
  const normalized: Record<string, number> = {};
  for (const state of model.states) {
    const rawId = rawAssignments[state] ?? 0;
    let mappedId = remap.get(rawId);
    if (mappedId === undefined) {
      mappedId = remap.size;
      remap.set(rawId, mappedId);
    }
    normalized[state] = mappedId;
  }

  return normalized;
}

export function computeTrajectoryResidence(
  rows: ReadonlyArray<TrajectoryRow>,
  visibleStates: ReadonlyArray<string>,
  communities: Readonly<Record<number | string, number>>
): SeriesResidenceMetrics[] {
  const visibleSet = new Set(visibleStates);
  const bySeries = new Map<string, TrajectoryRow[]>();

  for (const row of rows) {
    const list = bySeries.get(row.seriesId);
    if (list) {
      list.push(row);
    } else {
      bySeries.set(row.seriesId, [row]);
    }
  }

  const results: SeriesResidenceMetrics[] = [];

  for (const [seriesId, seriesRows] of bySeries.entries()) {
    const visibleSteps = [...seriesRows]
      .sort((a, b) => a.step - b.step)
      .filter((r) => visibleSet.has(r.state));

    const total = visibleSteps.length;
    if (total === 0) {
      results.push({
        seriesId,
        visibleStepCount: 0,
        communityResidence: {},
        terminalBasin: null,
      });
      continue;
    }

    const counts: Record<number, number> = {};
    for (const stepRow of visibleSteps) {
      const commId = communities[stepRow.state] ?? 0;
      counts[commId] = (counts[commId] ?? 0) + 1;
    }

    const communityResidence: Record<number, number> = {};
    for (const [commKey, count] of Object.entries(counts)) {
      communityResidence[Number(commKey)] = count / total;
    }

    const tailCount = Math.max(1, Math.ceil(total * 0.2));
    const tailSteps = visibleSteps.slice(total - tailCount);
    const tailCounts = new Map<number, number>();
    for (const stepRow of tailSteps) {
      const commId = communities[stepRow.state] ?? 0;
      tailCounts.set(commId, (tailCounts.get(commId) ?? 0) + 1);
    }

    let terminalBasin: number | null = null;
    let bestTailFreq = -1;
    for (const [commId, freq] of tailCounts.entries()) {
      if (freq > bestTailFreq) {
        bestTailFreq = freq;
        terminalBasin = commId;
      }
    }

    results.push({
      seriesId,
      visibleStepCount: total,
      communityResidence,
      terminalBasin,
    });
  }

  return results;
}
