import { describe, expect, it } from 'vitest';
import {
  AbsorbingHiddenClassError,
  buildEmpiricalMarkovModel,
  buildMarkovModelFromEdges,
  computeSchurTrace,
  computeTrajectoryResidence,
  detectMarkovCommunities,
  discretizeNumericSeries,
  type EdgeProbabilityRow,
  type TrajectoryRow,
} from './traceLogic';

const EPSILON = 1e-9;

function expectRowStochastic(matrix: number[][], tolerance = EPSILON): void {
  for (let i = 0; i < matrix.length; i++) {
    let rowSum = 0;
    for (let j = 0; j < matrix[i].length; j++) {
      const val = matrix[i][j];
      expect(val).toBeGreaterThanOrEqual(0);
      expect(val).toBeLessThanOrEqual(1 + tolerance);
      rowSum += val;
    }
    expect(Math.abs(rowSum - 1)).toBeLessThan(tolerance);
  }
}

function expectMatricesClose(a: number[][], b: number[][], tolerance = EPSILON): void {
  expect(a.length).toBe(b.length);
  for (let i = 0; i < a.length; i++) {
    expect(a[i].length).toBe(b[i].length);
    for (let j = 0; j < a[i].length; j++) {
      expect(Math.abs(a[i][j] - b[i][j])).toBeLessThan(tolerance);
    }
  }
}

describe('traceLogic mathematical invariants', () => {
  const sixStateEdges: EdgeProbabilityRow[] = [
    { fromState: 'S0', toState: 'S0', probability: 0.45 },
    { fromState: 'S0', toState: 'S1', probability: 0.35 },
    { fromState: 'S0', toState: 'S2', probability: 0.15 },
    { fromState: 'S0', toState: 'S3', probability: 0.05 },

    { fromState: 'S1', toState: 'S0', probability: 0.30 },
    { fromState: 'S1', toState: 'S1', probability: 0.40 },
    { fromState: 'S1', toState: 'S2', probability: 0.25 },
    { fromState: 'S1', toState: 'S4', probability: 0.05 },

    { fromState: 'S2', toState: 'S0', probability: 0.20 },
    { fromState: 'S2', toState: 'S1', probability: 0.30 },
    { fromState: 'S2', toState: 'S2', probability: 0.45 },
    { fromState: 'S2', toState: 'S5', probability: 0.05 },

    { fromState: 'S3', toState: 'S3', probability: 0.50 },
    { fromState: 'S3', toState: 'S4', probability: 0.30 },
    { fromState: 'S3', toState: 'S5', probability: 0.15 },
    { fromState: 'S3', toState: 'S0', probability: 0.05 },

    { fromState: 'S4', toState: 'S3', probability: 0.25 },
    { fromState: 'S4', toState: 'S4', probability: 0.45 },
    { fromState: 'S4', toState: 'S5', probability: 0.25 },
    { fromState: 'S4', toState: 'S1', probability: 0.05 },

    { fromState: 'S5', toState: 'S3', probability: 0.15 },
    { fromState: 'S5', toState: 'S4', probability: 0.35 },
    { fromState: 'S5', toState: 'S5', probability: 0.45 },
    { fromState: 'S5', toState: 'S2', probability: 0.05 },
  ];

  it('maintains strict row-stochasticity across arbitrary visible subsets', () => {
    const baseModel = buildMarkovModelFromEdges(sixStateEdges);
    expectRowStochastic(baseModel.matrix);

    const subsets = [
      ['S0', 'S1', 'S2', 'S3', 'S4', 'S5'],
      ['S0', 'S2', 'S3', 'S5'],
      ['S0', 'S3'],
      ['S1', 'S4', 'S5'],
      ['S2'],
    ];

    for (const visible of subsets) {
      const traced = computeSchurTrace(baseModel, visible);
      expect(traced.states).toEqual(visible);
      expectRowStochastic(traced.matrix);
    }
  });

  it('satisfies sequential Schur complement trace invariance', () => {
    const baseModel = buildMarkovModelFromEdges(sixStateEdges);
    const step1 = computeSchurTrace(baseModel, ['S0', 'S1', 'S3', 'S4', 'S5']);
    const step2Sequential = computeSchurTrace(step1, ['S0', 'S1', 'S3']);
    const direct = computeSchurTrace(baseModel, ['S0', 'S1', 'S3']);

    expect(step2Sequential.states).toEqual(direct.states);
    expectMatricesClose(step2Sequential.matrix, direct.matrix, 1e-11);
  });

  it('computes exact analytical Schur complement values on a 3-state chain', () => {
    const model = buildMarkovModelFromEdges([
      { fromState: 'A', toState: 'A', probability: 0.5 },
      { fromState: 'A', toState: 'H', probability: 0.5 },
      { fromState: 'B', toState: 'A', probability: 0.2 },
      { fromState: 'B', toState: 'B', probability: 0.4 },
      { fromState: 'B', toState: 'H', probability: 0.4 },
      { fromState: 'H', toState: 'A', probability: 0.25 },
      { fromState: 'H', toState: 'B', probability: 0.25 },
      { fromState: 'H', toState: 'H', probability: 0.5 },
    ]);

    const projected = computeSchurTrace(model, ['A', 'B']);
    expectMatricesClose(projected.matrix, [
      [0.75, 0.25],
      [0.4, 0.6],
    ]);
  });

  it('throws AbsorbingHiddenClassError when hidden states form an absorbing trap', () => {
    const trapModel = buildMarkovModelFromEdges([
      { fromState: 'Visible', toState: 'Visible', probability: 0.7 },
      { fromState: 'Visible', toState: 'TrapA', probability: 0.3 },
      { fromState: 'TrapA', toState: 'TrapB', probability: 1.0 },
      { fromState: 'TrapB', toState: 'TrapA', probability: 1.0 },
    ]);

    expect(() => computeSchurTrace(trapModel, ['Visible'])).toThrowError(
      AbsorbingHiddenClassError
    );
  });

  it('builds empirical transition matrices without bridging across separate seriesId runs', () => {
    const rows: TrajectoryRow[] = [
      { step: 0, seriesId: 'run_1', state: 'A' },
      { step: 1, seriesId: 'run_1', state: 'B' },
      { step: 2, seriesId: 'run_1', state: 'A' },
      { step: 0, seriesId: 'run_2', state: 'C' },
      { step: 1, seriesId: 'run_2', state: 'C' },
    ];

    const empirical = buildEmpiricalMarkovModel(rows);
    expect(empirical.states).toEqual(['A', 'B', 'C']);
    expectRowStochastic(empirical.matrix);
    expectMatricesClose(empirical.matrix, [
      [0, 1, 0],
      [1, 0, 0],
      [0, 0, 1],
    ]);
  });

  it('detects planted communities and computes trajectory residence metrics accurately', () => {
    const baseModel = buildMarkovModelFromEdges(sixStateEdges);
    const communities = detectMarkovCommunities(baseModel, { seed: 123 });

    expect(communities['S0']).toBe(communities['S1']);
    expect(communities['S1']).toBe(communities['S2']);
    expect(communities['S3']).toBe(communities['S4']);
    expect(communities['S4']).toBe(communities['S5']);
    expect(communities['S0']).not.toBe(communities['S3']);

    const trajectories: TrajectoryRow[] = [
      { step: 0, seriesId: 'healthy', state: 'S0' },
      { step: 1, seriesId: 'healthy', state: 'S1' },
      { step: 2, seriesId: 'healthy', state: 'S2' },
      { step: 3, seriesId: 'healthy', state: 'S0' },
      { step: 0, seriesId: 'perturbed', state: 'S0' },
      { step: 1, seriesId: 'perturbed', state: 'S3' },
      { step: 2, seriesId: 'perturbed', state: 'S4' },
      { step: 3, seriesId: 'perturbed', state: 'S5' },
    ];

    const visibleSubset = ['S0', 'S2', 'S3', 'S5'];
    const residence = computeTrajectoryResidence(trajectories, visibleSubset, communities);

    const healthyStats = residence.find((r) => r.seriesId === 'healthy')!;
    expect(healthyStats.visibleStepCount).toBe(3);
    expect(healthyStats.communityResidence[communities['S0']]).toBeCloseTo(1.0, 6);
    expect(healthyStats.terminalBasin).toBe(communities['S0']);

    const perturbedStats = residence.find((r) => r.seriesId === 'perturbed')!;
    expect(perturbedStats.visibleStepCount).toBe(3);
    expect(perturbedStats.communityResidence[communities['S0']]).toBeCloseTo(1 / 3, 6);
    expect(perturbedStats.communityResidence[communities['S3']]).toBeCloseTo(2 / 3, 6);
    expect(perturbedStats.terminalBasin).toBe(communities['S3']);
  });

  it('discretizes continuous numeric trajectories cleanly into state bands', () => {
    const discretized = discretizeNumericSeries(
      [
        { step: 0, seriesId: 'bio_1', value: -60 },
        { step: 1, seriesId: 'bio_1', value: -30 },
        { step: 2, seriesId: 'bio_1', value: 0 },
      ],
      3
    );

    expect(discretized.map((d) => d.state)).toEqual(['Band_0', 'Band_1', 'Band_2']);
  });
});
