import type { EdgeProbabilityRow, TrajectoryRow } from '../math/traceLogic';

export type PresetFormat = 'edges' | 'trajectories';

export interface MarkovPreset {
  id: string;
  name: string;
  subtitle: string;
  description: string;
  format: PresetFormat;
  defaultHiddenStates: string[];
  edges?: EdgeProbabilityRow[];
  trajectories?: TrajectoryRow[];
}

function seededRandom(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildPlantedThreeCommunityEdges(): EdgeProbabilityRow[] {
  const clusters: string[][] = [
    ['A1', 'A2', 'A3'],
    ['B1', 'B2', 'B3'],
    ['C1', 'C2', 'C3'],
  ];

  const edges: EdgeProbabilityRow[] = [];

  for (let c = 0; c < clusters.length; c++) {
    const group = clusters[c];
    const nextGroup = clusters[(c + 1) % clusters.length];
    const prevGroup = clusters[(c + clusters.length - 1) % clusters.length];

    for (let i = 0; i < group.length; i++) {
      const from = group[i];
      edges.push({ fromState: from, toState: group[i], probability: 0.44 });
      edges.push({ fromState: from, toState: group[(i + 1) % 3], probability: 0.28 });
      edges.push({ fromState: from, toState: group[(i + 2) % 3], probability: 0.22 });

      if (i === 2) {
        edges.push({ fromState: from, toState: nextGroup[0], probability: 0.04 });
        edges.push({ fromState: from, toState: prevGroup[0], probability: 0.02 });
      } else {
        edges.push({ fromState: from, toState: group[2], probability: 0.06 });
      }
    }
  }

  return edges;
}

function buildBioelectricTrajectories(): TrajectoryRow[] {
  const rng = seededRandom(202612);
  const rows: TrajectoryRow[] = [];

  for (let run = 1; run <= 2; run++) {
    const seriesId = `healthy_morpho_${run}`;
    let current = 'Transient_Flux';
    for (let step = 0; step < 60; step++) {
      rows.push({ step, seriesId, state: current });
      const r = rng();
      if (current === 'Transient_Flux') {
        current = r < 0.65 ? 'Mid_Resting' : 'Transient_Flux';
      } else if (current === 'Mid_Resting') {
        current = r < 0.55 ? 'Polarized_Grad' : r < 0.85 ? 'Mid_Resting' : 'Transient_Flux';
      } else if (current === 'Polarized_Grad') {
        current = r < 0.6 ? 'Hyperpol_Core' : r < 0.92 ? 'Polarized_Grad' : 'Mid_Resting';
      } else {
        current = r < 0.78 ? 'Hyperpol_Core' : 'Polarized_Grad';
      }
    }
  }

  for (let run = 1; run <= 2; run++) {
    const seriesId = `perturbed_tumor_${run}`;
    let current = 'Mid_Resting';
    for (let step = 0; step < 60; step++) {
      rows.push({ step, seriesId, state: current });
      const r = rng();
      if (current === 'Mid_Resting') {
        current = r < 0.6 ? 'Transient_Flux' : 'Mid_Resting';
      } else if (current === 'Transient_Flux') {
        current = r < 0.7 ? 'Depol_Drift' : r < 0.9 ? 'Transient_Flux' : 'Mid_Resting';
      } else if (current === 'Depol_Drift') {
        current = r < 0.65 ? 'Depol_Lock' : r < 0.88 ? 'Erratic_Spike' : 'Depol_Drift';
      } else if (current === 'Depol_Lock') {
        current = r < 0.72 ? 'Depol_Lock' : r < 0.95 ? 'Erratic_Spike' : 'Depol_Drift';
      } else {
        current = r < 0.65 ? 'Depol_Lock' : 'Depol_Drift';
      }
    }
  }

  return rows;
}

function buildHierarchicalPolicyEdges(): EdgeProbabilityRow[] {
  return [
    { fromState: 'W_Sensory_1', toState: 'W_Sensory_1', probability: 0.45 },
    { fromState: 'W_Sensory_1', toState: 'W_Sensory_2', probability: 0.35 },
    { fromState: 'W_Sensory_1', toState: 'W_Sensory_3', probability: 0.12 },
    { fromState: 'W_Sensory_1', toState: 'Pol_Explore', probability: 0.08 },

    { fromState: 'W_Sensory_2', toState: 'W_Sensory_1', probability: 0.30 },
    { fromState: 'W_Sensory_2', toState: 'W_Sensory_2', probability: 0.42 },
    { fromState: 'W_Sensory_2', toState: 'W_Sensory_3', probability: 0.20 },
    { fromState: 'W_Sensory_2', toState: 'Pol_Explore', probability: 0.08 },

    { fromState: 'W_Sensory_3', toState: 'W_Sensory_2', probability: 0.32 },
    { fromState: 'W_Sensory_3', toState: 'W_Sensory_3', probability: 0.48 },
    { fromState: 'W_Sensory_3', toState: 'W_Motor_1', probability: 0.10 },
    { fromState: 'W_Sensory_3', toState: 'Pol_Regulate', probability: 0.10 },

    { fromState: 'W_Motor_1', toState: 'W_Motor_1', probability: 0.46 },
    { fromState: 'W_Motor_1', toState: 'W_Motor_2', probability: 0.34 },
    { fromState: 'W_Motor_1', toState: 'W_Motor_3', probability: 0.12 },
    { fromState: 'W_Motor_1', toState: 'Pol_Exploit', probability: 0.08 },

    { fromState: 'W_Motor_2', toState: 'W_Motor_1', probability: 0.28 },
    { fromState: 'W_Motor_2', toState: 'W_Motor_2', probability: 0.44 },
    { fromState: 'W_Motor_2', toState: 'W_Motor_3', probability: 0.20 },
    { fromState: 'W_Motor_2', toState: 'Pol_Exploit', probability: 0.08 },

    { fromState: 'W_Motor_3', toState: 'W_Motor_2', probability: 0.30 },
    { fromState: 'W_Motor_3', toState: 'W_Motor_3', probability: 0.50 },
    { fromState: 'W_Motor_3', toState: 'W_Sensory_1', probability: 0.10 },
    { fromState: 'W_Motor_3', toState: 'Pol_Regulate', probability: 0.10 },

    { fromState: 'Pol_Explore', toState: 'Pol_Explore', probability: 0.40 },
    { fromState: 'Pol_Explore', toState: 'Pol_Regulate', probability: 0.25 },
    { fromState: 'Pol_Explore', toState: 'W_Sensory_1', probability: 0.20 },
    { fromState: 'Pol_Explore', toState: 'W_Sensory_2', probability: 0.15 },

    { fromState: 'Pol_Exploit', toState: 'Pol_Exploit', probability: 0.45 },
    { fromState: 'Pol_Exploit', toState: 'Pol_Regulate', probability: 0.20 },
    { fromState: 'Pol_Exploit', toState: 'W_Motor_1', probability: 0.20 },
    { fromState: 'Pol_Exploit', toState: 'W_Motor_2', probability: 0.15 },

    { fromState: 'Pol_Regulate', toState: 'Pol_Regulate', probability: 0.42 },
    { fromState: 'Pol_Regulate', toState: 'Pol_Explore', probability: 0.24 },
    { fromState: 'Pol_Regulate', toState: 'Pol_Exploit', probability: 0.24 },
    { fromState: 'Pol_Regulate', toState: 'W_Sensory_3', probability: 0.05 },
    { fromState: 'Pol_Regulate', toState: 'W_Motor_3', probability: 0.05 },
  ];
}

export const MARKOV_PRESETS: MarkovPreset[] = [
  {
    id: 'planted-3-comm',
    name: 'Planted 3-Community Chain',
    subtitle: '9 states • 3 dense basins + bridge nodes',
    description:
      'Three tightly coupled Markov neighborhoods (A, B, C) linked via weak gateway states (A3, B3, C3). Hide bridge nodes to observe effective long-range coupling induced by the Schur complement.',
    format: 'edges',
    defaultHiddenStates: ['A3', 'B3'],
    edges: buildPlantedThreeCommunityEdges(),
  },
  {
    id: 'bioelectric-runs',
    name: 'Healthy vs. Perturbed Bioelectric Runs',
    subtitle: '7 voltage states • 4 time-series runs',
    description:
      'Simulated cellular resting-potential trajectories comparing normal hyperpolarized morphogenesis against gap-junction disrupted runs drifting into a depolarized lock.',
    format: 'trajectories',
    defaultHiddenStates: ['Transient_Flux'],
    trajectories: buildBioelectricTrajectories(),
  },
  {
    id: 'hierarchical-policy',
    name: '2-Tier Hierarchical Policy Graph',
    subtitle: '9 states • Observation windows + Meta-policies',
    description:
      'Models Hoffman’s recursive policy hierarchy: sensory and motor observation windows governed by higher-order policy states. Hide the meta-policy tier to inspect the induced lower-level dynamics.',
    format: 'edges',
    defaultHiddenStates: ['Pol_Explore', 'Pol_Exploit', 'Pol_Regulate'],
    edges: buildHierarchicalPolicyEdges(),
  },
];
