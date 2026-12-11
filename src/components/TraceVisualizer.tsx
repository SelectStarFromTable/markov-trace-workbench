import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import CytoscapeComponent from 'react-cytoscapejs';
import type cytoscape from 'cytoscape';
import Papa from 'papaparse';
import {
  AlertTriangle,
  Eye,
  EyeOff,
  FileSpreadsheet,
  GitBranch,
  Layers,
  RotateCcw,
  Sliders,
  Upload,
} from 'lucide-react';
import {
  AbsorbingHiddenClassError,
  buildEmpiricalMarkovModel,
  buildMarkovModelFromEdges,
  computeSchurTrace,
  computeTrajectoryResidence,
  detectMarkovCommunities,
  discretizeNumericSeries,
  type EdgeProbabilityRow,
  type MarkovModel,
  type TrajectoryRow,
} from '../math/traceLogic';
import { MARKOV_PRESETS } from '../data/presets';

const COMMUNITY_PALETTE = [
  { border: '#38bdf8', fill: 'rgba(56, 189, 248, 0.12)', node: '#0284c7', badge: 'bg-sky-500/20 text-sky-300 border-sky-500/40' },
  { border: '#34d399', fill: 'rgba(52, 211, 153, 0.12)', node: '#059669', badge: 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40' },
  { border: '#f59e0b', fill: 'rgba(245, 158, 11, 0.12)', node: '#d97706', badge: 'bg-amber-500/20 text-amber-300 border-amber-500/40' },
  { border: '#a78bfa', fill: 'rgba(167, 139, 250, 0.12)', node: '#7c3aed', badge: 'bg-violet-500/20 text-violet-300 border-violet-500/40' },
  { border: '#fb7185', fill: 'rgba(251, 113, 133, 0.12)', node: '#e11d48', badge: 'bg-rose-500/20 text-rose-300 border-rose-500/40' },
  { border: '#2dd4bf', fill: 'rgba(45, 212, 191, 0.12)', node: '#0d9488', badge: 'bg-teal-500/20 text-teal-300 border-teal-500/40' },
];

function getPalette(communityId: number) {
  return COMMUNITY_PALETTE[Math.abs(communityId) % COMMUNITY_PALETTE.length];
}

export const TraceVisualizer: React.FC = () => {
  const initialPreset = MARKOV_PRESETS[0];

  const [activeSourceName, setActiveSourceName] = useState<string>(initialPreset.name);
  const [rawTrajectories, setRawTrajectories] = useState<TrajectoryRow[] | null>(null);
  const [numericSeriesRaw, setNumericSeriesRaw] = useState<Array<{
    step: number;
    seriesId: string;
    value: number;
  }> | null>(null);
  const [binCount, setBinCount] = useState<number>(5);
  const [baseModel, setBaseModel] = useState<MarkovModel>(() =>
    buildMarkovModelFromEdges(initialPreset.edges ?? [])
  );

  const [visibleStates, setVisibleStates] = useState<string[]>(() => {
    const m = buildMarkovModelFromEdges(initialPreset.edges ?? []);
    const hiddenSet = new Set(initialPreset.defaultHiddenStates);
    return m.states.filter((s) => !hiddenSet.has(s));
  });

  const [edgeCutoff, setEdgeCutoff] = useState<number>(0.03);
  const [resolution, setResolution] = useState<number>(1.0);
  const [stateFilter, setStateFilter] = useState<string>('');
  const [activeTab, setActiveTab] = useState<'residence' | 'matrix'>('residence');
  const [guardrailWarning, setGuardrailWarning] = useState<string | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const cyRef = useRef<cytoscape.Core | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadPreset = useCallback((presetId: string) => {
    const preset = MARKOV_PRESETS.find((p) => p.id === presetId);
    if (!preset) return;

    setUploadError(null);
    setGuardrailWarning(null);
    setNumericSeriesRaw(null);
    setActiveSourceName(preset.name);

    let model: MarkovModel;
    if (preset.format === 'trajectories' && preset.trajectories) {
      setRawTrajectories(preset.trajectories);
      model = buildEmpiricalMarkovModel(preset.trajectories);
    } else {
      setRawTrajectories(null);
      model = buildMarkovModelFromEdges(preset.edges ?? []);
    }

    const hiddenSet = new Set(preset.defaultHiddenStates);
    const initialVisible = model.states.filter((s) => !hiddenSet.has(s));

    setBaseModel(model);
    setVisibleStates(initialVisible.length > 0 ? initialVisible : model.states);
  }, []);

  useEffect(() => {
    if (!numericSeriesRaw) return;
    const discretized = discretizeNumericSeries(numericSeriesRaw, binCount);
    const model = buildEmpiricalMarkovModel(discretized);
    setRawTrajectories(discretized);
    setBaseModel(model);
    setVisibleStates(model.states);
    setGuardrailWarning(null);
  }, [numericSeriesRaw, binCount]);

  const handleCsvUpload = (file: File) => {
    setUploadError(null);
    setGuardrailWarning(null);

    Papa.parse<Record<string, string>>(file, {
      header: true,
      skipEmptyLines: true,
      complete: (results) => {
        try {
          const rows = results.data;
          if (!rows || rows.length === 0) {
            throw new Error('CSV file contains no data rows.');
          }

          const headers = Object.keys(rows[0]).map((h) => h.trim().toLowerCase());

          if (headers.includes('from_state') && headers.includes('to_state')) {
            const edges: EdgeProbabilityRow[] = rows.map((r, idx) => {
              const fromState = (r.from_state ?? r.FROM_STATE ?? '').trim();
              const toState = (r.to_state ?? r.TO_STATE ?? '').trim();
              const probRaw = Number(r.probability ?? r.PROBABILITY ?? 1);
              if (!fromState || !toState || !Number.isFinite(probRaw)) {
                throw new Error(`Invalid edge row at line ${idx + 2}.`);
              }
              return { fromState, toState, probability: probRaw };
            });

            const model = buildMarkovModelFromEdges(edges);
            setNumericSeriesRaw(null);
            setRawTrajectories(null);
            setBaseModel(model);
            setVisibleStates(model.states);
            setActiveSourceName(file.name);
            return;
          }

          if (headers.includes('state') || headers.includes('value')) {
            const hasNumericValue =
              headers.includes('value') &&
              rows.every((r) => Number.isFinite(Number(r.value ?? r.VALUE)));

            if (hasNumericValue) {
              const numericRows = rows.map((r, idx) => ({
                step: Number(r.step ?? r.STEP ?? idx),
                seriesId: (r.series_id ?? r.SERIES_ID ?? 'default_run').trim(),
                value: Number(r.value ?? r.VALUE),
              }));
              setNumericSeriesRaw(numericRows);
              setActiveSourceName(file.name);
              return;
            }

            const trajRows: TrajectoryRow[] = rows.map((r, idx) => {
              const state = (r.state ?? r.STATE ?? '').trim();
              if (!state) {
                throw new Error(`Missing state label at line ${idx + 2}.`);
              }
              return {
                step: Number(r.step ?? r.STEP ?? idx),
                seriesId: (r.series_id ?? r.SERIES_ID ?? 'default_run').trim(),
                state,
              };
            });

            const model = buildEmpiricalMarkovModel(trajRows);
            setNumericSeriesRaw(null);
            setRawTrajectories(trajRows);
            setBaseModel(model);
            setVisibleStates(model.states);
            setActiveSourceName(file.name);
            return;
          }

          throw new Error(
            'Unrecognized CSV schema. Expected (step, series_id, state) or (from_state, to_state, probability).'
          );
        } catch (err) {
          setUploadError(err instanceof Error ? err.message : 'Failed to parse CSV.');
        }
      },
      error: (err) => {
        setUploadError(err.message);
      },
    });
  };

  const toggleStateVisibility = (targetState: string) => {
    const isCurrentlyVisible = visibleStates.includes(targetState);

    if (isCurrentlyVisible) {
      if (visibleStates.length <= 1) {
        setGuardrailWarning('Cannot hide: at least one state must remain visible in the headset.');
        return;
      }
      const candidateVisible = visibleStates.filter((s) => s !== targetState);
      try {
        computeSchurTrace(baseModel, candidateVisible);
        setVisibleStates(candidateVisible);
        setGuardrailWarning(null);
      } catch (err) {
        if (err instanceof AbsorbingHiddenClassError) {
          setGuardrailWarning(
            `Cannot hide "${targetState}": creates an absorbing hidden trap with [${err.hiddenStates.join(', ')}].`
          );
        } else {
          setGuardrailWarning('Cannot hide state due to numerical singularity.');
        }
      }
    } else {
      const nextSet = new Set([...visibleStates, targetState]);
      const ordered = baseModel.states.filter((s) => nextSet.has(s));
      setVisibleStates(ordered);
      setGuardrailWarning(null);
    }
  };

  const showAllStates = () => {
    setVisibleStates([...baseModel.states]);
    setGuardrailWarning(null);
  };

  const projectedModel = useMemo(() => {
    try {
      return computeSchurTrace(baseModel, visibleStates);
    } catch {
      return computeSchurTrace(baseModel, baseModel.states);
    }
  }, [baseModel, visibleStates]);

  const communities = useMemo(
    () =>
      detectMarkovCommunities(projectedModel, {
        resolution,
        minEdgeWeight: edgeCutoff,
        seed: 42,
      }),
    [projectedModel, resolution, edgeCutoff]
  );

  const uniqueCommunityIds = useMemo(() => {
    const ids = new Set<number>(Object.values(communities));
    return Array.from(ids).sort((a, b) => a - b);
  }, [communities]);

  const residenceMetrics = useMemo(() => {
    if (!rawTrajectories) return null;
    return computeTrajectoryResidence(rawTrajectories, projectedModel.states, communities);
  }, [rawTrajectories, projectedModel.states, communities]);

  const maxRowStochasticError = useMemo(() => {
    let maxErr = 0;
    for (const row of projectedModel.matrix) {
      const sum = row.reduce((a, b) => a + b, 0);
      maxErr = Math.max(maxErr, Math.abs(sum - 1));
    }
    return maxErr;
  }, [projectedModel]);

  const cyElements = useMemo(() => {
    const elements: cytoscape.ElementDefinition[] = [];

    for (const commId of uniqueCommunityIds) {
      const palette = getPalette(commId);
      elements.push({
        data: {
          id: `comm_${commId}`,
          label: `Community ${commId + 1}`,
          borderColor: palette.border,
          fillColor: palette.fill,
        },
      });
    }

    const totalVisits = Object.values(projectedModel.visitCounts).reduce((a, b) => a + b, 0);

    projectedModel.states.forEach((state, idx) => {
      const commId = communities[state] ?? 0;
      const palette = getPalette(commId);
      const visits = projectedModel.visitCounts[state] ?? 0;
      const selfLoop = projectedModel.matrix[idx][idx];
      const weightRatio = totalVisits > 0 ? visits / totalVisits : selfLoop;
      const size = Math.round(36 + Math.min(28, weightRatio * 70));

      elements.push({
        data: {
          id: state,
          label: state,
          parent: `comm_${commId}`,
          nodeColor: palette.node,
          size,
        },
      });
    });

    const n = projectedModel.states.length;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        const prob = projectedModel.matrix[i][j];
        if (prob >= edgeCutoff) {
          const source = projectedModel.states[i];
          const target = projectedModel.states[j];
          elements.push({
            data: {
              id: `${source}__${target}`,
              source,
              target,
              probability: prob,
              label: prob.toFixed(2),
              width: Math.max(1.2, prob * 7.5),
            },
          });
        }
      }
    }

    return elements;
  }, [projectedModel, communities, uniqueCommunityIds, edgeCutoff]);

  const cyStylesheet = useMemo<cytoscape.StylesheetJson>(
    () => [
      {
        selector: '$node > node',
        style: {
          'background-color': 'data(fillColor)',
          'border-color': 'data(borderColor)',
          'border-width': 1.5,
          'border-style': 'dashed',
          label: 'data(label)',
          color: '#cbd5e1',
          'font-size': '11px',
          'font-weight': 600,
          'text-valign': 'top',
          'text-halign': 'center',
          'text-margin-y': -6,
          padding: '22px',
          shape: 'round-rectangle',
        },
      },
      {
        selector: 'node[!parent]',
        style: {
          'background-color': 'data(nodeColor)',
        },
      },
      {
        selector: 'node[parent]',
        style: {
          'background-color': 'data(nodeColor)',
          'border-color': '#f8fafc',
          'border-width': 1.5,
          width: 'data(size)',
          height: 'data(size)',
          label: 'data(label)',
          color: '#f8fafc',
          'font-size': '11px',
          'font-weight': 600,
          'text-valign': 'bottom',
          'text-halign': 'center',
          'text-margin-y': 5,
          'text-background-color': '#0f172a',
          'text-background-opacity': 0.85,
          'text-background-padding': '2px',
        },
      },
      {
        selector: 'edge',
        style: {
          width: 'data(width)',
          'line-color': '#64748b',
          'target-arrow-color': '#94a3b8',
          'target-arrow-shape': 'triangle',
          'curve-style': 'bezier',
          label: 'data(label)',
          color: '#94a3b8',
          'font-size': '9px',
          'text-background-color': '#0f172a',
          'text-background-opacity': 0.85,
          'text-background-padding': '1px',
        },
      },
      {
        selector: 'edge[source = target]',
        style: {
          'curve-style': 'loop',
          'loop-direction': '-45deg',
          'loop-sweep': '55deg',
        },
      },
    ],
    []
  );

  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;
    const layout = cy.layout({
      name: 'cose',
      animate: true,
      animationDuration: 350,
      nodeRepulsion: () => 9500,
      idealEdgeLength: () => 95,
      nestingFactor: 1.4,
      padding: 28,
    } as cytoscape.LayoutOptions);
    layout.run();
  }, [cyElements]);

  const filteredStates = baseModel.states.filter((s) =>
    s.toLowerCase().includes(stateFilter.toLowerCase())
  );

  return (
    <div className="flex h-screen w-full flex-col bg-slate-950 text-slate-100 font-sans overflow-hidden">
      <header className="flex items-center justify-between border-b border-slate-800 bg-slate-900/90 px-4 py-2.5">
        <div className="flex items-center gap-3">
          <GitBranch className="h-5 w-5 text-sky-400"/>
          <div>
            <h1 className="text-sm font-semibold tracking-tight text-slate-100">
              Recursive Trace Logic — Markov Community Workbench
            </h1>
            <p className="text-xs text-slate-400">
              Active Dataset: <span className="text-slate-200 font-medium">{activeSourceName}</span>{' '}
              • Visible Headset: {projectedModel.states.length}/{baseModel.states.length} states
            </p>
          </div>
        </div>

        <div className="flex items-center gap-4 text-xs">
          <div className="rounded border border-slate-700 bg-slate-800/80 px-2.5 py-1 font-mono text-slate-300">
            Row Sum Drift: <span className="text-emerald-400">{maxRowStochasticError.toExponential(1)}</span>
          </div>
          <div className="rounded border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-slate-300">
            Detected Communities:{' '}
            <span className="font-semibold text-sky-400">{uniqueCommunityIds.length}</span>
          </div>
        </div>
      </header>

      <div className="flex flex-1 overflow-hidden">
        <aside className="flex w-72 flex-col border-r border-slate-800 bg-slate-900/60 overflow-y-auto">
          <section className="border-b border-slate-800 p-3.5 space-y-2.5">
            <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <FileSpreadsheet className="h-3.5 w-3.5"/>
              Data Source
            </div>

            <select
              value={MARKOV_PRESETS.find((p) => p.name === activeSourceName)?.id ?? ''}
              onChange={(e) => loadPreset(e.target.value)}
              className="w-full rounded border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs text-slate-100 focus:border-sky-500 focus:outline-none"
            >
              <option value="" disabled>
                Custom Uploaded CSV
              </option>
              {MARKOV_PRESETS.map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {preset.name}
                </option>
              ))}
            </select>

            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) handleCsvUpload(f);
              }}
            />

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="flex w-full items-center justify-center gap-1.5 rounded border border-dashed border-slate-600 bg-slate-800/50 px-3 py-1.5 text-xs text-slate-300 hover:border-sky-400 hover:text-sky-300 transition"
            >
              <Upload className="h-3.5 w-3.5"/>
              Upload Trajectory or Edge CSV
            </button>

            {numericSeriesRaw && (
              <div className="pt-1">
                <div className="flex justify-between text-xs text-slate-400">
                  <span>Numeric Discretization Bins</span>
                  <span className="font-mono text-slate-200">{binCount}</span>
                </div>
                <input
                  type="range"
                  min={3}
                  max={10}
                  value={binCount}
                  onChange={(e) => setBinCount(Number(e.target.value))}
                  className="mt-1 w-full accent-sky-400"
                />
              </div>
            )}

            {uploadError && (
              <div className="rounded border border-rose-500/40 bg-rose-950/50 p-2 text-xs text-rose-300">
                {uploadError}
              </div>
            )}
          </section>

          <section className="flex-1 border-b border-slate-800 p-3.5 flex flex-col min-h-0">
            <div className="flex items-center justify-between mb-2">
              <span className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Layers className="h-3.5 w-3.5"/>
                Observer Headset (V)
              </span>
              <button
                type="button"
                onClick={showAllStates}
                className="flex items-center gap-1 text-[11px] text-sky-400 hover:text-sky-300"
              >
                <RotateCcw className="h-3 w-3"/>
                Show All
              </button>
            </div>

            <input
              type="text"
              placeholder="Filter states..."
              value={stateFilter}
              onChange={(e) => setStateFilter(e.target.value)}
              className="mb-2 w-full rounded border border-slate-700 bg-slate-800/80 px-2 py-1 text-xs text-slate-200 placeholder-slate-500 focus:border-sky-500 focus:outline-none"
            />

            {guardrailWarning && (
              <div className="mb-2 flex items-start gap-1.5 rounded border border-amber-500/40 bg-amber-950/50 p-2 text-[11px] text-amber-300">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 mt-0.5"/>
                <span>{guardrailWarning}</span>
              </div>
            )}

            <div className="flex-1 overflow-y-auto space-y-1 pr-1">
              {filteredStates.map((state) => {
                const isVisible = visibleStates.includes(state);
                const commId = communities[state];
                const palette = commId !== undefined ? getPalette(commId) : null;

                return (
                  <button
                    key={state}
                    type="button"
                    onClick={() => toggleStateVisibility(state)}
                    className={`flex w-full items-center justify-between rounded px-2 py-1.5 text-left text-xs transition ${
                      isVisible
                        ? 'bg-slate-800/90 text-slate-100 hover:bg-slate-800'
                        : 'bg-slate-900/40 text-slate-500 hover:bg-slate-800/40'
                    }`}
                  >
                    <span className="flex items-center gap-2 truncate">
                      {isVisible ? (
                        <Eye className="h-3.5 w-3.5 text-sky-400 shrink-0"/>
                      ) : (
                        <EyeOff className="h-3.5 w-3.5 text-slate-600 shrink-0"/>
                      )}
                      <span className="truncate font-mono">{state}</span>
                    </span>

                    {isVisible && palette ? (
                      <span className={`rounded border px-1.5 py-0.2 text-[10px] ${palette.badge}`}>
                        C{commId + 1}
                      </span>
                    ) : (
                      <span className="text-[10px] uppercase tracking-wider text-slate-600">
                        Hidden
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </section>

          <section className="p-3.5 space-y-3">
            <div className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Sliders className="h-3.5 w-3.5"/>
              Projection Controls
            </div>

            <div>
              <div className="flex justify-between text-xs text-slate-400">
                <span>Edge Cutoff</span>
                <span className="font-mono text-slate-200">{edgeCutoff.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.01}
                max={0.4}
                step={0.01}
                value={edgeCutoff}
                onChange={(e) => setEdgeCutoff(Number(e.target.value))}
                className="mt-1 w-full accent-sky-400"
              />
            </div>

            <div>
              <div className="flex justify-between text-xs text-slate-400">
                <span>Louvain Resolution (γ)</span>
                <span className="font-mono text-slate-200">{resolution.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.4}
                max={2.2}
                step={0.05}
                value={resolution}
                onChange={(e) => setResolution(Number(e.target.value))}
                className="mt-1 w-full accent-sky-400"
              />
            </div>
          </section>
        </aside>

        <main className="relative flex-1 bg-slate-950">
          <CytoscapeComponent
            elements={cyElements}
            stylesheet={cyStylesheet}
            style={{ width: '100%', height: '100%' }}
            cy={(cy) => {
              cyRef.current = cy;
            }}
          />

          <div className="pointer-events-none absolute bottom-3 left-3 rounded border border-slate-800 bg-slate-900/90 px-3 py-2 text-[11px] text-slate-300 backdrop-blur">
            <div className="font-semibold text-slate-200 mb-1">Schur Projection P_V</div>
            <div className="font-mono text-[10px] text-slate-400">
              P_V = P_VV + P_VH(I - P_HH)⁻¹P_HV
            </div>
          </div>
        </main>

        <aside className="flex w-80 flex-col border-l border-slate-800 bg-slate-900/60">
          <div className="flex border-b border-slate-800 text-xs font-medium">
            <button
              type="button"
              onClick={() => setActiveTab('residence')}
              className={`flex-1 py-2.5 text-center transition ${
                activeTab === 'residence'
                  ? 'border-b-2 border-sky-400 text-sky-300 bg-slate-800/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Trajectory Residence
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('matrix')}
              className={`flex-1 py-2.5 text-center transition ${
                activeTab === 'matrix'
                  ? 'border-b-2 border-sky-400 text-sky-300 bg-slate-800/40'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Projected Matrix (P_V)
            </button>
          </div>

          <div className="flex-1 overflow-y-auto p-3.5">
            {activeTab === 'residence' ? (
              residenceMetrics ? (
                <div className="space-y-4">
                  <p className="text-xs text-slate-400">
                    Share of visible steps each <code className="text-slate-300">series_id</code>{' '}
                    spends inside detected communities:
                  </p>
                  {residenceMetrics.map((series) => (
                    <div
                      key={series.seriesId}
                      className="rounded border border-slate-800 bg-slate-900 p-2.5 space-y-2"
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono font-semibold text-slate-200">
                          {series.seriesId}
                        </span>
                        {series.terminalBasin !== null && (
                          <span
                            className={`rounded border px-1.5 py-0.5 text-[10px] ${
                              getPalette(series.terminalBasin).badge
                            }`}
                          >
                            Terminal: C{series.terminalBasin + 1}
                          </span>
                        )}
                      </div>

                      <div className="flex h-3 w-full overflow-hidden rounded bg-slate-800">
                        {uniqueCommunityIds.map((commId) => {
                          const frac = series.communityResidence[commId] ?? 0;
                          if (frac <= 0) return null;
                          return (
                            <div
                              key={commId}
                              style={{
                                width: `${(frac * 100).toFixed(1)}%`,
                                backgroundColor: getPalette(commId).node,
                              }}
                              title={`Community ${commId + 1}: ${(frac * 100).toFixed(1)}%`}
                            />
                          );
                        })}
                      </div>

                      <div className="flex flex-wrap gap-2 text-[11px] text-slate-400">
                        {uniqueCommunityIds.map((commId) => {
                          const frac = series.communityResidence[commId] ?? 0;
                          return (
                            <span key={commId} className="font-mono">
                              C{commId + 1}: {(frac * 100).toFixed(0)}%
                            </span>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="rounded border border-slate-800 bg-slate-900/70 p-3 text-xs text-slate-400 space-y-2">
                  <p className="font-medium text-slate-300">Edge-List Dataset Loaded</p>
                  <p>
                    This preset defines transition probabilities directly without time-series
                    trajectories. Switch to{' '}
                    <button
                      type="button"
                      onClick={() => loadPreset('bioelectric-runs')}
                      className="text-sky-400 underline hover:text-sky-300"
                    >
                      Healthy vs. Perturbed Bioelectric Runs
                    </button>{' '}
                    or upload a <code className="text-slate-300">step,series_id,state</code> CSV to
                    inspect trajectory residence distributions.
                  </p>
                </div>
              )
            ) : (
              <div className="space-y-3">
                <p className="text-xs text-slate-400">
                  Row-normalized Schur complement matrix <code className="text-slate-300">P_V</code>{' '}
                  ({projectedModel.states.length}×{projectedModel.states.length}):
                </p>
                <div className="overflow-x-auto rounded border border-slate-800">
                  <table className="w-full border-collapse text-[10px] font-mono">
                    <thead>
                      <tr className="bg-slate-800/80 text-slate-300">
                        <th className="border-b border-r border-slate-700 p-1.5 text-left">
                          From \ To
                        </th>
                        {projectedModel.states.map((s) => (
                          <th key={s} className="border-b border-slate-700 p-1.5 text-right">
                            {s}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {projectedModel.states.map((fromState, i) => (
                        <tr key={fromState} className="border-b border-slate-800/80">
                          <td className="border-r border-slate-800 bg-slate-900/90 p-1.5 font-semibold text-slate-200">
                            {fromState}
                          </td>
                          {projectedModel.matrix[i].map((val, j) => {
                            const alpha = Math.min(0.65, val * 0.85);
                            return (
                              <td
                                key={projectedModel.states[j]}
                                style={{
                                  backgroundColor:
                                    val > 0.005 ? `rgba(56, 189, 248, ${alpha})` : 'transparent',
                                }}
                                className="p-1.5 text-right text-slate-100"
                              >
                                {val.toFixed(2)}
                              </td>
                            );
                          })}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
};
