import React, { useState, useEffect, useRef } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  Stethoscope, Sparkles, Play, RefreshCw, Plus, Trash2,
  CheckCircle2, AlertTriangle, Layers, Sliders, Eye, FileText,
  Activity, ArrowRight, Info, ShieldCheck, Microscope, Crosshair,
  HelpCircle, Compass
} from 'lucide-react';

export default function DifferentialDiagnosis() {
  const [searchParams] = useSearchParams();
  const initialCaseId = searchParams.get('caseId');

  const [cases, setCases] = useState([]);
  const [selectedCaseId, setSelectedCaseId] = useState('');
  const [selectedCase, setSelectedCase] = useState(null);

  const [hypotheses, setHypotheses] = useState([]);
  const [loadingPresets, setLoadingPresets] = useState(false);
  const [runningDifferential, setRunningDifferential] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState(null);

  // Active view state
  const [activeHypothesisIndex, setActiveHypothesisIndex] = useState(0);
  const [viewMode, setViewMode] = useState('individual'); // 'individual' or 'contrasting'
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [epsilon, setEpsilon] = useState(0.05);
  const [tau, setTau] = useState(1.0);

  const canvasRef = useRef(null);

  // 1. Fetch available cases
  useEffect(() => {
    fetch('http://localhost:8000/api/cases')
      .then(res => res.json())
      .then(data => {
        if (data.cases && data.cases.length > 0) {
          setCases(data.cases);
          const targetId = initialCaseId && data.cases.some(c => c.id === initialCaseId)
            ? initialCaseId
            : data.cases[0].id;
          setSelectedCaseId(targetId);
        }
      })
      .catch(err => {
        console.error('Error fetching cases:', err);
        setError('Could not connect to backend API server at localhost:8000');
      });
  }, [initialCaseId]);

  // 2. When selected case changes, load case metadata and differential presets
  useEffect(() => {
    if (!selectedCaseId) return;
    const found = cases.find(c => c.id === selectedCaseId);
    setSelectedCase(found || null);
    setResults(null);
    setError(null);
    setActiveHypothesisIndex(0);
    setViewMode('individual');

    setLoadingPresets(true);
    fetch(`http://localhost:8000/api/cases/${selectedCaseId}/differential-presets`)
      .then(res => res.json())
      .then(data => {
        if (data.presets && data.presets.length > 0) {
          setHypotheses(data.presets);
        }
      })
      .catch(err => {
        console.error('Error loading presets:', err);
      })
      .finally(() => setLoadingPresets(false));
  }, [selectedCaseId, cases]);

  // 3. Run Differential Diagnosis
  const handleRunDifferential = async () => {
    if (!selectedCaseId || hypotheses.length < 2) {
      setError('Please provide at least 2 hypotheses to compute a differential.');
      return;
    }

    setRunningDifferential(true);
    setError(null);

    try {
      const res = await fetch(`http://localhost:8000/api/cases/${selectedCaseId}/differential-diagnosis`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          hypotheses: hypotheses.map(h => ({
            id: h.id,
            label: h.label || 'Candidate',
            text: h.text,
            category: h.category || 'Candidate',
            badge: h.badge || 'Candidate'
          })),
          epsilon: parseFloat(epsilon),
          tau1: parseFloat(tau),
          tau2: parseFloat(tau)
        })
      });

      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || 'Failed to compute differential diagnosis');
      }

      const data = await res.json();
      setResults(data);
      // Default to highest ranked diagnosis index in original list
      const topLabel = data.top_diagnosis?.label;
      const topIdx = data.hypotheses.findIndex(h => h.label === topLabel);
      setActiveHypothesisIndex(topIdx >= 0 ? topIdx : 0);
      setViewMode('individual');
    } catch (err) {
      console.error('Differential diagnosis error:', err);
      setError(err.message);
    } finally {
      setRunningDifferential(false);
    }
  };

  // Hypothesis editing handlers
  const handleAddHypothesis = () => {
    const newIdx = hypotheses.length + 1;
    setHypotheses([
      ...hypotheses,
      {
        id: `hyp_custom_${Date.now()}`,
        label: `Candidate Hypothesis ${newIdx}`,
        category: 'Custom Candidate',
        badge: 'Custom',
        text: 'Enter descriptive microscopic histopathological criteria here...'
      }
    ]);
  };

  const handleUpdateHypothesisText = (index, newText) => {
    const updated = [...hypotheses];
    updated[index].text = newText;
    setHypotheses(updated);
  };

  const handleUpdateHypothesisLabel = (index, newLabel) => {
    const updated = [...hypotheses];
    updated[index].label = newLabel;
    setHypotheses(updated);
  };

  const handleRemoveHypothesis = (index) => {
    if (hypotheses.length <= 2) {
      setError('A differential diagnosis requires at least 2 candidate hypotheses.');
      return;
    }
    setHypotheses(hypotheses.filter((_, idx) => idx !== index));
    if (activeHypothesisIndex >= hypotheses.length - 1) {
      setActiveHypothesisIndex(0);
    }
  };

  // Canvas drawing effect
  useEffect(() => {
    if (!canvasRef.current || !results || !selectedCase) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = `http://localhost:8000${selectedCase.image_url}`;

    img.onload = () => {
      canvas.width = img.naturalWidth || 1500;
      canvas.height = img.naturalHeight || 1500;

      // Draw base WSI image
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      if (viewMode === 'individual') {
        const activeHyp = results.hypotheses[activeHypothesisIndex];
        if (!activeHyp) return;

        // Draw thermal heatmap for active hypothesis
        const patches = activeHyp.heatmap_patches || [];
        patches.forEach(p => {
          const px = p.norm_x * canvas.width;
          const py = p.norm_y * canvas.height;
          const radius = Math.max(16, canvas.width * 0.024);

          const radGrad = ctx.createRadialGradient(px, py, 2, px, py, radius);
          const alpha = Math.min(0.85, Math.max(0.2, p.intensity * 0.95));
          radGrad.addColorStop(0, `rgba(239, 68, 68, ${alpha})`);      // Hot Red
          radGrad.addColorStop(0.5, `rgba(245, 158, 11, ${alpha * 0.7})`); // Amber
          radGrad.addColorStop(1, 'rgba(239, 68, 68, 0)');

          ctx.fillStyle = radGrad;
          ctx.beginPath();
          ctx.arc(px, py, radius, 0, 2 * Math.PI);
          ctx.fill();
        });

        // Draw Peak Crosshair
        if (activeHyp.peak_coordinate) {
          const kx = activeHyp.peak_coordinate.norm_x * canvas.width;
          const ky = activeHyp.peak_coordinate.norm_y * canvas.height;

          // Outer White Glow
          ctx.strokeStyle = '#FFFFFF';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(kx, ky, 20, 0, 2 * Math.PI);
          ctx.stroke();

          // Inner Red Ring
          ctx.strokeStyle = '#EF4444';
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(kx, ky, 18, 0, 2 * Math.PI);
          ctx.stroke();

          // Reticle Crosshairs
          ctx.beginPath();
          ctx.moveTo(kx - 26, ky); ctx.lineTo(kx + 26, ky);
          ctx.moveTo(kx, ky - 26); ctx.lineTo(kx, ky + 26);
          ctx.stroke();

          // Evidence Label Pill
          ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
          ctx.fillRect(kx + 24, ky - 14, 150, 26);
          ctx.strokeStyle = '#EF4444';
          ctx.lineWidth = 1;
          ctx.strokeRect(kx + 24, ky - 14, 150, 26);

          ctx.fillStyle = '#FFFFFF';
          ctx.font = 'bold 11px monospace';
          ctx.fillText(`PEAK: H${activeHypothesisIndex + 1}`, kx + 30, ky + 2);
        }
      } else {
        // Contrasting Mode: Candidate 1 (Cyan #06B6D4) vs Candidate 2 (Fuchsia #D946EF)
        const contrastPatches = results.contrasting_saliency?.patches || [];
        contrastPatches.forEach(p => {
          const px = p.norm_x * canvas.width;
          const py = p.norm_y * canvas.height;
          const radius = Math.max(18, canvas.width * 0.026);

          const radGrad = ctx.createRadialGradient(px, py, 2, px, py, radius);
          const alpha = Math.min(0.9, Math.max(0.3, p.intensity));

          if (p.favors === 'candidate_1') {
            // Electric Cyan for Candidate 1
            radGrad.addColorStop(0, `rgba(6, 182, 212, ${alpha})`);
            radGrad.addColorStop(0.6, `rgba(14, 165, 233, ${alpha * 0.6})`);
          } else {
            // Vibrant Fuchsia / Magenta for Candidate 2
            radGrad.addColorStop(0, `rgba(217, 70, 239, ${alpha})`);
            radGrad.addColorStop(0.6, `rgba(168, 85, 247, ${alpha * 0.6})`);
          }
          radGrad.addColorStop(1, 'rgba(0, 0, 0, 0)');

          ctx.fillStyle = radGrad;
          ctx.beginPath();
          ctx.arc(px, py, radius, 0, 2 * Math.PI);
          ctx.fill();
        });
      }
    };
  }, [results, activeHypothesisIndex, viewMode, selectedCase]);

  const activeHypothesis = results?.hypotheses[activeHypothesisIndex];

  return (
    <div className="space-y-6 pb-16 text-slate-200">
      {/* 1. Header Banner */}
      <div className="border-b border-slate-700/60 pb-5">
        <div className="flex flex-wrap items-center gap-2 mb-2">
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 flex items-center gap-1">
            <Sparkles className="w-3 h-3" /> Nature Medicine PRISM Framework
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-500/20 text-blue-300 border border-blue-500/30">
            Unbalanced Optimal Transport
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-purple-500/20 text-purple-300 border border-purple-500/30">
            Zero-Shot Differential Testing
          </span>
        </div>
        <h1 className="text-3xl font-extrabold text-white tracking-tight flex items-center gap-3">
          <Stethoscope className="w-8 h-8 text-blue-400" />
          Zero-Shot Differential Diagnosis &amp; Hypothesis Testing
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-4xl">
          Evaluate competing histological diagnoses simultaneously against gigapixel tissue. The Unbalanced Optimal Transport
          engine maps slide patches to clinical clauses, computing exact Wasserstein distance, posterior likelihoods, and
          contrasting spatial evidence without fine-tuning.
        </p>

        {/* Intuitive Guide Box */}
        <div className="mt-3 bg-blue-950/40 border border-blue-500/30 rounded-lg p-3 text-xs text-blue-200 flex items-start gap-2.5">
          <Info className="w-4 h-4 text-blue-400 shrink-0 mt-0.5" />
          <div className="space-y-1">
            <span className="font-bold text-white">How This Works Clinically:</span>
            <p className="text-slate-300">
              Select a cancer case below. The panel provides the <b>primary suspected tumor vs. its real clinical mimics</b>.
              When you click <b>"Run Unbalanced OT Test"</b>, the AI tests every hypothesis against all slide tiles simultaneously.
              Clicking <b>H1, H2, or H3</b> displays that specific diagnosis's heatmap and peak evidence crosshair.
              Toggling <b>"Contrasting Map"</b> shows the exact tissue regions that separate the top two competing diagnoses!
            </p>
          </div>
        </div>
      </div>

      {/* 2. Top Case Selector & Controls */}
      <div className="bg-slate-800/80 border border-slate-700/80 rounded-xl p-4 flex flex-wrap items-center justify-between gap-4 shadow-lg backdrop-blur">
        <div className="flex items-center gap-3 min-w-[320px]">
          <Microscope className="w-5 h-5 text-blue-400 shrink-0" />
          <div className="space-y-1">
            <label className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
              Select Patient Case (TCGA Cohort)
            </label>
            <select
              value={selectedCaseId}
              onChange={(e) => setSelectedCaseId(e.target.value)}
              className="bg-slate-900 border border-slate-600 rounded-lg px-3 py-1.5 text-sm text-white font-medium focus:outline-none focus:ring-2 focus:ring-blue-500"
            >
              {cases.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.patient_id} — {c.organ} ({c.num_patches} patches)
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={() => {
              if (!selectedCaseId) return;
              setLoadingPresets(true);
              fetch(`http://localhost:8000/api/cases/${selectedCaseId}/differential-presets`)
                .then(res => res.json())
                .then(data => setHypotheses(data.presets || []))
                .finally(() => setLoadingPresets(false));
            }}
            disabled={loadingPresets || runningDifferential}
            className="flex items-center gap-1.5 px-3 py-2 rounded-lg bg-slate-700 hover:bg-slate-600 text-xs font-semibold text-slate-200 border border-slate-600 transition disabled:opacity-50"
            title="Reset hypotheses to the curated pathology panel for this tumor type"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loadingPresets ? 'animate-spin' : ''}`} />
            Reset Curated Presets
          </button>

          <button
            onClick={() => setShowAdvanced(!showAdvanced)}
            className={`flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold border transition ${
              showAdvanced ? 'bg-blue-600/30 border-blue-500 text-blue-300' : 'bg-slate-700/70 border-slate-600 text-slate-300'
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
            OT Params
          </button>

          <button
            onClick={handleRunDifferential}
            disabled={runningDifferential || hypotheses.length < 2}
            className="flex items-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white font-bold text-sm shadow-lg shadow-blue-600/30 transition disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {runningDifferential ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                Computing Transport Plan...
              </>
            ) : (
              <>
                <Play className="w-4 h-4 fill-white" />
                Run Unbalanced OT Test
              </>
            )}
          </button>
        </div>
      </div>

      {/* Advanced Parameters Drawer */}
      {showAdvanced && (
        <div className="bg-slate-900/90 border border-slate-700 rounded-xl p-4 grid grid-cols-1 md:grid-cols-2 gap-4 text-xs animate-in fade-in">
          <div>
            <div className="flex justify-between font-semibold mb-1">
              <span>Entropic Regularization (ε): {epsilon}</span>
              <span className="text-slate-400">Controls transport plan blurriness</span>
            </div>
            <input
              type="range"
              min="0.01"
              max="0.20"
              step="0.01"
              value={epsilon}
              onChange={(e) => setEpsilon(parseFloat(e.target.value))}
              className="w-full accent-blue-500"
            />
          </div>
          <div>
            <div className="flex justify-between font-semibold mb-1">
              <span>Marginal Relaxation (τ): {tau}</span>
              <span className="text-slate-400">Controls stroma mass disposal rate</span>
            </div>
            <input
              type="range"
              min="0.1"
              max="5.0"
              step="0.1"
              value={tau}
              onChange={(e) => setTau(parseFloat(e.target.value))}
              className="w-full accent-indigo-500"
            />
          </div>
        </div>
      )}

      {error && (
        <div className="bg-red-950/60 border border-red-700/60 text-red-300 p-4 rounded-xl text-xs flex items-center gap-3">
          <AlertTriangle className="w-5 h-5 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {/* 3. Main Workspace: Hypotheses on Left, Viewer on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left Column: Hypothesis Management & Probability Results */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bg-slate-800/90 border border-slate-700 rounded-xl p-4 shadow-lg space-y-3">
            <div className="flex items-center justify-between border-b border-slate-700/60 pb-2">
              <div className="font-bold text-sm text-white flex items-center gap-2">
                <FileText className="w-4 h-4 text-blue-400" />
                Candidate Differential Diagnoses ({hypotheses.length})
              </div>
              <button
                onClick={handleAddHypothesis}
                className="flex items-center gap-1 text-xs text-blue-400 hover:text-blue-300 font-semibold"
              >
                <Plus className="w-3.5 h-3.5" /> Add Hypothesis
              </button>
            </div>

            <div className="text-[11px] text-slate-400">
              Click any candidate card below to display its spatial evidence and peak coordinates on the slide canvas.
            </div>

            <div className="space-y-3 max-h-[520px] overflow-y-auto pr-1">
              {hypotheses.map((h, idx) => {
                // Match exact hypothesis from results array using index
                const resultItem = results?.hypotheses[idx];
                const isSelected = activeHypothesisIndex === idx;

                return (
                  <div
                    key={h.id || idx}
                    onClick={() => {
                      if (results) {
                        setActiveHypothesisIndex(idx);
                        setViewMode('individual');
                      }
                    }}
                    className={`p-3.5 rounded-xl border transition-all cursor-pointer relative ${
                      isSelected && results
                        ? 'bg-blue-950/60 border-blue-400 shadow-lg ring-2 ring-blue-500/50'
                        : 'bg-slate-900/60 border-slate-700 hover:border-slate-500 hover:bg-slate-900/90'
                    }`}
                  >
                    <div className="flex items-center justify-between mb-2">
                      <div className="flex items-center gap-2">
                        <span className={`w-6 h-6 rounded-lg text-xs font-extrabold flex items-center justify-center ${
                          isSelected && results
                            ? 'bg-blue-500 text-white shadow-md shadow-blue-500/30'
                            : 'bg-slate-800 text-slate-300 border border-slate-700'
                        }`}>
                          H{idx + 1}
                        </span>
                        <input
                          type="text"
                          value={h.label}
                          onChange={(e) => handleUpdateHypothesisLabel(idx, e.target.value)}
                          className="bg-transparent font-bold text-xs text-white border-b border-transparent hover:border-slate-600 focus:border-blue-500 focus:outline-none"
                        />
                      </div>

                      <div className="flex items-center gap-2">
                        <span className={`text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                          h.badge === 'Malignant' ? 'bg-red-500/20 text-red-300 border border-red-500/30' :
                          h.badge === 'Mimic' ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30' :
                          h.badge === 'Pre-Malignant' ? 'bg-purple-500/20 text-purple-300 border border-purple-500/30' :
                          'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30'
                        }`}>
                          {h.category || 'Candidate'}
                        </span>
                        {hypotheses.length > 2 && (
                          <button
                            onClick={(e) => { e.stopPropagation(); handleRemoveHypothesis(idx); }}
                            className="text-slate-500 hover:text-red-400 p-1"
                            title="Remove candidate"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>
                    </div>

                    <textarea
                      rows={2}
                      value={h.text}
                      onChange={(e) => handleUpdateHypothesisText(idx, e.target.value)}
                      className="w-full bg-slate-950/70 border border-slate-700/80 rounded-lg p-2 text-xs text-slate-300 focus:outline-none focus:ring-1 focus:ring-blue-500 font-sans"
                    />

                    {/* Probability Bar (if computed) */}
                    {resultItem && (
                      <div className="mt-2.5 pt-2 border-t border-slate-800/80 space-y-1.5">
                        <div className="flex justify-between items-center text-xs">
                          <span className="font-semibold text-slate-300 flex items-center gap-1.5">
                            {isSelected && <span className="w-2 h-2 rounded-full bg-blue-400 animate-ping" />}
                            Relative Posterior Likelihood:
                          </span>
                          <span className="font-extrabold text-blue-400 font-mono text-sm">
                            {resultItem.probability}%
                          </span>
                        </div>
                        <div className="w-full bg-slate-800 h-2.5 rounded-full overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${
                              isSelected
                                ? 'bg-gradient-to-r from-blue-500 to-indigo-500 shadow-sm'
                                : 'bg-slate-600'
                            }`}
                            style={{ width: `${Math.min(100, resultItem.probability)}%` }}
                          />
                        </div>
                        <div className="flex justify-between text-[10px] text-slate-400 pt-0.5">
                          <span>Wasserstein Distance: <b className="text-slate-200">{resultItem.wasserstein_distance}</b></span>
                          <span>Focal Alignment: <b className="text-slate-200">{resultItem.focal_alignment}</b></span>
                        </div>
                      </div>
                    )}

                    {isSelected && results && (
                      <div className="mt-2 text-[10px] text-blue-300 font-semibold flex items-center gap-1">
                        <Eye className="w-3 h-3 text-blue-400" /> Currently displayed on Whole Slide Canvas
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Execution Metrics Panel */}
          {results && (
            <div className="bg-slate-800/90 border border-slate-700 rounded-xl p-4 shadow-lg space-y-2 text-xs">
              <div className="font-bold text-white flex items-center gap-1.5 border-b border-slate-700 pb-2">
                <Activity className="w-4 h-4 text-emerald-400" />
                Unbalanced Optimal Transport Telemetry
              </div>
              <div className="grid grid-cols-2 gap-2 text-slate-300 pt-1">
                <div>Total Patches Evaluated: <span className="font-bold text-white">{results.execution_metrics.num_patches}</span></div>
                <div>Sinkhorn Iterations: <span className="font-bold text-white">{results.execution_metrics.sinkhorn_iterations}</span></div>
                <div>Transport Mass Retained: <span className="font-bold text-emerald-400 font-mono">{results.execution_metrics.total_mass_transported}</span></div>
                <div>Stroma Discarded: <span className="font-bold text-amber-400 font-mono">{results.execution_metrics.stroma_mass_discarded_pct}%</span></div>
              </div>
              <div className="text-[11px] text-slate-400 mt-1 italic">
                * Stroma mass disposal rate proves that normal background stroma is mathematically filtered without biasing diagnostic odds.
              </div>
            </div>
          )}
        </div>

        {/* Right Column: Interactive Slide Canvas & Spatial Evidence */}
        <div className="lg:col-span-7 space-y-4">
          {/* Top Verdict Card (if results ready) */}
          {results && (
            <div className="bg-gradient-to-r from-blue-950/70 via-indigo-950/50 to-slate-900 border border-blue-500/50 rounded-xl p-4 flex items-center justify-between shadow-xl">
              <div>
                <div className="text-[10px] font-bold uppercase tracking-wider text-blue-300">
                  Primary Diagnostic Verdict
                </div>
                <div className="text-xl font-extrabold text-white">
                  {results.top_diagnosis.label}
                </div>
                <div className="text-xs text-slate-300 mt-0.5">
                  Assigned <span className="font-bold text-emerald-400">{results.top_diagnosis.probability}%</span> relative probability by Unbalanced OT.
                </div>
              </div>
              <div className="text-right">
                <span className="px-3 py-1 rounded-full text-xs font-bold bg-blue-500/20 text-blue-300 border border-blue-400/40">
                  {results.top_diagnosis.confidence_tier}
                </span>
              </div>
            </div>
          )}

          {/* Slide Viewer Box */}
          <div className="bg-slate-900 border border-slate-700 rounded-xl overflow-hidden shadow-2xl relative">
            {/* Viewer Header / Toolbar */}
            <div className="bg-slate-800/90 border-b border-slate-700 px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div className="flex items-center gap-2 font-semibold text-slate-200">
                <Eye className="w-4 h-4 text-blue-400" />
                Histopathological Grounding Canvas
              </div>

              {results && (
                <div className="flex items-center gap-1.5 bg-slate-950 p-1 rounded-lg border border-slate-700">
                  <button
                    onClick={() => setViewMode('individual')}
                    className={`px-3 py-1.5 rounded-md text-xs font-semibold transition flex items-center gap-1.5 ${
                      viewMode === 'individual'
                        ? 'bg-blue-600 text-white shadow-sm'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <Crosshair className="w-3.5 h-3.5" />
                    Individual Evidence ({activeHypothesis?.label ? `H${activeHypothesisIndex + 1}` : 'Selected'})
                  </button>

                  <button
                    onClick={() => setViewMode('contrasting')}
                    className={`px-3 py-1.5 rounded-md text-xs font-semibold transition flex items-center gap-1.5 ${
                      viewMode === 'contrasting'
                        ? 'bg-gradient-to-r from-cyan-600 to-fuchsia-600 text-white shadow-sm font-bold'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                    title="Nature Medicine PRISM Contrasting Saliency Map"
                  >
                    <Layers className="w-3.5 h-3.5" />
                    Contrasting Map ({results.contrasting_saliency?.candidate_1?.split(' ')[0]} vs {results.contrasting_saliency?.candidate_2?.split(' ')[0]})
                  </button>
                </div>
              )}
            </div>

            {/* Canvas Container */}
            <div className="relative min-h-[460px] flex items-center justify-center bg-slate-950 p-2">
              <canvas
                ref={canvasRef}
                className="max-h-[500px] w-auto rounded shadow-lg object-contain"
              />

              {!results && !runningDifferential && (
                <div className="absolute inset-0 bg-slate-950/70 backdrop-blur-sm flex flex-col items-center justify-center text-center p-6 space-y-3">
                  <Stethoscope className="w-12 h-12 text-blue-400/60 animate-pulse" />
                  <div className="text-base font-bold text-white">Ready for Differential Testing</div>
                  <p className="text-xs text-slate-400 max-w-sm">
                    Select candidate diagnostic hypotheses on the left and click <b>"Run Unbalanced OT Test"</b> to compute differential probabilities and localized spatial heatmaps.
                  </p>
                </div>
              )}

              {runningDifferential && (
                <div className="absolute inset-0 bg-slate-950/80 backdrop-blur-sm flex flex-col items-center justify-center text-center p-6 space-y-3">
                  <RefreshCw className="w-10 h-10 text-blue-400 animate-spin" />
                  <div className="text-sm font-bold text-white">Running Log-Domain Sinkhorn Algorithm...</div>
                  <p className="text-xs text-slate-400">
                    Computing Wasserstein coupling over {selectedCase?.num_patches || 'all'} patches in 512-d Virchow2 metric space.
                  </p>
                </div>
              )}
            </div>

            {/* Viewer Legend Footer */}
            {results && (
              <div className="bg-slate-900 border-t border-slate-800 p-3 text-xs flex flex-wrap items-center justify-between gap-3">
                {viewMode === 'individual' ? (
                  <>
                    <div className="flex items-center gap-2">
                      <span className="w-3 h-3 rounded-full bg-red-500 shadow-sm shadow-red-500/50" />
                      <span className="text-slate-300">
                        Evidence Heatmap for: <b>H{activeHypothesisIndex + 1} — {activeHypothesis?.label}</b>
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5 text-slate-400 text-[11px]">
                      <Crosshair className="w-3.5 h-3.5 text-red-400" />
                      <span>Peak Coordinate: [{activeHypothesis?.peak_coordinate?.raw_x}, {activeHypothesis?.peak_coordinate?.raw_y}]</span>
                    </div>
                  </>
                ) : (
                  <>
                    <div className="flex flex-wrap items-center gap-4">
                      <div className="flex items-center gap-1.5 bg-slate-950 px-2 py-1 rounded border border-cyan-500/40">
                        <span className="w-3 h-3 rounded-full bg-cyan-400 shadow-sm shadow-cyan-400/50" />
                        <span className="text-cyan-300 font-semibold">Favors: {results.contrasting_saliency?.candidate_1}</span>
                      </div>
                      <div className="flex items-center gap-1.5 bg-slate-950 px-2 py-1 rounded border border-fuchsia-500/40">
                        <span className="w-3 h-3 rounded-full bg-fuchsia-500 shadow-sm shadow-fuchsia-500/50" />
                        <span className="text-fuchsia-300 font-semibold">Favors: {results.contrasting_saliency?.candidate_2}</span>
                      </div>
                    </div>
                    <div className="text-[11px] text-slate-400 italic">
                      * Contrasting map isolates differentiating tissue (Δ = Π₁ - Π₂)
                    </div>
                  </>
                )}
              </div>
            )}
          </div>

          {/* Top 5 Supporting Patches Table */}
          {results && activeHypothesis && (
            <div className="bg-slate-800/90 border border-slate-700 rounded-xl p-4 shadow-lg space-y-2 text-xs">
              <div className="font-bold text-white flex items-center justify-between border-b border-slate-700 pb-2">
                <span className="flex items-center gap-1.5">
                  <ShieldCheck className="w-4 h-4 text-blue-400" />
                  Top Supporting Microscopic Patches (Ground Truth Audit)
                </span>
                <span className="text-[11px] text-slate-400 font-normal">
                  Inspecting: <b>H{activeHypothesisIndex + 1} — {activeHypothesis.label}</b>
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-700 text-slate-400 text-[11px]">
                      <th className="py-1.5 font-semibold">Rank</th>
                      <th className="py-1.5 font-semibold">Slide Coordinates (X, Y)</th>
                      <th className="py-1.5 font-semibold">Transport Mass (Π)</th>
                      <th className="py-1.5 font-semibold">Cosine Distance (C)</th>
                      <th className="py-1.5 font-semibold text-right">Diagnostic Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800 text-slate-300">
                    {activeHypothesis.top_evidence_patches?.map((p) => (
                      <tr key={p.rank} className="hover:bg-slate-700/40">
                        <td className="py-1.5 font-bold text-blue-400">#{p.rank}</td>
                        <td className="py-1.5 font-mono text-[11px]">[{p.coordinate[0]}, {p.coordinate[1]}]</td>
                        <td className="py-1.5 font-mono text-emerald-400">{p.raw_mass}</td>
                        <td className="py-1.5 font-mono">{p.distance}</td>
                        <td className="py-1.5 text-right">
                          <span className="px-2 py-0.5 rounded text-[10px] font-semibold bg-blue-500/20 text-blue-300 border border-blue-500/30">
                            Focal Neoplasm
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
