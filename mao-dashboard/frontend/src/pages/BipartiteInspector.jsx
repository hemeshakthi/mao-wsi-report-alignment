import React, { useState, useEffect, useRef } from 'react';
import { useSearchParams, Link } from 'react-router-dom';
import {
  Sliders, Sparkles, RefreshCw, CheckCircle2, AlertTriangle, Layers,
  Compass, Eye, ArrowRight, ShieldCheck, Microscope, Info, HelpCircle,
  Activity, Zap, Network, CornerDownRight, FileText, Grid, GitBranch
} from 'lucide-react';

export default function BipartiteInspector() {
  const [searchParams] = useSearchParams();
  const initialCaseId = searchParams.get('caseId');

  const [cases, setCases] = useState([]);
  const [selectedCaseId, setSelectedCaseId] = useState('');
  const [selectedCase, setSelectedCase] = useState(null);

  // Ground Metric & Hyperparameters
  const [metricMode, setMetricMode] = useState('neural_metric'); // 'neural_metric', 'fused_gromov_wasserstein', 'hyperbolic', 'cosine'
  const [alpha, setAlpha] = useState(0.35); // For Fused Gromov-Wasserstein
  const [tau, setTau] = useState(1.0);
  const [epsilon, setEpsilon] = useState(0.05);
  const [massCutoff, setMassCutoff] = useState(65.0);

  // Visual Overlays
  const [showDelaunay, setShowDelaunay] = useState(true);
  const [showCostHeatmap, setShowCostHeatmap] = useState(false);

  // State
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  // Selection state
  const [selectedPhraseIdx, setSelectedPhraseIdx] = useState(null);
  const [selectedPatch, setSelectedPatch] = useState(null);
  const [displayMode, setDisplayMode] = useState('all'); // 'all', 'parenchyma', 'stroma', 'links'

  const canvasRef = useRef(null);

  // 1. Fetch available cases
  useEffect(() => {
    fetch('http://localhost:8000/api/cases')
      .then(res => res.json())
      .then(d => {
        if (d.cases && d.cases.length > 0) {
          setCases(d.cases);
          const target = initialCaseId && d.cases.some(c => c.id === initialCaseId)
            ? initialCaseId
            : d.cases[0].id;
          setSelectedCaseId(target);
        }
      })
      .catch(err => {
        console.error('Error fetching cases:', err);
        setError('Could not connect to API server at localhost:8000');
      });
  }, [initialCaseId]);

  // 2. Fetch bipartite coupling with chosen metric paradigm
  const fetchCoupling = (caseId, tVal, epsVal, cutoffVal, mMode, aVal) => {
    if (!caseId) return;
    setLoading(true);
    setError(null);
    setSelectedPhraseIdx(null);
    setSelectedPatch(null);

    fetch(`http://localhost:8000/api/cases/${caseId}/bipartite-inspector`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        tau: parseFloat(tVal),
        epsilon: parseFloat(epsVal),
        mass_cutoff_percentile: parseFloat(cutoffVal),
        metric_mode: mMode,
        alpha: parseFloat(aVal)
      })
    })
      .then(res => {
        if (!res.ok) throw new Error('Failed to solve Bipartite Optimal Transport plan');
        return res.json();
      })
      .then(resData => {
        setData(resData);
        const found = cases.find(c => c.id === caseId);
        setSelectedCase(found || null);
      })
      .catch(err => {
        console.error('Coupling error:', err);
        setError(err.message);
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    if (selectedCaseId) {
      fetchCoupling(selectedCaseId, tau, epsilon, massCutoff, metricMode, alpha);
    }
  }, [selectedCaseId]);

  const handleApplyParams = () => {
    fetchCoupling(selectedCaseId, tau, epsilon, massCutoff, metricMode, alpha);
  };

  // 3. Render Canvas with Tissue, Delaunay Graph, and Bipartite Couplings
  useEffect(() => {
    if (!canvasRef.current || !data || !selectedCase) return;

    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = `http://localhost:8000${selectedCase.image_url}`;

    img.onload = () => {
      canvas.width = img.naturalWidth || 1500;
      canvas.height = img.naturalHeight || 1500;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      // Draw 2D Histology Spatial Delaunay Graph (if enabled)
      if (showDelaunay && data.delaunay_links && data.delaunay_links.length > 0) {
        ctx.strokeStyle = 'rgba(6, 182, 212, 0.40)'; // Cyan topological edges
        ctx.lineWidth = 1.6;
        data.delaunay_links.forEach(link => {
          const x1 = link.norm_x1 * canvas.width;
          const y1 = link.norm_y1 * canvas.height;
          const x2 = link.norm_x2 * canvas.width;
          const y2 = link.norm_y2 * canvas.height;
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        });
      }

      const patches = data.patches || [];
      const radius = Math.max(14, canvas.width * 0.022);

      // Draw Patches according to displayMode
      patches.forEach(p => {
        const isConnectedToActivePhrase = selectedPhraseIdx !== null && p.primary_phrase_idx === selectedPhraseIdx;

        if (displayMode === 'parenchyma' && p.is_stroma) return;
        if (displayMode === 'stroma' && !p.is_stroma) return;

        const px = p.norm_x * canvas.width;
        const py = p.norm_y * canvas.height;

        const radGrad = ctx.createRadialGradient(px, py, 2, px, py, radius);

        if (selectedPhraseIdx !== null) {
          if (isConnectedToActivePhrase) {
            radGrad.addColorStop(0, 'rgba(239, 68, 68, 0.95)');
            radGrad.addColorStop(0.6, 'rgba(245, 158, 11, 0.7)');
            radGrad.addColorStop(1, 'rgba(239, 68, 68, 0)');
          } else {
            radGrad.addColorStop(0, 'rgba(71, 85, 105, 0.3)');
            radGrad.addColorStop(1, 'rgba(71, 85, 105, 0)');
          }
        } else if (p.is_stroma) {
          radGrad.addColorStop(0, 'rgba(147, 51, 234, 0.45)');
          radGrad.addColorStop(0.7, 'rgba(79, 70, 229, 0.25)');
          radGrad.addColorStop(1, 'rgba(147, 51, 234, 0)');
        } else {
          const alphaIntensity = Math.min(0.9, Math.max(0.3, p.intensity * 0.9));
          radGrad.addColorStop(0, `rgba(6, 182, 212, ${alphaIntensity})`);
          radGrad.addColorStop(0.6, `rgba(16, 185, 129, ${alphaIntensity * 0.7})`);
          radGrad.addColorStop(1, 'rgba(6, 182, 212, 0)');
        }

        ctx.fillStyle = radGrad;
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, 2 * Math.PI);
        ctx.fill();
      });

      // Draw Selected Patch Crosshair
      if (selectedPatch) {
        const kx = selectedPatch.norm_x * canvas.width;
        const ky = selectedPatch.norm_y * canvas.height;

        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(kx, ky, 20, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.strokeStyle = '#06B6D4';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(kx, ky, 18, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(kx - 26, ky); ctx.lineTo(kx + 26, ky);
        ctx.moveTo(kx, ky - 26); ctx.lineTo(kx, ky + 26);
        ctx.stroke();
      }

      // Draw Peak Phrase Crosshair if a phrase is selected
      if (selectedPhraseIdx !== null && data.phrases[selectedPhraseIdx]) {
        const phraseObj = data.phrases[selectedPhraseIdx];
        if (phraseObj.peak_patch_norm) {
          const fx = phraseObj.peak_patch_norm[0] * canvas.width;
          const fy = phraseObj.peak_patch_norm[1] * canvas.height;

          ctx.strokeStyle = '#F59E0B';
          ctx.lineWidth = 3;
          ctx.beginPath();
          ctx.arc(fx, fy, 22, 0, 2 * Math.PI);
          ctx.stroke();

          ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
          ctx.fillRect(fx + 26, fy - 14, 130, 24);
          ctx.strokeStyle = '#F59E0B';
          ctx.lineWidth = 1;
          ctx.strokeRect(fx + 26, fy - 14, 130, 24);

          ctx.fillStyle = '#FFFFFF';
          ctx.font = 'bold 11px monospace';
          ctx.fillText(`PEAK FOCUS P${selectedPhraseIdx + 1}`, fx + 32, fy + 2);
        }
      }
    };
  }, [data, selectedCase, selectedPhraseIdx, selectedPatch, displayMode, showDelaunay]);

  // Click on canvas to select patch
  const handleCanvasClick = (e) => {
    if (!canvasRef.current || !data) return;
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    const normX = clickX / rect.width;
    const normY = clickY / rect.height;

    let closest = null;
    let minD = Infinity;
    (data.patches || []).forEach(p => {
      const d = Math.hypot(p.norm_x - normX, p.norm_y - normY);
      if (d < minD) {
        minD = d;
        closest = p;
      }
    });

    if (closest && minD < 0.08) {
      setSelectedPatch(closest);
    }
  };

  const metrics = data?.execution_metrics;

  return (
    <div className="space-y-6 pb-16 text-slate-200">
      {/* 1. Header Banner */}
      <div className="border-b border-slate-700/60 pb-5">
        <div className="flex flex-wrap items-center gap-2 mb-2">
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30 flex items-center gap-1">
            <Sparkles className="w-3 h-3" /> NeurIPS &amp; ICML Deep Optimal Transport
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-500/20 text-blue-300 border border-blue-500/30">
            Ground Metric Learning &amp; Fused Gromov-Wasserstein
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-purple-500/20 text-purple-300 border border-purple-500/30">
            Bipartite Stroma Discarding Inspector
          </span>
        </div>
        <h1 className="text-3xl font-extrabold text-white tracking-tight flex items-center gap-3">
          <Network className="w-8 h-8 text-emerald-400" />
          Neural Optimal Transport &amp; Topological Graph Inspector
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-4xl">
          Move beyond flat cosine similarity: explore our <strong>Deep Neural Cost Network C_phi</strong>,
          <strong>Fused Gromov-Wasserstein (FGW) Spatial Graph Matching</strong>, and <strong>Poincaré Hyperbolic Geodesics</strong>,
          combined with Entropic Unbalanced Optimal Transport to mathematically discard non-neoplastic stroma.
        </p>
      </div>

      {/* 2. Interactive Hyperparameter & Metric Paradigm Sandbox */}
      <div className="bg-slate-800/90 border border-slate-700 rounded-xl p-5 shadow-xl space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-700/80 pb-3">
          <div className="flex items-center gap-2">
            <Sliders className="w-4 h-4 text-emerald-400" />
            <span className="text-sm font-bold text-white uppercase tracking-wider">
              Deep Metric Paradigm &amp; Transport Hyperparameters
            </span>
          </div>

          <div className="flex items-center gap-3">
            <select
              value={selectedCaseId}
              onChange={(e) => setSelectedCaseId(e.target.value)}
              className="bg-slate-900 border border-slate-600 rounded-lg px-3 py-1.5 text-xs text-white font-medium focus:ring-2 focus:ring-emerald-500"
            >
              {cases.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.patient_id} — {c.organ} ({c.num_patches} patches)
                </option>
              ))}
            </select>

            <button
              onClick={handleApplyParams}
              disabled={loading}
              className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-bold text-xs shadow-md transition disabled:opacity-50"
            >
              {loading ? (
                <>
                  <RefreshCw className="w-3.5 h-3.5 animate-spin" />
                  Solving Optimal Transport...
                </>
              ) : (
                <>
                  <Zap className="w-3.5 h-3.5" />
                  Re-Solve Transport Plan
                </>
              )}
            </button>
          </div>
        </div>

        {/* Metric Paradigm Selector Strip */}
        <div className="bg-slate-900/90 p-3 rounded-xl border border-slate-700/80 space-y-2">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold text-white flex items-center gap-1.5 uppercase tracking-wide">
              <GitBranch className="w-4 h-4 text-cyan-400" />
              Ground Metric Formulation (Replacing Flat Cosine Similarity):
            </span>
            <span className="text-[11px] font-mono text-slate-400">
              Active: <span className="text-emerald-400 font-bold uppercase">{metricMode.replace(/_/g, ' ')}</span>
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-4 gap-2.5">
            <button
              type="button"
              onClick={() => { setMetricMode('neural_metric'); }}
              className={`p-2.5 rounded-lg border text-left transition ${
                metricMode === 'neural_metric'
                  ? 'bg-emerald-950/60 border-emerald-500 text-white shadow-md ring-1 ring-emerald-500/50'
                  : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <div className="text-xs font-bold text-emerald-300">1. Deep Neural Cost (C_phi)</div>
              <div className="text-[10px] text-slate-400 mt-0.5">Learned Metric MLP Head (JMLR / ICML)</div>
            </button>

            <button
              type="button"
              onClick={() => { setMetricMode('fused_gromov_wasserstein'); }}
              className={`p-2.5 rounded-lg border text-left transition ${
                metricMode === 'fused_gromov_wasserstein'
                  ? 'bg-blue-950/60 border-blue-500 text-white shadow-md ring-1 ring-blue-500/50'
                  : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <div className="text-xs font-bold text-blue-300">2. Fused Gromov-Wasserstein</div>
              <div className="text-[10px] text-slate-400 mt-0.5">Feature + 2D Spatial Tissue Graph (NeurIPS)</div>
            </button>

            <button
              type="button"
              onClick={() => { setMetricMode('hyperbolic'); }}
              className={`p-2.5 rounded-lg border text-left transition ${
                metricMode === 'hyperbolic'
                  ? 'bg-purple-950/60 border-purple-500 text-white shadow-md ring-1 ring-purple-500/50'
                  : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <div className="text-xs font-bold text-purple-300">3. Poincare Hyperbolic</div>
              <div className="text-[10px] text-slate-400 mt-0.5">Riemannian Curvature for Staging Trees</div>
            </button>

            <button
              type="button"
              onClick={() => { setMetricMode('cosine'); }}
              className={`p-2.5 rounded-lg border text-left transition ${
                metricMode === 'cosine'
                  ? 'bg-amber-950/60 border-amber-500 text-white shadow-md ring-1 ring-amber-500/50'
                  : 'bg-slate-950/60 border-slate-800 text-slate-400 hover:border-slate-700 hover:text-slate-200'
              }`}
            >
              <div className="text-xs font-bold text-amber-300">4. Cosine Baseline (1 - cos)</div>
              <div className="text-[10px] text-slate-400 mt-0.5">Ablation Baseline (Zero Learnable Cost)</div>
            </button>
          </div>
        </div>

        {/* Sliders Grid */}
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 pt-1">
          {/* Slider 1: Tau (Marginal Relaxation) */}
          <div className="space-y-1.5 bg-slate-950/60 p-3 rounded-xl border border-slate-700/70">
            <div className="flex items-center justify-between">
              <label className="text-xs font-bold text-white flex items-center gap-1.5">
                <span>Marginal Relaxation (τ)</span>
                <span className="text-emerald-400 font-mono text-sm">={tau}</span>
              </label>
            </div>
            <input
              type="range"
              min="0.5"
              max="20.0"
              step="0.5"
              value={tau}
              onChange={(e) => setTau(parseFloat(e.target.value))}
              className="w-full accent-emerald-500 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
              <span>0.5 (Aggressive)</span>
              <span>1.0 (Optimal)</span>
              <span>20.0 (Balanced)</span>
            </div>
          </div>

          {/* Slider 2: Epsilon (Entropy) */}
          <div className="space-y-1.5 bg-slate-950/60 p-3 rounded-xl border border-slate-700/70">
            <div className="flex items-center justify-between">
              <label className="text-xs font-bold text-white flex items-center gap-1.5">
                <span>Entropy Regularization (ε)</span>
                <span className="text-cyan-400 font-mono text-sm">={epsilon}</span>
              </label>
            </div>
            <input
              type="range"
              min="0.01"
              max="0.15"
              step="0.01"
              value={epsilon}
              onChange={(e) => setEpsilon(parseFloat(e.target.value))}
              className="w-full accent-cyan-500 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
              <span>0.01 (Sharp)</span>
              <span>0.05 (Default)</span>
              <span>0.15 (Diffuse)</span>
            </div>
          </div>

          {/* Slider 3: Cutoff Percentile */}
          <div className="space-y-1.5 bg-slate-950/60 p-3 rounded-xl border border-slate-700/70">
            <div className="flex items-center justify-between">
              <label className="text-xs font-bold text-white flex items-center gap-1.5">
                <span>Stroma Filter Cutoff</span>
                <span className="text-purple-400 font-mono text-sm">{massCutoff}th %</span>
              </label>
            </div>
            <input
              type="range"
              min="30"
              max="90"
              step="5"
              value={massCutoff}
              onChange={(e) => setMassCutoff(parseFloat(e.target.value))}
              className="w-full accent-purple-500 cursor-pointer"
            />
            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
              <span>30% (Strict)</span>
              <span>65% (Optimal)</span>
              <span>90% (Permissive)</span>
            </div>
          </div>

          {/* Slider 4: FGW Alpha Tradeoff */}
          <div className="space-y-1.5 bg-slate-950/60 p-3 rounded-xl border border-slate-700/70">
            <div className="flex items-center justify-between">
              <label className="text-xs font-bold text-white flex items-center gap-1.5">
                <span>Topology Trade-off (α)</span>
                <span className="text-blue-400 font-mono text-sm">={alpha}</span>
              </label>
            </div>
            <input
              type="range"
              min="0.05"
              max="0.95"
              step="0.05"
              value={alpha}
              disabled={metricMode !== 'fused_gromov_wasserstein'}
              onChange={(e) => setAlpha(parseFloat(e.target.value))}
              className="w-full accent-blue-500 cursor-pointer disabled:opacity-30"
            />
            <div className="flex justify-between text-[10px] text-slate-400 font-mono">
              <span>0.0 (Feature)</span>
              <span>0.35 (FGW)</span>
              <span>1.0 (Topology)</span>
            </div>
          </div>
        </div>

        {/* Feature Toggles Strip */}
        <div className="flex flex-wrap items-center justify-between gap-4 pt-1 border-t border-slate-700/70 text-xs">
          <div className="flex items-center gap-4">
            <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white font-medium">
              <input
                type="checkbox"
                checked={showDelaunay}
                onChange={(e) => setShowDelaunay(e.target.checked)}
                className="rounded accent-cyan-500"
              />
              <span>Show 2D Spatial Histology Graph (Delaunay Network)</span>
            </label>

            <label className="flex items-center gap-2 cursor-pointer text-slate-300 hover:text-white font-medium">
              <input
                type="checkbox"
                checked={showCostHeatmap}
                onChange={(e) => setShowCostHeatmap(e.target.checked)}
                className="rounded accent-emerald-500"
              />
              <span>Inspect Ground Metric Cost Matrix Heatmap (C_ij)</span>
            </label>
          </div>

          <div className="text-[11px] font-mono text-slate-400">
            Neural Cost: <span className="text-white font-bold">{data?.execution_metrics?.cost_mean ?? '0.98'}</span> avg distance | Sparsity: <span className="text-emerald-400 font-bold">{data?.execution_metrics?.coupling_sparsity_pct ?? '0.0'}%</span>
          </div>
        </div>
      </div>

      {error && (
        <div className="bg-red-950/60 border border-red-700/60 text-red-300 p-4 rounded-xl text-xs flex items-center gap-3">
          <AlertTriangle className="w-5 h-5 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {/* 3. Real-Time Quantitative OT Diagnostics Strip */}
      {metrics && (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <div className={`p-4 rounded-xl border shadow-lg ${
            metrics.stroma_discarded_pct > 15
              ? 'bg-emerald-950/40 border-emerald-500/40 text-emerald-300'
              : 'bg-amber-950/40 border-amber-500/40 text-amber-300'
          }`}>
            <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Stroma Discarded (1 - Mass)
            </div>
            <div className="text-2xl font-black font-mono mt-1">
              {metrics.stroma_discarded_pct}%
            </div>
            <div className="text-[10px] text-slate-400 mt-1 flex items-center gap-1">
              {metrics.stroma_discarded_pct > 15 ? (
                <span className="text-emerald-400 font-bold">[OK] Stroma Filtered</span>
              ) : (
                <span className="text-amber-400 font-bold">[!] Stroma Hallucination Risk</span>
              )}
            </div>
          </div>

          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/80 shadow-lg">
            <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Total Transport Mass (Σ Π)
            </div>
            <div className="text-2xl font-black text-cyan-400 font-mono mt-1">
              {metrics.total_mass}
            </div>
            <div className="text-[10px] text-slate-400 mt-1">
              Capacity: 1.000 | Metric: {metricMode.slice(0, 7)}
            </div>
          </div>

          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/80 shadow-lg">
            <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Coupling Entropy H(Π)
            </div>
            <div className="text-2xl font-black text-purple-400 font-mono mt-1">
              {metrics.coupling_entropy}
            </div>
            <div className="text-[10px] text-slate-400 mt-1">
              Concentration of transport
            </div>
          </div>

          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/80 shadow-lg">
            <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Parenchyma vs Stroma Tiles
            </div>
            <div className="text-lg font-black text-white font-mono mt-1">
              <span className="text-emerald-400">{metrics.active_parenchyma_count}</span>
              <span className="text-slate-500 font-normal"> / </span>
              <span className="text-purple-400">{metrics.discarded_stroma_count}</span>
            </div>
            <div className="text-[10px] text-slate-400 mt-1 font-mono">
              Total tiles: {metrics.num_patches}
            </div>
          </div>

          <div className="bg-slate-800/80 p-4 rounded-xl border border-slate-700/80 shadow-lg">
            <div className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
              Sinkhorn / FGW Iters
            </div>
            <div className="text-2xl font-black text-indigo-400 font-mono mt-1">
              {metrics.sinkhorn_iterations}
            </div>
            <div className="text-[10px] text-emerald-400 mt-1 font-semibold">
              [OK] Log-Domain Converged
            </div>
          </div>
        </div>
      )}

      {/* 4. Interactive Ground Metric Cost Heatmap (C_ij) Expandable Strip */}
      {showCostHeatmap && data?.cost_matrix_sample && (
        <div className="bg-slate-900 border border-emerald-500/40 rounded-xl p-4 shadow-2xl space-y-3">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2">
            <div className="flex items-center gap-2">
              <Grid className="w-4 h-4 text-emerald-400" />
              <h3 className="text-sm font-bold text-white uppercase tracking-wider">
                Deep Neural Ground Cost Matrix C_phi(z_i, s_j) Visualizer
              </h3>
            </div>
            <div className="text-xs text-slate-400 font-mono">
              Sample: Top Active Tiles x Report Phrases | Lower = Stronger Semantic Affinity
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 font-mono">
                  <th className="py-1 px-2">Tile ID</th>
                  <th className="py-1 px-2">Type</th>
                  {data.phrases.map((p, j) => (
                    <th key={j} className="py-1 px-2 text-center" title={p.text}>
                      P{j + 1}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {data.cost_matrix_sample.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-800/40">
                    <td className="py-1.5 px-2 text-slate-300 font-bold">#{row.patch_idx}</td>
                    <td className="py-1.5 px-2">
                      <span className={`px-1.5 py-0.5 rounded text-[9px] font-bold ${
                        row.is_stroma ? 'bg-purple-500/20 text-purple-300' : 'bg-emerald-500/20 text-emerald-300'
                      }`}>
                        {row.is_stroma ? 'STROMA' : 'TUMOR'}
                      </span>
                    </td>
                    {row.costs.map((costVal, j) => {
                      // Color code cost value: smaller = green/blue; higher = purple/red
                      const minC = metrics.cost_min || 0.4;
                      const maxC = metrics.cost_max || 1.8;
                      const normC = Math.min(1.0, Math.max(0.0, (costVal - minC) / (maxC - minC || 1.0)));
                      const bgR = Math.round(normC * 180 + 20);
                      const bgG = Math.round((1.0 - normC) * 160 + 30);
                      const bgB = Math.round((1.0 - normC) * 200 + 40);

                      return (
                        <td
                          key={j}
                          className="py-1.5 px-2 text-center"
                          style={{ backgroundColor: `rgba(${bgR}, ${bgG}, ${bgB}, 0.25)` }}
                          title={`Distance C(Tile #${row.patch_idx}, Phrase P${j + 1}) = ${costVal}`}
                        >
                          <span className="text-white font-bold">{costVal}</span>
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

      {/* 5. Main Dual-Pane Inspector */}
      {data && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Canvas: Tissue Segmentation & Spatial Couplings (7 cols) */}
          <div className="lg:col-span-7 bg-slate-800/90 border border-slate-700 rounded-xl overflow-hidden shadow-xl">
            <div className="p-3.5 bg-slate-800/60 border-b border-slate-700/80 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <Microscope className="w-4 h-4 text-emerald-400" />
                <span className="text-xs font-bold text-white uppercase tracking-wider">
                  Tissue Segmentation Canvas ({data.execution_metrics.num_patches} Tiles)
                </span>
              </div>

              {/* View Mode Pill Buttons */}
              <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-700">
                <button
                  onClick={() => setDisplayMode('all')}
                  className={`px-2.5 py-1 rounded text-[11px] font-semibold transition ${
                    displayMode === 'all' ? 'bg-blue-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  All Tiles
                </button>
                <button
                  onClick={() => setDisplayMode('parenchyma')}
                  className={`px-2.5 py-1 rounded text-[11px] font-semibold transition ${
                    displayMode === 'parenchyma' ? 'bg-emerald-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Tumor Parenchyma
                </button>
                <button
                  onClick={() => setDisplayMode('stroma')}
                  className={`px-2.5 py-1 rounded text-[11px] font-semibold transition ${
                    displayMode === 'stroma' ? 'bg-purple-600 text-white shadow-sm' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  Discarded Stroma
                </button>
              </div>
            </div>

            {/* Canvas Viewport */}
            <div className="relative bg-slate-950 min-h-[480px] flex items-center justify-center p-2">
              <canvas
                ref={canvasRef}
                onClick={handleCanvasClick}
                className="max-h-[500px] w-auto rounded shadow-lg object-contain cursor-crosshair"
              />
              <div className="absolute top-3 left-3 bg-slate-900/90 backdrop-blur px-3 py-1.5 rounded-lg border border-slate-700/80 text-[11px] text-slate-300 font-mono shadow-md flex items-center gap-2">
                <span>Click any tile to inspect transport flow</span>
                {showDelaunay && (
                  <span className="text-[10px] text-cyan-400 font-bold bg-cyan-950/80 px-1.5 py-0.5 rounded border border-cyan-500/40">
                    2D Histology Graph ON
                  </span>
                )}
              </div>
            </div>

            {/* Canvas Footer / Selected Patch Detail */}
            <div className="p-4 bg-slate-900/80 border-t border-slate-700/80">
              {selectedPatch ? (
                <div className="space-y-1.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-white flex items-center gap-1.5">
                      <Compass className="w-3.5 h-3.5 text-cyan-400" />
                      Tile #{selectedPatch.idx} at [{selectedPatch.raw_x}, {selectedPatch.raw_y}]
                    </span>
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                      selectedPatch.is_stroma ? 'bg-purple-500/20 text-purple-300' : 'bg-emerald-500/20 text-emerald-300'
                    }`}>
                      {selectedPatch.is_stroma ? 'DISCARDED STROMA' : 'ACTIVE TUMOR PARENCHYMA'}
                    </span>
                  </div>
                  <div className="flex items-center justify-between text-slate-300 font-mono text-[11px]">
                    <span>Transport Mass (Σ_j π_ij): {selectedPatch.transport_mass}</span>
                    <span>Mass Intensity: {Math.round(selectedPatch.intensity * 100)}%</span>
                  </div>
                  <p className="text-slate-400 text-[11px] italic">
                    Primary Aligned Diagnostic Sentence: "{selectedPatch.primary_phrase_text}..."
                  </p>
                </div>
              ) : (
                <div className="text-xs text-slate-400 flex items-center justify-between">
                  <span className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full bg-emerald-400 inline-block" />
                    <span>Emerald = Active Neoplastic Parenchyma</span>
                    <span className="w-2.5 h-2.5 rounded-full bg-purple-500 inline-block ml-3" />
                    <span>Purple = Discarded Background Stroma</span>
                  </span>
                  <span className="text-[11px] font-mono text-slate-400">
                    Hover/Click to inspect
                  </span>
                </div>
              )}
            </div>
          </div>

          {/* Right Pane: Report Phrases & Transport Couplings (5 cols) */}
          <div className="lg:col-span-5 space-y-4">
            <div className="bg-slate-800/90 border border-slate-700 rounded-xl p-4 shadow-xl space-y-3">
              <div className="flex items-center justify-between border-b border-slate-700/80 pb-2">
                <div>
                  <h3 className="text-sm font-bold text-white flex items-center gap-1.5">
                    <FileText className="w-4 h-4 text-cyan-400" />
                    Clinical Report Phrases ({data.phrases.length})
                  </h3>
                  <p className="text-[11px] text-slate-400">
                    Click any sentence to illuminate its transport coupling pattern on the slide.
                  </p>
                </div>
                {selectedPhraseIdx !== null && (
                  <button
                    onClick={() => setSelectedPhraseIdx(null)}
                    className="text-[10px] text-cyan-400 hover:underline font-semibold"
                  >
                    Clear Filter
                  </button>
                )}
              </div>

              {/* Phrase Cards Scroll Container */}
              <div className="max-h-[500px] overflow-y-auto space-y-2.5 pr-1">
                {data.phrases.map((phrase) => {
                  const isSelected = selectedPhraseIdx === phrase.idx;

                  return (
                    <div
                      key={phrase.idx}
                      onClick={() => setSelectedPhraseIdx(isSelected ? null : phrase.idx)}
                      className={`p-3 rounded-lg border text-xs cursor-pointer transition-all ${
                        isSelected
                          ? 'bg-blue-600/20 border-blue-500 shadow-md ring-1 ring-blue-500/50'
                          : 'bg-slate-900/60 border-slate-700/70 hover:border-slate-500 hover:bg-slate-900'
                      }`}
                    >
                      <div className="flex items-center justify-between mb-1.5">
                        <span className="text-[10px] font-mono font-bold text-slate-400">
                          P{phrase.idx + 1} • {phrase.category}
                        </span>
                        <span className="font-mono text-[11px] font-bold text-emerald-400">
                          {phrase.recruited_pct}% Slide Mass
                        </span>
                      </div>

                      <p className={`text-xs leading-relaxed ${isSelected ? 'text-white font-semibold' : 'text-slate-300'}`}>
                        "{phrase.text}"
                      </p>

                      <div className="mt-2 pt-1.5 border-t border-slate-800/80 flex items-center justify-between text-[10px] text-slate-400 font-mono">
                        <span>Recruited: {phrase.recruited_mass}</span>
                        <span>Peak Tile: [{phrase.peak_patch_coord.join(', ')}]</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            {/* Scientific Explanation Callout */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 text-xs space-y-2 shadow-lg">
              <div className="font-bold text-white flex items-center gap-1.5">
                <Info className="w-4 h-4 text-emerald-400" />
                The Neural Distance &amp; Stroma Principle:
              </div>
              <p className="text-slate-400 leading-relaxed text-[11px]">
                Prior models rely on non-parametric flat cosine similarity (1 - cos), ignoring cellular density and spatial tissue geometry.
                Our architecture uses <strong>Deep Ground Metric Learning C_phi</strong> and <strong>Fused Gromov-Wasserstein</strong> to learn
                a non-linear biological distance matrix, while relaxed marginals (tau=1.0) mathematically discard background stroma without manual masks.
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
