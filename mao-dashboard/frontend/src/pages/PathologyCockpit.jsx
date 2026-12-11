import React, { useState, useEffect, useRef } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { 
  Flame, 
  ZoomIn, 
  ZoomOut, 
  RotateCcw, 
  FileText, 
  CheckCircle2, 
  Crosshair, 
  FileSearch, 
  Bot, 
  Send, 
  Sparkles, 
  X, 
  AlertCircle,
  HelpCircle,
  MousePointerClick,
  Sliders,
  Search,
  BarChart2,
  Cpu,
  Stethoscope,
  Users,
  Network
} from 'lucide-react';

export default function PathologyCockpit() {
  const [searchParams] = useSearchParams();
  const urlCaseId = searchParams.get('caseId');

  const [cases, setCases] = useState([]);
  const [selectedCaseId, setSelectedCaseId] = useState(null);
  const [caseDetails, setCaseDetails] = useState(null);
  const [selectedPhraseIdx, setSelectedPhraseIdx] = useState(0);
  const [groundingData, setGroundingData] = useState(null);
  const [mode, setMode] = useState('mao'); // 'mao' vs 'baseline'
  
  // Active Tab: 'report' | 'custom' | 'copilot' | 'inspector'
  const [activeTab, setActiveTab] = useState('report');

  // Full Report Modal
  const [showFullReportModal, setShowFullReportModal] = useState(false);
  const [fullReportData, setFullReportData] = useState(null);

  // Reverse grounding click indicator
  const [clickIndicator, setClickIndicator] = useState(null);

  // Custom Query Grounding state
  const [customQueryInput, setCustomQueryInput] = useState('');
  const [customActive, setCustomActive] = useState(false);

  // Copilot Chat state
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState('');
  const [chatLoading, setChatLoading] = useState(false);

  // Heatmap Tuning
  const [opacity, setOpacity] = useState(0.8);
  const [radius, setRadius] = useState(18);
  const [zoom, setZoom] = useState(1.0);
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const canvasRef = useRef(null);
  const imageRef = useRef(null);
  const containerRef = useRef(null);
  const chatBottomRef = useRef(null);

  // 1. Fetch available cases
  useEffect(() => {
    fetch('/api/cases')
      .then(res => res.json())
      .then(data => {
        if (data.cases && data.cases.length > 0) {
          setCases(data.cases);
          const target = urlCaseId && data.cases.some(c => c.id === urlCaseId)
            ? urlCaseId
            : data.cases[0].id;
          setSelectedCaseId(target);
        }
      })
      .catch(err => {
        console.error("Failed to load cases", err);
        setError("Could not connect to backend server. Make sure port 8000 is running.");
      });
  }, [urlCaseId]);

  // 2. Fetch case details when selectedCaseId changes
  useEffect(() => {
    if (!selectedCaseId) return;
    setLoading(true);
    setClickIndicator(null);
    setCustomActive(false);
    fetch(`/api/cases/${selectedCaseId}/details`)
      .then(res => res.json())
      .then(data => {
        setCaseDetails(data);
        const firstInformative = data.phrases.findIndex(p => p.is_informative);
        setSelectedPhraseIdx(firstInformative >= 0 ? firstInformative : 0);
        setZoom(1.0);

        setChatMessages([
          {
            role: 'assistant',
            text: `Hello! I am your **Multimodal Pathology Copilot** powered by Virchow2 and MAO Unbalanced Optimal Transport. I have loaded Case **${data.case.patient_id}** (${data.case.organ}). Ask me anything about the diagnosis, margins, grading, or click any region on the slide!`,
            groundingPhrase: null
          }
        ]);
      })
      .catch(err => {
        console.error("Failed to load case details", err);
        setError("Failed to load case details.");
      })
      .finally(() => setLoading(false));

    fetch(`/api/cases/${selectedCaseId}/full-report`)
      .then(res => res.json())
      .then(data => setFullReportData(data))
      .catch(err => console.error("Could not fetch full report", err));
  }, [selectedCaseId]);

  // 3. Compute grounding for standard phrase
  useEffect(() => {
    if (!selectedCaseId || caseDetails === null || customActive) return;
    setLoading(true);
    fetch(`/api/cases/${selectedCaseId}/ground`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        phrase_idx: selectedPhraseIdx,
        mode: mode,
        percentile_threshold: 85.0,
        epsilon: 0.05,
        tau1: 1.0,
        tau2: 1.0
      })
    })
      .then(res => res.json())
      .then(data => {
        setGroundingData(data);
      })
      .catch(err => {
        console.error("Grounding calculation failed", err);
      })
      .finally(() => setLoading(false));
  }, [selectedCaseId, selectedPhraseIdx, mode, caseDetails, customActive]);

  // 4. Custom query grounding
  const handleCustomGrounding = (customText) => {
    const q = customText || customQueryInput;
    if (!q.trim() || !selectedCaseId) return;

    setLoading(true);
    setCustomActive(true);

    fetch(`/api/cases/${selectedCaseId}/custom-ground`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        custom_query: q,
        mode: mode,
        percentile_threshold: 85.0
      })
    })
      .then(res => res.json())
      .then(data => {
        setGroundingData({
          ...data,
          has_grounding: true,
          phrase_text: data.custom_query,
          classification: { category: "Zero-Shot Custom Query", badge: "Custom" }
        });
      })
      .catch(err => console.error("Custom grounding failed", err))
      .finally(() => setLoading(false));
  };

  // 5. Render clean, localized heatmap onto Canvas
  useEffect(() => {
    if (!canvasRef.current || !imageRef.current || !groundingData) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const img = imageRef.current;

    canvas.width = img.clientWidth || 800;
    canvas.height = img.clientHeight || 800;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!showHeatmap || !groundingData.has_grounding || !groundingData.patches) return;

    ctx.save();
    ctx.globalAlpha = opacity;

    const patches = groundingData.patches;
    const patchRadius = Math.max(6, Math.round(radius * (canvas.width / 800)));

    patches.forEach(p => {
      if (p.intensity <= 0.01) return; // Clean transparent background

      const px = p.norm_x * canvas.width;
      const py = p.norm_y * canvas.height;

      const grad = ctx.createRadialGradient(px, py, 0, px, py, patchRadius * 2.0);

      if (mode === 'baseline') {
        grad.addColorStop(0, `rgba(234, 179, 8, ${p.intensity * 0.7})`);
        grad.addColorStop(0.5, `rgba(59, 130, 246, ${p.intensity * 0.35})`);
        grad.addColorStop(1, 'rgba(59, 130, 246, 0)');
      } else {
        grad.addColorStop(0, `rgba(255, 255, 255, ${Math.min(1.0, p.intensity * 1.3)})`);
        grad.addColorStop(0.25, `rgba(239, 68, 68, ${p.intensity * 0.95})`);
        grad.addColorStop(0.65, `rgba(245, 158, 11, ${p.intensity * 0.5})`);
        grad.addColorStop(1, 'rgba(245, 158, 11, 0)');
      }

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(px, py, patchRadius * 2.0, 0, Math.PI * 2);
      ctx.fill();
    });

    // Draw Crosshair for Rank 1 Peak
    if (groundingData.top_patches && groundingData.top_patches.length > 0) {
      const top = groundingData.top_patches[0];
      const pTop = patches[top.index];
      if (pTop && pTop.intensity > 0.05) {
        const tx = pTop.norm_x * canvas.width;
        const ty = pTop.norm_y * canvas.height;

        ctx.strokeStyle = '#22c55e';
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(tx, ty, patchRadius * 1.6, 0, Math.PI * 2);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(tx - patchRadius * 2.2, ty);
        ctx.lineTo(tx + patchRadius * 2.2, ty);
        ctx.moveTo(tx, ty - patchRadius * 2.2);
        ctx.lineTo(tx, ty + patchRadius * 2.2);
        ctx.stroke();
      }
    }

    // Draw Reverse Grounding Click Ring if active
    if (clickIndicator && canvas.width > 0) {
      const cx = clickIndicator.norm_x * canvas.width;
      const cy = clickIndicator.norm_y * canvas.height;

      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 3;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(cx, cy, patchRadius * 2.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.restore();
  }, [groundingData, opacity, radius, showHeatmap, mode, zoom, clickIndicator]);

  // 6. Handle Click on Whole Slide Image -> Reverse Grounding
  const handleImageClick = (e) => {
    if (!imageRef.current || !selectedCaseId) return;
    const rect = imageRef.current.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    const norm_x = Math.max(0, Math.min(1, clickX / rect.width));
    const norm_y = Math.max(0, Math.min(1, clickY / rect.height));

    fetch(`/api/cases/${selectedCaseId}/reverse-ground`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ norm_x, norm_y })
    })
      .then(res => res.json())
      .then(data => {
        setClickIndicator({
          norm_x: data.norm_x,
          norm_y: data.norm_y,
          matchedPhraseText: data.matched_phrase_text,
          coordinate: data.coordinate
        });
        setCustomActive(false);
        setSelectedPhraseIdx(data.matched_phrase_index);
      })
      .catch(err => console.error("Reverse grounding failed", err));
  };

  // 7. Send Copilot Query
  const sendCopilotQuery = (queryText) => {
    const q = queryText || chatInput;
    if (!q.trim() || !selectedCaseId) return;

    const userMsg = { role: 'user', text: q };
    setChatMessages(prev => [...prev, userMsg]);
    setChatInput('');
    setChatLoading(true);

    fetch(`/api/cases/${selectedCaseId}/copilot`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query: q })
    })
      .then(res => res.json())
      .then(data => {
        setChatMessages(prev => [
          ...prev, 
          {
            role: 'assistant',
            text: data.answer,
            groundedPhrase: data.grounded_phrase,
            groundedPhraseIdx: data.grounded_phrase_idx
          }
        ]);
        if (data.grounded_phrase_idx !== undefined) {
          setCustomActive(false);
          setSelectedPhraseIdx(data.grounded_phrase_idx);
        }
      })
      .catch(err => {
        console.error("Copilot query failed", err);
        setChatMessages(prev => [
          ...prev,
          { role: 'assistant', text: "Error connecting to clinical reasoning engine." }
        ]);
      })
      .finally(() => {
        setChatLoading(false);
        setTimeout(() => chatBottomRef.current?.scrollIntoView({ behavior: 'smooth' }), 100);
      });
  };

  const currentCase = cases.find(c => c.id === selectedCaseId);
  const currentPhraseObj = caseDetails && caseDetails.phrases[selectedPhraseIdx];

  const quickPrompts = [
    "What is the definitive diagnosis & subtype?",
    "Evaluate histologic grade and nuclear features",
    "Assess surgical margins and vascular invasion",
    "Describe non-neoplastic tissue changes"
  ];

  const sampleCustomQueries = [
    "Invasive adenocarcinoma with cellular atypia",
    "Tumor necrosis with apoptotic bodies",
    "Vascular emboli and perineural extension",
    "Dense chronic lymphocytic infiltration"
  ];

  return (
    <div className="space-y-6">
      {/* Top Banner / Case Selection & Actions */}
      <div className="bg-slate-800/80 backdrop-blur border border-slate-700 rounded-xl p-4 shadow-lg">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <div className="flex items-center space-x-2">
              <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                Log-Domain Unbalanced Sinkhorn
              </span>
              <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-500/10 text-blue-400 border border-blue-500/20">
                Virchow2 + BioClinicalBERT
              </span>
            </div>
            <h1 className="text-xl font-bold text-white mt-1">
              Dual-Pane Pathology Cockpit & Copilot
            </h1>
            <p className="text-xs text-slate-400">
              Interactive region-text alignment with bidirectional grounding, live custom queries, and clinical reasoning.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              onClick={() => setShowFullReportModal(true)}
              className="flex items-center space-x-1.5 px-3 py-2 rounded-lg bg-indigo-600/20 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-600/30 transition-all text-xs font-medium shadow-sm"
            >
              <FileSearch className="w-4 h-4 text-indigo-400" />
              <span>View Original Report</span>
            </button>

            {selectedCaseId && (
              <Link
                to={`/differential?caseId=${selectedCaseId}`}
                className="flex items-center space-x-1.5 px-3 py-2 rounded-lg bg-emerald-600/20 text-emerald-300 border border-emerald-500/30 hover:bg-emerald-600/30 transition-all text-xs font-medium shadow-sm"
                title="Evaluate competing diagnoses on this slide via Nature Medicine PRISM Zero-Shot OT"
              >
                <Stethoscope className="w-4 h-4 text-emerald-400" />
                <span>Zero-Shot Differential (PRISM)</span>
              </Link>
            )}

            {selectedCaseId && (
              <Link
                to={`/consult?caseId=${selectedCaseId}`}
                className="flex items-center space-x-1.5 px-3 py-2 rounded-lg bg-indigo-600/20 text-indigo-300 border border-indigo-500/30 hover:bg-indigo-600/30 transition-all text-xs font-medium shadow-sm"
                title="Search matching histology across all TCGA patient cohorts (Nature PathChat DX CBIR)"
              >
                <Users className="w-4 h-4 text-indigo-400" />
                <span>Digital Consult (CBIR)</span>
              </Link>
            )}

            {selectedCaseId && (
              <Link
                to={`/bipartite?caseId=${selectedCaseId}`}
                className="flex items-center space-x-1.5 px-3 py-2 rounded-lg bg-purple-600/20 text-purple-300 border border-purple-500/30 hover:bg-purple-600/30 transition-all text-xs font-medium shadow-sm"
                title="Inspect full bipartite optimal transport coupling and stroma discarding (NeurIPS / CVPR OT Sandbox)"
              >
                <Network className="w-4 h-4 text-purple-400" />
                <span>OT Sandbox &amp; Stroma</span>
              </Link>
            )}

            <div className="flex items-center space-x-2">
              <label className="text-xs font-medium text-slate-300">Case:</label>
              <select
                value={selectedCaseId || ''}
                onChange={(e) => setSelectedCaseId(e.target.value)}
                className="bg-slate-900 border border-slate-600 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
              >
                {cases.map((c, i) => (
                  <option key={c.id} value={c.id}>
                    #{i+1}: {c.patient_id} ({c.organ}) — {c.num_patches} patches
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 text-red-400 p-4 rounded-xl text-sm">
          {error}
        </div>
      )}

      {/* Main Dual-Pane Cockpit */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        
        {/* LEFT PANE: Whole Slide Viewer & Canvas (7 cols) */}
        <div className="lg:col-span-7 space-y-4">
          <div className="bg-slate-800/80 border border-slate-700 rounded-xl overflow-hidden shadow-xl flex flex-col">
            
            {/* Viewer Header */}
            <div className="px-4 py-3 bg-slate-800 border-b border-slate-700 flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center space-x-2">
                <Flame className="w-5 h-5 text-amber-400" />
                <span className="font-semibold text-sm text-white">Whole Slide Microscopic Field</span>
                {currentCase && (
                  <span className="text-xs px-2 py-0.5 rounded bg-slate-700 text-slate-300">
                    {currentCase.organ}
                  </span>
                )}
              </div>

              {/* MAO vs Baseline Toggle */}
              <div className="flex items-center bg-slate-900 p-1 rounded-lg border border-slate-700 text-xs">
                <button
                  onClick={() => setMode('mao')}
                  className={`px-3 py-1 rounded-md font-medium transition-all ${
                    mode === 'mao' 
                      ? 'bg-blue-600 text-white shadow' 
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Unbalanced Optimal Transport: Sharp tumor focus with normal tissue suppression"
                >
                  MAO (Unbalanced OT)
                </button>
                <button
                  onClick={() => setMode('baseline')}
                  className={`px-3 py-1 rounded-md font-medium transition-all ${
                    mode === 'baseline' 
                      ? 'bg-amber-600 text-white shadow' 
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                  title="Attention-Pooled InfoNCE: Standard diffuse baseline"
                >
                  Baseline (InfoNCE)
                </button>
              </div>

              {/* Zoom Controls */}
              <div className="flex items-center space-x-1">
                <button 
                  onClick={() => setZoom(prev => Math.max(0.7, prev - 0.2))}
                  className="p-1.5 rounded hover:bg-slate-700 text-slate-300"
                  title="Zoom Out"
                >
                  <ZoomOut className="w-4 h-4" />
                </button>
                <span className="text-xs text-slate-400 font-mono w-12 text-center">
                  {Math.round(zoom * 100)}%
                </span>
                <button 
                  onClick={() => setZoom(prev => Math.min(2.5, prev + 0.2))}
                  className="p-1.5 rounded hover:bg-slate-700 text-slate-300"
                  title="Zoom In"
                >
                  <ZoomIn className="w-4 h-4" />
                </button>
                <button 
                  onClick={() => setZoom(1.0)}
                  className="p-1.5 rounded hover:bg-slate-700 text-slate-300"
                  title="Reset Zoom"
                >
                  <RotateCcw className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Click-to-Query Helper Alert */}
            <div className="bg-slate-900/90 px-4 py-1.5 border-b border-slate-800 text-[11px] text-slate-400 flex items-center justify-between">
              <span className="flex items-center space-x-1.5">
                <MousePointerClick className="w-3.5 h-3.5 text-sky-400" />
                <span>Tip: <strong>Click anywhere on the tissue</strong> to locate its corresponding diagnostic finding in the report!</span>
              </span>
              {clickIndicator && (
                <div className="flex items-center space-x-2">
                  <span className="text-sky-300 font-mono text-[10px]">
                    Clicked: [{clickIndicator.coordinate.join(', ')}]
                  </span>
                  <Link
                    to={`/consult?caseId=${selectedCaseId}&normX=${clickIndicator.norm_x}&normY=${clickIndicator.norm_y}`}
                    className="inline-flex items-center space-x-1 px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 border border-sky-500/40 hover:bg-sky-500/30 text-[10px] font-semibold transition-all"
                    title="Search across all 9 TCGA patients for matching histology to this lesion"
                  >
                    <Users className="w-3 h-3 text-sky-400" />
                    <span>Consult Similar Patients &rarr;</span>
                  </Link>
                </div>
              )}
            </div>

            {/* Viewport Area */}
            <div 
              ref={containerRef}
              className="relative w-full h-[520px] bg-slate-950 flex items-center justify-center overflow-auto p-2"
            >
              {currentCase ? (
                <div 
                  className="relative transition-transform duration-150 origin-center cursor-crosshair"
                  style={{ transform: `scale(${zoom})` }}
                  onClick={handleImageClick}
                >
                  <img
                    ref={imageRef}
                    src={currentCase.image_url}
                    alt={currentCase.patient_id}
                    className="max-h-[500px] w-auto object-contain rounded shadow-2xl select-none"
                    onLoad={() => {
                      if (canvasRef.current && imageRef.current) {
                        canvasRef.current.width = imageRef.current.clientWidth;
                        canvasRef.current.height = imageRef.current.clientHeight;
                      }
                    }}
                  />
                  <canvas
                    ref={canvasRef}
                    className="absolute inset-0 pointer-events-none"
                  />
                </div>
              ) : (
                <div className="text-slate-500 text-sm">No slide selected</div>
              )}

              {loading && (
                <div className="absolute top-4 right-4 bg-slate-900/90 border border-slate-700 px-3 py-1.5 rounded-full flex items-center space-x-2 text-xs text-blue-400 shadow-xl">
                  <div className="w-3 h-3 border-2 border-blue-400 border-t-transparent rounded-full animate-spin"></div>
                  <span>Solving Log-Domain Sinkhorn...</span>
                </div>
              )}
            </div>

            {/* Heatmap Controls Bar */}
            <div className="px-4 py-3 bg-slate-850 border-t border-slate-700/80 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-300">
              <div className="flex items-center space-x-4">
                <label className="flex items-center space-x-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showHeatmap}
                    onChange={(e) => setShowHeatmap(e.target.checked)}
                    className="rounded bg-slate-900 border-slate-700 text-blue-600 focus:ring-0"
                  />
                  <span>Show Heatmap</span>
                </label>

                <div className="flex items-center space-x-2">
                  <span>Opacity:</span>
                  <input
                    type="range"
                    min="0.1"
                    max="1.0"
                    step="0.05"
                    value={opacity}
                    onChange={(e) => setOpacity(parseFloat(e.target.value))}
                    className="w-20 accent-blue-500"
                  />
                  <span className="font-mono text-slate-400">{Math.round(opacity * 100)}%</span>
                </div>

                <div className="flex items-center space-x-2">
                  <span>Radius:</span>
                  <input
                    type="range"
                    min="8"
                    max="36"
                    step="2"
                    value={radius}
                    onChange={(e) => setRadius(parseInt(e.target.value))}
                    className="w-20 accent-blue-500"
                  />
                  <span className="font-mono text-slate-400">{radius}px</span>
                </div>
              </div>

              {/* Grounding Status / Coordinate Badge */}
              {groundingData && (
                <div>
                  {groundingData.has_grounding && groundingData.top_patches && groundingData.top_patches[0] ? (
                    <div className="flex items-center space-x-1.5 text-emerald-400 bg-emerald-500/10 border border-emerald-500/20 px-2.5 py-1 rounded-md">
                      <Crosshair className="w-3.5 h-3.5" />
                      <span>Cancer Focus:</span>
                      <span className="font-mono font-bold">
                        [{groundingData.top_patches[0].coordinate.join(', ')}]
                      </span>
                    </div>
                  ) : (
                    <div className="flex items-center space-x-1 text-slate-400 bg-slate-800 border border-slate-700 px-2.5 py-1 rounded-md text-[11px]">
                      <Info className="w-3.5 h-3.5 text-slate-400" />
                      <span>Header / Non-Histological Text (No Coordinate)</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Mathematical Proof Metrics Bar */}
          {groundingData && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="bg-slate-800/60 border border-slate-700/60 p-3 rounded-xl">
                <div className="text-xs text-slate-400">Total Transported Mass</div>
                <div className="text-lg font-bold text-white font-mono mt-0.5">
                  {groundingData.metrics.total_mass}
                </div>
                <div className="text-[10px] text-slate-500">Unbalanced Mass Relaxation</div>
              </div>

              <div className="bg-slate-800/60 border border-slate-700/60 p-3 rounded-xl">
                <div className="text-xs text-slate-400">Sinkhorn Iterations</div>
                <div className="text-lg font-bold text-emerald-400 font-mono mt-0.5">
                  {groundingData.metrics.iterations} iters
                </div>
                <div className="text-[10px] text-slate-500">Log-Domain Convergence</div>
              </div>

              <div className="bg-slate-800/60 border border-slate-700/60 p-3 rounded-xl">
                <div className="text-xs text-slate-400">Coupling Entropy H(π)</div>
                <div className="text-lg font-bold text-amber-400 font-mono mt-0.5">
                  {groundingData.metrics.entropy || "N/A"}
                </div>
                <div className="text-[10px] text-slate-500">Regularization Weight ε=0.05</div>
              </div>

              <div className="bg-slate-800/60 border border-slate-700/60 p-3 rounded-xl">
                <div className="text-xs text-slate-400">Patch Dimension</div>
                <div className="text-lg font-bold text-blue-400 font-mono mt-0.5">
                  512-d
                </div>
                <div className="text-[10px] text-slate-500">Virchow2 Projected</div>
              </div>
            </div>
          )}
        </div>

        {/* RIGHT PANE: Multi-Tab Clinical Panel (5 cols) */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bg-slate-800/80 border border-slate-700 rounded-xl p-4 shadow-xl flex flex-col h-[650px]">
            
            {/* Tab Navigation */}
            <div className="flex items-center justify-between pb-3 border-b border-slate-700">
              <div className="flex items-center space-x-1 bg-slate-900 p-1 rounded-lg border border-slate-700 overflow-x-auto">
                <button
                  onClick={() => setActiveTab('report')}
                  className={`flex items-center space-x-1 px-2.5 py-1.5 rounded-md text-xs font-semibold transition-all whitespace-nowrap ${
                    activeTab === 'report' ? 'bg-blue-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <FileText className="w-3.5 h-3.5" />
                  <span>Report</span>
                </button>

                <button
                  onClick={() => setActiveTab('custom')}
                  className={`flex items-center space-x-1 px-2.5 py-1.5 rounded-md text-xs font-semibold transition-all whitespace-nowrap ${
                    activeTab === 'custom' ? 'bg-emerald-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Search className="w-3.5 h-3.5" />
                  <span>Zero-Shot Query</span>
                </button>

                <button
                  onClick={() => setActiveTab('copilot')}
                  className={`flex items-center space-x-1 px-2.5 py-1.5 rounded-md text-xs font-semibold transition-all whitespace-nowrap ${
                    activeTab === 'copilot' ? 'bg-indigo-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Bot className="w-3.5 h-3.5" />
                  <span>AI Copilot</span>
                </button>

                <button
                  onClick={() => setActiveTab('inspector')}
                  className={`flex items-center space-x-1 px-2.5 py-1.5 rounded-md text-xs font-semibold transition-all whitespace-nowrap ${
                    activeTab === 'inspector' ? 'bg-amber-600 text-white shadow' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <BarChart2 className="w-3.5 h-3.5" />
                  <span>OT Inspector</span>
                </button>
              </div>

              <span className="text-xs text-slate-400 font-mono">
                {caseDetails ? `${caseDetails.phrases.length} phrases` : ''}
              </span>
            </div>

            {/* TAB 1: Grounded Diagnostic Report */}
            {activeTab === 'report' && (
              <div className="flex-1 flex flex-col overflow-hidden pt-2">
                <div className="text-xs text-slate-400 pb-2">
                  Select any diagnostic sentence below. Non-informative headers are clearly identified:
                </div>

                <div className="flex-1 overflow-y-auto space-y-2 pr-1 custom-scrollbar">
                  {caseDetails && caseDetails.phrases.map((phraseObj) => {
                    const idx = phraseObj.index;
                    const isSelected = selectedPhraseIdx === idx && !customActive;
                    const isInformative = phraseObj.is_informative;

                    return (
                      <div
                        key={idx}
                        onClick={() => { setCustomActive(false); setSelectedPhraseIdx(idx); }}
                        className={`p-3 rounded-lg border text-xs cursor-pointer transition-all duration-150 relative ${
                          isSelected
                            ? isInformative
                              ? 'bg-blue-600/15 border-blue-500 text-white shadow-md'
                              : 'bg-slate-800 border-slate-500 text-slate-200'
                            : isInformative
                              ? 'bg-slate-900/70 border-slate-800 text-slate-300 hover:border-slate-600 hover:bg-slate-800/40'
                              : 'bg-slate-950/40 border-slate-900 text-slate-500 hover:text-slate-400'
                        }`}
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="flex items-center space-x-1.5">
                            <span className={`inline-block font-mono text-[10px] px-1.5 py-0.5 rounded ${
                              isSelected ? 'bg-blue-500 text-white font-bold' : 'bg-slate-800 text-slate-400'
                            }`}>
                              #{idx + 1}
                            </span>
                            <span className={`text-[10px] px-2 py-0.5 rounded-full font-medium ${
                              phraseObj.category === 'Primary Diagnosis' ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/30' :
                              phraseObj.category === 'Histologic Grade' ? 'bg-purple-500/20 text-purple-300 border border-purple-500/30' :
                              phraseObj.category === 'Margins & Invasions' ? 'bg-amber-500/20 text-amber-300 border border-amber-500/30' :
                              phraseObj.category === 'Non-Neoplastic Tissue' ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/30' :
                              isInformative ? 'bg-blue-500/10 text-blue-300 border border-blue-500/20' :
                              'bg-slate-800 text-slate-500 border border-slate-700/50'
                            }`}>
                              {phraseObj.category}
                            </span>
                          </div>

                          {isSelected && (
                            <CheckCircle2 className="w-4 h-4 text-blue-400 shrink-0" />
                          )}
                        </div>

                        <p className="mt-2 leading-relaxed">
                          {phraseObj.text}
                        </p>

                        {isSelected && (
                          <div className="mt-2.5 pt-2 border-t border-slate-700/60 text-[11px]">
                            {isInformative && groundingData && groundingData.top_patches && groundingData.top_patches[0] ? (
                              <div className="flex items-center justify-between text-blue-300">
                                <span className="flex items-center space-x-1">
                                  <Crosshair className="w-3 h-3 text-emerald-400" />
                                  <span>Peak Focus: [{groundingData.top_patches[0].coordinate.join(', ')}]</span>
                                </span>
                                <span className="font-mono text-emerald-400">
                                  OT Mass: {groundingData.top_patches[0].raw_mass.toExponential(2)}
                                </span>
                              </div>
                            ) : (
                              <div className="text-slate-400 flex items-center space-x-1.5 text-[11px]">
                                <AlertCircle className="w-3.5 h-3.5 text-slate-500" />
                                <span>Section Header: Non-histological string (no tissue coordinate placed).</span>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}

            {/* TAB 2: Live Zero-Shot Custom Query */}
            {activeTab === 'custom' && (
              <div className="flex-1 flex flex-col overflow-hidden pt-2 space-y-4">
                <div className="text-xs text-slate-400 leading-relaxed">
                  Type <strong>any arbitrary clinical finding</strong>. BioClinicalBERT will embed it live offline, project it into the 512-d shared space, and run Sinkhorn to locate matching tissue:
                </div>

                <div className="space-y-2">
                  <div className="text-[11px] font-semibold text-slate-300 flex items-center space-x-1">
                    <Sparkles className="w-3.5 h-3.5 text-amber-400" />
                    <span>Quick Test Queries:</span>
                  </div>
                  <div className="grid grid-cols-1 gap-1.5">
                    {sampleCustomQueries.map((sq, i) => (
                      <button
                        key={i}
                        onClick={() => { setCustomQueryInput(sq); handleCustomGrounding(sq); }}
                        className="text-left text-xs p-2 rounded bg-slate-900 border border-slate-700/80 hover:border-emerald-500/50 text-slate-300 hover:text-white transition-all"
                      >
                        "{sq}"
                      </button>
                    ))}
                  </div>
                </div>

                <form onSubmit={(e) => { e.preventDefault(); handleCustomGrounding(); }} className="space-y-2">
                  <textarea
                    rows={3}
                    value={customQueryInput}
                    onChange={(e) => setCustomQueryInput(e.target.value)}
                    placeholder="Enter custom diagnostic query (e.g. 'Invasive carcinoma with nuclear pleomorphism')..."
                    className="w-full bg-slate-900 border border-slate-700 rounded-lg p-2.5 text-xs text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-emerald-500"
                  />
                  <button
                    type="submit"
                    disabled={loading || !customQueryInput.trim()}
                    className="w-full py-2 rounded-lg bg-emerald-600 text-white font-semibold text-xs hover:bg-emerald-500 disabled:opacity-50 transition-all flex items-center justify-center space-x-1.5 shadow-lg shadow-emerald-600/20"
                  >
                    <Search className="w-3.5 h-3.5" />
                    <span>Ground Custom Query On Slide</span>
                  </button>
                </form>

                {customActive && groundingData && (
                  <div className="p-3 bg-emerald-500/10 border border-emerald-500/30 rounded-xl space-y-2">
                    <div className="text-xs font-bold text-emerald-400 flex items-center space-x-1.5">
                      <CheckCircle2 className="w-4 h-4" />
                      <span>Zero-Shot Grounding Active</span>
                    </div>
                    <p className="text-xs text-slate-300 font-mono">
                      Query: "{groundingData.custom_query}"
                    </p>
                    {groundingData.top_patches && groundingData.top_patches[0] && (
                      <div className="text-xs text-emerald-300 font-mono">
                        Target Focus: [{groundingData.top_patches[0].coordinate.join(', ')}]
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {/* TAB 3: AI Pathology Copilot */}
            {activeTab === 'copilot' && (
              <div className="flex-1 flex flex-col overflow-hidden pt-2">
                <div className="text-xs text-slate-400 pb-2">
                  Ask clinical questions. The Copilot reasons over the WSI embeddings and highlights findings on the slide:
                </div>

                <div className="grid grid-cols-2 gap-1.5 mb-3">
                  {quickPrompts.map((qp, i) => (
                    <button
                      key={i}
                      onClick={() => sendCopilotQuery(qp)}
                      className="text-left text-[11px] p-2 rounded-lg bg-slate-900/90 border border-slate-700/80 hover:border-blue-500/50 text-slate-300 hover:text-white transition-all flex items-start space-x-1.5"
                    >
                      <Sparkles className="w-3 h-3 text-amber-400 shrink-0 mt-0.5" />
                      <span className="line-clamp-2">{qp}</span>
                    </button>
                  ))}
                </div>

                <div className="flex-1 overflow-y-auto space-y-3 p-3 bg-slate-900/50 rounded-lg border border-slate-800 custom-scrollbar">
                  {chatMessages.map((msg, i) => (
                    <div
                      key={i}
                      className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}
                    >
                      <div className={`max-w-[90%] p-3 rounded-xl text-xs leading-relaxed ${
                        msg.role === 'user'
                          ? 'bg-blue-600 text-white rounded-br-none'
                          : 'bg-slate-800 border border-slate-700 text-slate-200 rounded-bl-none shadow-md'
                      }`}>
                        <div className="font-semibold text-[10px] text-slate-400 mb-1 flex items-center space-x-1">
                          {msg.role === 'user' ? <span>Pathologist</span> : <><Bot className="w-3 h-3 text-indigo-400" /><span>MAO Pathology Copilot</span></>}
                        </div>
                        <p className="whitespace-pre-line">{msg.text}</p>

                        {msg.groundedPhrase && (
                          <div className="mt-2 pt-1.5 border-t border-slate-700 text-[10px] text-emerald-400 flex items-center space-x-1">
                            <Crosshair className="w-3 h-3" />
                            <span>Grounded in Slide: <em>"{msg.groundedPhrase.slice(0, 50)}..."</em></span>
                          </div>
                        )}
                      </div>
                    </div>
                  ))}
                  {chatLoading && (
                    <div className="flex items-center space-x-2 text-xs text-slate-400 p-2">
                      <div className="w-2.5 h-2.5 bg-blue-400 rounded-full animate-pulse"></div>
                      <span>Copilot reasoning over WSI embeddings...</span>
                    </div>
                  )}
                  <div ref={chatBottomRef} />
                </div>

                <form 
                  onSubmit={(e) => { e.preventDefault(); sendCopilotQuery(); }}
                  className="mt-3 flex items-center space-x-2"
                >
                  <input
                    type="text"
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    placeholder="Ask about histology, margin status, subtype..."
                    className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-3 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-blue-500"
                  />
                  <button
                    type="submit"
                    disabled={chatLoading || !chatInput.trim()}
                    className="p-2 rounded-lg bg-blue-600 text-white hover:bg-blue-500 disabled:opacity-50 transition-all"
                  >
                    <Send className="w-4 h-4" />
                  </button>
                </form>
              </div>
            )}

            {/* TAB 4: Optimal Transport Matrix Inspector */}
            {activeTab === 'inspector' && (
              <div className="flex-1 flex flex-col overflow-y-auto space-y-4 pt-2 pr-1 custom-scrollbar">
                <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-3 space-y-2">
                  <h4 className="font-bold text-xs text-white flex items-center space-x-1.5">
                    <Cpu className="w-4 h-4 text-amber-400" />
                    <span>MAO Mathematical Formulation</span>
                  </h4>
                  <div className="bg-slate-950 p-2.5 rounded font-mono text-[11px] text-amber-300 overflow-x-auto">
                    D(μ, ν) = min_π [ ⟨π, C⟩ + ε H(π) + τ₁ KL(π1 || μ) + τ₂ KL(πᵀ1 || ν) ]
                  </div>
                  <p className="text-[11px] text-slate-400 leading-relaxed">
                    Unlike InfoNCE which assumes every patch has a positive pair, MAO uses <strong>Unbalanced Optimal Transport</strong> with soft marginal penalties (τ₁, τ₂), mathematically permitting the model to leave normal healthy stroma untransported.
                  </p>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="bg-slate-900/70 border border-slate-800 p-2.5 rounded-lg">
                    <div className="text-slate-400 text-[10px]">Mass Relaxation (τ₁, τ₂)</div>
                    <div className="font-mono font-bold text-white text-sm mt-0.5">1.0 / 1.0</div>
                    <div className="text-[10px] text-emerald-400">Unbalanced Permitted</div>
                  </div>

                  <div className="bg-slate-900/70 border border-slate-800 p-2.5 rounded-lg">
                    <div className="text-slate-400 text-[10px]">Regularization (ε)</div>
                    <div className="font-mono font-bold text-white text-sm mt-0.5">0.05</div>
                    <div className="text-[10px] text-amber-400">Sharp Coupling Limit</div>
                  </div>
                </div>

                {/* Phrase Coupling Mass Distribution List */}
                <div className="space-y-1.5">
                  <div className="text-[11px] font-semibold text-slate-300">
                    Phrase Transport Mass Allocations:
                  </div>
                  <div className="space-y-1.5 max-h-[220px] overflow-y-auto custom-scrollbar">
                    {caseDetails && caseDetails.phrases.slice(0, 10).map((p, i) => (
                      <div key={i} className="bg-slate-900/90 border border-slate-800/80 p-2 rounded text-[11px] flex items-center justify-between">
                        <span className="truncate max-w-[200px] text-slate-300 font-mono">
                          #{i+1}: {p.text}
                        </span>
                        <span className={`text-[10px] px-1.5 py-0.5 rounded font-bold ${
                          p.is_informative ? 'bg-emerald-500/20 text-emerald-300' : 'bg-slate-800 text-slate-500'
                        }`}>
                          {p.badge}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {/* Patient Footer */}
            {currentCase && (
              <div className="pt-3 border-t border-slate-700/80 mt-2 text-xs text-slate-400 flex items-center justify-between">
                <span>Case: <span className="font-mono text-slate-200">{currentCase.patient_id}</span></span>
                <span>Diagnosis: <span className="text-slate-200 font-semibold">{currentCase.organ}</span></span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* FULL ORIGINAL PATHOLOGY REPORT MODAL */}
      {showFullReportModal && fullReportData && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-700 rounded-2xl max-w-3xl w-full max-h-[85vh] flex flex-col shadow-2xl overflow-hidden animate-in fade-in zoom-in-95 duration-150">
            <div className="px-6 py-4 bg-slate-800/90 border-b border-slate-700 flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <FileText className="w-5 h-5 text-indigo-400" />
                <h3 className="font-bold text-white text-base">
                  Official Surgical Pathology Report
                </h3>
              </div>
              <button
                onClick={() => setShowFullReportModal(false)}
                className="p-1.5 rounded-lg hover:bg-slate-700 text-slate-400 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="p-6 overflow-y-auto space-y-4 font-mono text-xs text-slate-300 leading-relaxed custom-scrollbar bg-slate-950/60">
              <div className="border border-slate-800 rounded-lg p-4 bg-slate-900/60 space-y-2 text-slate-300">
                <div className="flex justify-between border-b border-slate-800 pb-2">
                  <span><strong>PATIENT ID:</strong> {fullReportData.patient_id}</span>
                  <span><strong>ORGAN SITE:</strong> {fullReportData.organ}</span>
                </div>
                <div className="flex justify-between border-b border-slate-800 pb-2">
                  <span><strong>SPECIMEN:</strong> Whole Slide Biopsy / Resection</span>
                  <span><strong>SOURCE ARCHIVE:</strong> The Cancer Genome Atlas (TCGA)</span>
                </div>
              </div>

              <div>
                <h4 className="font-sans font-bold text-white text-sm uppercase tracking-wide border-b border-slate-700 pb-1 mb-2">
                  Unabridged Clinical Diagnostic Text
                </h4>
                <div className="bg-slate-900 p-4 rounded-lg border border-slate-800 whitespace-pre-line text-slate-300 leading-relaxed">
                  {fullReportData.full_report}
                </div>
              </div>
            </div>

            <div className="px-6 py-3 bg-slate-800 border-t border-slate-700 flex items-center justify-between text-xs text-slate-400">
              <span>Verified Machine-Readable Pathology Record</span>
              <button
                onClick={() => setShowFullReportModal(false)}
                className="px-4 py-1.5 rounded-lg bg-blue-600 text-white font-medium hover:bg-blue-500"
              >
                Close Document
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
