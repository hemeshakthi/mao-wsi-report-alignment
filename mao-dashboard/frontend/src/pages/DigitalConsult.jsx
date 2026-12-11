import React, { useState, useEffect, useRef } from 'react';
import { useSearchParams, useNavigate } from 'react-router-dom';
import {
  Users, Sparkles, Search, Compass, Microscope, RefreshCw,
  CheckCircle2, ArrowRight, ExternalLink, FileText, ChevronDown,
  ChevronUp, Crosshair, ShieldCheck, Activity, Layers, Sliders
} from 'lucide-react';

export default function DigitalConsult() {
  const [searchParams] = useSearchParams();
  const navigate = useNavigate();

  const initialCaseId = searchParams.get('caseId');
  const initialPatchIdx = searchParams.get('patchIdx');
  const initialNormX = searchParams.get('normX');
  const initialNormY = searchParams.get('normY');
  const autoSearchedRef = useRef(false);
  const isFirstMount = useRef(true);

  const [cases, setCases] = useState([]);
  const [queryMode, setQueryMode] = useState('patch'); // 'patch' or 'text'

  // Patch query state
  const [selectedCaseId, setSelectedCaseId] = useState('');
  const [selectedCase, setSelectedCase] = useState(null);
  const [activePatchIdx, setActivePatchIdx] = useState(0);
  const [clickedCoord, setClickedCoord] = useState(null);

  // Text query state
  const [textQuery, setTextQuery] = useState(
    'Invasive adenocarcinoma, moderately differentiated with irregular infiltrating malignant glands and cribriform architecture'
  );

  const [searching, setSearching] = useState(false);
  const [searchResults, setSearchResults] = useState(null);
  const [error, setError] = useState(null);
  const [expandedReportId, setExpandedReportId] = useState(null);

  const queryCanvasRef = useRef(null);

  const samplePresets = [
    {
      label: 'Adenocarcinoma (Glandular/Cribriform)',
      text: 'Invasive adenocarcinoma, moderately differentiated with irregular infiltrating malignant glands and cribriform architecture'
    },
    {
      label: 'Clear Cell Neoplasm (Clear Cytoplasm)',
      text: 'Clear cell renal cell carcinoma, malignant epithelial neoplasm with abundant clear cytoplasm and prominent nested architecture'
    },
    {
      label: 'Melanocytic Proliferation (Pigmented)',
      text: 'Malignant melanoma, invasive nodular atypical melanocytes with abundant melanin pigment, marked nuclear pleomorphism and prominent nucleoli'
    },
    {
      label: 'High-Grade Nuclear Atypia',
      text: 'High-grade carcinoma with marked nuclear pleomorphism, enlarged hyperchromatic nuclei, and brisk mitotic activity'
    }
  ];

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
          if (initialPatchIdx) {
            setActivePatchIdx(parseInt(initialPatchIdx, 10));
          }
          if (initialNormX && initialNormY) {
            setClickedCoord({
              norm_x: parseFloat(initialNormX),
              norm_y: parseFloat(initialNormY)
            });
          }
        }
      })
      .catch(err => {
        console.error('Error fetching cases:', err);
        setError('Could not connect to backend server at localhost:8000');
      });
  }, [initialCaseId, initialPatchIdx, initialNormX, initialNormY]);

  // 2. When selectedCaseId changes, load case details
  useEffect(() => {
    if (!selectedCaseId) return;
    const found = cases.find(c => c.id === selectedCaseId);
    setSelectedCase(found || null);
    if (!isFirstMount.current) {
      setClickedCoord(null);
    } else {
      isFirstMount.current = false;
    }
  }, [selectedCaseId, cases]);

  // 3. Render Query Canvas with crosshair on active patch
  useEffect(() => {
    if (!queryCanvasRef.current || !selectedCase || queryMode !== 'patch') return;

    const canvas = queryCanvasRef.current;
    const ctx = canvas.getContext('2d');
    const img = new Image();
    img.src = `http://localhost:8000${selectedCase.image_url}`;

    img.onload = () => {
      canvas.width = img.naturalWidth || 1500;
      canvas.height = img.naturalHeight || 1500;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      // If clicked coordinates exist, draw crosshair
      if (clickedCoord) {
        const kx = clickedCoord.norm_x * canvas.width;
        const ky = clickedCoord.norm_y * canvas.height;

        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.arc(kx, ky, 18, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.strokeStyle = '#06B6D4'; // Cyan
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.arc(kx, ky, 16, 0, 2 * Math.PI);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(kx - 24, ky); ctx.lineTo(kx + 24, ky);
        ctx.moveTo(kx, ky - 24); ctx.lineTo(kx, ky + 24);
        ctx.stroke();

        ctx.fillStyle = 'rgba(15, 23, 42, 0.9)';
        ctx.fillRect(kx + 22, ky - 14, 110, 24);
        ctx.strokeStyle = '#06B6D4';
        ctx.lineWidth = 1;
        ctx.strokeRect(kx + 22, ky - 14, 110, 24);

        ctx.fillStyle = '#FFFFFF';
        ctx.font = 'bold 11px monospace';
        ctx.fillText('QUERY LESION', kx + 28, ky + 2);
      }
    };
  }, [selectedCase, clickedCoord, queryMode]);

  // Canvas click handler to pick query patch
  const handleCanvasClick = (e) => {
    if (!queryCanvasRef.current || !selectedCase) return;
    const canvas = queryCanvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    const normX = Math.max(0.01, Math.min(0.99, clickX / rect.width));
    const normY = Math.max(0.01, Math.min(0.99, clickY / rect.height));

    setClickedCoord({ norm_x: normX, norm_y: normY });
  };

  // 4. Run Cross-Patient Search
  const executeSearch = async (overrideCoord) => {
    setSearching(true);
    setError(null);
    setExpandedReportId(null);

    const coordToUse = overrideCoord !== undefined ? overrideCoord : clickedCoord;

    const payload = queryMode === 'patch'
      ? {
          query_case_id: selectedCaseId,
          norm_x: coordToUse ? coordToUse.norm_x : undefined,
          norm_y: coordToUse ? coordToUse.norm_y : undefined,
          patch_idx: (!coordToUse) ? activePatchIdx : undefined,
          top_k: 5
        }
      : {
          text_query: textQuery,
          top_k: 5
        };

    try {
      const res = await fetch('http://localhost:8000/api/cross-patient-search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });

      if (!res.ok) {
        const errData = await res.json();
        throw new Error(errData.detail || 'Cross-patient search failed');
      }

      const data = await res.json();
      setSearchResults(data);

      // If patch query and no clicked coord yet, set it from query_meta
      if (data.query_meta?.norm_coord) {
        setClickedCoord({
          norm_x: data.query_meta.norm_coord[0],
          norm_y: data.query_meta.norm_coord[1]
        });
      }
    } catch (err) {
      console.error('CBIR search error:', err);
      setError(err.message);
    } finally {
      setSearching(false);
    }
  };

  const handleSearch = () => {
    executeSearch();
  };

  // Auto-search if navigating from Cockpit with clicked lesion coordinates
  useEffect(() => {
    if (selectedCase && initialNormX && initialNormY && !autoSearchedRef.current) {
      autoSearchedRef.current = true;
      executeSearch({
        norm_x: parseFloat(initialNormX),
        norm_y: parseFloat(initialNormY)
      });
    }
  }, [selectedCase, initialNormX, initialNormY]);

  return (
    <div className="space-y-6 pb-16 text-slate-200">
      {/* 1. Header Banner */}
      <div className="border-b border-slate-700/60 pb-5">
        <div className="flex flex-wrap items-center gap-2 mb-2">
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-500/20 text-indigo-300 border border-indigo-500/30 flex items-center gap-1">
            <Sparkles className="w-3 h-3" /> Nature PathChat DX Inspired
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-500/20 text-blue-300 border border-blue-500/30">
            Content-Based Histopathology Retrieval (CBIR)
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
            Virchow2 512-d Hypersphere Search
          </span>
        </div>
        <h1 className="text-3xl font-extrabold text-white tracking-tight flex items-center gap-3">
          <Users className="w-8 h-8 text-indigo-400" />
          Cross-Patient Histological Search &amp; Digital Consult
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-4xl">
          Search across the multi-patient TCGA repository to find histologically identical tissue patterns.
          Pathologists can click any suspicious lesion on an active slide or type a morphological description
          to retrieve verified patient cases with matching surgical pathology outcomes.
        </p>
      </div>

      {/* 2. Query Configuration Box */}
      <div className="bg-slate-800/90 border border-slate-700 rounded-xl p-5 shadow-xl space-y-4">
        {/* Mode Selector Tabs */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-700/80 pb-3">
          <div className="flex items-center gap-2 bg-slate-950 p-1 rounded-lg border border-slate-700">
            <button
              onClick={() => { setQueryMode('patch'); setSearchResults(null); }}
              className={`px-3 py-1.5 rounded-md text-xs font-bold transition flex items-center gap-1.5 ${
                queryMode === 'patch'
                  ? 'bg-blue-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <Crosshair className="w-3.5 h-3.5" />
              Search by Slide Lesion (Tissue-to-Tissue CBIR)
            </button>
            <button
              onClick={() => { setQueryMode('text'); setSearchResults(null); }}
              className={`px-3 py-1.5 rounded-md text-xs font-bold transition flex items-center gap-1.5 ${
                queryMode === 'text'
                  ? 'bg-indigo-600 text-white shadow-sm'
                  : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              Search by Histological Description (Text-to-Tissue CBIR)
            </button>
          </div>

          <button
            onClick={handleSearch}
            disabled={searching}
            className="flex items-center gap-2 px-5 py-2.5 rounded-lg bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white font-bold text-xs shadow-lg shadow-blue-600/30 transition disabled:opacity-50"
          >
            {searching ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin" />
                Scanning All TCGA Patient Patches...
              </>
            ) : (
              <>
                <Search className="w-4 h-4" />
                Search Database for Similar Patients
              </>
            )}
          </button>
        </div>

        {/* Patch Query Mode UI */}
        {queryMode === 'patch' && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
            <div className="lg:col-span-5 space-y-3">
              <div className="space-y-1">
                <label className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
                  Source Patient Case
                </label>
                <select
                  value={selectedCaseId}
                  onChange={(e) => setSelectedCaseId(e.target.value)}
                  className="w-full bg-slate-900 border border-slate-600 rounded-lg px-3 py-2 text-xs text-white font-medium focus:ring-2 focus:ring-blue-500"
                >
                  {cases.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.patient_id} — {c.organ} ({c.num_patches} patches)
                    </option>
                  ))}
                </select>
              </div>

              <div className="bg-slate-950/70 border border-slate-700/80 rounded-lg p-3 text-xs space-y-2">
                <div className="font-bold text-white flex items-center gap-1.5">
                  <Compass className="w-3.5 h-3.5 text-cyan-400" />
                  Target Lesion Selection:
                </div>
                <p className="text-slate-400 text-[11px]">
                  Click anywhere on the preview thumbnail to the right to place a target crosshair on a specific microscopic lesion.
                </p>
                {clickedCoord ? (
                  <div className="text-cyan-300 font-mono text-[11px] bg-slate-900 px-2 py-1 rounded border border-cyan-500/30 flex items-center justify-between">
                    <span>Selected Coord: [{Math.round(clickedCoord.norm_x * 100)}%, {Math.round(clickedCoord.norm_y * 100)}%]</span>
                    <span className="text-emerald-400 font-bold">Active Query</span>
                  </div>
                ) : (
                  <div className="text-amber-400 font-mono text-[11px] bg-slate-900 px-2 py-1 rounded border border-amber-500/30">
                    Defaulting to primary diagnostic lesion (Patch #0)
                  </div>
                )}
              </div>
            </div>

            <div className="lg:col-span-7">
              <div className="relative bg-slate-950 border border-slate-700 rounded-lg overflow-hidden flex items-center justify-center p-2">
                <canvas
                  ref={queryCanvasRef}
                  onClick={handleCanvasClick}
                  className="max-h-[220px] w-auto rounded object-contain cursor-crosshair hover:ring-1 hover:ring-cyan-400 transition"
                />
                <div className="absolute top-2 right-2 bg-slate-900/80 px-2 py-0.5 rounded text-[10px] text-slate-300 font-mono border border-slate-700">
                  Click Slide to Reposition Query
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Text Query Mode UI */}
        {queryMode === 'text' && (
          <div className="space-y-3">
            <div className="space-y-1">
              <label className="text-[11px] font-bold tracking-wider text-slate-400 uppercase">
                Histopathological Morphological Criteria Query
              </label>
              <textarea
                rows={2}
                value={textQuery}
                onChange={(e) => setTextQuery(e.target.value)}
                className="w-full bg-slate-950 border border-slate-700 rounded-lg p-3 text-xs text-white focus:outline-none focus:ring-2 focus:ring-indigo-500 font-sans"
              />
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[11px] font-bold text-slate-400">Quick Presets:</span>
              {samplePresets.map((sp, idx) => (
                <button
                  key={idx}
                  onClick={() => setTextQuery(sp.text)}
                  className="px-2.5 py-1 rounded-md text-[11px] font-medium bg-slate-700/60 hover:bg-slate-700 text-slate-300 border border-slate-600 transition"
                >
                  {sp.label}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>

      {error && (
        <div className="bg-red-950/60 border border-red-700/60 text-red-300 p-4 rounded-xl text-xs flex items-center gap-3">
          <ShieldCheck className="w-5 h-5 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {/* 3. Search Results Gallery */}
      {searchResults && (
        <div className="space-y-4">
          <div className="flex items-center justify-between border-b border-slate-700 pb-2">
            <div>
              <h2 className="text-lg font-bold text-white flex items-center gap-2">
                <ShieldCheck className="w-5 h-5 text-emerald-400" />
                Top Similar Patient Cases in Repository ({searchResults.results.length} Matches)
              </h2>
              <p className="text-xs text-slate-400">
                Searched across 8,909 microscopic patch embeddings in the Virchow2 512-d unit hypersphere.
              </p>
            </div>
            <span className="px-2.5 py-1 rounded-full text-xs font-bold bg-emerald-500/20 text-emerald-300 border border-emerald-500/30">
              Sub-second Retrieval
            </span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
            {searchResults.results.map((res, idx) => {
              const isExpanded = expandedReportId === res.case_id;

              return (
                <div
                  key={res.case_id}
                  className="bg-slate-800/90 border border-slate-700 rounded-xl overflow-hidden shadow-xl flex flex-col justify-between hover:border-slate-500 transition-all group"
                >
                  {/* Card Header */}
                  <div className="p-4 space-y-2 border-b border-slate-700/80 bg-slate-800/40">
                    <div className="flex items-center justify-between">
                      <span className="px-2 py-0.5 rounded text-[11px] font-extrabold bg-blue-500/20 text-blue-300 border border-blue-500/40">
                        #{idx + 1} Best Match
                      </span>
                      <span className="font-mono text-sm font-extrabold text-emerald-400">
                        {res.similarity_pct}% Match
                      </span>
                    </div>

                    <div>
                      <div className="text-base font-extrabold text-white group-hover:text-blue-300 transition">
                        {res.patient_id}
                      </div>
                      <div className="text-xs text-slate-300 font-semibold flex items-center gap-1.5 mt-0.5">
                        <span className="w-2 h-2 rounded-full bg-emerald-400" />
                        {res.organ}
                      </div>
                    </div>
                  </div>

                  {/* Thumbnail with Reticle */}
                  <div className="relative bg-slate-950 p-2 flex items-center justify-center min-h-[160px] border-b border-slate-800">
                    <img
                      src={`http://localhost:8000${res.image_url}`}
                      alt={res.patient_id}
                      className="max-h-[150px] w-auto rounded object-contain opacity-90 group-hover:opacity-100 transition"
                    />

                    {/* Target Crosshair on Matched Coordinate */}
                    <div
                      className="absolute w-6 h-6 -ml-3 -mt-3 rounded-full border-2 border-red-500 animate-pulse pointer-events-none"
                      style={{
                        left: `${Math.round(res.norm_coord[0] * 100)}%`,
                        top: `${Math.round(res.norm_coord[1] * 100)}%`
                      }}
                    >
                      <span className="absolute -top-4 -left-6 text-[9px] font-bold text-white bg-red-600 px-1 rounded">
                        MATCH
                      </span>
                    </div>
                  </div>

                  {/* Matched Finding from Patient Report */}
                  <div className="p-4 space-y-3 flex-1 flex flex-col justify-between">
                    <div className="space-y-1">
                      <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                        Aligned Surgical Pathology Finding:
                      </div>
                      <div className="text-xs text-slate-200 bg-slate-900/80 p-2.5 rounded-lg border border-slate-700/80 font-sans italic">
                        "{res.aligned_phrase}"
                      </div>
                    </div>

                    {/* Report Preview / Accordion */}
                    <div>
                      <button
                        onClick={() => setExpandedReportId(isExpanded ? null : res.case_id)}
                        className="text-[11px] font-semibold text-blue-400 hover:text-blue-300 flex items-center justify-between w-full pt-1"
                      >
                        <span>{isExpanded ? 'Hide Full Report' : 'Read Surgical Pathology Note'}</span>
                        {isExpanded ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                      </button>

                      {isExpanded && (
                        <div className="mt-2 p-2 bg-slate-950 text-[10px] text-slate-300 rounded border border-slate-800 max-h-36 overflow-y-auto font-mono">
                          {res.report_preview}
                        </div>
                      )}
                    </div>

                    {/* Navigation Link to Cockpit */}
                    <div className="pt-2 border-t border-slate-700/60 flex items-center justify-between text-xs">
                      <span className="text-[10px] text-slate-400 font-mono">
                        Coord: [{res.raw_coord[0]}, {res.raw_coord[1]}]
                      </span>
                      <button
                        onClick={() => navigate(`/?caseId=${res.case_id}`)}
                        className="flex items-center gap-1 text-xs font-bold text-indigo-400 hover:text-indigo-300 transition"
                        title="Open this patient slide in the Pathology Cockpit"
                      >
                        Open in Cockpit <ArrowRight className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
