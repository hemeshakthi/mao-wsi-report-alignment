import React, { useEffect, useState } from 'react';
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { FileSearch, Sparkles, Database, Layers, Info } from 'lucide-react';

export default function EmbeddingSpace() {
  const [cases, setCases] = useState([]);
  const [selectedCaseId, setSelectedCaseId] = useState(null);
  const [latentData, setLatentData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch('/api/cases')
      .then(res => res.json())
      .then(data => {
        if (data.cases && data.cases.length > 0) {
          setCases(data.cases);
          setSelectedCaseId(data.cases[0].id);
        }
      })
      .catch(err => {
        console.error("Failed to load cases", err);
        setError("Could not connect to backend server.");
      });
  }, []);

  useEffect(() => {
    if (!selectedCaseId) return;
    setLoading(true);
    fetch(`/api/cases/${selectedCaseId}/latent-space`)
      .then(res => res.json())
      .then(data => {
        setLatentData(data);
      })
      .catch(err => {
        console.error("Failed to load latent space", err);
        setError("Could not load latent space data.");
      })
      .finally(() => setLoading(false));
  }, [selectedCaseId]);

  const currentCase = cases.find(c => c.id === selectedCaseId);

  const CustomTooltip = ({ active, payload }) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      return (
        <div className="bg-slate-900 border border-slate-700 p-3 rounded-lg shadow-xl text-xs max-w-xs space-y-1 z-50">
          <div className="font-bold flex items-center space-x-1.5">
            <span className={`w-2.5 h-2.5 rounded-full ${data.type === 'Clinical Phrase' ? 'bg-amber-400' : 'bg-blue-400'}`}></span>
            <span className="text-white">{data.type}</span>
          </div>
          {data.type === 'Clinical Phrase' ? (
            <>
              <p className="text-slate-300 italic">"{data.text}"</p>
              <div className="text-[10px] text-amber-300 font-semibold">{data.category}</div>
            </>
          ) : (
            <div className="text-slate-300 font-mono">
              Coordinates: [{data.coord ? data.coord.join(', ') : 'N/A'}]
            </div>
          )}
          <div className="text-[10px] text-slate-500 font-mono">
            PCA: ({data.x.toFixed(3)}, {data.y.toFixed(3)})
          </div>
        </div>
      );
    }
    return null;
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="bg-slate-800/80 backdrop-blur border border-slate-700 rounded-xl p-4 shadow-lg flex flex-col md:flex-row md:items-center md:justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-500/10 text-blue-400 border border-blue-500/20">
              512-Dimensional Shared Latent Space
            </span>
            <span className="inline-flex items-center px-2.5 py-0.5 rounded-full text-xs font-semibold bg-amber-500/10 text-amber-400 border border-amber-500/20">
              Principal Component Analysis (PCA)
            </span>
          </div>
          <h2 className="text-xl font-bold text-white mt-1">Cross-Modal Latent Embedding Space</h2>
          <p className="text-xs text-slate-400">
            Direct visualization of Virchow2 patch features and BioClinicalBERT phrase features aligned in the learned 512-d metric space.
          </p>
        </div>

        <div className="flex items-center space-x-2">
          <label className="text-xs font-medium text-slate-300">Case:</label>
          <select 
            className="bg-slate-900 border border-slate-600 rounded-lg px-3 py-2 text-xs text-white focus:outline-none focus:ring-2 focus:ring-blue-500"
            value={selectedCaseId || ''}
            onChange={(e) => setSelectedCaseId(e.target.value)}
          >
            {cases.map((s, i) => (
              <option key={s.id} value={s.id}>
                #{i+1}: {s.patient_id} ({s.organ})
              </option>
            ))}
          </select>
        </div>
      </div>

      {error && (
        <div className="bg-red-500/10 border border-red-500/30 text-red-400 p-4 rounded-xl text-sm">
          {error}
        </div>
      )}

      {loading ? (
        <div className="flex flex-col items-center justify-center py-24 text-blue-400 space-y-3">
          <div className="w-8 h-8 border-3 border-blue-400 border-t-transparent rounded-full animate-spin"></div>
          <span className="text-xs font-medium">Projecting 512-d multimodal manifolds...</span>
        </div>
      ) : latentData ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          
          {/* Main 2D Scatter Chart (8 cols) */}
          <div className="lg:col-span-8 bg-slate-800/80 p-5 rounded-xl border border-slate-700 shadow-xl flex flex-col h-[520px]">
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center space-x-2">
                <FileSearch className="w-5 h-5 text-blue-400" />
                <h3 className="text-sm font-semibold text-white">Multimodal 2D Co-Embedding Scatter</h3>
              </div>
              <div className="text-xs text-slate-400 font-mono">
                Variance Explained: PC1={((latentData.variance_explained[0] || 0)*100).toFixed(1)}%, PC2={((latentData.variance_explained[1] || 0)*100).toFixed(1)}%
              </div>
            </div>

            <div className="flex-1 w-full mt-2">
              <ResponsiveContainer width="100%" height="100%">
                <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 10 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#334155" opacity={0.6} />
                  <XAxis 
                    dataKey="x" 
                    type="number" 
                    name="PC 1" 
                    stroke="#94a3b8" 
                    fontSize={11}
                    tickLine={false}
                  />
                  <YAxis 
                    dataKey="y" 
                    type="number" 
                    name="PC 2" 
                    stroke="#94a3b8" 
                    fontSize={11}
                    tickLine={false}
                  />
                  <Tooltip content={<CustomTooltip />} />
                  <Legend 
                    wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} 
                  />
                  
                  {/* Virchow2 Image Patches */}
                  <Scatter 
                    name="Virchow2 Patches (Vision)" 
                    data={latentData.patches} 
                    fill="#38bdf8" 
                    opacity={0.5} 
                  />

                  {/* BioClinicalBERT Report Phrases */}
                  <Scatter 
                    name="BioClinicalBERT Phrases (Text)" 
                    data={latentData.phrases} 
                    fill="#f59e0b" 
                    opacity={0.9} 
                  />
                </ScatterChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Side Info & Legend (4 cols) */}
          <div className="lg:col-span-4 space-y-4">
            <div className="bg-slate-800/80 p-5 rounded-xl border border-slate-700 shadow-xl space-y-4">
              <div className="flex items-center space-x-2 border-b border-slate-700 pb-3">
                <Layers className="w-4 h-4 text-emerald-400" />
                <h4 className="font-semibold text-white text-xs">Alignment Mechanics</h4>
              </div>

              <div className="space-y-3 text-xs text-slate-300 leading-relaxed">
                <p>
                  In unaligned models, vision and text encoders produce features on completely disjoint manifolds.
                </p>
                <div className="p-3 bg-slate-900 rounded-lg border border-slate-800 space-y-1.5 font-mono text-[11px]">
                  <div className="flex items-center space-x-2 text-sky-400">
                    <span className="w-2 h-2 rounded-full bg-sky-400"></span>
                    <span>Vision Tower: Virchow2 (2560d → 512d)</span>
                  </div>
                  <div className="flex items-center space-x-2 text-amber-400">
                    <span className="w-2 h-2 rounded-full bg-amber-400"></span>
                    <span>Text Tower: BioClinicalBERT (768d → 512d)</span>
                  </div>
                </div>
                <p>
                  The <strong>Measure Alignment Objective (MAO)</strong> trains linear projection heads with Sinkhorn regularized transport, dragging the relevant phrase embeddings into geometric proximity with the corresponding tumor patches.
                </p>
              </div>

              {/* Sample Phrases List */}
              <div className="pt-2 border-t border-slate-700 space-y-2">
                <div className="text-[11px] font-semibold text-slate-300">
                  Extracted Phrases in Space:
                </div>
                <div className="max-h-[180px] overflow-y-auto space-y-1.5 pr-1 custom-scrollbar">
                  {latentData.phrases.map((p, idx) => (
                    <div key={idx} className="bg-slate-900/90 border border-slate-800 p-2 rounded text-[11px] space-y-0.5">
                      <div className="flex items-center justify-between text-[10px]">
                        <span className="text-amber-400 font-bold">#{idx + 1}</span>
                        <span className="text-slate-500">{p.category}</span>
                      </div>
                      <p className="text-slate-300 truncate">{p.text}</p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
