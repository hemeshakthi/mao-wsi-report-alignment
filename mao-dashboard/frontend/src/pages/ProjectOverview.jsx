import React from 'react';
import { Link } from 'react-router-dom';

export default function ProjectOverview() {
  return (
    <div className="space-y-8 pb-12 animate-fade-in">
      {/* Hero Banner */}
      <div className="text-center space-y-4 max-w-4xl mx-auto pt-4">
        <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-semibold bg-blue-500/10 text-blue-300 border border-blue-500/30 mb-2">
          <span></span> Paige-AI Virchow2 + BioClinicalBERT Multimodal Alignment
        </div>
        <h1 className="text-4xl sm:text-5xl font-black tracking-tight text-white leading-tight">
          Measure Alignment via Optimal Transport (<span className="text-transparent bg-clip-text bg-gradient-to-r from-blue-400 via-cyan-300 to-emerald-400">MAO</span>) for Pathology
        </h1>
        <p className="text-base sm:text-lg text-slate-300 max-w-2xl mx-auto leading-relaxed">
          Grounding gigapixel Whole-Slide Images with clinical pathology reports under weak bag-level supervision using Entropic Unbalanced Optimal Transport.
        </p>

        {/* Quick action buttons */}
        <div className="flex flex-wrap justify-center gap-3 pt-3">
          <Link
            to="/cockpit"
            className="px-6 py-3 bg-blue-600 hover:bg-blue-500 text-white rounded-xl text-sm font-bold shadow-lg shadow-blue-600/30 transition flex items-center gap-2"
          >
            <span></span> Launch Pathology Cockpit
          </Link>
          <Link
            to="/results"
            className="px-6 py-3 bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 rounded-xl text-sm font-bold transition flex items-center gap-2"
          >
            <span></span> View Evaluation Benchmarks
          </Link>
          <Link
            to="/latent-space"
            className="px-6 py-3 bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 rounded-xl text-sm font-bold transition flex items-center gap-2"
          >
            <span></span> 2D Latent Co-Embedding
          </Link>
        </div>
      </div>

      {/* High-Resolution Metric Bar */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-4 bg-slate-800/90 p-4 rounded-xl border border-slate-700 shadow-xl text-center">
        <div>
          <span className="block text-2xl font-black text-white font-mono">105</span>
          <span className="text-xs text-slate-400">Real TCGA WSIs (Cohort)</span>
        </div>
        <div>
          <span className="block text-2xl font-black text-blue-400 font-mono">2,560-d</span>
          <span className="text-xs text-slate-400">Virchow2 Vision Features</span>
        </div>
        <div>
          <span className="block text-2xl font-black text-purple-400 font-mono">768-d</span>
          <span className="text-xs text-slate-400">BioClinicalBERT Text</span>
        </div>
        <div>
          <span className="block text-2xl font-black text-emerald-400 font-mono">512-d</span>
          <span className="text-xs text-slate-400">Shared Latent Space</span>
        </div>
        <div>
          <span className="block text-2xl font-black text-amber-400 font-mono">+36.1%</span>
          <span className="text-xs text-slate-400">Recall@1 over InfoNCE (4.2×)</span>
        </div>
      </div>

      {/* Interactive Architecture Flow */}
      <div className="bg-slate-800/90 p-6 sm:p-8 rounded-xl border border-slate-700 shadow-xl space-y-6">
        <div className="flex flex-col sm:flex-row justify-between sm:items-center gap-2 border-b border-slate-700/60 pb-4">
          <div>
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-cyan-400"></span>
              End-to-End Multimodal System Architecture
            </h2>
            <p className="text-xs text-slate-400">
              Unbalanced optimal transport couples unpooled patch distributions with structured clinical phrases.
            </p>
          </div>
          <span className="text-xs font-mono text-cyan-300 bg-cyan-950/40 px-3 py-1 rounded border border-cyan-500/30">
            Log-Domain Sinkhorn · fp32
          </span>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 items-center">
          {/* Visual Tower */}
          <div className="bg-slate-900 p-5 rounded-xl border border-slate-700/80 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-pink-400 uppercase tracking-wider">Vision Pipeline</span>
              <span className="text-[10px] font-mono text-slate-500">20× Mag</span>
            </div>
            <div className="space-y-2 text-xs font-mono">
              <div className="p-2.5 bg-slate-800/90 rounded border border-slate-700 text-slate-200">
                <span className="text-pink-300 font-bold block mb-0.5">Gigapixel WSI (.svs)</span>
                <span className="text-[11px] text-slate-400">TCGA Surgical Resection</span>
              </div>
              <div className="text-center text-slate-500 text-xs">↓ Otsu Filtering &amp; 224×224 Tiling</div>
              <div className="p-2.5 bg-slate-800/90 rounded border border-slate-700 text-slate-200">
                <span className="text-emerald-400 font-bold block mb-0.5">Paige-AI Virchow2 ViT-H</span>
                <span className="text-[11px] text-slate-400">2,560-d Patch Embeddings (Frozen)</span>
              </div>
              <div className="text-center text-slate-500 text-xs">↓ Linear Projection (Trainable)</div>
              <div className="p-2.5 bg-blue-950/40 rounded border border-blue-500/40 text-blue-200">
                <span className="font-bold block mb-0.5">Visual Empirical Measure μ_W</span>
                <span className="text-[11px] text-blue-300">N atoms z_i ∈ ℝ⁵¹²</span>
              </div>
            </div>
          </div>

          {/* Core Transport Engine */}
          <div className="bg-gradient-to-b from-blue-950/30 to-purple-950/30 p-5 rounded-xl border-2 border-blue-500/50 shadow-[0_0_25px_rgba(59,130,246,0.2)] text-center space-y-3">
            <span className="px-3 py-1 bg-blue-600 text-white rounded-full text-xs font-bold font-mono uppercase tracking-wider inline-block">
              Measure Alignment Objective (MAO)
            </span>
            <div className="text-xs font-mono text-slate-300 py-2">
              <div className="text-slate-400 text-[11px] mb-1">Entropic Unbalanced OT Discrepancy</div>
              <div className="p-2 bg-black/60 rounded border border-slate-800 text-cyan-300 text-[11px] font-bold">
                D_ε,τ(μ_W, ν_T) = min ⟨π, C⟩ + ε·H(π) + KL
              </div>
            </div>
            <div className="p-3 bg-slate-900/80 rounded-lg text-xs space-y-1.5 text-left border border-slate-700 font-sans">
              <div className="text-blue-300 font-bold text-xs flex items-center gap-1.5">
                <span></span> Envelope Theorem Gradient:
              </div>
              <p className="text-[11px] text-slate-300 leading-relaxed font-mono">
                {"∇_θ D = ∑_{i,j} π*_{ij} · ∇_θ C_{ij}(θ)"}
              </p>
              <div className="text-[10px] text-emerald-400 font-mono">
                Exact first-order autodiff without unrolling Sinkhorn
              </div>
            </div>
          </div>

          {/* Text Tower */}
          <div className="bg-slate-900 p-5 rounded-xl border border-slate-700/80 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-bold text-purple-400 uppercase tracking-wider">Report Pipeline</span>
              <span className="text-[10px] font-mono text-slate-500">MIMIC-III Trained</span>
            </div>
            <div className="space-y-2 text-xs font-mono">
              <div className="p-2.5 bg-slate-800/90 rounded border border-slate-700 text-slate-200">
                <span className="text-purple-300 font-bold block mb-0.5">Diagnostic Report</span>
                <span className="text-[11px] text-slate-400">TCGA Surgical Synoptic Notes</span>
              </div>
              <div className="text-center text-slate-500 text-xs">↓ Abbreviation-Aware Segmentation</div>
              <div className="p-2.5 bg-slate-800/90 rounded border border-slate-700 text-slate-200">
                <span className="text-yellow-400 font-bold block mb-0.5">BioClinicalBERT</span>
                <span className="text-[11px] text-slate-400">768-d Phrase Embeddings (Frozen)</span>
              </div>
              <div className="text-center text-slate-500 text-xs">↓ Linear Projection (Trainable)</div>
              <div className="p-2.5 bg-purple-950/40 rounded border border-purple-500/40 text-purple-200">
                <span className="font-bold block mb-0.5">Report Empirical Measure ν_T</span>
                <span className="text-[11px] text-purple-300">M atoms s_j ∈ ℝ⁵¹²</span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* 3 Pillars of Innovation */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-slate-800/80 p-5 rounded-xl border border-slate-700 flex flex-col justify-between">
          <div>
            <div className="text-xs font-mono font-bold text-blue-400 mb-1">PILLAR 1</div>
            <h3 className="text-base font-bold text-white mb-2">Zero Pre-Pooling Degradation</h3>
            <p className="text-xs text-slate-300 leading-relaxed">
              Standard pathology VLMs pool 10,000 patches into one vector before computing InfoNCE. MAO preserves unpooled patch vectors, enabling native region-to-phrase grounding as a direct mathematical byproduct.
            </p>
          </div>
          <div className="mt-4 pt-3 border-t border-slate-700/60 text-[11px] text-emerald-400 font-mono font-bold">
            +22.2% Retrieval Advantage
          </div>
        </div>

        <div className="bg-slate-800/80 p-5 rounded-xl border border-slate-700 flex flex-col justify-between">
          <div>
            <div className="text-xs font-mono font-bold text-purple-400 mb-1">PILLAR 2</div>
            <h3 className="text-base font-bold text-white mb-2">Unbalanced Mass Flexibility</h3>
            <p className="text-xs text-slate-300 leading-relaxed">
              Most tissue area consists of benign fat and non-neoplastic stroma with no corresponding report text. Soft KL-marginal relaxations allow irrelevant tissue mass to be discarded rather than forcing false positive matches.
            </p>
          </div>
          <div className="mt-4 pt-3 border-t border-slate-700/60 text-[11px] text-purple-300 font-mono font-bold">
            τ₁ = 1.0, τ₂ = 1.0 Penalties
          </div>
        </div>

        <div className="bg-slate-800/80 p-5 rounded-xl border border-slate-700 flex flex-col justify-between">
          <div>
            <div className="text-xs font-mono font-bold text-amber-400 mb-1">PILLAR 3</div>
            <h3 className="text-base font-bold text-white mb-2">Log-Domain Sinkhorn Stability</h3>
            <p className="text-xs text-slate-300 leading-relaxed">
              Implemented directly in the log-potential dual domain in fp32 precision. Guarantees numerical stability as regularization ε decays from 0.1 to 0.012 without catastrophic underflow or gradient explosion.
            </p>
          </div>
          <div className="mt-4 pt-3 border-t border-slate-700/60 text-[11px] text-amber-400 font-mono font-bold">
            100% Convergence Rate (tol &lt; 1e-9)
          </div>
        </div>
      </div>
    </div>
  );
}
