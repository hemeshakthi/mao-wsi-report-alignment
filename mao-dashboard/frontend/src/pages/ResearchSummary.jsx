import React from 'react';

export default function ResearchSummary() {
  return (
    <div className="space-y-6 pb-12">
      {/* Header */}
      <div className="border-b border-slate-700/60 pb-5">
        <div className="flex items-center gap-2 mb-1">
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-purple-500/20 text-purple-300 border border-purple-500/30">
            Theoretical Formulation
          </span>
          <span className="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-blue-500/20 text-blue-300 border border-blue-500/30">
            Axiomatic Derivation
          </span>
        </div>
        <h1 className="text-3xl font-extrabold text-white tracking-tight">
          Research Contribution &amp; Mathematical Foundation
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Rigorous mathematical justification for Measure Alignment via Optimal Transport (MAO) in gigapixel digital histopathology.
        </p>
      </div>

      {/* Section 1: The Research Gap & Novelty */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="bg-slate-800/90 p-6 rounded-xl border border-slate-700 shadow-xl space-y-3">
          <div className="flex items-center gap-2">
            <span className="p-2 rounded-lg bg-rose-500/20 text-rose-400 font-bold text-xs">GAP</span>
            <h3 className="text-lg font-bold text-white">The Pathology Supervision Paradox</h3>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">
            Existing vision-language foundation models (CONCH, PLIP, MI-Zero, TITAN) apply <strong>InfoNCE contrastive loss</strong>. However, InfoNCE mathematically requires genuine point-level pairs drawn from the joint distribution <code className="text-blue-300 bg-slate-900 px-1 py-0.5 rounded">(x, y) ~ p(x,y)</code>.
          </p>
          <p className="text-xs text-slate-300 leading-relaxed">
            In gigapixel pathology, datasets provide only <strong>bag-level supervision</strong> (one whole-slide image to one diagnostic report). Because an arbitrary patch and an arbitrary phrase rarely correspond, previous models are forced to pool thousands of patches into a single global vector <em>before</em> contrastive alignment—permanently destroying region-level spatial grounding.
          </p>
        </div>

        <div className="bg-slate-800/90 p-6 rounded-xl border border-blue-500/50 shadow-xl space-y-3">
          <div className="flex items-center gap-2">
            <span className="p-2 rounded-lg bg-blue-500/20 text-blue-400 font-bold text-xs">NOVELTY</span>
            <h3 className="text-lg font-bold text-blue-300">Our Contribution &amp; Defensive Position</h3>
          </div>
          <p className="text-xs text-slate-300 leading-relaxed">
            <strong>MGPath (ICLR 2025 Workshop)</strong> is the closest prior art, but applies optimal transport only downstream on a handful of pre-pooled prompt vectors with synthetic prompts.
          </p>
          <div className="bg-slate-900/90 p-3 rounded-lg border border-slate-700 text-xs text-slate-200 space-y-1.5 font-mono">
            <div className="text-blue-400 font-bold font-sans">Our Narrow, Defensible Gap:</div>
            <div>[OK] Unbalanced Optimal Transport (soft marginal relaxations)</div>
            <div>[OK] Raw-patch pretraining-stage alignment (unpooled N patches)</div>
            <div>[OK] Real clinical diagnostic reports (not synthetic class names)</div>
            <div>[OK] Scalable log-domain Sinkhorn solver with Envelope Gradient</div>
          </div>
        </div>
      </div>

      {/* Section 2: The Six Axioms & Elimination of Alternatives */}
      <div className="bg-slate-800/90 p-6 rounded-xl border border-slate-700 shadow-xl space-y-4">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-emerald-400"></span>
            The 6 Axioms a Valid Pathology Discrepancy D(μ, ν) Must Satisfy
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            System Specification Section 3.3: Why Entropic Unbalanced Optimal Transport is the unique survivor among all mathematical candidates.
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
          <div className="p-3 bg-slate-900 rounded-lg border border-slate-700/80">
            <span className="text-blue-400 font-mono font-bold block mb-1">Axiom A1: No Shared Support</span>
            <p className="text-slate-300 leading-relaxed text-[11px]">
              D(μ, ν) must remain finite even when supp(μ) and supp(ν) do not overlap (true early in training when visual and text encoders are independently initialized).
            </p>
          </div>

          <div className="p-3 bg-slate-900 rounded-lg border border-slate-700/80">
            <span className="text-blue-400 font-mono font-bold block mb-1">Axiom A2: Cardinality Flexibility</span>
            <p className="text-slate-300 leading-relaxed text-[11px]">
              Defined for measures with vastly different atoms: N patches (10³–10⁵) versus M sentences (10–50).
            </p>
          </div>

          <div className="p-3 bg-slate-900 rounded-lg border border-slate-700/80">
            <span className="text-blue-400 font-mono font-bold block mb-1">Axiom A3: Permutation Invariance</span>
            <p className="text-slate-300 leading-relaxed text-[11px]">
              Invariant under reordering of visual patches and clinical phrases, as no canonical spatial or syntactic ordering exists.
            </p>
          </div>

          <div className="p-3 bg-slate-900 rounded-lg border border-slate-700/80">
            <span className="text-blue-400 font-mono font-bold block mb-1">Axiom A4: Recoverable Correspondence</span>
            <p className="text-slate-300 leading-relaxed text-[11px]">
              Computing D must yield a transport plan π* that encodes which patches correspond to which phrases (region grounding).
            </p>
          </div>

          <div className="p-3 bg-slate-900 rounded-lg border border-slate-700/80">
            <span className="text-blue-400 font-mono font-bold block mb-1">Axiom A5: Mass Flexibility</span>
            <p className="text-slate-300 leading-relaxed text-[11px]">
              Must not force every unit of mass in μ to be explained by ν. Most tissue patches (normal stroma, fat) correspond to zero phrases.
            </p>
          </div>

          <div className="p-3 bg-slate-900 rounded-lg border border-slate-700/80">
            <span className="text-blue-400 font-mono font-bold block mb-1">Axiom A6: Differentiability</span>
            <p className="text-slate-300 leading-relaxed text-[11px]">
              D(μ_θ, ν_θ) must be differentiable in projection parameters θ for end-to-end gradient descent backpropagation.
            </p>
          </div>
        </div>

        {/* Elimination Table */}
        <div className="mt-4 border-t border-slate-700/60 pt-4">
          <h4 className="text-xs font-bold text-slate-300 uppercase tracking-wider mb-2">
            Rigorous Elimination of Competing Mathematical Alternatives:
          </h4>
          <div className="overflow-x-auto">
            <table className="min-w-full text-xs font-mono">
              <thead className="text-slate-400 bg-slate-900/60 text-[11px]">
                <tr>
                  <th className="py-2 px-3 text-left">Mathematical Candidate</th>
                  <th className="py-2 px-2 text-center">A1</th>
                  <th className="py-2 px-2 text-center">A2</th>
                  <th className="py-2 px-2 text-center">A3</th>
                  <th className="py-2 px-2 text-center">A4</th>
                  <th className="py-2 px-2 text-center">A5</th>
                  <th className="py-2 px-2 text-center">A6</th>
                  <th className="py-2 px-3 text-left font-sans">Elimination Rationale</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-700/40 text-[11px]">
                <tr>
                  <td className="py-2 px-3 text-rose-300">f-Divergences (KL, JS)</td>
                  <td className="text-center text-rose-500 font-bold">[No]</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="py-2 px-3 font-sans text-slate-400">Fails A1: Requires shared support &amp; absolute continuity</td>
                </tr>
                <tr>
                  <td className="py-2 px-3 text-rose-300">MMD / Kernel Embeddings</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-rose-500 font-bold">[No]</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="py-2 px-3 font-sans text-slate-400">Fails A4: Yields only a scalar distance; correspondence π* is lost</td>
                </tr>
                <tr>
                  <td className="py-2 px-3 text-rose-300">Hungarian Bijective Matching</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-rose-500 font-bold">[No]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-rose-500 font-bold">[No]</td>
                  <td className="text-center text-slate-500">-</td>
                  <td className="py-2 px-3 font-sans text-slate-400">Fails A2 &amp; A5: Requires equal cardinality; forces 1-to-1 matching</td>
                </tr>
                <tr>
                  <td className="py-2 px-3 text-rose-300">Balanced Kantorovich OT</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-rose-500 font-bold">[No]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="py-2 px-3 font-sans text-slate-400">Fails A5: Forces strict marginal matching; normal stroma mapped to cancer</td>
                </tr>
                <tr>
                  <td className="py-2 px-3 text-rose-300">Unregularized Unbalanced OT</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-rose-500 font-bold">[No]</td>
                  <td className="py-2 px-3 font-sans text-slate-400">Fails A6: Classical LP solution is piecewise constant and non-differentiable</td>
                </tr>
                <tr className="bg-emerald-950/30 font-bold">
                  <td className="py-2.5 px-3 text-emerald-400">Entropic Unbalanced OT (MAO)</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="text-center text-emerald-400">[OK]</td>
                  <td className="py-2.5 px-3 font-sans text-emerald-300">Unique survivor satisfying all 6 axioms simultaneously</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Section 3: Exact Mathematical Equations */}
      <div className="bg-slate-800/90 p-6 rounded-xl border border-slate-700 shadow-xl space-y-4">
        <h3 className="text-base font-bold text-white flex items-center gap-2">
          <span className="w-2.5 h-2.5 rounded-full bg-purple-400"></span>
          Formal Mathematical Formulation &amp; Optimization
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs font-mono">
          <div className="p-4 bg-slate-900 rounded-lg border border-slate-700 space-y-2">
            <span className="text-purple-300 font-bold block">1. Primal Unbalanced OT Discrepancy:</span>
            <div className="p-3 bg-black/60 rounded text-slate-200 leading-loose border border-slate-800 overflow-x-auto text-[11px]">
              {"D_ε,τ(μ, ν) = min_{π ≥ 0} [ ⟨π, C⟩ + ε·H(π) + τ₁·KL(π·1 || μ) + τ₂·KL(πᵀ·1 || ν) ]"}
            </div>
            <p className="text-[11px] text-slate-400 font-sans leading-relaxed">
              Where C_ij = 1 - cos(z_i, s_j) is cosine ground cost. ε provides entropic regularization, and τ₁, τ₂ provide soft marginal relaxations.
            </p>
          </div>

          <div className="p-4 bg-slate-900 rounded-lg border border-slate-700 space-y-2">
            <span className="text-blue-300 font-bold block">2. Envelope Theorem Backward Pass:</span>
            <div className="p-3 bg-black/60 rounded text-slate-200 leading-loose border border-slate-800 overflow-x-auto text-[11px]">
              {"∇_θ D_ε,τ(μ_θ, ν_θ) = ∑_{i,j} π*_{ij} · ∇_θ C_{ij}(θ)"}
            </div>
            <p className="text-[11px] text-slate-400 font-sans leading-relaxed">
              Because π* satisfies first-order optimality of a strictly convex objective, implicit differentiation holds. No expensive unrolling through Sinkhorn iterations needed.
            </p>
          </div>
        </div>

        <div className="p-4 bg-slate-900 rounded-lg border border-slate-700 text-xs font-mono space-y-2">
          <span className="text-emerald-300 font-bold block">3. Corrected Theoretical Reduction: MAO → InfoNCE Limit:</span>
          <p className="text-[11px] text-slate-300 font-sans leading-relaxed">
            For N=M=1, optimal coupling is p* = exp(-C(z,s) / Λ), where Λ = ε + τ₁ + τ₂. This induces a saturating exponential critic:
          </p>
          <div className="p-2.5 bg-black/60 rounded text-emerald-400 text-[11px] border border-slate-800">
            ψ_MAO(z, s) = (Λ / γ) · exp( -C(z,s) / Λ )  —  in limit Λ → ∞, ψ_MAO → -C(z,s)/γ  (Exact InfoNCE Linear Critic)
          </div>
          <p className="text-[11px] text-slate-400 font-sans leading-relaxed">
            Proven in System Specification Section 3.6: InfoNCE is the hard-marginal (balanced) degenerate special case of MAO under infinite penalty.
          </p>
        </div>
      </div>

      {/* Section 4: Transparent Academic Scope & Limitations */}
      <div className="bg-slate-800/80 p-5 rounded-xl border border-slate-700 text-xs space-y-2">
        <h3 className="text-sm font-bold text-white flex items-center gap-2">
          <span>️</span> Academic Integrity &amp; Methodological Scope Limitations (System Specification Section 9)
        </h3>
        <ul className="list-disc list-inside text-slate-300 space-y-1.5 leading-relaxed text-[11px]">
          <li>
            <strong>Frozen Encoder Ceiling:</strong> Virchow2 and BioClinicalBERT backbones are kept frozen in v1 to isolate the training objective (MAO vs InfoNCE) as the sole tested variable. Slide-level feedback does not backpropagate into early ViT layers.
          </li>
          <li>
            <strong>Diffuse Phrase Assumption:</strong> Unbalanced OT naturally handles sparse focal lesions (most patches correspond to nothing), but diffuse findings (e.g. "moderately differentiated") distribute mass across many patches softly.
          </li>
          <li>
            <strong>False Negative Noise:</strong> Unsupervised in-batch contrastive learning treats two patients with the same adenocarcinoma subtype as negative pairs.
          </li>
        </ul>
      </div>
    </div>
  );
}
