# CLAUDE.md — MAO Pathology Project: Permanent Source of Truth

RULE: Nothing in this codebase may contradict anything in this file. If an implementation
decision seems to require deviating from what's written here, STOP and report the conflict.
Do not resolve it silently by picking whatever seems reasonable.

## 1. The Research Gap

Current pathology vision-language foundation models can only learn from slide-level supervision
because their learning objective assumes point-level positive image-text pairs, but pathology
datasets naturally provide only bag-level (whole-slide-to-whole-report) supervision. There is no
established pretraining objective that directly learns fine-grained region-text correspondence
from raw WSI patches and real pathology reports under this weak supervision.

## 2. Novelty Position (what already exists, what does not)

MGPath (ICLR 2025 Workshop) is the closest prior art: it uses optimal transport (OT and
unbalanced OT) to align pooled visual "prompts" with LLM-generated class-description text for
few-shot WSI classification. Critically: (a) MGPath applies OT only downstream, on a small
handful of pre-pooled prompt vectors, never on raw patches; (b) its own foundational alignment
step still uses standard InfoNCE-style contrastive loss, not OT; (c) it uses synthetic
class-description prompts, not real diagnostic report text; (d) it does not use scalable
(post-2025 linear/log-linear) OT solvers because it never needs to, having avoided WSI-patch
scale entirely. No discovered work combines: unbalanced OT + raw-patch pretraining-stage
alignment + real report text + scalable OT solvers. This is the exact, narrow, defensible gap
this project fills. Cite MGPath explicitly in any resulting paper; do not claim OT-for-pathology
is novel in general, only this specific combination.

## 3. Mathematical Foundation

### 3.1 The problem, formally
A whole slide W decomposes into N patches; embeddings z_i = E_I(x_i) in R^d after a vision
encoder. A report T decomposes into M phrases; embeddings s_j = E_T(t_j) in R^d after a text
encoder. Represent each as an empirical measure:
  mu_W = (1/N) * sum_{i=1}^N delta_{z_i}
  nu_T = (1/M) * sum_{j=1}^M delta_{s_j}
The only genuine supervision is at the level of the PAIR (mu_W, nu_T) ~ p(mu, nu) -- the
patch-to-phrase correspondence within a pair is an unobserved latent variable, never annotated,
with no reliable ground truth at scale.

### 3.2 Why standard InfoNCE cannot be applied directly at patch-phrase granularity
InfoNCE requires a genuine sample (x, y) drawn from the TRUE joint p(x,y) at the POINT level.
For an arbitrary patch z_i and phrase s_j from the same slide-report pair, we cannot assert
(z_i, s_j) ~ p(z,s) -- most such pairs are not a true correspondence, and there's no way to know
which (if any) are, without exactly the region-level annotation this project's data structurally
lacks. This is why every existing pathology VLM (CONCH, PLIP, MI-Zero, TITAN) pools patches into
one vector and phrases into one vector BEFORE applying InfoNCE -- pooling manufactures the
point-level correspondence InfoNCE needs, at the cost of destroying region-level resolution.

### 3.3 The six axioms a valid discrepancy function D(mu, nu) must satisfy
- (A1) Well-definedness without shared support: D(mu,nu) finite even when supp(mu) and supp(nu)
  don't overlap (true early in training, when two independently-initialized encoders' outputs
  don't occupy the same region of embedding space).
- (A2) Cardinality flexibility: defined for measures with different numbers of atoms (N patches,
  typically 10^4-10^5, is nothing like M phrases, typically tens).
- (A3) Permutation invariance: no canonical ordering of patches or phrases exists.
- (A4) Correspondence recoverability: computing D must yield, as a byproduct, a soft assignment
  between atoms of mu and atoms of nu -- this encodes the actual scientific goal (region-text
  grounding), not just a similarity scalar.
- (A5) Mass flexibility: D must not require every unit of mass in mu to be explained by mass in
  nu and vice versa -- most patches correspond to no specific phrase at all.
- (A6) Differentiability: D(mu_theta, nu_theta) must be differentiable in theta for gradient-based
  training.

### 3.4 Elimination of alternatives (why entropic unbalanced OT is the unique survivor)
- f-divergences (KL, JS, chi-squared): FAIL A1 -- require shared support / absolute continuity.
- MMD / kernel mean embeddings: satisfy A1-A3 but FAIL A4 -- give a scalar distance with no
  recoverable coupling, discarding the region-grounding signal.
- Hard/bijective assignment (Hungarian matching): FAILS A2 and A5 -- assumes comparable
  cardinality and forces every patch to be explained.
- Balanced (Kantorovich) optimal transport: satisfies A1-A4 but FAILS A5 -- forces exact marginal
  matching, contradicting the fact that most patches correspond to nothing.
- Unregularized unbalanced OT: satisfies A1-A5 but FAILS A6 -- the exact LP solution is not
  everywhere differentiable in its inputs.
- Energy-based models / learned Set-Transformer compatibility scores: don't independently resolve
  the question; if a coupling is extracted from internal attention, it inherits the documented
  problem that MIL attention weights are not a faithful signal of causal contribution -- a real,
  separately-established finding in this project's evidence base.
- ENTROPY-REGULARIZED UNBALANCED OPTIMAL TRANSPORT satisfies all six simultaneously and is the
  unique member of the standard toolkit that does.

### 3.5 The Measure Alignment Objective (MAO), written in full
Given encoders E_I(.;theta_I), E_T(.;theta_T), induced measures mu_{W;theta}, nu_{T;theta} as in 3.1.
Ground cost: C_ij = c(z_i, s_j), where c(a,b) = 1 - cos(a,b) (cosine-distance-based).

Entropic unbalanced OT discrepancy, with entropic weight epsilon > 0 and marginal-relaxation
weights tau_1, tau_2 > 0:

  D_{epsilon,tau}(mu,nu) = min_{pi >= 0} [
      sum_{i,j} pi_ij * C_ij
    + epsilon * sum_{i,j} pi_ij * (log(pi_ij) - 1)
    + tau_1 * KL(pi*1 || mu)
    + tau_2 * KL(pi^T*1 || nu)
  ]

Training objective (Measure Alignment Objective, MAO), for a batch of B (WSI, report) pairs,
following the standard noise-contrastive-estimation construction (of which InfoNCE is one
instance -- this is the same estimation principle applied to a measure-valued discrepancy
instead of a point-valued one):

  L_MAO(theta) = -(1/B) * sum_{k=1}^B log[
      exp(-D_{epsilon,tau}(mu_{W^(k)}, nu_{T^(k)}) / gamma)
      / sum_{k'=1}^B exp(-D_{epsilon,tau}(mu_{W^(k)}, nu_{T^(k')}) / gamma)
  ]
  (symmetrized in both image-to-text and text-to-image directions in practice)

### 3.6 Proven: MAO reduces to InfoNCE -- the exact, corrected special case
For N=M=1, mu=delta_z, nu=delta_s, coupling is a single scalar p=pi_11. Let
Lambda := epsilon + tau_1 + tau_2. The optimal p* solving the resulting scalar optimization is:

  p* = exp(-C(z,s) / Lambda)

and the resulting discrepancy is:

  D_{epsilon,tau}(delta_z, delta_s) = (tau_1 + tau_2) - Lambda * exp(-C(z,s) / Lambda)

The (tau_1+tau_2) term is a constant independent of (z,s) and cancels in the NCE softmax ratio.
What survives is a SATURATING EXPONENTIAL critic: psi_MAO(z,s) = (Lambda/gamma) * exp(-C(z,s)/Lambda).

CRITICAL, CORRECTED FINDING: this is NOT identical to InfoNCE's linear critic
psi_NCE(z,s) = -C(z,s)/gamma for finite Lambda. Exact equivalence to InfoNCE requires the
ADDITIONAL limit Lambda -> infinity (i.e., tau_1, tau_2 dominating -- the balanced, hard-marginal
regime), under which Taylor expansion gives D ~= C - epsilon, recovering InfoNCE's linear critic
exactly (the -epsilon term is a constant that cancels in the ratio). MAO's N=M=1 special case
under FINITE, UNBALANCED tau is a related but genuinely distinct, well-defined, bounded
alternative to InfoNCE, not identical to it. Any test of this reduction (e.g., a unit test) MUST
account for this: testing MAO-vs-InfoNCE equivalence at N=M=1 is only expected to hold in the
large-tau limit, not at the frozen v1 tau values used in real training.

### 3.7 Optimization: how MAO is actually minimized
INNER problem (solve for pi given fixed theta): the entropic-regularized dual is unconstrained
and separable across two dual potentials. Alternating row/column normalization (Sinkhorn
iteration) is exactly block coordinate ascent on this dual, provably equivalent to alternating
Bregman projections using KL divergence as the Bregman generator -- i.e., SINKHORN IS MIRROR
DESCENT specialized to this exact dual structure, not a competing alternative to it. For the
unbalanced case, hard marginal constraints become soft KL-penalty terms, and the corresponding
generalized Sinkhorn iteration is a proximal version of the same alternating-Bregman scheme.
IMPLEMENTATION REQUIREMENT: naive Sinkhorn iteration in probability space is numerically unstable
at small epsilon -- the solver MUST be implemented in LOG-DOMAIN (working with log-potentials, not
raw probabilities) to be numerically safe across the full epsilon-annealing schedule in Section
3.9 below, especially as epsilon approaches its floor value.

OUTER problem (update theta given the converged pi*): use IMPLICIT / ENVELOPE-THEOREM
DIFFERENTIATION, not backpropagation-through-the-Sinkhorn-iterations (unrolling). Since pi*(theta)
satisfies first-order optimality of a strictly convex (for epsilon>0) problem, the envelope
theorem gives:

  d/d(theta) D(theta) = (partial L / partial theta) evaluated at pi = pi*(theta), pi held FIXED

The term from pi*'s own dependence on theta vanishes at the optimum -- this is exact given
epsilon>0 (which keeps pi* strictly positive, avoiding boundary/non-smoothness issues). In this
project's standard setup (fixed uniform atom WEIGHTS, only atom LOCATIONS z_i(theta), s_j(theta)
depend on theta), the marginal KL-penalty terms do not depend on theta directly -- only
C_ij(theta) = c(z_i(theta), s_j(theta)) does. This gives the clean final gradient:

  grad_theta D_{epsilon,tau}(mu_theta, nu_theta) = sum_{i,j} pi*_ij * grad_theta C_ij(theta)

IMPLEMENTATION REQUIREMENT: compute this by (1) running the log-domain Sinkhorn solver to
convergence to get pi* (or its dual potentials), (2) treating pi* as a CONSTANT, (3) backpropagating
only through C_ij(theta) via standard autodiff through the encoders, weighted by pi*. Do NOT
unroll/backpropagate through the T Sinkhorn iterations themselves -- this is both mathematically
unnecessary (per the derivation above) and far more memory-expensive.

### 3.8 Complexity (concrete numbers, verified)
At N=100,000 patches, M=20 sentences: cost matrix is N*M = 2,000,000 entries (a few MB at
float32) -- trivial to store. Per-Sinkhorn-iteration cost is O(N*M), and because M is small and
roughly constant while N is large, this is LINEAR in N, not quadratic -- a rectangular, not
square, transport problem. Near-linear-time convergence for Sinkhorn is a proven result
(Altschuler, Weed, Rigollet, NeurIPS 2017): the number of iterations needed is independent of the
matrix dimension being balanced. THE OT COMPUTATION IS NOT THE SYSTEM'S BOTTLENECK. The dominant
cost is running the frozen vision encoder (Virchow2) over up to 100,000 patches per slide -- a
cost every baseline in this project pays equally, not something specific to MAO, and tractable on
a single modern GPU in the order of minutes per slide at reasonable batch sizes.

### 3.9 The central open trade-off -- MUST be respected by the training strategy
Small epsilon gives sharper correspondence recovery (as epsilon -> 0, the optimal coupling
converges toward an extreme point of the transport polytope, which by classical LP theory has at
most N+M-1 nonzero entries out of N*M possible -- automatically sparse) but small epsilon also
causes numerical instability and "overspreading" (the field's own term for entropic smoothing
producing an artificially dense coupling relative to the true sparse structure). Large epsilon
gives training stability and a proven dimension-free statistical convergence rate (O(1/sqrt(n)),
vs. the much worse O(n^{-1/d}) rate of unregularized OT) but blurrier, less sparse correspondence.
THERE IS NO SINGLE EPSILON VALUE THAT OPTIMIZES BOTH PROPERTIES SIMULTANEOUSLY. This is why
Section 5's training strategy anneals epsilon rather than fixing it -- starting high (stability,
while randomly-initialized projection heads produce near-noise embeddings) and decreasing over
training (sharpening, once projection heads have converged to something meaningful).

### 3.10 What is proven vs. what is honestly open
PROVEN (inherited from established OT theory, not re-derived here, correctly scoped): existence
and uniqueness of the optimal coupling pi* for epsilon>0 (strict convexity); near-linear-time
solver convergence (Section 3.8); differentiability via the envelope theorem (Section 3.7);
dimension-free O(1/sqrt(n)) statistical rate for the entropic-OT discrepancy itself (Section 3.9).
NOT PROVEN, AND MUST NOT BE CLAIMED AS PROVEN ANYWHERE IN THIS CODEBASE OR ANY RESULTING PAPER:
convergence of the outer (encoder/projection-head) nonconvex optimization; consistency (that
minimizing empirical MAO risk recovers population-optimal parameters); any formal robustness
guarantee against noisy text, adversarial patches, or the false-negative problem in Section 9;
whether the sparse-correspondence-recovery property (Section 3.9) actually reflects TRUE semantic
correspondence rather than just cost-function-minimizing correspondence -- this requires the
additional, unproven, working assumption that the learned cost function tracks true semantic
relevance.

### 3.11 The honest relationship to a more general framework
Entropic OT is itself a special (point-estimate / MAP) case of a more general variational
formulation: treating the coupling pi as a latent random variable with a learned posterior
q_phi(pi | W,T) rather than a point estimate, trained via an evidence lower bound. This would give
genuine UNCERTAINTY over correspondence (which patches a phrase might refer to, with probabilities)
rather than a single entropic-smoothed point estimate. The hierarchy is:
  InfoNCE (point estimate, N=M=1) is contained in MAO (point estimate, set-to-set)
  is contained in Variational Bayesian correspondence (full posterior, set-to-set)
MAO is deliberately frozen as v1 -- NOT because it's the final answer (it explicitly is not) --
but because it is fully derived, proven where provable, and testable NOW, while the variational
extension has not been derived to the same rigor. The variational extension is the correct, named
v2 direction if v1's results show point-estimate correspondence is too rigid, not a redesign to
attempt in v1.

## 4. Architecture -- FROZEN (Phase 7)

VISION ENCODER: Virchow2 (HuggingFace: paige-ai/Virchow2), FROZEN (no fine-tuning in v1).
- Chosen over UNI2-h, Prov-GigaPath, H-optimus-0 specifically because it has the best
  EXTERNAL (out-of-distribution) benchmark performance (0.82 +/- 0.17), the property that
  matters most for a meaningful OT cost matrix on data outside its own training distribution.
  H-optimus-0 was explicitly disqualified: it ranks 2nd in-distribution but drops to 7th
  externally -- an overfitting signature that would be specifically damaging here.
- Output embedding convention: CONCATENATE the CLS token (1280-dim) with the mean-pooled patch
  tokens (1280-dim) to get the standard 2560-dim Virchow2 feature vector, per the model's own
  documented usage convention. Do not use only the raw 1280-dim transformer hidden state.
- License: CC-BY-NC-ND 4.0, non-commercial academic research only, gated behind HuggingFace
  institutional-email-verified access request. Explicitly prohibits diagnostic/clinical use.
  Every serious candidate encoder in this project carries essentially the same restriction --
  this is not a Virchow2-specific limitation.

TEXT ENCODER: BioClinicalBERT (HuggingFace: emilyalsentzer/Bio_ClinicalBERT), FROZEN.
- Chosen over PubMedBERT because pathology reports are real clinical documents (templated,
  diagnostic shorthand) -- a closer linguistic register match to BioClinicalBERT's MIMIC-III
  clinical-notes training than to PubMedBERT's biomedical-literature-abstract training.
- Chosen over CONCH's own text tower or any general LLM embedding extractor specifically because
  CONCH's text encoder is already contrastively pretrained AGAINST pathology images -- using it
  would mean any correspondence MAO recovers could be partly attributable to that prior
  alignment, not to MAO's own mechanism. BioClinicalBERT has zero exposure to paired visual
  pathology data, keeping the comparison clean.
- Output dimension: 768 (standard BERT-base).

PROJECTION HEADS: LINEAR (not MLP), trained. Embedding dimension d=512, matching CONCH's own
validated choice for this type of cross-modal pathology alignment task -- not an arbitrary number.
These are the ONLY trainable parameters in the entire v1 system, since both encoders are frozen.

PATCH REPRESENTATION: 224x224 pixels, single fixed magnification of 20x, for v1. Virchow2's
native ViT input is 224x224; 20x matches the field's de facto standard extraction magnification
(and UNI2-h's own public feature-release convention). Virchow2 was trained mixed-magnification
and natively supports multi-scale use -- deliberately NOT used in v1, to avoid adding a second
simultaneously-varying design axis before the core objective is validated at all. Mixed
magnification is a well-motivated v1.5/v2 extension, not a v1 requirement.

WHY FROZEN ENCODERS (acknowledged limitation, not an oversight -- Phase 11 finding):
A December 2025 Nature Communications paper argues directly that pretraining a slide aggregator
on top of a FIXED patch extractor caps the achievable alignment quality, since slide-level
multimodal signal can never flow back to improve patch-level features. This is a real, current,
credible objection. v1 freezes encoders anyway, specifically to isolate the learning OBJECTIVE
(MAO vs. InfoNCE) as the sole tested variable and avoid a cold-start problem (randomly-initialized
projection heads would otherwise be trying to learn from a simultaneously-changing, initially
meaningless cost matrix). This must be stated explicitly in any resulting paper's limitations
section as a deliberately constrained v1 setting, with fine-tuning as the well-evidenced next step.

## 5. Training Strategy -- FROZEN (Phase 8)

EPSILON/TAU SCHEDULE: epsilon on a COSINE-DECAY schedule from a stability-favoring starting value
to a sharpness-favoring floor value, per Section 3.9's trade-off. tau_1, tau_2 are FIXED constants
for the entire run (they encode a structural fact about the data -- most patches correspond to
nothing -- that doesn't change over training, unlike epsilon's training-dynamics role). Exact
numerical start/floor values for epsilon are intentionally NOT frozen here -- they must be tuned
empirically using the coupling-diagnostics monitoring already specified in Section 7 below
(entropy, sparsity, marginal-violation logging), not guessed in advance.

OPTIMIZER: AdamW, weight decay 1e-2, learning rate in the 1e-4 to 1e-3 range, cosine LR decay.
This is grounded in real precedent, not assumed: every relevant paper checked (MGPath, AttriMIL,
a pathology feature-extractor benchmarking study, a morphological-prototyping paper, SurGen, a
multi-scale graph-transformer WSI paper) uses Adam/AdamW with no exceptions. The LR range
specifically matches the "frozen-feature-extractor, train-a-small-head" regime this project is
actually in (benchmarking-paper precedent: LR 1e-3; morphological-prototyping precedent: LR 1e-4
with cosine decay) -- NOT the much smaller LR (9e-6) MGPath uses, because MGPath is fine-tuning its
full backbone, a different regime from this project's frozen-encoder setup.

BATCH CONSTRUCTION: batch size 8-16, REAL in-batch negatives (not gradient-accumulated
pseudo-batches -- MAO's loss structurally needs genuine cross-pair comparisons within a single
computational graph, which sequential gradient-accumulation steps don't provide). The field's
real convention (batch size 1 per WSI, using gradient accumulation) is the near-universal default
for single-bag classification, motivated by variable patch counts making true batching expensive
-- but doesn't directly transfer here because MAO needs real negatives. The closest real precedent
for a genuinely contrastive/unsupervised pathology setup uses batch size 32; this project freezes
SMALLER than that specifically because MAO's per-pair cost is a full inner-loop OT solve, not a
cheap dot product, and a batch of B pairs needs on the order of B^2 such solves -- a cost standard
contrastive learning doesn't carry. Gradient accumulation remains available as a secondary lever
to reach a larger EFFECTIVE batch for the projection-head update, applied ON TOP OF real in-batch
negatives, not instead of them. NO memory bank/negative queue for v1.

MIXED PRECISION: this MUST be a per-module POLICY, not one blanket setting. fp16/bf16 is safe and
recommended for the frozen encoders' forward passes (Virchow2, BioClinicalBERT). fp32 is MANDATORY
for the Sinkhorn solver, given the documented numerical instability at small epsilon (Section 3.7,
3.9) -- applying mixed precision there risks exactly the instability already identified as a known
risk in this project's own theory.

REGULARIZATION: weight decay only (per the optimizer setting above). No dropout. LINEAR
(explicitly not MLP) projection heads. Reasoning: the trainable parameter count is already small
(two linear maps on frozen features), overfitting risk is low even on a modest pilot dataset, and
MAO's own entropic/marginal-relaxation terms already regularize the coupling itself. Adding
nonlinear projection heads or dropout would introduce degrees of freedom this v1 experiment
doesn't need and would blur the "isolate one variable" discipline this entire project has held to.

## 6. Datasets -- FROZEN (Phase 9)

PRIMARY PILOT: a small subset of TCGA-Reports -- 2-3 cancer types with good per-type sample counts
(breast, lung, colon are reasonable candidates), a few hundred to roughly 1,000 pairs, matched to
TCGA WSIs via the GDC portal.

VALIDATION (scale-up, once pilot succeeds): the full TCGA-Reports corpus (9,523 pairs, 32 cancer
types).

TCGA-Reports (Kefeli et al.) was chosen over REG 2025 as the PRIMARY dataset after direct
verification reversed an earlier tentative lean -- this reversal is documented explicitly because
it should be, not because it's embarrassing. TCGA-Reports: 9,523 machine-readable, OCR-cleaned
pathology reports, 32 cancer types, released CC-BY, no gating, no institutional-email approval
needed, independently validated by two separate curation efforts (Kefeli et al. and a separate
PathText/WsiCaption effort landing on a similarly-sized clean corpus). REG 2025: real (7,385
pairs, 7 organs) but carries two concrete, current risks: (1) its server was recently taken
offline after a malware detection, with data "being fully cleared and reuploaded" -- an
operational reliability concern; (2) its direct successor challenge (REG-squared, 2026) explicitly
bars using challenge data for publications until the official meta-paper is public -- evidence of
standard practice on this platform that, while not confirmed to bind REG 2025 itself (a paper
already publishes using REG 2025 data), should be verified directly before relying on it.

SECONDARY / CROSS-CORPUS GENERALIZATION CHECK: REG 2025's 7,385 pairs, used specifically because
it draws from a different institutional/geographic population (Pan-Asian institutions) than
TCGA (US-based) -- CONTINGENT on direct confirmation of its current publication-use terms, not
assumed clean by default. Training/piloting on TCGA-Reports and evaluating a held-out check on
REG 2025 (or the reverse) is a legitimate, currently-accessible proxy for institutional/geographic
distribution shift -- not as strong as a genuine prospective clinical deployment test (which
honestly requires an institutional partnership that doesn't currently exist), but a real signal,
available now.

AUGMENTATION: light GEOMETRIC augmentation only (rotation, flip) on image patches, applied BEFORE
the frozen Virchow2 encoder -- explicitly EXCLUDING any color or stain augmentation. This connects
directly to an earlier finding in this same project's evidence base: default, ImageNet-style
color-jitter augmentation is documented as actively harmful in H&E histopathology specifically,
because stain intensity is diagnostic signal, not incidental appearance ("weakening color jitter
augmentations improved histopathology self-supervised learning performance," per the field's own
methodology literature). NO text augmentation at all -- paraphrasing or synonym replacement risks
altering diagnostic meaning in clinical text, with no offsetting benefit large enough to justify
the risk in a v1 pilot.

## 7. Pipeline Stages (from the frozen pipeline design)

Stage A (data ingestion): tissue detection, patch extraction (224x224@20x per Section 4), report
segmentation (whole-sentence decomposition -- see Section 6's note: NOT LLM-extracted atomic
findings, deliberately kept simple for v1; naive sentence-splitters break on clinical
abbreviations like "Dr.", "cm.", "gr." -- use an abbreviation-aware splitter).
Stage B (encoding): vision/text encoder forward passes (Section 4), shared-space projection
(Section 4).
Stage C (measure construction): mu_W, nu_T as in Section 3.1; cost matrix C_ij as in Section 3.5.
Stage D (inner optimization): log-domain Sinkhorn solve (Section 3.7) to get pi*, D value.
Stage E (batch assembly): true positives + in-batch negatives (Section 5's batch construction),
NCE-style ratio assembly.
Stage F (backward pass): envelope-theorem gradient (Section 3.7) -- NOT unrolled backprop through
Sinkhorn.
Stage G (monitoring hooks, built into the pipeline, not a separate phase):
  G1. N=M=1 consistency probe: periodically run a forced-degenerate batch and confirm the loss
      matches the Section 3.6 reduction IN THE BALANCED (LARGE-TAU) LIMIT specifically -- not at
      the frozen v1 tau values, per the corrected finding in Section 3.6.
  G2. Coupling diagnostics: log entropy and effective sparsity of pi* every training step.
  G3. Marginal-violation tracking: log KL(pi*1 || mu) and KL(pi*^T 1 || nu) every training step --
      near-zero means the model is behaving close to balanced OT regardless of tau; large values
      confirm the unbalanced/mass-flexibility structure (Axiom A5) is genuinely being used.

## 8. Experiments -- FROZEN (Phase 10) plus Phase 11 additions (STATUS: pending explicit confirmation)

BASELINES:
  A. Attention-pooled InfoNCE -- identical Virchow2+BioClinicalBERT+projection heads+training
     setup, differing only in MIL-attention pooling (not mean pooling -- attention pooling is
     what CONCH/PLIP/MI-Zero actually use) into one embedding per side, then standard InfoNCE.
     Isolates the objective as the sole variable.
  B. Reimplemented MGPath (downstream OT on pooled prompts, per Section 2) -- isolates the
     novelty claim against the closest real prior art.
  C. [PENDING MY CONFIRMATION -- include only if explicitly approved] Attention-pooled InfoNCE
     with the vision encoder UNFROZEN/fine-tuned -- directly tests the Phase 11 objection that
     frozen encoders cap achievable performance (Section 4's "why frozen encoders" note).

METRICS: retrieval (Recall@1/5/10, both directions) as PRIMARY -- matches PathAlign's established
evaluation convention for this model type. Zero-shot classification as a secondary
sanity/generalization signal, not the headline metric. Correspondence-recovery accuracy
(pointing-game style: does the model's highest-transport-mass patch for a phrase fall within a
pathologist-marked region for that phrase) on a SMALL, EXPERT-ANNOTATED evaluation-only subset --
order of 20-50 cases. THIS REQUIRES REAL PATHOLOGIST TIME AND CANNOT BE SUBSTITUTED WITH ANYTHING
SCRAPED FROM PUBLIC DATA -- it is the one genuine external resource dependency in this entire
project, and must be flagged loudly, not silently assumed available, anywhere it's needed.
[PENDING MY CONFIRMATION] Faithfulness/ablation evaluation: ablate the highest-transport-mass
patches for a given phrase and measure whether the model's downstream prediction actually
changes -- tests whether pi* is a FAITHFUL signal of the model's reasoning, not just an ACCURATE
one relative to human annotation (these are different questions; accuracy-vs-annotation does not
establish faithfulness-to-model-reasoning, per this project's own earlier finding that MIL
attention weights are not reliably faithful).

ABLATIONS (exactly three, not a sweep):
  1. MAO vs. Baseline A (tests the objective itself).
  2. Unbalanced MAO (frozen v1 tau values) vs. forced-balanced MAO (tau_1, tau_2 set very large,
     approximating the hard-marginal limit) -- tests whether Axiom A5 (mass flexibility) is doing
     real work.
  3. Annealed epsilon (frozen v1 schedule) vs. a single fixed epsilon value -- tests whether the
     Section 5 scheduling decision matters.

STATISTICS: paired bootstrap resampling for retrieval-metric comparisons (report confidence
intervals on the DIFFERENCE, not just each system's own score). Spearman rank correlation for
both trend hypotheses (H1: does MAO's advantage over baseline correlate with per-case
correspondence heterogeneity; H2: does correspondence-recovery accuracy correlate with decreasing
epsilon across the ablation grid). EXPLICIT, MANDATORY CAVEAT: the correspondence-recovery
evaluation set is small (20-50 cases) by necessity -- any statistical test run on it has genuinely
limited power, and a non-significant result there must be reported as UNDERPOWERED, not as
evidence the underlying hypothesis is false. This caveat must appear in any generated report
output, not be silently omitted.

## 9. Phase 11 Algorithm-Verification Findings (all must be respected, not re-litigated)

- Frozen-encoder ceiling: acknowledged, Section 4, must appear in any paper's limitations section.
- Weakest assumption 1: not every phrase maps to one localized region (e.g., "moderately
  differentiated" applies diffusely) -- MAO's unbalanced formulation handles sparse correspondence
  (most patches to nothing) but the reverse (one phrase, diffuse mass across many patches) is only
  softly accommodated and UNTESTED.
- Weakest assumption 2: linear projection heads (Section 4) may not be expressive enough to align
  two independently-pretrained, unrelated embedding manifolds -- if true, this affects BOTH MAO
  and the InfoNCE baseline equally, making the comparison less informative, not favoring either.
- Weakest assumption 3 (false negatives): two patients' WSIs showing the same diagnosis are
  treated as full negatives despite real morphological/diagnostic overlap. This may hurt MAO MORE
  than InfoNCE, since MAO's loss operates at patch-phrase granularity, pushing the model to assign
  LOW correspondence between a specific patch and specific phrase even when substantively correct
  -- untested whether this is worse in practice than InfoNCE's single global negative score.
- Failure modes acknowledged as v1 scope limitations, not bugs to fix now: duplicated findings
  across report sections (gross vs. microscopic) can artificially concentrate transport mass;
  metastatic/multi-specimen cases (one report, multiple WSIs) are NOT supported by the v1 pipeline,
  which assumes exactly one WSI per report -- this must be stated explicitly as a scope limitation.
- No formal robustness guarantee exists anywhere in this project (Section 3.10) -- must not be
  implied to exist by any generated documentation or paper draft.
- pi*'s faithfulness (not just accuracy against annotations) is untested -- see Section 8's
  pending faithfulness-evaluation addition.

## 10. Verified External Data & Model Sources

| What | Exact source | Access | Destination |
|---|---|---|---|
| TCGA whole-slide images | GDC Data Portal, portal.gdc.cancer.gov, GDC Data Transfer Tool | Open | data/raw/wsi/ |
| TCGA-Reports (9,523 cleaned reports) | Mendeley Data: data.mendeley.com/datasets/hyg5xkznpx/1 (CC-BY) | Open | data/raw/reports/ |
| TCGA-Reports processing code (reference only) | github.com/jkefeli/tcga-path-reports | Open | not needed for v1 |
| Virchow2 weights | HuggingFace: paige-ai/Virchow2 | GATED -- institutional email required | auto-cached by transformers/timm, do not commit |
| BioClinicalBERT weights | HuggingFace: emilyalsentzer/Bio_ClinicalBERT | Open | auto-cached, do not commit |

PRECAUTION: raw .svs files are large (hundreds of MB to a few GB each). NEVER bulk-download the
full pilot set. Process one WSI at a time: download, patch, filter, encode, save ONLY the
resulting embedding to data/cache/embeddings/, then delete the raw slide. Embeddings are the
persistent artifact; raw slides are not.

## 11. Non-Negotiable Engineering Requirements (from the Phase 12 implementation audit)

1. Patch filtering (blur/pen-mark/fold removal) is a required module, not optional -- never named
   in early architecture discussions but standard and necessary.
2. Train/val/test splitting MUST be PATIENT-LEVEL, not slide-level. Some patients have multiple
   specimens. Slide-level splitting risks the same patient appearing in both training data and
   the correspondence-recovery evaluation set, silently invalidating H1/H2.
3. Feature caching is required: since both encoders are frozen, embeddings never change during
   training and must be computed ONCE, cached, and reused -- not recomputed every step.
4. The Sinkhorn solver MUST be log-domain stabilized (Section 3.7) -- this is a documented,
   real numerical-stability requirement, not a style preference.
5. A gradient-verification module (finite-difference check of the analytical envelope-theorem
   gradient against a numerical gradient, on small toy tensors) is MANDATORY and must pass before
   any other phase proceeds. The envelope-theorem gradient is a custom backward pass, not standard
   autodiff-through-everything -- an implementation error here would silently corrupt every
   downstream result without throwing any error.
6. Mixed precision must be a per-module policy (Section 5), never a single blanket toggle.
