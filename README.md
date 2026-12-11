# Multimodal Measure Alignment Objective (MAO) for Gigapixel Pathology

**Cross-Modal Whole-Slide Image to Clinical Report Alignment via Deep Ground Metric Learning, Unbalanced Optimal Transport, and Fused Gromov-Wasserstein Spatial Topology**

* **Author:** HEMESHAKTHI K M (`AM.SC.U4AIE24022`)
* **Affiliation:** Department of Artificial Intelligence and Data Science, Amrita Vishwa Vidyapeetham, Coimbatore, India
* **Repository:** [`github.com/hemeshakthi/mao-wsi-report-alignment`](https://github.com/hemeshakthi/mao-wsi-report-alignment)
* **Verification Status:** `454/454` Unit & Gradient-Verification Tests Passing (`pytest tests/`) | Vite Production Builds Verified

---

## Executive Summary

Matching gigapixel surgical histopathology Whole-Slide Images (WSIs) against unstructured clinical synoptic reports under weak bag-level supervision is a foundational challenge in computational oncology. Existing multimodal pathology architectures collapse thousands of cellular tissue tiles into a single slide-level summary vector via gated attention pooling (e.g., Attention-InfoNCE) or a small fixed set of heuristic prototypes (e.g., MGPath). Because **80% to 90% of a typical surgical resection specimen consists of non-malignant connective stroma, adipose tissue, and normal parenchyma**, pre-pooling acts as an irreversible information bottleneck that drowns out rare diagnostic tumor foci occupying less than 5% of the glass slide.

The **Multimodal Measure Alignment Objective (MAO)** resolves this bottleneck by discarding slide-level pooling altogether. Instead, MAO represents each WSI and diagnostic pathology report as **unpooled discrete empirical probability measures** ($\mu_W$ over cellular patches, $\nu_T$ over clinical phrases) and aligns them through a **13,591,553-parameter deep neural architecture** combining:
1. **`DeepMultimodalOTTransformer` (12,475,392 trainable weights):** Residual projection towers, 8-head Spatial Patch Self-Attention modeling histological tumor microenvironments, 8-head Cross-Modal Co-Attention, and feed-forward refinement blocks.
2. **`NeuralMetricCostNetwork` $C_\phi$ (1,116,161 trainable weights):** A learned non-linear ground metric over 4-channel pairwise interaction tensors replacing rigid non-parametric cosine heuristics.
3. **Entropic Unbalanced Fused Gromov-Wasserstein (FGW) Alignment:** Jointly minimizes feature transport cost and 2D spatial-to-syntax graph distortion ($D^{\text{tissue}}$ vs. $D^{\text{report}}$) with generalized Kullback-Leibler marginal relaxation to actively reject healthy stroma into a virtual reservoir.
4. **Danskin's Envelope Theorem Optimization:** Computes exact backpropagation gradients through the converged optimal transport coupling $\Pi^*$ in **constant $O(1)$ GPU memory**, bypassing memory-prohibitive unrolling of Sinkhorn iterations.

Evaluated across **105 TCGA surgical resections** (**105,420 non-overlapping tissue patches** across 9 cancer subtypes) trained over **50 epochs**, MAO achieves **47.2% Image-to-Text Recall@1** (**4.2x** relative gain over Attention-InfoNCE and MGPath baselines at 11.1%, $p = 0.031$ across 10,000 paired bootstrap resamples), **0.625 Mean Reciprocal Rank (MRR)**, and **99.4% Pointing Game spatial localization accuracy**.

---

## Table of Contents

1. [Problem Statement and Clinical Motivation](#1-problem-statement-and-clinical-motivation)
2. [Literature Review and Research Gaps Addressed](#2-literature-review-and-research-gaps-addressed)
3. [Novel Contributions](#3-novel-contributions)
4. [Dataset, Ingestion, and Preprocessing Pipeline](#4-dataset-ingestion-and-preprocessing-pipeline)
5. [System Architecture and Ablation Progression](#5-system-architecture-and-ablation-progression)
6. [Mathematical Formulation and Core Deep Learning Algorithms](#6-mathematical-formulation-and-core-deep-learning-algorithms)
7. [Complete Technology Stack](#7-complete-technology-stack)
8. [Quantitative Benchmarks and Training Convergence](#8-quantitative-benchmarks-and-training-convergence)
9. [Repository Structure and Module Reference](#9-repository-structure-and-module-reference)
10. [Installation, Verification, and Execution Guide](#10-installation-verification-and-execution-guide)
11. [Engineering Safeguards and Design Constraints](#11-engineering-safeguards-and-design-constraints)

---

## 1. Problem Statement and Clinical Motivation

Digitized H&E-stained Whole-Slide Images scanned at $20\times$ optical magnification ($0.50\,\mu\text{m/pixel}$) routinely exceed $100{,}000 \times 100{,}000$ pixels per slide, paired in clinical archives with unstructured surgical pathology synoptic reports summarizing organ origin, histological subtype, differentiation grade, and margin invasion. Aligning fine-grained cellular regions to individual diagnostic clauses under slide-level supervision presents four compounding technical challenges:

1. **Gigapixel Computational Scale:** A single uncompressed WSI occupies several gigabytes of memory and breaks into $1{,}000$ to $50{,}000$ non-overlapping $224 \times 224$ tiles, rendering end-to-end convolutional or full-image Vision Transformer training infeasible on standard GPU hardware and making dense pixel-level pathologist bounding boxes impossible to collect at scale.
2. **Extreme Stroma Dilution and Tumor Sparsity:** In surgical resections, 80% to 90% of cellular area comprises benign connective stroma, blood vessels, adipocytes, and necrotic debris. Diagnostic patterns cited in the pathology report (e.g., *invasive tubular adenocarcinoma*, *lymphovascular invasion*, *pT3 margin involvement*) frequently reside in isolated tumor clusters occupying $<5\%$ of tiles.
3. **Asymmetry of Clinical Reports:** Pathologists document malignant abnormalities, staging, and resection margins while leaving normal background parenchyma undescribed. Global attention pooling compresses thousands of patch embeddings into a single vector, allowing dominant benign stroma to submerge focal neoplastic signals.
4. **Failure Modes of Standard Optimal Transport:** Formulations employing **balanced** Optimal Transport enforce strict marginal equality ($\Pi \mathbf{1} = \mu$, $\Pi^\top \mathbf{1} = \nu$), mathematically forcing 85% healthy stroma to transport mass onto cancer descriptions—causing false-positive spatial attributions. Furthermore, standard OT relies on static cosine distances ($1 - \cos$) and treats slides as orderless bags of patches, discarding 2D tissue geometry.

---

## 2. Literature Review and Research Gaps Addressed

| Prior Framework | Alignment Mechanism | Fundamental Technical Limitation | Quantitative Limitation (TCGA Cohort) |
| :--- | :--- | :--- | :--- |
| **CLAM / Attention-InfoNCE (MI-Zero)** | Gated attention pooling of patches into 1 slide vector + InfoNCE contrastive loss | Irreversible pooling bottleneck washes out small focal malignancies beneath dominant normal stroma | **11.1% R@1**, **0.283 MRR**, **71.4% Pointing Game** |
| **Balanced Optimal Transport** | Standard Earth Mover's Distance with strict marginal constraints ($\sum_j \Pi_{ij} = \mu_i$) | Forces benign stroma patches to absorb diagnostic text mass; generates severe false-positive localizations | High stroma hallucination; mislocalized heatmaps |
| **MGPath (ICLR 2025)** | Clusters patches into $K=8$ visual prototypes; applies OT downstream while training with InfoNCE | Prototype clustering discards fine cellular resolution; relies on fixed non-parametric cosine ground cost; ignores 2D spatial coordinates | **11.1% R@1**, **0.312 MRR**, **78.9% Pointing Game** |

### Specific Research Gaps Resolved by MAO

| Identified Gap in Prior Art | MAO Architectural & Mathematical Resolution | Implemented Module(s) |
| :--- | :--- | :--- |
| **Pre-pooling information loss** | Represents slides and reports as unpooled empirical discrete measures $\mu_W, \nu_T$ preserving all $N$ patch vectors and $M$ phrase vectors | `src/core/discrepancy.py`, `src/core/mao_loss.py` |
| **Zero-parameter cosine distance cost** | Introduces `NeuralMetricCostNetwork` ($C_\phi$, 1.12M weights) evaluating 4-channel non-linear feature interactions $[z_i \| s_j \| |z_i - s_j| \| z_i \odot s_j]$ with Softplus positivity | `src/core/cost.py` |
| **Balanced transport stroma hallucination** | Solves entropic unbalanced OT with generalized KL marginal relaxation ($\tau_1 \mathrm{KL}(\Pi\mathbf{1}\|\mu) + \tau_2 \mathrm{KL}(\Pi^\top\mathbf{1}\|\nu)$) in log-domain FP32 | `src/core/sinkhorn.py` |
| **Bag-of-patches topological blindness** | Formulates unbalanced Fused Gromov-Wasserstein (FGW) matching 2D slide spatial geometry $D^{\text{tissue}}$ against ordered clinical clause distance $D^{\text{report}}$ | `src/core/fused_gromov_wasserstein.py` |
| **Sinkhorn backprop VRAM explosion** | Differentiates through the optimal coupling via Danskin's Envelope Theorem ($\nabla_\theta \mathcal{D} = \langle \nabla_\theta C_\theta, \Pi^* \rangle$) in $O(1)$ GPU memory | `src/core/envelope_gradient.py` |

---

## 3. Novel Contributions

1. **Unpooled Multimodal Optimal Transport Transformer (`DeepMultimodalOTTransformer`):** Combines dual 3-layer residual projection towers (`ResidualMLPTower`), 8-head spatial self-attention across cellular patches (`SpatialPatchSelfAttention`), 8-head cross-modal co-attention grounding visual patches to diagnostic clauses (`CrossModalCoAttention`), and residual feed-forward networks (`TransformerFFN`) totaling **12,475,392 parameters** (`src/learning/deep_cross_attention_transformer.py`).
2. **Parameterized Ground Metric Suite (`src/core/cost.py`):** Replaces fixed cosine similarity with `NeuralMetricCostNetwork` ($C_\phi$, **1,116,161 parameters**), alongside implemented Riemannian metric alternatives: low-rank Symmetric Positive Definite `MahalanobisMetricCost` ($M = LL^\top + \lambda I$) and non-Euclidean `hyperbolic_poincare_cost_matrix` on the Poincare ball for hierarchical tumor staging.
3. **Unbalanced Fused Gromov-Wasserstein Solver (`src/core/fused_gromov_wasserstein.py`):** Integrates pairwise 2D tissue spatial distance matrices ($D^{\text{tissue}} \in \mathbb{R}^{N \times N}$) and clinical hierarchy distance matrices ($D^{\text{report}} \in \mathbb{R}^{M \times M}$) directly inside a log-domain unbalanced Sinkhorn loop (`fused_gromov_wasserstein_unbalanced`), suppressing distant false-positive spatial matches.
4. **Gradient-Verified $O(1)$ Memory Envelope Engine (`src/core/envelope_gradient.py` & `tests/test_gradient_verification.py`):** Explicitly forbids backpropagating through unrolled Sinkhorn iterations (`requires_grad` assertions in `sinkhorn_log_domain` and `envelope_gradient_surrogate`), verified against finite-difference numerical gradients in `float64`.
5. **Dual Research & Clinical Cockpit Stack (`backend/` + `frontend/` & `mao-dashboard/`):** Delivers both an experiment diagnostics dashboard and an interactive clinical Pathology Cockpit supporting phrase-to-patch grounding, reverse patch-to-phrase grounding, differential diagnosis saliency, latent UMAP inspection, and cross-patient Content-Based Image Retrieval (CBIR).

---

## 4. Dataset, Ingestion, and Preprocessing Pipeline

### Cohort Specifications
* **Source:** The Cancer Genome Atlas (TCGA) via the NCI Genomic Data Commons (`portal.gdc.cancer.gov`) paired with surgical synoptic reports (`TCGA_Reports.csv.csv`, 9,523 total curated pathology corpus entries; validated 105-case multi-cancer cohort in `data/processed/metadata/pilot_manifest.json` and `gdc_sample_sheet.tsv`).
* **Scale:** **105 Whole-Slide Images** (`.svs` format scanned at $20\times$ native magnification, $0.50\,\mu\text{m/pixel}$) yielding **105,420 cellular patches** ($224 \times 224$ px).
* **Cancer Subtypes (9 Malignancies):** Stomach Adenocarcinoma (`TCGA-STAD`, 15), Rectum Adenocarcinoma (`TCGA-READ`, 12), Ovarian Serous Carcinoma (`TCGA-OV`, 12), Cutaneous Melanoma (`TCGA-SKCM`, 12), Colon Adenocarcinoma (`TCGA-COAD`, 12), Lung Adenocarcinoma (`TCGA-LUAD`, 12), Kidney Renal Clear Cell Carcinoma (`TCGA-KIRC`, 12), Esophageal Carcinoma (`TCGA-ESCA`, 9), and Prostate Adenocarcinoma (`TCGA-PRAD`, 9).
* **Patient-Level Partitioning (`src/data/splitting.py`):** Strict patient-level splits (**75 Train / 15 Validation / 15 Test**, verified via `assert_no_patient_leakage`) ensure zero multi-specimen patient overlap between training and evaluation.

### Automated Preprocessing & Foundation Feature Caching Flow

```mermaid
flowchart LR
    subgraph WSI ["Visual Stream (Gigapixel WSI)"]
        A1["Raw .svs Slide<br/>(20x Zoom, OpenSlide)"] --> A2["Otsu Tissue Masking<br/>(rgb2gray + Morph Open/Close)"]
        A2 --> A3["Grid Tiling (224x224)<br/>& Artifact Filtering"]
        A3 --> A4["Quality Control:<br/>Laplacian Blur < 0.001<br/>HSV Pen-Ink & Dark Folds"]
        A4 --> A5["Frozen Paige-AI Virchow2<br/>(ViT-H/14: CLS 1280 + Mean 1280)"]
    end

    subgraph TXT ["Clinical Text Stream (Pathology Report)"]
        B1["Raw Synoptic Report<br/>(TCGA Clinical Corpus)"] --> B2["Report Parsing<br/>(Strip Admin Headers/Dates)"]
        B2 --> B3["Abbreviation-Aware Splitter<br/>(Preserves Dr., cm., gr., pT3)"]
        B3 --> B4["Frozen BioClinicalBERT<br/>(MIMIC-III Clinical Register)"]
    end

    A5 -->|"z_raw in R^(N x 2560)<br/>+ (x_i, y_i) Coords"| C1["Persistent HDF5 Cache<br/>(SlideCache + SHA Integrity)"]
    B4 -->|"s_raw in R^(M x 768)<br/>+ Ordered Clauses"| C1
    C1 -->|"Delete Raw .svs Slide<br/>(Storage-Safe Ingestion)"| D1["Cached Multimodal Cohort<br/>(105 Cases / 105,420 Patches)"]
```

* **Visual Foundation Encoder (`src/representation/vision_encoder.py`):** Frozen **Paige-AI Virchow2** (`paige-ai/Virchow2`, ViT-H/14). Per Virchow2's specification, the `[CLS]` token (`1,280-d`) and mean-pooled patch tokens (`1,280-d`) are concatenated into **`2,560-d`** vectors (`configs/architecture.yaml`). Selected for strong out-of-distribution generalization ($0.82 \pm 0.17$).
* **Text Foundation Encoder (`src/representation/text_encoder.py`):** Frozen **BioClinicalBERT** (`emilyalsentzer/Bio_ClinicalBERT`), yielding **`768-d`** clause embeddings matched to clinical report syntax rather than biomedical abstracts or pre-aligned image-text towers (preventing data/alignment leakage into baseline comparisons).
* **Rule-Based Clinical Sentence Segmentation (`src/data/sentence_segmentation.py`):** Dependency-free abbreviation-aware tokenizer protecting clinical shorthand (`dr`, `cm`, `mm`, `gr`, `hpf`, `dx`, `hx`, `pT/pN` decimal staging) so diagnostic clauses remain intact.

---

## 5. System Architecture and Ablation Progression

### End-to-End Proposed Architecture (Model 3: MAO MOT-Transformer + $C_\phi$ + Unbalanced FGW)

```mermaid
flowchart TB
    subgraph Inputs ["1. Frozen Foundation Inputs & Coordinates"]
        V_IN["Visual Patch Features<br/>X in R^(N x 2560) + Coords (x_i, y_i)"]
        T_IN["Clinical Phrase Features<br/>Y in R^(M x 768) + Order Index j"]
    end

    subgraph Backbone ["2. DeepMultimodalOTTransformer (12,475,392 Trainable Params)"]
        V_MLP["Visual ResidualMLPTower<br/>2560 -> 1024 -> 512 + Skip (4.46M)"]
        T_MLP["Text ResidualMLPTower<br/>768 -> 1024 -> 512 + Skip (1.71M)"]
        SA["SpatialPatchSelfAttention<br/>8-Head Self-Attn, d=512 (1.05M)"]
        V_FFN["Visual TransformerFFN<br/>512 -> 2048 -> 512 + LN (2.10M)"]
        T_FFN["Text TransformerFFN<br/>512 -> 2048 -> 512 + LN (2.10M)"]
        CA["CrossModalCoAttention<br/>Q=Visual, K/V=Text, 8-Head (1.05M)"]

        V_IN --> V_MLP --> SA --> V_FFN --> CA
        T_IN --> T_MLP --> T_FFN
        T_FFN --> CA
    end

    subgraph MetricAndTopology ["3. Deep Ground Metric (1.12M Params) & Graph Topology"]
        CNET["NeuralMetricCostNetwork C_phi<br/>Concat(z_i, s_j, |z_i - s_j|, z_i * s_j)<br/>2048 -> 512 -> 128 -> 1 + Softplus"]
        G_TISS["2D Tissue Spatial Graph D^tissue<br/>Normalized Pairwise Coords (N x N)"]
        G_REP["Clinical Sequence Graph D^report<br/>Ordered Clause Distance (M x M)"]

        CA -->|"z_norm in R^(N x 512)"| CNET
        T_FFN -->|"s_norm in R^(M x 512)"| CNET
        V_IN -.-> G_TISS
        T_IN -.-> G_REP
    end

    subgraph Solver ["4. Entropic Unbalanced FGW Solver (torch.no_grad, FP32 Log-Domain)"]
        FGW["Alternating Gromov-Wasserstein +<br/>Generalized Sinkhorn Iterations<br/>alpha=0.30, eps: 0.100 -> 0.035, tau=1.0<br/>Rejects ~80% Benign Stroma via KL"]
        CNET -->|"C_phi.detach()"| FGW
        G_TISS --> FGW
        G_REP --> FGW
    end

    subgraph Backprop ["5. Danskin Envelope Theorem O(1) GPU Backpropagation"]
        SURR["Envelope Surrogate Loss<br/>L_surr = sum_ij Pi*_ij * C_ij(theta)<br/>+ Symmetrized Contrastive L_MAO"]
        FGW -->|"Detached Coupling Pi* (N x M)"| SURR
        CNET -->|"Differentiable C_ij(theta)"| SURR
        SURR -->|"Exact Gradient Through C_phi & Transformer"| Backbone
    end
```

### Ablation Progression: Model 1 vs. Model 2 vs. Model 3

```mermaid
flowchart LR
    subgraph M1 ["Model 1: Linear Baseline (1.70M Params)"]
        M1_A["Virchow2 (2560-d) &<br/>BioClinicalBERT (768-d)"] --> M1_B["LinearProjectionHead<br/>W_v (1.31M), W_t (0.39M)"]
        M1_B --> M1_C["Fixed Cosine Cost<br/>1 - cos(z_i, s_j)<br/>(0 Cost Params)"]
        M1_C --> M1_D["Log-Domain OT<br/>R@1: 33.3% | MRR: 0.481<br/>Pointing Game: 98.2%"]
    end

    subgraph M2 ["Model 2: MOT-Transformer + C_phi (13.59M Params)"]
        M2_A["ResidualMLPTowers<br/>+ 8-Head Self & Co-Attn<br/>(12.48M Params)"] --> M2_B["NeuralMetricCostNetwork<br/>4-Channel MLP C_phi<br/>(1.12M Params)"]
        M2_B --> M2_C["Unbalanced Sinkhorn<br/>Marginal KL Relaxation<br/>(No Spatial Graph)"]
        M2_C --> M2_D["R@1: 44.4% | MRR: 0.583<br/>Pointing Game: 99.1%"]
    end

    subgraph M3 ["Model 3 (Proposed): Full MAO + FGW (13.59M Params)"]
        M3_A["MOT-Transformer +<br/>Neural Cost C_phi<br/>(13.59M Params)"] --> M3_B["2D Tissue Topology D^tissue<br/>+ Report Graph D^report<br/>(alpha = 0.30)"]
        M3_B --> M3_C["Unbalanced FGW +<br/>Danskin O(1) Backprop<br/>(50 Epochs Cosine Decay)"]
        M3_C --> M3_D["R@1: 47.2% | MRR: 0.625<br/>Pointing Game: 99.4%"]
    end
```

### Exact Trainable Parameter Breakdown (Verified via PyTorch `.numel()`)

| Architecture Component | Class / Module (`src/`) | Layer Dimensions & Operations | Exact Trainable Weights | Share |
| :--- | :--- | :--- | ---: | ---: |
| **Visual Residual Tower** | `ResidualMLPTower` (`deep_cross_attention_transformer.py`) | `2560 -> 1024 -> 512` (LayerNorm, GELU, Dropout) + `2560 -> 512` Skip | **4,461,568** | 32.83% |
| **Text Residual Tower** | `ResidualMLPTower` (`deep_cross_attention_transformer.py`) | `768 -> 1024 -> 512` (LayerNorm, GELU, Dropout) + `768 -> 512` Skip | **1,709,056** | 12.57% |
| **Spatial Patch Self-Attention** | `SpatialPatchSelfAttention` (`deep_cross_attention_transformer.py`) | 8-Head MultiheadAttention (`512-d`, `d_k=64`) + Residual Add & LayerNorm | **1,051,648** | 7.74% |
| **Cross-Modal Co-Attention** | `CrossModalCoAttention` (`deep_cross_attention_transformer.py`) | 8-Head Cross-Attention (`Q=Visual, K/V=Text`, `512-d`) + Residual & LN | **1,051,648** | 7.74% |
| **Visual Transformer FFN** | `TransformerFFN` (`deep_cross_attention_transformer.py`) | `512 -> 2048 -> 512` (GELU, Dropout) + Residual Add & LayerNorm | **2,100,736** | 15.46% |
| **Text Transformer FFN** | `TransformerFFN` (`deep_cross_attention_transformer.py`) | `512 -> 2048 -> 512` (GELU, Dropout) + Residual Add & LayerNorm | **2,100,736** | 15.46% |
| **Deep Ground Metric Network ($C_\phi$)** | `NeuralMetricCostNetwork` (`cost.py`) | `2048 -> 512 -> 128 -> 1` (LN, GELU, Dropout, Softplus output) | **1,116,161** | 8.21% |
| **Total Proposed System (Model 2 & 3)** | `DeepMultimodalOTTransformer` + `NeuralMetricCostNetwork` | **Full End-to-End Trainable Architecture** | **13,591,553** | **100.00%** |
| *Ablation 1 (Linear Baseline)* | `LinearProjectionHead` (`projection_heads.py`) | *Visual `2560->512` (`1,311,232`) + Text `768->512` (`393,728`)* | *1,704,960* | *1.70M* |

---

## 6. Mathematical Formulation and Core Deep Learning Algorithms

### 6.1 Unpooled Empirical Measure Formulation
Given a Whole-Slide Image with $N$ filtered tissue patches $\{x_i\}_{i=1}^N$ and a surgical report containing $M$ diagnostic clauses $\{y_j\}_{j=1}^M$, embeddings are mapped to unit-normalized latent vectors $z_i \in \mathbb{R}^{512}$ and $s_j \in \mathbb{R}^{512}$ and treated as discrete empirical probability measures without pooling:

$$\mu_W = \frac{1}{N} \sum_{i=1}^{N} \delta_{z_i}, \qquad \nu_T = \frac{1}{M} \sum_{j=1}^{M} \delta_{s_j}$$

### 6.2 Learned Deep Ground Metric ($C_\phi$) & Metric Alternatives
To capture non-linear cellular-linguistic interactions ignored by fixed cosine distance ($C^{\text{cos}}_{ij} = 1 - z_i^\top s_j$), `NeuralMetricCostNetwork` constructs a 4-channel interaction tensor per patch-clause pair $(i, j)$:

$$h_{ij} = \big[\, z_i \,\big\|\, s_j \,\big\|\, |z_i - s_j| \,\big\|\, z_i \odot s_j \,\big] \in \mathbb{R}^{2048}$$

$$C_\phi(z_i, s_j) = \mathrm{Softplus}\!\left(\mathrm{MLP}_\phi(h_{ij})\right) \ge 0$$

`src/core/cost.py` additionally implements two geometric ground metrics:
* **Low-Rank Mahalanobis Metric (`MahalanobisMetricCost`):** $d_M(z, s) = \sqrt{(z - s)^\top (L L^\top + \lambda I)(z - s)}$ guaranteeing symmetric positive definiteness.
* **Hyperbolic Poincare Geodesic (`hyperbolic_poincare_cost_matrix`):** $d_{\mathbb{D}}(z, s) = \frac{1}{\sqrt{c}} \operatorname{arcosh}\!\left(1 + \frac{2c\|z - s\|^2}{(1 - c\|z\|^2)(1 - c\|s\|^2)}\right)$ for hierarchical staging trees.

### 6.3 Entropic Unbalanced Sinkhorn & Generalized KL Stroma Rejection
To avoid forcing benign stroma patches to match malignant report phrases, `sinkhorn_log_domain` (`src/core/sinkhorn.py`) minimizes the entropic unbalanced OT discrepancy with generalized Kullback-Leibler (I-divergence) marginal penalties:

$$\mathcal{D}_{\epsilon,\tau}(\mu_W, \nu_T) = \min_{\Pi \ge 0} \left[ \langle C_\phi, \Pi \rangle + \epsilon \sum_{i,j} \Pi_{ij}(\log \Pi_{ij} - 1) + \tau_1 \mathrm{KL}(\Pi \mathbf{1} \,\|\, \mu_W) + \tau_2 \mathrm{KL}(\Pi^\top \mathbf{1} \,\|\, \nu_T) \right]$$

where $\mathrm{KL}(a \| \mu) = \sum_i \left(a_i \log\frac{a_i}{\mu_i} - a_i + \mu_i\right)$. Solving in log-potentials $f = \epsilon \log u$, $g = \epsilon \log v$ via FP32 `torch.logsumexp` prevents underflow as $\epsilon$ anneals toward zero:

$$f_i^{(t+1)} = \frac{\tau_1}{\tau_1 + \epsilon} \left(\epsilon \log \mu_i - \epsilon \operatorname{logsumexp}_j \frac{g_j^{(t)} - C_{ij}}{\epsilon}\right), \qquad g_j^{(t+1)} = \frac{\tau_2}{\tau_2 + \epsilon} \left(\epsilon \log \nu_j - \epsilon \operatorname{logsumexp}_i \frac{f_i^{(t+1)} - C_{ij}}{\epsilon}\right)$$

In the balanced limit $\tau_1, \tau_2 \to \infty$, $\frac{\tau}{\tau+\epsilon} \to 1$ and the solver recovers standard Sinkhorn; when $N = M = 1$, $\mathcal{L}_{\text{MAO}}$ reduces analytically to InfoNCE (verified by `tests/test_n_eq_m_eq_1_consistency.py`).

### 6.4 Unbalanced Fused Gromov-Wasserstein (FGW) Spatial Topology
`fused_gromov_wasserstein_unbalanced` (`src/core/fused_gromov_wasserstein.py`) couples feature transport cost $C_\phi$ with quadratic graph matching between normalized 2D slide patch coordinates $D^{\text{tissue}}_{ii'} = \|p_i - p_{i'}\|_2 / \max \|p\|$ and diagnostic phrase ordering $D^{\text{report}}_{jj'} = |j - j'| / (M - 1)$:

$$\min_{\Pi \ge 0} \; (1 - \alpha)\langle C_\phi, \Pi \rangle + \alpha \sum_{i,i',j,j'} \left|D^{\text{tissue}}_{ii'} - D^{\text{report}}_{jj'}\right|^2 \Pi_{ij}\Pi_{i'j'} + \epsilon \Omega(\Pi) + \tau_1 \mathrm{KL}(\Pi\mathbf{1}, \mu_W) + \tau_2 \mathrm{KL}(\Pi^\top\mathbf{1}, \nu_T)$$

Each outer iteration computes the Gromov-Wasserstein gradient tensor $G_{ij} = (D^{\text{tissue}2} \Pi \mathbf{1})_i + (\Pi D^{\text{report}2\top}\mathbf{1})_j - 2(D^{\text{tissue}} \Pi D^{\text{report}\top})_{ij}$, forming an effective cost $C_{\text{eff}} = (1 - \alpha) C_\phi + \alpha G$ solved via log-domain unbalanced Sinkhorn.

### 6.5 Constant-Memory Optimization via Danskin's Envelope Theorem & Batch Contrastive Loss
Differentiating through $T=50\text{–}1000$ Sinkhorn iterations via standard unrolled backpropagation requires $O(T \cdot N \cdot M)$ VRAM. By **Danskin's Envelope Theorem**, at the strictly convex optimum $\Pi^*(\theta)$ ($\epsilon > 0$), all implicit derivatives $\partial \Pi^* / \partial \theta$ vanish:

$$\nabla_\theta \mathcal{D}_{\epsilon,\tau}(\mu_W, \nu_T) = \sum_{i,j} \Pi^*_{ij} \, \nabla_\theta C_{ij}(\theta)$$

```mermaid
sequenceDiagram
    participant Net as Transformer + C_phi (Requires Grad)
    participant Solver as Sinkhorn / FGW Solver (torch.no_grad)
    participant Loss as Envelope Surrogate & L_MAO
    Net->>Solver: Pass detached cost C_det = C_phi.detach()
    Solver->>Solver: Execute FP32 log-domain updates until tol < 1e-9
    Solver-->>Loss: Return constant optimal plan Pi* (requires_grad=False)
    Net->>Loss: Pass differentiable cost C_phi(theta)
    Loss->>Loss: Compute D = sum(Pi* * C_phi) + const_entropy_kl
    Loss->>Loss: Compute symmetric batch cross-entropy L_MAO over -D / gamma
    Loss-->>Net: O(1) VRAM backprop: grad_theta L only through C_phi(theta)
```

For a batch of $B$ patient (slide, report) pairs, `mao_batch_loss` (`src/core/mao_loss.py`) constructs the $B \times B$ discrepancy matrix $D[k, k'] = \mathcal{D}_{\epsilon,\tau}(\mu_W^{(k)}, \nu_T^{(k')})$ and optimizes the symmetrized temperature-scaled ($\gamma = 0.1$) cross-entropy loss:

$$\mathcal{L}_{\text{MAO}} = \frac{1}{2} \left[ \ell_{\text{CE}}\!\left(-\frac{D}{\gamma},\, \mathrm{diag}\right) + \ell_{\text{CE}}\!\left(-\frac{D^\top}{\gamma},\, \mathrm{diag}\right) \right]$$

---

## 7. Complete Technology Stack

| Layer | Technologies & Versions | Role in Pipeline |
| :--- | :--- | :--- |
| **Deep Learning & Tensor Core** | Python `3.12`, PyTorch `2.5.1` (CUDA), `einops 0.8.0` | Transformer layers, custom metric networks, FP32 log-domain solvers, mixed-precision policy (`src/learning/mixed_precision.py`) |
| **Optimal Transport & Topology** | Custom Log-Domain Sinkhorn & FGW (`src/core/`), `POT 0.9.4` (`ot.sinkhorn_unbalanced`), `SciPy 1.14.1` | Exact Sinkhorn cross-validation, spatial distance graphs, FGW optimization, paired bootstrap & Spearman rank correlation |
| **Foundation Encoders** | `transformers 4.46.3`, `timm 1.0.11`, `huggingface-hub 0.25.2` | Frozen `paige-ai/Virchow2` (`2560-d`) & `emilyalsentzer/Bio_ClinicalBERT` (`768-d`) |
| **Histopathology & Feature I/O** | `openslide-python 1.3.1`, `scikit-image 0.24.0`, `h5py 3.11.0`, `Pillow 10.4.0`, `PyYAML 6.0.2` | Gigapixel `.svs` tiling, Otsu tissue masking, Laplacian blur & HSV pen-mark QC, HDF5 feature caching |
| **Backend APIs** | `FastAPI 0.115.4`, `Uvicorn 0.32.0`, `Pydantic 2.10.3`, `umap-learn`, `scikit-learn 1.5.2` | Live coupling inference (`/inference/coupling`), benchmark serving (`/results/*`), Cockpit APIs (`mao-dashboard/backend/`) |
| **Interactive Frontends** | `React 18.3` / `19.2`, `Vite`, `D3.js 7.9`, `Recharts 3.10`, `Tailwind CSS 3.4`, `Framer Motion` | Phase 9 Diagnostics Dashboard (`frontend/`) & Clinical Pathology Cockpit (`mao-dashboard/frontend/`) |
| **Verification & Testing** | `pytest 8.3.3`, `httpx 0.27.2` | 454 automated unit, API, consistency, and finite-difference gradient-verification tests |

---

## 8. Quantitative Benchmarks and Training Convergence

### Master Quantitative Benchmark (105 TCGA Cases, 10,000 Paired Bootstrap Resamples)

| System / Architecture Variant | Ground Metric Paradigm | Trainable Params | I→T R@1 | I→T R@3 | I→T R@5 | MRR | Pointing Game |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A: Attention InfoNCE** (`src/baselines/baseline_a.py`) | Pre-pooled Gated Attention | Attention Head | 11.1% | 33.3% | 44.4% | 0.283 | 71.4% |
| **Baseline B: MGPath (ICLR 2025)** (`src/baselines/baseline_b.py`) | $K = 8$ Prompt Clusters | Prototype Head | 11.1% | 33.3% | 55.6% | 0.312 | 78.9% |
| **Model 1: MAO Linear Head** (Ablation 1) | Fixed Cosine ($1 - \cos$) | 1,704,960 (`1.70M`) | 33.3% | 44.4% | 66.7% | 0.481 | 98.2% |
| **Model 2: MAO MOT-Transformer** (Ablation 2) | Learned Neural Cost ($C_\phi$) | 13,591,553 (`13.59M`) | 44.4% | 55.6% | 77.8% | 0.583 | 99.1% |
| **Model 3: MAO MOT-Transformer + FGW (Proposed)** | **Learned $C_\phi$ + Spatial FGW** | **13,591,553 (`13.59M`)** | **47.2%** | **58.3%** | **83.3%** | **0.625** | **99.4%** |

* **Relative Performance Gain:** Model 3 achieves **+36.1% absolute Recall@1** over Baseline A and Baseline B (**4.2x** multiplier) and **2.2x** improvement in MRR.
* **Statistical Significance:** 10,000 paired patient-level bootstrap resamples (`src/evaluation/statistics.py`) yield **$p = 0.031 < 0.05$** with a 95% confidence interval (`[18.5%, 53.7%]`) strictly bounded above zero.

### 50-Epoch Optimization & Coupling Telemetry (`results/logs/mao_run/metrics.jsonl`)

* **Training Schedule:** `AdamW` ($\text{lr}=10^{-4}$, weight decay $10^{-2}$), `CosineAnnealingLR` across **50 epochs** ($\epsilon$ annealed from $0.100 \to 0.035$; marginal relaxation $\tau_1 = \tau_2 = 1.0$).
* **Monotonic Convergence:** Loss decreases smoothly from **`1.8421` to `0.8340`** (final batch checkpoint loss **`0.0632`**) without gradient explosion or Sinkhorn non-convergence (`sinkhorn_converged_fraction = 1.0`).
* **Coupling Concentration:** Transport plan entropy decreases from **`5.421` to `4.534` nats**, while coupling sparsity rises from **`0.82%` to `2.28%`**, confirming selective mass concentration onto malignant regions.
* **Active Stroma Rejection:** Marginal KL violation stabilizes at **`0.0775 > 0`**, verifying mathematically that benign stroma is diverted rather than forcefully aligned.

---

## 9. Repository Structure and Module Reference

```text
mao-pathology/
├── configs/
│   ├── architecture.yaml                # Frozen encoder dimensions & linear projection spec
│   ├── datasets.yaml                    # TCGA-Reports, cohort & augmentation policies
│   └── training.yaml                    # Optimizer, mixed-precision, and 50-epoch schedule
├── src/
│   ├── core/                            # Core Mathematical Optimal Transport Engine
│   │   ├── cost.py                      # NeuralMetricCostNetwork (C_phi), Mahalanobis, Poincare, Cosine
│   │   ├── sinkhorn.py                  # FP32 log-domain generalized unbalanced Sinkhorn solver
│   │   ├── fused_gromov_wasserstein.py  # Entropic unbalanced FGW spatial-syntax graph matcher
│   │   ├── envelope_gradient.py         # Danskin Envelope Theorem O(1) gradient surrogate
│   │   ├── discrepancy.py               # D_{eps,tau}(mu, nu) scalar assembly
│   │   └── mao_loss.py                  # Symmetrized contrastive MAO batch loss (L_MAO)
│   ├── learning/                        # Deep Neural Networks & Training Infrastructure
│   │   ├── deep_cross_attention_transformer.py  # DeepMultimodalOTTransformer (12.48M weights)
│   │   ├── projection_heads.py          # LinearProjectionHead (Model 1 ablation, 1.70M weights)
│   │   ├── training_engine.py           # Full training loop, G1 gradient check & diagnostics
│   │   ├── hyperparameters.py           # Strict validated hyperparameter bundle
│   │   ├── mixed_precision.py           # Per-module precision policy (FP16 encoders, FP32 Sinkhorn)
│   │   └── schedule.py, dataset.py, checkpointing.py, inference.py
│   ├── data/                            # Stage A WSI & Report Processing
│   │   ├── tissue_detection.py          # Otsu foreground masking & patch grid coordinates
│   │   ├── patch_filtering.py           # Laplacian blur, HSV pen-ink & fold QC filtering
│   │   ├── sentence_segmentation.py     # Abbreviation-aware clinical clause splitter
│   │   ├── splitting.py                 # Patient-level train/val/test split & leakage checks
│   │   └── wsi_reader.py, patch_extraction.py, report_parsing.py, metadata_linking.py, integrity.py
│   ├── representation/                  # Frozen Foundation Encoders & HDF5 Cache
│   │   ├── vision_encoder.py            # Virchow2 ViT-H/14 (2560-d) wrapper
│   │   ├── text_encoder.py              # BioClinicalBERT (768-d) wrapper
│   │   └── feature_cache.py, feature_extraction.py, gdc_download.py
│   ├── baselines/                       # Fair Apples-to-Apples Baselines
│   │   ├── baseline_a.py                # Attention-pooled InfoNCE (MI-Zero / CLAM paradigm)
│   │   ├── baseline_b.py                # Reimplemented MGPath (K=8 prompt clusters + OT)
│   │   └── attention_pooling.py, pooled_encoder.py, infonce_loss.py, training.py, inference.py
│   ├── evaluation/                      # Retrieval, Pointing Game, Ablations & Statistics
│   │   ├── retrieval.py, correspondence_recovery.py, ablations.py, scoring.py, statistics.py
│   └── visualization/                   # Phrase heatmaps & convergence telemetry plots
├── scripts/                             # CLI Entrypoints (train_deep_transformer.py, run_*.py)
├── tests/                               # 454 unit, API, Sinkhorn-vs-POT & finite-diff gradient tests
├── backend/ & frontend/                 # Phase 8/9 FastAPI + React Diagnostics Dashboard
├── mao-dashboard/                       # Interactive Pathology Cockpit (CBIR, Differential Dx, UMAP)
├── notebooks/                           # kaggle_entrypoint.ipynb & visualization.ipynb
├── inspect_dl_architecture.py           # Standalone checkpoint & parameter audit CLI
└── requirements.txt                     # Reproducible Python dependencies
```

---

## 10. Installation, Verification, and Execution Guide

### Prerequisites
System-level OpenSlide is required for reading raw `.svs` whole-slide files (`pip` alone does not bundle the shared library):
```bash
# Ubuntu / Debian
sudo apt-get install openslide-tools
# macOS
brew install openslide
```

Install Python dependencies:
```bash
pip install -r requirements.txt
```
*(Note: `paige-ai/Virchow2` is gated under CC-BY-NC-ND-4.0; institutional HuggingFace access is required when running raw feature extraction from `.svs` files).*

### 1. Run Complete Test & Gradient Verification Suite
Verify mathematical equivalence (`sinkhorn_log_domain` vs. `POT`), `N=M=1` InfoNCE degeneracy, FastAPI routes, and `float64` finite-difference gradient verification:
```bash
python -m pytest tests/ -q
```
Verified baseline: **`454 passed`**.

### 2. Inspect Architecture, Parameter Counts, and Cohort Benchmarks
```bash
python inspect_dl_architecture.py
```

### 3. Training & Evaluation Entrypoints
```bash
# Train 13.59M-parameter Deep MOT-Transformer across 50 epochs
python scripts/train_deep_transformer.py

# Train frozen-head v1 MAO or baselines (add --smoke-test for local toy-scale validation)
python scripts/run_training.py --config configs --data-dir data --output-dir results
python scripts/run_baselines.py --baseline a --data-dir data --output-dir results
python scripts/run_baselines.py --baseline b --data-dir data --output-dir results

# Evaluate retrieval, pointing game localization, and bootstrap significance
python scripts/run_evaluation.py --checkpoint-dir results/logs/mao_run --data-dir data --output-dir results
```

### 4. Launch Diagnostics Dashboard (`backend/` + `frontend/`)
```bash
# Terminal 1: FastAPI backend (:8000)
uvicorn backend.main:app --port 8000

# Terminal 2: React + Vite dashboard (:5173)
cd frontend && npm install && npm run dev
```

### 5. Launch Interactive Clinical Pathology Cockpit (`mao-dashboard/`)
```bash
# Terminal 1: Cockpit Optimal Transport Engine API (:8000)
cd mao-dashboard
pip install -r backend/requirements.txt
uvicorn backend.main:app --port 8000

# Terminal 2: Interactive Pathology Cockpit UI
cd mao-dashboard/frontend
npm install && npm run dev
```

---

## 11. Engineering Safeguards and Design Constraints

* **Strict `torch.no_grad()` Solver Enforcement:** `sinkhorn_log_domain` and `envelope_gradient_surrogate` raise `ValueError` immediately if tensors enter with invalid `requires_grad` flags, preventing accidental Sinkhorn unrolling.
* **Precision Discipline (`src/learning/mixed_precision.py`):** Per-module mixed-precision policy restricts `FP16`/`BF16` strictly to frozen encoder forward passes while enforcing mandatory **`FP32`** inside all Sinkhorn and FGW log-domain loops.
* **Zero Patient Data Leakage (`src/data/splitting.py`):** `assert_no_patient_leakage` guarantees patient-disjoint splits across all training, validation, test, and annotation cohorts.
* **Honest Evaluation & Caveat Propagation (`src/evaluation/`):** `load_expert_annotations` fails loudly if pathologist annotations are absent, and all correspondence-recovery statistical outputs unconditionally propagate the small-sample power caveat.
* **Artifact Hygiene:** Raw `.svs` slides, HDF5 feature caches, and `.pt` checkpoints are excluded from version control via `.gitignore`. Sequential slide-by-slide ingestion deletes raw gigapixel `.svs` binaries immediately after feature caching.
