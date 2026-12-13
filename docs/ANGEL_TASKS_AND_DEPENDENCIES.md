# AFS-VFM — Post-Merge Tasks, Outputs & Ownership Guide (Angel & Aman)

## 1. Where We Are Right Now

* All **20 distributed shards** (`500 images x 5 degradations x 20 frames = 50,000 rows/shard`) have been merged into `results/full_benchmark_10k.csv` (**1,000,000 frame evaluations** across 10,000 images: 5,000 COCO + 5,000 ImageNet, evaluated on **DINOv2-Base**, **CLIP**, and **DETR**).
* Everything we do from here serves our **two core paper goals**:
  1. **Scientific Goal:** Prove whether internal model signals (confidence, logit margin, attention entropy, embedding drift) degrade *before* task-level predictions fail, and map exact failure boundaries across architectures.
  2. **Engineering Goal:** Train and benchmark a lightweight, sub-millisecond early-warning monitor (`src/earlywarning/`) that predicts imminent failure frames ahead of time so live video/image systems can trigger human handoff or fallback sensors.

---

## 2. Quick Dependency Overview (What You Can Start Now vs. What Waits for Aman)

| Task | Owner | Can Angel Start Now? | Depends on Aman's Output? |
|------|-------|----------------------|---------------------------|
| **Task 1:** Failure Boundaries & Survival Analysis | **Angel** | **Yes — Start immediately** | **No** (just needs `full_benchmark_10k.csv`) |
| **Task 2:** Signal Re-Extraction & Lead-Time Analysis | **Aman** | — | Aman's task |
| **Task 3A:** 3-Model Cross-Model Comparison | **Angel** | **Yes — Start immediately** | **No** (runs directly on `full_benchmark_10k.csv`) |
| **Task 3B:** 2-Model Generalization (SigLIP & DINOv2-Large) | **Aman** | — | Aman's task |
| **Task 4:** Early Warning ML Training, Baselines & Video Demo | **Aman** | — | Aman's task |
| **Task 5 (Stage 1):** Polish Figure Scripts & Draft Paper Sections | **Angel** | **Yes — Start immediately** | **No** (can style scripts & write setup/Task 1/3A) |
| **Task 5 (Stage 2):** Render Final Figures (3–9) & Finalize Tables 2–3 | **Angel** | **Wait for Aman** | **Yes** — needs Aman's Task 2, 3B, and 4 CSVs/metrics |
| **Ongoing:** Analysis / Visualization Tests & PRs | **Angel** | **Yes — Start immediately** | **No** |

---

## 3. Detailed Breakdown of the 5 Tasks

### Task 1 — Failure Boundaries & Survival Analysis
* **Owner:** **Angel**
* **Wait for Aman?** **No.** As long as you have `results/full_benchmark_10k.csv` (from Drive / local merge), you can run and complete this completely on your own.
* **What to do:**
  * Run `src/analysis/failure_boundaries.py` on `results/full_benchmark_10k.csv`.
  * Verify that results are broken down cleanly by:
    * **Model:** DINOv2-Base, CLIP, DETR
    * **Dataset:** COCO vs. ImageNet separately (flagging DETR on ImageNet as low-validity since ImageNet lacks detection annotations)
    * **Degradation:** Motion Blur, Occlusion, Lighting, Scale, Viewpoint
  * Check censoring handling (images that never fail or fail at frame 0) and ensure bootstrap confidence intervals over image IDs are reported.
* **Expected End Outputs:**
  * Failure boundary summary CSVs/JSONs (critical severity threshold $S^*$, mean survival rate, and 95% bootstrap CIs).
  * **Paper Table 1:** Critical failure thresholds and survival comparisons across models and degradations.
  * Data ready for **Figures 1, 2, and 9**.

---

### Task 2 — Internal Signal Re-Extraction, Ground-Truth Labels & Lead-Time Analysis
* **Owner:** **Aman**
* **What Aman is doing:**
  * Adding ground-truth correctness labels (ImageNet class IDs + COCO annotations) alongside prediction divergence.
  * Running signal re-extraction on the 10k images to log reference-free signals (`top1_confidence`, `logit_margin`, `attention_entropy`, `detr_objectness`, `detr_num_detections`) separately from reference-dependent signals (`cosine_sim`, `l2_distance`, `top5_overlap`).
  * Running `src/analysis/anticipatory_signals.py` to measure exact lead time ($\Delta t$ in frames and severity units, including zero and negative lead times) with image-level bootstrap CIs.
* **Expected End Outputs:**
  * Enriched 10k signal CSVs + lead-time and per-signal AUROC summary files.
  * **Paper Table 2:** Mean/median anticipatory lead time ($\Delta t$) per model and degradation.
* **How this affects Angel:**
  * Angel does **not** need to run this GPU extraction. However, **Task 5 Figures 3, 4, and 6** and **Table 2** depend on these outputs from Aman.

---

### Task 3 — Cross-Model Comparison & Out-of-Distribution Generalization
This task has **two independent parts** so you don't block each other:

#### Part 3A — 3-Model Comparison (DINOv2-Base, CLIP, DETR)
* **Owner:** **Angel**
* **Wait for Aman?** **No.** Can be completed immediately on `results/full_benchmark_10k.csv`.
* **What to do:**
  * Run `src/analysis/cross_model_comparison.py` on `results/full_benchmark_10k.csv`.
  * Compute pairwise failure correlation across DINOv2-Base, CLIP, and DETR, and measure multi-model ensemble / handoff resilience.
* **Expected End Outputs:**
  * Cross-model correlation matrix and ensemble survival metrics.
  * Data ready for **Figures 7 and 8**.

#### Part 3B — 2-Model Generalization (SigLIP & DINOv2-Large)
* **Owner:** **Aman**
* **What Aman is doing:**
  * Evaluating **DINOv2-Large** (scale generalization: 86M vs. 304M params) and **SigLIP** (loss-objective generalization: softmax vs. sigmoid BCE) on a focused evaluation subset.
* **Expected End Outputs:**
  * Generalization AUROC / transfer metrics proving the early-warning signals hold on unseen architectures.
* **How this affects Angel:**
  * Angel can finish Part 3A right away; once Aman finishes Part 3B, Angel adds the 2-model generalization row/panel into the final comparison table and paper Results section.

---

### Task 4 — Learned Early Warning Training, Baselines & Real-Time Video Demo
* **Owner:** **Aman**
* **What Aman is doing:**
  * Training and evaluating the early-warning predictors (`train_early_warning_models.py` — ElasticNet Logistic Regression, HistGradientBoosting, Random Forest, Calibrated MLP) using **image-ID GroupKFold splits** and **held-out-degradation splits** (train on 4 degradations, test on the 5th).
  * Benchmarking against simple baselines (raw confidence, entropy, frame-index-only, and old static thresholds).
  * Measuring real-time inference latency (with exact hardware and batch size) and validating on a live/stored video stream.
* **Expected End Outputs:**
  * Trained models, AUROC / PR-AUC / Brier calibration / false-alarm-rate metrics, latency numbers, and video demo screenshots/logs.
  * **Paper Table 3:** Classifier vs. baseline benchmark + latency table.
* **How this affects Angel:**
  * Angel does **not** need to train these models. Once Aman shares the final benchmark CSVs/JSONs from Task 4, Angel uses them to generate **Figures 4 and 5** and fill **Table 3** in the paper.

---

### Task 5 — Publication Figures (9 Figures), Tables & Research Paper
* **Owner:** **Angel** (with Aman contributing technical/method/latency sections)
* **Wait for Aman?** **Partially — split into Stage 1 (Start Now) and Stage 2 (After Aman finishes Tasks 2, 3B, 4).**

#### Stage 1 — Start Immediately (No Wait on Aman)
* **Code & Styling (`src/visualization/generate_figures.py`):**
  * Review and polish all 9 figure functions (`fig1_robustness_heatmap` through `fig9_architecture_radar`): clean axis labels, readable font sizes, consistent colorblind-safe palettes, confidence interval bars/ribbons, and high-DPI export.
  * Generate preliminary versions of **Figures 1, 2, 7, 8, and 9** from your **Task 1** and **Task 3A** outputs.
* **Paper Draft (Overleaf / LaTeX):**
  * Set up the paper structure and write:
    * Abstract (draft) & Introduction
    * Related Work (robustness benchmarks, OOD/failure detection)
    * Experimental Setup (datasets, 5 degradations, 5 models, 20-shard protocol)
    * Results subsections for **Failure Boundaries (Task 1)** and **Cross-Model Resilience (Task 3A)** + **Table 1**.

#### Stage 2 — Finalize After Aman Finishes Tasks 2, 3B, and 4
* **Wait for Aman's outputs:** Wait for Aman's signal/lead-time CSVs (Task 2), SigLIP/DINOv2-Large transfer numbers (Task 3B), and classifier/baseline/latency outputs (Task 4).
* **Final Deliverables:**
  * Re-run `src/visualization/generate_figures.py` to produce all **9 final camera-ready figures** (**Figures 1–9**).
  * Populate **Table 2** (Lead Time) and **Table 3** (Early Warning Classifiers & Latency).
  * Integrate Aman's Method / Real-Time Latency / Video Validation sections and finalize the complete manuscript for submission.

---

## 4. Recommended Order of Work for Angel

1. **Right now (Zero dependency on Aman):**
   * Run **Task 1** (`failure_boundaries.py`) and **Task 3A** (`cross_model_comparison.py`) on `results/full_benchmark_10k.csv`.
   * Generate **Figures 1, 2, 7, 8, 9** and build **Table 1**.
   * Polish `src/visualization/generate_figures.py` and start drafting the paper's Intro, Related Work, Experimental Setup, and Task 1/3A Results.
   * Continue raising clean PRs for analysis/visualization/test improvements.
2. **Once Aman shares Task 2, Task 3B, and Task 4 outputs:**
   * Generate final **Figures 3, 4, 5, 6** (and refresh any combined figures).
   * Fill **Tables 2 & 3** and finalize the manuscript together.
