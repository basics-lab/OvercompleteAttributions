# Overcomplete Logical Dictionaries for Machine Learning Attribution

Reproducible experiment codebase and exact $n = 16$ attribution truth tables for the 60th Asilomar Conference on Signals, Systems, and Computers (2026) paper:

**Overcomplete Logical Dictionaries for Machine Learning Attribution**  
Landon Butler, Justin Singh Kang, Yigit Efe Erginbas, and Kannan Ramchandran  
*Department of Electrical Engineering and Computer Sciences, University of California, Berkeley*

## Overview

This repository provides:
1. **Exact Logical Dictionary & Exhaustive OMP Engine (`src/`):**
   - `src/truth_table.py`: Canonical LSB-first $n = 16$ truth tables ($2^{16} = 65{,}536$ masks), deterministic seeding, and exact probability / one-vs-rest log-odds conversion.
   - `src/dictionaries.py`: Exact $O(n 2^n)$ Kronecker transforms for centered, unit-norm `AND` (Möbius), `OR` (co-Möbius), and `XOR` (Walsh–Hadamard) dictionaries up to order $d$.
   - `src/omp.py`: Exhaustive Orthogonal Matching Pursuit (vectorized double Modified Gram–Schmidt, plus exact top-$k$ Walsh–Hadamard shortcut for `XOR`) with sequential marginal $\Delta R^2$ tracking.
2. **Eight Reproducible Exact $n = 16$ Attribution Benchmarks (`src/tasks/`):**
   20 test instances per task $\times 2^{16}$ masks ($10.5\text{M}$ exact model queries total), saving both one-vs-rest log-odds (`logit`, primary in paper) and probabilities (`prob`) for classifiers:
   1. `breast_cancer_tabpfn`: Breast Cancer Wisconsin — **TabPFN v3.5** (top-16 val-selected features, native `NaN` masking)
   2. `covtype_mlp`: Forest CoverType — **MLP** (top-16 val-selected covariates, empirical-mean masking)
   3. `nhanes_gbt`: CDC NHANES 2017–2018 — **HistGBT** (top-16 val-selected clinical features, empirical-mean masking)
   4. `mnist_cnn`: MNIST — **CNN** ($4 \times 4$ patches, zero-pixel masking)
   5. `cifar10_resnet20`: CIFAR-10 — **ResNet-20** ($4 \times 4$ patches, empirical-mean masking)
   6. `sentiment_distilbert`: Movie Reviews — **DistilBERT** (20 balanced 16-word reviews, `[MASK]` token ablation)
   7. `flickr_clip`: Flickr30k — **CLIP ViT-B/32** ($4 \times 3$ heavy-blur patches on $240 \times 240$ + 4 word-dropped caption segments; cosine similarity)
   8. `vqav2_vilt`: VQA v2 — **ViLT** ($4 \times 3$ heavy-blur patches on $240 \times 240$ + 4 `[MASK]` question segments)
3. **Precomputed Exact Truth Tables & OMP Results (`artifacts/`):**
   - `artifacts/truth_tables/`: All 160 exact $2^{16}$ truth tables (`.npy` + JSON metadata), allowing immediate benchmarking of new dictionaries or sparse solvers without re-querying models.
   - `artifacts/results/`: Precomputed exhaustive OMP results (`omp_logit.npz`, `omp_prob.npz`, and summary JSONs) across all six dictionaries (`Linear`, `AND`, `OR`, `XOR`, `AND+OR`, `AND+OR+XOR`) up to $d = 5$.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Experiments

### 1. Unit Tests & Numerical Verification of Propositions 1–2
```bash
pytest tests/
python scripts/verify_theory.py
```

### 2. Run Exhaustive OMP on the Included Exact $2^{16}$ Truth Tables
*(Runs directly on `artifacts/truth_tables/`—no GPU or dataset downloads required.)*
```bash
# Primary paper experiments (one-vs-rest log-odds for classifiers, cosine similarity for CLIP)
python scripts/run_omp.py --output-mode logit

# Optional: probability-scale outputs
python scripts/run_omp.py --output-mode prob
```

### 3. (Optional) Regenerate All 160 Exact $2^{16}$ Truth Tables from Scratch
*(Downloads datasets/models automatically; GPU / Apple Silicon MPS recommended for vision/text/multimodal tasks.)*
```bash
python scripts/generate_truth_tables.py --tasks all --n-instances 20 --force
```

## Citation

```bibtex
@inproceedings{butler2026overcomplete,
  author    = {Butler, Landon and Kang, Justin Singh and Erginbas, Yigit Efe and Ramchandran, Kannan},
  title     = {Overcomplete Logical Dictionaries for Machine Learning Attribution},
  booktitle = {Proc. Asilomar Conf. Signals, Syst., Comput.},
  year      = {2026}
}
```
