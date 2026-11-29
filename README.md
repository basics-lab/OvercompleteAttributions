# Overcomplete Logical Dictionaries for Machine Learning Attribution

Reproducible experiment codebase and exact $n = 16$ attribution truth tables for the 60th Asilomar Conference on Signals, Systems, and Computers (2026) paper:

**Overcomplete Logical Dictionaries for Machine Learning Attribution**  
Landon Butler, Justin Singh Kang, Yigit Efe Erginbas, and Kannan Ramchandran  
*Department of Electrical Engineering and Computer Sciences, University of California, Berkeley*

## Overview

- **`src/`** — Exact logical dictionary & exhaustive OMP engine:
  - `src/truth_table.py`: Canonical LSB-first $n = 16$ truth tables ($2^{16} = 65{,}536$ masks), deterministic seeding, and exact probability / one-vs-rest log-odds conversion.
  - `src/dictionaries.py`: Exact $O(n 2^n)$ Kronecker transforms for centered, unit-norm `AND` (Möbius), `OR` (co-Möbius), and `XOR` (Walsh–Hadamard) dictionaries up to order $d$.
  - `src/omp.py`: Exhaustive Orthogonal Matching Pursuit (vectorized double Modified Gram–Schmidt, plus exact top-$k$ Walsh–Hadamard shortcut for `XOR`) with sequential marginal $\Delta R^2$ tracking.
  - `src/tasks/`: Eight reproducible exact $n = 16$ attribution benchmarks (20 instances $\times 2^{16}$ masks each, $10.5\text{M}$ exact model queries total):
    1. `breast_cancer_tabpfn` — Breast Cancer Wisconsin, **TabPFN v3.5** (top-16 features, native `NaN` masking)
    2. `covtype_mlp` — Forest CoverType, **MLP** (top-16 covariates, empirical-mean masking)
    3. `nhanes_gbt` — CDC NHANES 2017–2018, **HistGBT** (top-16 clinical features, empirical-mean masking)
    4. `mnist_cnn` — MNIST, **CNN** ($4 \times 4$ patches, zero-pixel masking)
    5. `cifar10_resnet20` — CIFAR-10, **ResNet-20** ($4 \times 4$ patches, empirical-mean masking)
    6. `sentiment_distilbert` — Movie Reviews, **DistilBERT** (16-word reviews, `[MASK]` token ablation)
    7. `flickr_clip` — Flickr30k, **CLIP ViT-B/32** ($4 \times 3$ heavy-blur patches + 4 word-dropped caption segments; cosine similarity)
    8. `vqav2_vilt` — VQA v2, **ViLT** ($4 \times 3$ heavy-blur patches + 4 `[MASK]` question segments)
- **`artifacts/truth_tables/`** — All 160 precomputed exact $2^{16}$ truth tables (both `logit` and `prob` outputs for classifiers, `score` for CLIP).
- **`artifacts/results/`** — Precomputed exhaustive OMP results (`omp_logit.npz`, `omp_prob.npz`, and JSON summaries) across all six dictionaries (`Linear`, `AND`, `OR`, `XOR`, `AND+OR`, `AND+OR+XOR`) up to $d = 5$.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Experiments

### Run Exhaustive OMP on the Included Exact $2^{16}$ Truth Tables
*(Runs directly on `artifacts/truth_tables/`—no GPU or dataset downloads required.)*
```bash
# Primary paper experiments (one-vs-rest log-odds for classifiers, cosine similarity for CLIP)
python scripts/run_omp.py --output-mode logit

# Optional: probability-scale outputs
python scripts/run_omp.py --output-mode prob
```

### (Optional) Regenerate All 160 Exact $2^{16}$ Truth Tables from Scratch
*(Downloads datasets and models automatically; GPU or Apple Silicon MPS recommended for vision/text/multimodal tasks.)*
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
