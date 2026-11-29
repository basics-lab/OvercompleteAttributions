# Overcomplete Logical Dictionaries for Machine Learning Attribution

Experiment code and precomputed exact $n = 16$ truth tables for *Overcomplete Logical Dictionaries for Machine Learning Attribution*.

## Repository Structure

```text
.
├── src/
│   ├── truth_table.py          # Canonical LSB-first 2^16 indexing & prob/logit utilities
│   ├── dictionaries.py         # Exact O(n 2^n) Kronecker transforms for AND, OR, XOR
│   ├── omp.py                  # Exhaustive OMP across single and overcomplete dictionaries
│   └── tasks/                  # 8 exact n=16 attribution tasks (20 instances each)
│       ├── breast_cancer_tabpfn.py
│       ├── covtype_mlp.py
│       ├── nhanes_gbt.py
│       ├── mnist_cnn.py
│       ├── cifar10_resnet.py
│       ├── sentiment_distilbert.py
│       ├── flickr_clip.py
│       └── vqav2_vilt.py
├── scripts/
│   ├── generate_truth_tables.py  # Evaluate & cache all 2^16 masks per instance
│   └── run_omp.py                # Run exhaustive OMP (d=5) on cached truth tables
├── artifacts/
│   ├── truth_tables/           # Precomputed exact 2^16 truth tables for all 8 tasks
│   └── results/                # Precomputed OMP outputs (omp_logit.npz, omp_prob.npz)
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt

# Run exhaustive OMP directly on the precomputed truth tables
python scripts/run_omp.py --output-mode logit

# (Optional) Regenerate all 160 exact 2^16 truth tables from scratch
python scripts/generate_truth_tables.py --tasks all --n-instances 20 --force
```
