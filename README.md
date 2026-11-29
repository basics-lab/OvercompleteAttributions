# Overcomplete Logical Dictionaries for Machine Learning Attribution

Code and precomputed $n = 16$ truth tables for *Overcomplete Logical Dictionaries for Machine Learning Attribution*.

## Repository Structure

```text
.
├── src/
│   ├── truth_table.py          # Truth-table helpers and prob/logit conversion
│   ├── dictionaries.py         # AND, OR, and XOR logical dictionaries
│   ├── omp.py                  # Orthogonal matching pursuit over logical dictionaries
│   └── tasks/                  # 8 attribution benchmarks (n=16, 20 instances each)
│       ├── breast_cancer_tabpfn.py
│       ├── covtype_mlp.py
│       ├── nhanes_gbt.py
│       ├── mnist_cnn.py
│       ├── cifar10_resnet.py
│       ├── sentiment_distilbert.py
│       ├── flickr_clip.py
│       └── vqav2_vilt.py
├── scripts/
│   ├── generate_truth_tables.py  # Evaluate and save all 2^16 masks per instance
│   └── run_omp.py                # Run OMP (d=5) on the saved truth tables
├── artifacts/
│   ├── truth_tables/           # Precomputed truth tables for all 8 tasks
│   └── results/                # Precomputed OMP outputs (omp_logit.npz, omp_prob.npz)
└── requirements.txt
```

## Usage

```bash
pip install -r requirements.txt

# Run OMP directly on the precomputed truth tables
python scripts/run_omp.py --output-mode logit

# (Optional) Regenerate all truth tables from scratch
python scripts/generate_truth_tables.py --tasks all --n-instances 20 --force
```
