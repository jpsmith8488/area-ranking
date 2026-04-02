# Reproducing the Paper's Results

This document maps each table, figure, and claim in the paper to the
command that produces it.  All commands are run from the repository
root.


## Prerequisites

```bash
pip install -r requirements.txt
```

Tested on Python 3.11 and 3.12.  All computations are single-threaded.


## Estimated runtimes (Apple M3 Max, 64 GB)

| Command | Scope | Time |
|---|---|---|
| `python src/main.py` | Euclidean, n = 3..7 | ~5 min |
| `python src/compute_n8.py --n 5` | Three geometries, n = 5 only | ~6 s |
| `python src/compute_n8.py --max-n 8` | Three geometries, n = 3..8 | ~3 h |
| `python src/compute_n8.py --max-n 10` | Three geometries, n = 3..10 | ~21 h |
| `python src/investigate.py` | Decomposition + pendant analysis | ~20 min |
| `python src/curvature_sweep.py` | Curvature sweep, n = 5 | ~30 min |


## Table 1: Enumeration counts

```bash
python src/enumerate_fast.py
```

Prints the number of connected, planar, and cyclic graphs for each
n = 3..10.  These correspond directly to the columns of Table 1.


## Table 2: Cross-geometry ranking for n = 5

```bash
python src/compute_n8.py --n 5
```

Produces `results_production/checkpoints/n5.json` with areas and ranks
for all six equivalence classes in Euclidean, spherical, and hyperbolic
geometry.  The six rows of Table 2 are these six classes.

The precomputed version is in `data/full_report.txt` (search for
"n = 5").


## Table 3: Reversal counts by n

```bash
python src/compute_n8.py --max-n 10
```

The full report (`results_production/full_report.txt`) lists the
number of hyperbolic and spherical rank reversals for each n.  These
counts populate Table 3.  Precomputed: `data/full_report.txt`.


## Figure 1: Crossover plot

The figure is generated from the curvature sweep data.  To regenerate
the sweep data:

```bash
python src/curvature_sweep.py
```

This produces `results_production/sweep_n5_pair*.csv`.  Precomputed
versions are in `data/sweep_n5_pair*.csv`.

The figure itself (`data/crossover_n5.pdf`) was generated from these
CSVs using matplotlib.  To regenerate it:

```python
# Requires: pip install matplotlib
import csv, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

L0, sq, an = [], [], []
with open('data/sweep_n5_pair0.csv') as f:
    for row in csv.DictReader(f):
        L = float(row['L'].strip())
        if L <= 2.0:
            L0.append(L); sq.append(float(row['area_i'].strip()))
            an.append(float(row['area_j'].strip()))
L2, nm = [], []
with open('data/sweep_n5_pair2.csv') as f:
    for row in csv.DictReader(f):
        L = float(row['L'].strip())
        if L <= 2.0:
            L2.append(L); nm.append(float(row['area_i'].strip()))

fig, ax = plt.subplots(figsize=(6.5, 4.2))
fig.patch.set_alpha(0.0); ax.patch.set_alpha(0.0)
ax.plot(L0, an, color='#c44e28', lw=2, label=r'$\triangle$+2p (b): adjacent')
ax.plot(L0, sq, color='#2b5ea7', lw=1.6, label='4-gon+1p (Eucl. rank 2)')
ax.plot(L2, nm, color='#777', lw=1.4, ls='--', label=r'$\triangle$+2p (a,c): other')
ax.set_xlabel(r'Hyperbolic edge length $L$')
ax.set_ylabel('Maximum enclosed area')
ax.set_xlim(0, 2.05); ax.set_ylim(0, 3.6)
ax.legend(loc='upper left', frameon=True, framealpha=1, facecolor='white')
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('crossover_n5.pdf', bbox_inches='tight', transparent=True)
```


## Proposition 2: Biconnected-component decomposition

```bash
python src/investigate.py
```

Part A tests whether A*(G) = Σ A*(Bᵢ) for every graph in the census
with n ≤ 6.  Expected output: zero violations, maximum discrepancy
< 10⁻¹⁴.


## Section 5.3: Anomalous pendant topology

The same `investigate.py` run produces Part B, which identifies all
three triangle-with-two-pendants topologies at n = 5, computes their
hyperbolic areas at multiple edge lengths, and reports which attachment
pattern causes the reversal.


## SVG ranking figures

All SVG files in `data/ranking_n{3..10}.svg` are produced automatically
by `compute_n8.py`.  Open in any web browser.


## Verifying precomputed data

```bash
python src/compute_n8.py --n 5
diff results_production/checkpoints/n5.json <previous_checkpoint>
```

Numerical values should agree to within optimiser tolerance (~10⁻³
for hyperbolic areas, ~10⁻¹² for Euclidean cycle areas).
