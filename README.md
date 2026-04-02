# Area Ranking of Connected Planar Frameworks

Code and data accompanying the paper:

> **Area Ranking of Connected Planar Frameworks with Unit-Length Edges
> Across Euclidean, Spherical, and Hyperbolic Geometries**
>
> Justin P. Smith, *Journal of Experimental Mathematics* (2026)

## What this code does

Given *n* unit-length segments joined into a connected planar graph,
this code determines which graph topology encloses the most area.
It carries out a complete census for n = 3 through 10, ranking every
non-isomorphic connected planar topology by maximum enclosed area
across three constant-curvature geometries: Euclidean, spherical
(R = 10), and hyperbolic (K = −1).


## Requirements

- Python ≥ 3.10
- numpy ≥ 1.24
- scipy ≥ 1.10
- networkx ≥ 3.1

Optional (only needed to regenerate the crossover figure):
- matplotlib ≥ 3.7


## Installation

```bash
git clone https://github.com/jpsmith8488/area-ranking.git
cd area-ranking
pip install -r requirements.txt
```


## Quick start

**Euclidean-only demo** (a few minutes):
```bash
python src/main.py
```
Enumerates and optimises all topologies for n = 3..7 in Euclidean
geometry.  Produces SVG rankings and a summary report in `results/`.

**Full cross-geometry computation** (approximately 21 hours):
```bash
python src/compute_n8.py --max-n 10
```
Runs the complete pipeline — Euclidean, spherical (R = 10), and
hyperbolic (K = −1) — for n = 3..10.  Results appear in
`results_production/`.

**Reproduce all paper results in one command:**
```bash
./run_all.sh
```
Or for a quick five-minute check:
```bash
./run_all.sh --quick
```


## Repository structure

```
area-ranking/
├── src/
│   ├── enumerate.py          Original graph enumeration
│   ├── enumerate_fast.py     Optimised enumeration (used for paper)
│   ├── optimize.py           Euclidean-only optimiser (original)
│   ├── optimize_v2.py        Three-geometry optimiser (used for paper)
│   ├── render.py             SVG rendering of ranked configurations
│   ├── main.py               Euclidean-only driver (quick demo)
│   ├── compute_n8.py         Full cross-geometry production driver
│   ├── curvature_sweep.py    Binary search for reversal thresholds
│   └── investigate.py        Decomposition test & pendant analysis
├── data/                     Precomputed results (inspect without running)
│   ├── full_report.txt       Cross-geometry ranking, n = 3..10
│   ├── crossover_n5.pdf      Crossover figure for the paper
│   ├── ranking_n{3..10}.svg  Visual rankings for each n
│   └── sweep_n5_pair*.csv    Curvature sweep data for n = 5 reversals
├── requirements.txt
├── run_all.sh                One-command reproduction script
├── REPRODUCE.md              Maps each paper result to a command
├── LICENSE                   MIT License
└── CITATION.cff              Citation metadata
```


## Modules

The pipeline has three layers.

**Enumeration.** `enumerate_fast.py` grows connected graphs
edge-by-edge from K₂, deduplicates by multi-invariant hashing
(degree sequence, triangle count, Weisfeiler–Leman), filters for
planarity (Boyer–Myrvold) and cyclicity.  `enumerate.py` is the
original, slower implementation retained for reference.

**Optimisation.** `optimize_v2.py` maximises total bounded-face area
subject to unit-edge-length constraints using SLSQP with multiple
restarts.  Three geometry backends: Euclidean (2D coordinates),
spherical (θ, φ on S²), hyperbolic (Poincaré disk).  Also handles
equivalence-class collapsing via the `topo_sig` function.
`optimize.py` is the Euclidean-only original.

**Analysis and rendering.** `compute_n8.py` orchestrates the full
pipeline: enumerate, optimise in all three geometries, rank, detect
reversals, checkpoint, and render SVG.  `curvature_sweep.py` performs
a binary search over hyperbolic edge length to locate reversal
thresholds.  `investigate.py` tests the biconnected-component
decomposition conjecture and analyses the anomalous pendant topology.
`render.py` generates the SVG visualisations.


## Precomputed data

The `data/` directory contains all outputs so that reviewers can
inspect results without running the computation:

- `full_report.txt` — Complete cross-geometry ranking for n = 3..10
  (445 equivalence classes at n = 10, with Euclidean, spherical, and
  hyperbolic areas and ranks for each).
- `ranking_n{3..10}.svg` — Visual ranking of every configuration,
  openable in any web browser.
- `sweep_n5_pair{0..3}.csv` — Raw curvature sweep data for the four
  reversing pairs at n = 5.
- `crossover_n5.pdf` — The crossover figure from the paper.


## Resuming interrupted runs

The production driver checkpoints after each value of n:
```bash
python src/compute_n8.py --max-n 10 --resume
```
This skips any n for which a checkpoint already exists in
`results_production/checkpoints/`.


## Computing a single value of n

```bash
python src/compute_n8.py --n 5
```
Runs only n = 5, producing checkpoint JSON, SVG, and console output.


## Citation

```bibtex
@article{smith2026area,
  author  = {Smith, Justin P.},
  title   = {Area Ranking of Connected Planar Frameworks with
             Unit-Length Edges Across {Euclidean}, Spherical,
             and Hyperbolic Geometries},
  journal = {Journal of Experimental Mathematics},
  year    = {2026}
}
```


## License

MIT License.  See [LICENSE](LICENSE).
