#!/usr/bin/env bash
#
# Reproduce all results from the paper.
#
# Usage:
#   ./run_all.sh          # Full computation (n=3..10, ~21 hours)
#   ./run_all.sh --quick  # Quick demo (n=3..7, Euclidean only, ~5 min)
#
# Prerequisites:
#   pip install -r requirements.txt
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if [[ "${1:-}" == "--quick" ]]; then
    echo "=== Quick demo: Euclidean ranking, n=3..7 ==="
    python src/main.py
    echo ""
    echo "Done.  Results in results/"
    exit 0
fi

echo "=== Full cross-geometry computation ==="
echo "This will take approximately 21 hours on an Apple M3 Max."
echo ""

echo "--- Step 1/4: Cross-geometry ranking (n=3..10) ---"
python src/compute_n8.py --max-n 10

echo ""
echo "--- Step 2/4: Biconnected decomposition test ---"
python src/investigate.py

echo ""
echo "--- Step 3/4: Curvature sweep (n=5 reversals) ---"
python src/curvature_sweep.py

echo ""
echo "--- Step 4/4: Done ---"
echo "Results in results_production/"
echo "Report: results_production/full_report.txt"
echo "SVGs:   results_production/ranking_n*.svg"
