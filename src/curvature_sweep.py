#!/usr/bin/env python3
"""
Curvature sweep for rank-reversal threshold detection.

For each pair of topological classes that exhibit a rank reversal between
Euclidean and hyperbolic geometry, this script performs a binary search
over the curvature parameter to identify the critical curvature K* at
which the reversal occurs.

Strategy:
  - Hyperbolic: parametrize by edge_length L on the unit Poincaré disk (K=-1).
    As L → 0 we approach Euclidean behavior; as L → ∞ the hyperbolic effects
    dominate. The "effective curvature scale" is L (larger L = more hyperbolic).
    We sweep L from 0.1 to 3.0 and binary-search for the crossover.

  - Spherical: parametrize by R. As R → ∞ we approach Euclidean; as R → 0
    the spherical effects dominate. We sweep R from 1 to 100.

Output: CSV of (L_or_R, area_class_i, area_class_j, which_is_larger)
        and the crossover point to precision ±0.01.
"""

import os
import sys
import numpy as np
import networkx as nx
import csv
from pathlib import Path

# Allow running from repo root: python src/curvature_sweep.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from optimize_v2 import (
    optimize_area_hyperbolic, optimize_area_spherical,
    optimize_area_euclidean, collapse_equivalences, topo_sig
)
from enumerate import enumerate_area_enclosing_graphs


OUTPUT_DIR = Path("results_production")


def classify(G):
    v, e = G.number_of_nodes(), G.number_of_edges()
    cyc = e - v + 1
    if all(d == 2 for _, d in G.degree()) and nx.is_connected(G):
        return f"{v}-gon"
    core = nx.k_core(G, k=2)
    if core.number_of_nodes() > 0 and all(d == 2 for _, d in core.degree()):
        p = e - core.number_of_edges()
        if p > 0:
            return f"{core.number_of_nodes()}-gon+{p}p"
    if cyc > 1:
        return f"{v}V{e}E-{cyc}c"
    return f"{v}V{e}E"


def get_representative_pairs(n_edges):
    """Get pairs of equivalence classes and identify which ones reverse."""
    graphs = enumerate_area_enclosing_graphs(n_edges)
    configs = []
    for G in graphs:
        area, pos, nodes, faces, valid = optimize_area_euclidean(G, n_restarts=15)
        configs.append({
            'graph': G, 'positions': pos, 'node_list': nodes,
            'bounded_faces': faces, 'area': area if valid else 0.0,
            'label': classify(G), 'valid': valid,
        })

    collapsed = collapse_equivalences(configs)
    collapsed.sort(key=lambda c: c['area'], reverse=True)
    for i, c in enumerate(collapsed, 1):
        c['rank'] = i

    # Test hyperbolic at edge_length=1.0 to find reversing pairs
    for c in collapsed:
        a_h, _, _, _, v_h = optimize_area_hyperbolic(c['graph'], edge_length=1.0, n_restarts=10)
        c['area_h'] = a_h if v_h else 0.0

    h_order = sorted(range(len(collapsed)),
                     key=lambda k: collapsed[k]['area_h'], reverse=True)
    for rank, idx in enumerate(h_order, 1):
        collapsed[idx]['rank_h'] = rank

    # Find reversing pairs
    pairs = []
    e_order = sorted(range(len(collapsed)), key=lambda k: collapsed[k]['area'], reverse=True)
    for i in range(len(e_order)):
        for j in range(i + 1, len(e_order)):
            ci = collapsed[e_order[i]]
            cj = collapsed[e_order[j]]
            if ci['area_h'] < cj['area_h'] - 1e-6:
                pairs.append((ci, cj))

    return collapsed, pairs


def sweep_hyperbolic(G_i, G_j, label_i, label_j, L_values, n_restarts=10):
    """Sweep edge length in hyperbolic geometry and record areas."""
    results = []
    for L in L_values:
        a_i, _, _, _, v_i = optimize_area_hyperbolic(G_i, edge_length=L, n_restarts=n_restarts)
        a_j, _, _, _, v_j = optimize_area_hyperbolic(G_j, edge_length=L, n_restarts=n_restarts)
        if not v_i: a_i = 0.0
        if not v_j: a_j = 0.0
        results.append({
            'L': L, 'area_i': a_i, 'area_j': a_j,
            'i_leads': a_i > a_j + 1e-8,
            'label_i': label_i, 'label_j': label_j,
        })
        status = "i>j" if a_i > a_j + 1e-8 else ("j>i" if a_j > a_i + 1e-8 else "≈")
        print(f"    L={L:.3f}: {label_i}={a_i:.6f}, {label_j}={a_j:.6f} [{status}]")
    return results


def binary_search_crossover(G_i, G_j, L_lo, L_hi, n_restarts=8, tol=0.005):
    """Binary search for the crossover edge length where areas are equal."""
    print(f"    Binary search in [{L_lo:.3f}, {L_hi:.3f}]...")

    for iteration in range(30):
        L_mid = (L_lo + L_hi) / 2
        a_i, _, _, _, v_i = optimize_area_hyperbolic(G_i, edge_length=L_mid, n_restarts=n_restarts)
        a_j, _, _, _, v_j = optimize_area_hyperbolic(G_j, edge_length=L_mid, n_restarts=n_restarts)
        if not v_i: a_i = 0.0
        if not v_j: a_j = 0.0

        diff = a_i - a_j
        print(f"      iter {iteration}: L={L_mid:.4f}, diff={diff:.6f}")

        if abs(diff) < 1e-6 or (L_hi - L_lo) < tol:
            return L_mid, a_i, a_j

        if diff > 0:
            # i still leads, crossover is at higher L
            L_lo = L_mid
        else:
            # j leads, crossover is at lower L
            L_hi = L_mid

    return (L_lo + L_hi) / 2, a_i, a_j


def run_curvature_sweep(n_edges=5):
    """Main sweep for a given n."""
    print(f"\n{'='*60}")
    print(f"  CURVATURE SWEEP: n = {n_edges}")
    print(f"{'='*60}")

    collapsed, pairs = get_representative_pairs(n_edges)

    if not pairs:
        print("  No reversing pairs found.")
        return

    print(f"\n  Found {len(pairs)} reversing pair(s):")
    for ci, cj in pairs:
        print(f"    {ci['label']} (E_rank={ci['rank']}) ↔ {cj['label']} (E_rank={cj['rank']})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Sweep each pair
    all_crossovers = []
    for pair_idx, (ci, cj) in enumerate(pairs):
        print(f"\n  --- Pair {pair_idx+1}: {ci['label']} vs {cj['label']} ---")

        # Coarse sweep
        L_values = np.concatenate([
            np.arange(0.1, 0.5, 0.1),
            np.arange(0.5, 1.5, 0.05),
            np.arange(1.5, 3.0, 0.2),
        ])
        sweep_data = sweep_hyperbolic(
            ci['graph'], cj['graph'],
            ci['label'], cj['label'],
            L_values, n_restarts=8)

        # Find approximate crossover region
        crossover_lo = None
        for k in range(len(sweep_data) - 1):
            if sweep_data[k]['i_leads'] and not sweep_data[k+1]['i_leads']:
                crossover_lo = sweep_data[k]['L']
                crossover_hi = sweep_data[k+1]['L']
                break

        if crossover_lo is not None:
            L_star, a_i_star, a_j_star = binary_search_crossover(
                ci['graph'], cj['graph'],
                crossover_lo, crossover_hi, n_restarts=10)
            print(f"\n    ★ CROSSOVER at L* = {L_star:.4f}")
            print(f"      {ci['label']} area = {a_i_star:.6f}")
            print(f"      {cj['label']} area = {a_j_star:.6f}")
            all_crossovers.append({
                'pair': f"{ci['label']} vs {cj['label']}",
                'L_star': L_star,
                'euclid_areas': (ci['area'], cj['area']),
            })
        else:
            print("    No crossover found in sweep range.")

        # Save sweep data as CSV
        csv_path = OUTPUT_DIR / f"sweep_n{n_edges}_pair{pair_idx}.csv"
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['L', 'area_i', 'area_j',
                                                    'i_leads', 'label_i', 'label_j'])
            writer.writeheader()
            writer.writerows(sweep_data)

    # Summary
    if all_crossovers:
        summary_path = OUTPUT_DIR / f"crossovers_n{n_edges}.txt"
        with open(summary_path, 'w') as f:
            f.write(f"Curvature crossover points for n = {n_edges}\n")
            f.write("=" * 50 + "\n\n")
            for xo in all_crossovers:
                f.write(f"Pair: {xo['pair']}\n")
                f.write(f"  Euclidean areas: {xo['euclid_areas'][0]:.6f} > {xo['euclid_areas'][1]:.6f}\n")
                f.write(f"  Crossover edge length L* = {xo['L_star']:.4f}\n")
                f.write(f"  (On Poincaré disk with K=-1, L* is the geodesic edge length\n")
                f.write(f"   at which the ranking reverses. Smaller L ≈ Euclidean.)\n\n")
        print(f"\n  Summary written to {summary_path}")

    return all_crossovers


if __name__ == "__main__":
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)

    crossovers = run_curvature_sweep(n_edges=5)
