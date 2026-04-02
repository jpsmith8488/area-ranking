#!/usr/bin/env python3
"""
Production computation for n=3..9+ area ranking.

Optimized for Apple Silicon (M3 Max / M4 Max, 64 GB):
  - Fast recursive enumeration with multi-invariant hashing
  - Adaptive restart counts based on graph density
  - Checkpointing: saves results incrementally so crashes don't lose work
  - Memory-efficient: processes one topology at a time

Usage:
    python compute_n8.py                  # Run n=3..8
    python compute_n8.py --max-n 9        # Run n=3..9
    python compute_n8.py --resume         # Resume from checkpoint
    python compute_n8.py --n 9            # Run only n=9

Estimated runtime on M3 Max 64GB:
    n=3..6:  ~5 minutes
    n=7:     ~15 minutes
    n=8:     ~2-3 hours  (180 cyclic topologies)
    n=9:     ~8-12 hours (603 cyclic topologies)

Enumeration is fast (seconds even at n=9). Runtime is dominated
by the per-topology constrained nonlinear optimization.
"""

import os
import sys
import time
import json
import pickle
import argparse
import multiprocessing as mp
from pathlib import Path

# Allow running from repo root: python src/compute_n8.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import networkx as nx

from enumerate_fast import enumerate_area_enclosing_graphs, graph_summary
from optimize_v2 import (
    optimize_area_euclidean, optimize_area_spherical,
    optimize_area_hyperbolic, collapse_equivalences,
    verify_edge_lengths, topo_sig
)
from render import render_ranking_page


# ── Configuration ──

OUTPUT_DIR = Path("results_production")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
SPHERICAL_R = 10.0

def adaptive_restarts(G, base=20):
    """More restarts for denser, harder graphs."""
    v = G.number_of_nodes()
    e = G.number_of_edges()
    density = e / max(v, 1)
    if density > 2.5:
        return base * 3  # very dense
    elif density > 1.5:
        return base * 2
    return base


def classify(G):
    """Human-readable topological label."""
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


def optimize_single_euclidean(args):
    """Worker function for parallel Euclidean optimization."""
    G_data, idx, total, n_restarts = args
    G = nx.node_link_graph(G_data)
    label = classify(G)
    t0 = time.time()

    area, pos, nodes, faces, valid = optimize_area_euclidean(G, n_restarts=n_restarts)

    elapsed = time.time() - t0
    print(f"    [{idx+1}/{total}] {label}: area={area:.6f}, "
          f"valid={valid}, {elapsed:.1f}s", flush=True)

    return {
        'graph_data': G_data,
        'positions': pos.tolist(),
        'node_list': nodes,
        'bounded_faces': faces,
        'area': float(area) if valid else 0.0,
        'label': label,
        'valid': bool(valid),
        'topo_sig': str(topo_sig(G)),
    }


def optimize_single_spherical(args):
    """Worker for spherical optimization."""
    G_data, R, n_restarts = args
    G = nx.node_link_graph(G_data)
    label = classify(G)
    t0 = time.time()

    area, pos, nodes, faces, valid = optimize_area_spherical(
        G, edge_length=1.0, R=R, n_restarts=n_restarts)
    half_sphere = 2 * np.pi * R * R
    if area > half_sphere * 0.5:
        area = 0.0
        valid = False

    elapsed = time.time() - t0
    print(f"    [S] {label}: area={area:.6f}, {elapsed:.1f}s", flush=True)
    return float(area) if valid else 0.0


def optimize_single_hyperbolic(args):
    """Worker for hyperbolic optimization."""
    G_data, n_restarts = args
    G = nx.node_link_graph(G_data)
    label = classify(G)
    t0 = time.time()

    area, pos, nodes, faces, valid = optimize_area_hyperbolic(
        G, edge_length=1.0, n_restarts=n_restarts)

    elapsed = time.time() - t0
    print(f"    [H] {label}: area={area:.6f}, {elapsed:.1f}s", flush=True)
    return float(area) if valid else 0.0


def process_n(n_edges, use_parallel=True, resume_data=None):
    """Complete pipeline for one value of n."""
    print(f"\n{'='*70}")
    print(f"  n = {n_edges}")
    print(f"{'='*70}")
    t0 = time.time()

    # ── Step 1: Enumerate ──
    graphs = enumerate_area_enclosing_graphs(n_edges)
    if not graphs:
        return {'n': n_edges, 'classes': [], 'n_topo': 0}

    # ── Step 2: Euclidean optimization ──
    print(f"\n  [Euclidean] {len(graphs)} topologies...")

    configs = []
    for idx, G in enumerate(graphs):
        n_restarts = adaptive_restarts(G, base=20)
        result = optimize_single_euclidean(
            (nx.node_link_data(G), idx, len(graphs), n_restarts))
        # Reconstruct graph object for later use
        result['graph'] = G
        result['positions'] = np.array(result['positions'])
        configs.append(result)

    # ── Step 3: Collapse equivalence classes ──
    collapsed = collapse_equivalences(configs)
    collapsed.sort(key=lambda c: c['area'], reverse=True)
    for i, c in enumerate(collapsed, 1):
        c['rank'] = i
    nc = len(collapsed)
    print(f"    → {nc} equivalence classes")

    # ── Step 4: Spherical optimization on representatives ──
    print(f"\n  [Spherical R={SPHERICAL_R}] {nc} representatives...")
    for c in collapsed:
        n_restarts = adaptive_restarts(c['graph'], base=15)
        a_s = optimize_single_spherical(
            (nx.node_link_data(c['graph']), SPHERICAL_R, n_restarts))
        c['area_s'] = a_s

    # ── Step 5: Hyperbolic optimization on representatives ──
    print(f"\n  [Hyperbolic K=-1] {nc} representatives...")
    for c in collapsed:
        n_restarts = adaptive_restarts(c['graph'], base=15)
        a_h = optimize_single_hyperbolic(
            (nx.node_link_data(c['graph']), n_restarts))
        c['area_h'] = a_h

    # ── Step 6: Rankings and reversals ──
    s_order = sorted(range(nc), key=lambda k: collapsed[k]['area_s'], reverse=True)
    h_order = sorted(range(nc), key=lambda k: collapsed[k]['area_h'], reverse=True)
    for rank, idx in enumerate(s_order, 1):
        collapsed[idx]['rank_s'] = rank
    for rank, idx in enumerate(h_order, 1):
        collapsed[idx]['rank_h'] = rank

    e_order = sorted(range(nc), key=lambda k: collapsed[k]['area'], reverse=True)
    rev_s, rev_h = [], []
    for i in range(nc):
        for j in range(i + 1, nc):
            ci, cj = collapsed[e_order[i]], collapsed[e_order[j]]
            if ci['area_s'] < cj['area_s'] - 1e-6:
                rev_s.append((ci['label'], cj['label'],
                              ci['area'], cj['area'],
                              ci['area_s'], cj['area_s']))
            if ci['area_h'] < cj['area_h'] - 1e-6:
                rev_h.append((ci['label'], cj['label'],
                              ci['area'], cj['area'],
                              ci['area_h'], cj['area_h']))

    elapsed = time.time() - t0
    print(f"\n  Completed n={n_edges} in {elapsed:.1f}s")
    print(f"  Classes: {nc} | Rev_S: {len(rev_s)} | Rev_H: {len(rev_h)}")

    result = {
        'n': n_edges,
        'n_topo': len(graphs),
        'nc': nc,
        'classes': collapsed,
        'rev_s': rev_s,
        'rev_h': rev_h,
        'elapsed': elapsed,
    }

    # ── Checkpoint ──
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    # Save serializable version
    def to_native(v):
        """Convert numpy scalars to native Python types for JSON."""
        if isinstance(v, (np.bool_, np.generic)):
            return v.item()
        return v

    save_data = {
        'n': int(n_edges), 'n_topo': int(len(graphs)), 'nc': int(nc),
        'elapsed': float(elapsed),
        'rev_s': [(str(a), str(b), float(c), float(d), float(e), float(f))
                  for a, b, c, d, e, f in rev_s],
        'rev_h': [(str(a), str(b), float(c), float(d), float(e), float(f))
                  for a, b, c, d, e, f in rev_h],
        'class_summary': [
            {'label': str(c['label']),
             'area': float(c['area']),
             'area_s': float(c.get('area_s', 0)),
             'area_h': float(c.get('area_h', 0)),
             'rank': int(c['rank']),
             'rank_s': int(c['rank_s']) if isinstance(c.get('rank_s'), (int, np.integer)) else str(c.get('rank_s', '?')),
             'rank_h': int(c['rank_h']) if isinstance(c.get('rank_h'), (int, np.integer)) else str(c.get('rank_h', '?')),
             'equiv_count': int(c.get('equiv_count', 1)),
             'valid': bool(c.get('valid', True))}
            for c in collapsed
        ]
    }
    with open(CHECKPOINT_DIR / f"n{n_edges}.json", 'w') as f:
        json.dump(save_data, f, indent=2)

    # SVG
    svg_path = OUTPUT_DIR / f"ranking_n{n_edges}.svg"
    try:
        render_ranking_page(collapsed, n_edges, str(svg_path))
    except Exception as e:
        print(f"  Warning: SVG rendering failed: {e}")

    return result


def write_report(results):
    """Write comprehensive report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "full_report.txt"

    with open(path, 'w') as f:
        f.write("CROSS-GEOMETRY AREA RANKING OF CONNECTED PLANAR FRAMEWORKS\n")
        f.write("=" * 72 + "\n")
        f.write(f"Spherical R={SPHERICAL_R} | Hyperbolic K=-1 | Unit edge length\n")
        f.write("=" * 72 + "\n")

        total_rs, total_rh = 0, 0

        for res in results:
            if not res or not res.get('classes'):
                continue
            n = res['n']
            f.write(f"\n\nn = {n}: {res['n_topo']} topologies → {res['nc']} equiv. classes")
            f.write(f" ({res.get('elapsed', 0):.1f}s)\n")
            f.write("-" * 72 + "\n")
            f.write(f"  {'Topology':<18} {'#':>3}  {'A_E':>9} {'rE':>2}  "
                    f"{'A_S':>9} {'rS':>2}  {'A_H':>9} {'rH':>2}\n")
            f.write("-" * 72 + "\n")

            for c in sorted(res['classes'], key=lambda x: x['rank']):
                sf = " *" if c.get('rank_s') != c['rank'] else ""
                hf = " †" if c.get('rank_h') != c['rank'] else ""
                f.write(
                    f"  {c['label']:<18} {c.get('equiv_count',1):>3}  "
                    f"{c['area']:>9.5f} {c['rank']:>2}  "
                    f"{c.get('area_s',0):>9.5f} {c.get('rank_s','?'):>2}{sf}  "
                    f"{c.get('area_h',0):>9.5f} {c.get('rank_h','?'):>2}{hf}\n"
                )

            for tag, items in [("Spherical", res['rev_s']), ("Hyperbolic", res['rev_h'])]:
                if items:
                    f.write(f"\n  {tag} rank reversals ({len(items)}):\n")
                    for ci, cj, ae_i, ae_j, ax_i, ax_j in items:
                        f.write(f"    {ci} ↔ {cj}: "
                                f"E({ae_i:.4f}>{ae_j:.4f}) → ({ax_i:.4f}<{ax_j:.4f})\n")
            total_rs += len(res['rev_s'])
            total_rh += len(res['rev_h'])

        f.write(f"\n\n{'='*72}\nTOTALS\n")
        f.write(f"  Spherical rank reversals:  {total_rs}\n")
        f.write(f"  Hyperbolic rank reversals: {total_rh}\n")
        f.write("=" * 72 + "\n")

    print(f"\nReport written to {path}")


def main():
    parser = argparse.ArgumentParser(description="Area ranking computation")
    parser.add_argument('--n', type=int, default=None,
                        help="Compute only this value of n")
    parser.add_argument('--max-n', type=int, default=8,
                        help="Maximum n to compute (default: 8)")
    parser.add_argument('--resume', action='store_true',
                        help="Skip already-computed values")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.n is not None:
        n_range = [args.n]
    else:
        n_range = range(3, args.max_n + 1)

    results = []
    for n in n_range:
        # Check for existing checkpoint
        ckpt = CHECKPOINT_DIR / f"n{n}.json"
        if args.resume and ckpt.exists():
            print(f"\n  Skipping n={n} (checkpoint exists)")
            with open(ckpt) as f:
                data = json.load(f)
            results.append(data)
            continue

        res = process_n(n)
        results.append(res)

    write_report(results)
    print("\nDone.")


if __name__ == "__main__":
    # macOS requires spawn context for multiprocessing
    mp.set_start_method('spawn', force=True)
    main()
