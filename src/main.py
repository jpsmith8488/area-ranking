"""
Main driver for the area-ranking computation.

For each value of n (number of unit-length segments):
  1. Enumerate all non-isomorphic connected planar graphs with n edges
     that contain at least one cycle.
  2. For each graph, optimize vertex positions to maximize total enclosed area.
  3. Rank configurations by maximum enclosed area (descending).
  4. Produce SVG output showing all configurations in ranked order.
  5. Write a summary report.
"""

import os
import sys
import time
import numpy as np

# Allow running from repo root: python src/main.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from enumerate import enumerate_area_enclosing_graphs, graph_summary
from optimize import optimize_area, verify_edge_lengths
from render import render_ranking_page, render_single_config


def classify_graph(G) -> str:
    """Produce a human-readable topological label for the graph."""
    import networkx as nx
    v = G.number_of_nodes()
    e = G.number_of_edges()
    cyclomatic = e - v + 1

    # Check for special structures
    if all(d == 2 for _, d in G.degree()) and nx.is_connected(G):
        return f"{v}-cycle (regular {v}-gon)"

    # Check if it's a cycle plus pendants
    two_core = nx.k_core(G, k=2)
    if two_core.number_of_nodes() > 0:
        core_edges = two_core.number_of_edges()
        core_nodes = two_core.number_of_nodes()
        pendant_edges = e - core_edges
        if all(d == 2 for _, d in two_core.degree()):
            if pendant_edges > 0:
                return f"{core_nodes}-cycle + {pendant_edges} pendant(s)"

    # Check for multiple cycles sharing edges
    if cyclomatic > 1:
        return f"{v}V {e}E, {cyclomatic} independent cycles"

    # Generic
    max_deg = max(d for _, d in G.degree())
    return f"{v}V {e}E, max-deg={max_deg}"


def process_n(n_edges: int, output_dir: str, n_restarts: int = 25) -> dict:
    """Process all configurations for a given number of edges.

    Returns a summary dict.
    """
    print(f"\n{'='*60}")
    print(f"Processing n = {n_edges}")
    print(f"{'='*60}")

    t0 = time.time()

    # Step 1: Enumerate
    graphs = enumerate_area_enclosing_graphs(n_edges)

    if not graphs:
        print(f"  No area-enclosing configurations found for n = {n_edges}")
        return {'n': n_edges, 'count': 0, 'configs': []}

    # Step 2: Optimize each graph
    configs = []
    for i, G in enumerate(graphs):
        print(f"  Optimizing topology [{i+1}/{len(graphs)}]: {graph_summary(G)}")
        area, positions, node_list, bounded_faces = optimize_area(G, n_restarts=n_restarts)
        valid, max_err = verify_edge_lengths(positions, G, node_list)

        label = classify_graph(G)
        configs.append({
            'graph': G,
            'positions': positions,
            'node_list': node_list,
            'bounded_faces': bounded_faces,
            'area': area,
            'label': label,
            'edge_error': max_err,
            'valid': valid,
        })
        print(f"    Area = {area:.6f}, valid = {valid}, err = {max_err:.2e}")

    # Step 3: Rank by area (descending)
    configs.sort(key=lambda c: c['area'], reverse=True)
    for rank, cfg in enumerate(configs, 1):
        cfg['rank'] = rank

    # Step 4: Render SVG
    svg_path = os.path.join(output_dir, f"ranking_n{n_edges}.svg")
    render_ranking_page(configs, n_edges, svg_path)
    print(f"  SVG written to {svg_path}")

    # Also render individual SVGs
    indiv_dir = os.path.join(output_dir, f"n{n_edges}_individual")
    os.makedirs(indiv_dir, exist_ok=True)
    for cfg in configs:
        indiv_path = os.path.join(indiv_dir, f"rank{cfg['rank']:02d}.svg")
        svg_str = render_single_config(
            cfg['graph'], cfg['positions'], cfg['node_list'],
            cfg['bounded_faces'], cfg['area'], cfg['rank'], cfg['label']
        )
        with open(indiv_path, 'w') as f:
            f.write(svg_str)

    elapsed = time.time() - t0
    print(f"  Completed n = {n_edges} in {elapsed:.1f}s")

    return {
        'n': n_edges,
        'count': len(configs),
        'configs': configs,
        'elapsed': elapsed,
    }


def write_report(results: list, output_dir: str):
    """Write a summary report of all results."""
    report_path = os.path.join(output_dir, "report.txt")
    with open(report_path, 'w') as f:
        f.write("AREA-RANKING OF CONNECTED PLANAR CONFIGURATIONS\n")
        f.write("=" * 60 + "\n")
        f.write("Unit-length edges, Euclidean plane\n")
        f.write("Ranked by maximum achievable enclosed area (descending)\n\n")

        for res in results:
            n = res['n']
            count = res['count']
            f.write(f"\nn = {n}: {count} area-enclosing topologies\n")
            f.write("-" * 50 + "\n")

            if count == 0:
                f.write("  (no configurations enclose area)\n")
                continue

            f.write(f"  {'Rank':<6} {'Area':<14} {'Valid':<7} {'Topology'}\n")
            for cfg in res['configs']:
                f.write(f"  {cfg['rank']:<6} {cfg['area']:<14.6f} "
                        f"{'yes' if cfg['valid'] else 'NO':<7} {cfg['label']}\n")

            # Summary statistics
            areas = [c['area'] for c in res['configs']]
            f.write(f"\n  Max area: {max(areas):.6f}")
            f.write(f"  |  Min area: {min(areas):.6f}")
            f.write(f"  |  Ratio: {max(areas)/min(areas):.3f}\n" if min(areas) > 0 else "\n")

    print(f"\nReport written to {report_path}")


def main():
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
    os.makedirs(output_dir, exist_ok=True)

    # Process n = 3 through 7 (8 is feasible but slower)
    n_range = range(3, 8)

    results = []
    for n in n_range:
        res = process_n(n, output_dir, n_restarts=25)
        results.append(res)

    write_report(results, output_dir)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for res in results:
        n = res['n']
        count = res['count']
        elapsed = res.get('elapsed', 0)
        print(f"  n = {n}: {count} topologies, {elapsed:.1f}s")
    print()


if __name__ == "__main__":
    main()
