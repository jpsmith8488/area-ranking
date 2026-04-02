"""
Enumeration of non-isomorphic connected planar graphs with n unit-length edges.

Strategy:
  1. Recursive construction: grow connected graphs edge-by-edge from K2.
     At each step, either add a pendant vertex or bridge two existing non-adjacent vertices.
  2. Deduplicate via Weisfeiler-Leman hash with pairwise isomorphism confirmation.
  3. Filter for planarity using the Boyer-Myrvold algorithm (via NetworkX).
  4. Retain only graphs containing at least one cycle (trees enclose no area).
"""

import itertools
from typing import List, Set, Tuple, Dict
import networkx as nx
from networkx.algorithms import planarity


def canonical_hash(G: nx.Graph) -> str:
    """Compute a hash for isomorphism-class deduplication.
    Uses WL hash augmented with sorted degree sequence for collision resistance."""
    wl = nx.weisfeiler_lehman_graph_hash(G)
    deg_seq = tuple(sorted(d for _, d in G.degree()))
    return f"{wl}_{deg_seq}"


def is_new(G: nx.Graph, existing: List[nx.Graph], hash_index: Dict[str, List[int]]) -> bool:
    """Check whether G is isomorphic to any graph in `existing`, using hash_index for fast lookup."""
    h = canonical_hash(G)
    if h not in hash_index:
        return True
    for idx in hash_index[h]:
        if nx.is_isomorphic(G, existing[idx]):
            return False
    return True


def grow_by_one_edge(graphs: List[nx.Graph]) -> List[nx.Graph]:
    """Given a list of non-isomorphic connected graphs, produce all non-isomorphic
    connected graphs with one additional edge."""
    results = []
    hash_index: Dict[str, List[int]] = {}

    for G in graphs:
        nodes = list(G.nodes())

        # Strategy A: add a pendant vertex (new vertex + edge to existing vertex)
        new_node = max(nodes) + 1
        for v in nodes:
            H = G.copy()
            H.add_edge(v, new_node)
            if is_new(H, results, hash_index):
                h = canonical_hash(H)
                idx = len(results)
                results.append(H)
                hash_index.setdefault(h, []).append(idx)

        # Strategy B: add an edge between two existing non-adjacent vertices
        for u, v in itertools.combinations(nodes, 2):
            if not G.has_edge(u, v):
                H = G.copy()
                H.add_edge(u, v)
                if is_new(H, results, hash_index):
                    h = canonical_hash(H)
                    idx = len(results)
                    results.append(H)
                    hash_index.setdefault(h, []).append(idx)

    return results


def enumerate_connected_graphs(n_edges: int) -> List[nx.Graph]:
    """Enumerate all non-isomorphic connected simple graphs with exactly n_edges edges."""
    if n_edges < 1:
        return []

    # Base case: single edge
    G0 = nx.Graph()
    G0.add_edge(0, 1)
    current = [G0]

    for step in range(1, n_edges):
        current = grow_by_one_edge(current)

    return current


def filter_planar(graphs: List[nx.Graph]) -> List[nx.Graph]:
    """Retain only planar graphs."""
    return [G for G in graphs if planarity.check_planarity(G)[0]]


def filter_has_cycle(graphs: List[nx.Graph]) -> List[nx.Graph]:
    """Retain only graphs that contain at least one cycle (necessary to enclose area)."""
    results = []
    for G in graphs:
        n_vertices = G.number_of_nodes()
        n_edges = G.number_of_edges()
        # A connected graph has a cycle iff n_edges >= n_vertices
        if n_edges >= n_vertices:
            results.append(G)
    return results


def enumerate_area_enclosing_graphs(n_edges: int) -> List[nx.Graph]:
    """Main entry point: all non-isomorphic connected planar graphs with n_edges edges
    that contain at least one cycle (and thus can potentially enclose area)."""
    print(f"Enumerating connected graphs with {n_edges} edges...")
    all_connected = enumerate_connected_graphs(n_edges)
    print(f"  Found {len(all_connected)} connected graphs (all topologies)")

    planar = filter_planar(all_connected)
    print(f"  Of which {len(planar)} are planar")

    with_cycles = filter_has_cycle(planar)
    print(f"  Of which {len(with_cycles)} contain at least one cycle")

    return with_cycles


def graph_summary(G: nx.Graph) -> str:
    """Human-readable summary of a graph's structure."""
    v = G.number_of_nodes()
    e = G.number_of_edges()
    deg_seq = sorted((d for _, d in G.degree()), reverse=True)
    n_cycles = e - v + 1  # cyclomatic number (for connected graphs)
    return f"V={v}, E={e}, cycles={n_cycles}, degrees={deg_seq}"


if __name__ == "__main__":
    for n in range(3, 9):
        graphs = enumerate_area_enclosing_graphs(n)
        print(f"\nn = {n}: {len(graphs)} area-enclosing topologies")
        for i, G in enumerate(graphs):
            print(f"  [{i}] {graph_summary(G)}")
        print()
