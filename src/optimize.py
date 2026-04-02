"""
Area optimization for connected planar graphs with unit-length edges.

For a given planar graph G:
  1. Compute a combinatorial planar embedding (face structure).
  2. Identify bounded faces.
  3. Optimize vertex positions to maximize total bounded-face area,
     subject to the constraint that every edge has length exactly 1.

Uses SLSQP with multiple restarts to handle non-convexity.
"""

import numpy as np
from scipy.optimize import minimize
from typing import List, Tuple, Dict, Optional
import networkx as nx
from networkx.algorithms.planarity import check_planarity


def get_planar_faces(G: nx.Graph) -> Tuple[List[List[int]], Optional[object]]:
    """Extract bounded faces from a planar embedding of G.

    Returns (faces, embedding) where faces is a list of vertex-lists,
    each describing one bounded face in counterclockwise order.
    """
    is_planar, embedding = check_planarity(G)
    if not is_planar:
        return [], None

    # Traverse all faces of the embedding using the PlanarEmbedding API
    all_faces = []
    visited_half_edges = set()

    for v in embedding:
        for w in embedding.neighbors_cw_order(v):
            if (v, w) in visited_half_edges:
                continue
            # Trace the face starting from half-edge (v, w)
            face = list(embedding.traverse_face(v, w))
            # Mark all half-edges in this face as visited
            for k in range(len(face)):
                he = (face[k], face[(k + 1) % len(face)])
                visited_half_edges.add(he)

            if len(face) >= 3:
                all_faces.append(face)

    return all_faces, embedding


def signed_area_of_face(positions: np.ndarray, face: List[int]) -> float:
    """Compute signed area of a face using the shoelace formula.
    positions: (n_vertices, 2) array of vertex coordinates.
    face: list of vertex indices in order.
    """
    area = 0.0
    n = len(face)
    for i in range(n):
        j = (i + 1) % n
        xi, yi = positions[face[i]]
        xj, yj = positions[face[j]]
        area += xi * yj - xj * yi
    return area / 2.0


def identify_bounded_faces(faces: List[List[int]], positions: np.ndarray) -> List[List[int]]:
    """Given a list of faces and vertex positions, identify which faces are bounded
    (interior) by excluding the face with the largest absolute area, which is the
    exterior face."""
    if len(faces) <= 1:
        return faces

    areas = [abs(signed_area_of_face(positions, f)) for f in faces]
    max_idx = np.argmax(areas)

    bounded = [f for i, f in enumerate(faces) if i != max_idx]
    return bounded


def total_bounded_area(positions_flat: np.ndarray, node_list: List[int],
                       faces: List[List[int]], n_vertices: int) -> float:
    """Compute total bounded face area (negated for minimization).

    We compute all face areas, identify the exterior face, and sum the rest.
    """
    positions = positions_flat.reshape(n_vertices, 2)

    areas = []
    for face in faces:
        a = abs(signed_area_of_face(positions, face))
        areas.append(a)

    if len(areas) == 0:
        return 0.0

    # Exclude the largest face (exterior)
    areas_sorted = sorted(areas, reverse=True)
    total = sum(areas_sorted[1:])  # sum of all bounded faces

    return -total  # negate for minimization


def edge_length_constraints(positions_flat: np.ndarray, edges: List[Tuple[int, int]],
                            node_to_idx: Dict[int, int], n_vertices: int) -> np.ndarray:
    """Equality constraints: each edge must have length exactly 1.
    Returns array where each element should equal 0."""
    positions = positions_flat.reshape(n_vertices, 2)
    constraints = []
    for u, v in edges:
        i, j = node_to_idx[u], node_to_idx[v]
        dx = positions[i, 0] - positions[j, 0]
        dy = positions[i, 1] - positions[j, 1]
        constraints.append(dx * dx + dy * dy - 1.0)
    return np.array(constraints)


def initial_positions_spring(G: nx.Graph, node_list: List[int]) -> np.ndarray:
    """Generate initial positions using spring layout, then scale edges to ~1."""
    pos_dict = nx.spring_layout(G, seed=42)
    positions = np.array([pos_dict[n] for n in node_list])

    # Scale so average edge length is 1
    edges = list(G.edges())
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    total_len = 0
    for u, v in edges:
        d = np.linalg.norm(positions[node_to_idx[u]] - positions[node_to_idx[v]])
        total_len += d
    avg_len = total_len / len(edges) if edges else 1.0
    if avg_len > 1e-10:
        positions /= avg_len

    return positions


def initial_positions_random(n_vertices: int, rng: np.random.Generator) -> np.ndarray:
    """Generate random initial positions."""
    return rng.standard_normal((n_vertices, 2)) * 0.5


def initial_positions_regular_polygon(G: nx.Graph, node_list: List[int]) -> np.ndarray:
    """If the graph is a simple cycle, initialize as a regular polygon."""
    n = len(node_list)
    positions = np.zeros((n, 2))

    # Check if graph is a simple cycle
    if all(d == 2 for _, d in G.degree()) and nx.is_connected(G):
        # Place as regular polygon
        for i in range(n):
            angle = 2 * np.pi * i / n
            positions[i] = [np.cos(angle), np.sin(angle)]
        # Scale so edge length = 1
        if n >= 2:
            edge_len = np.linalg.norm(positions[0] - positions[1])
            if edge_len > 1e-10:
                positions /= edge_len
    else:
        positions = initial_positions_spring(G, node_list)

    return positions


def optimize_area(G: nx.Graph, n_restarts: int = 20) -> Tuple[float, np.ndarray, List[int], List[List[int]]]:
    """Find vertex positions maximizing total bounded area for graph G.

    Returns:
        (max_area, best_positions, node_list, bounded_faces)
    """
    node_list = sorted(G.nodes())
    n_vertices = len(node_list)
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    edges = list(G.edges())

    # Get planar faces
    faces, embedding = get_planar_faces(G)
    if not faces:
        return 0.0, np.zeros((n_vertices, 2)), node_list, []

    # Remap face vertex labels to indices
    faces_idx = []
    for face in faces:
        faces_idx.append([node_to_idx[v] for v in face])

    # Build constraint list for SLSQP
    constraints = []
    for k, (u, v) in enumerate(edges):
        i, j = node_to_idx[u], node_to_idx[v]

        def make_constraint(ii, jj):
            def con(x):
                pos = x.reshape(n_vertices, 2)
                dx = pos[ii, 0] - pos[jj, 0]
                dy = pos[ii, 1] - pos[jj, 1]
                return dx * dx + dy * dy - 1.0
            return con

        constraints.append({
            'type': 'eq',
            'fun': make_constraint(i, j)
        })

    # Pin first vertex at origin and second along x-axis to remove rigid-body modes
    # (translation and rotation)
    if n_vertices >= 1:
        constraints.append({'type': 'eq', 'fun': lambda x: x[0]})  # x_0 = 0
        constraints.append({'type': 'eq', 'fun': lambda x: x[1]})  # y_0 = 0
    if n_vertices >= 2 and G.has_edge(node_list[0], node_list[1]):
        constraints.append({'type': 'eq', 'fun': lambda x: x[3]})  # y_1 = 0
        # x_1 is free but constrained to be 1 by edge length
    elif n_vertices >= 2:
        constraints.append({'type': 'eq', 'fun': lambda x: x[3]})  # y_1 = 0

    def objective(x):
        return total_bounded_area(x, node_list, faces_idx, n_vertices)

    best_result = None
    best_area = -np.inf
    rng = np.random.default_rng(12345)

    # Try several initial configurations
    init_configs = []

    # Regular polygon initialization (good for cycle graphs)
    init_configs.append(initial_positions_regular_polygon(G, node_list).flatten())

    # Spring layout initialization
    init_configs.append(initial_positions_spring(G, node_list).flatten())

    # Random restarts
    for _ in range(n_restarts - 2):
        pos = initial_positions_random(n_vertices, rng)
        # Rough scaling
        init_configs.append(pos.flatten())

    for x0 in init_configs:
        try:
            result = minimize(
                objective, x0,
                method='SLSQP',
                constraints=constraints,
                options={'maxiter': 1000, 'ftol': 1e-12}
            )

            if result.success or abs(result.fun) > 0:
                area = -result.fun
                if area > best_area:
                    best_area = area
                    best_result = result.x.reshape(n_vertices, 2)
        except Exception:
            continue

    if best_result is None:
        best_result = np.zeros((n_vertices, 2))
        best_area = 0.0

    # Identify bounded faces for the best configuration
    bounded = identify_bounded_faces(faces_idx, best_result)

    return best_area, best_result, node_list, bounded


def verify_edge_lengths(positions: np.ndarray, G: nx.Graph, node_list: List[int],
                        tol: float = 1e-4) -> Tuple[bool, float]:
    """Verify all edges have unit length within tolerance."""
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    max_error = 0.0
    for u, v in G.edges():
        i, j = node_to_idx[u], node_to_idx[v]
        length = np.linalg.norm(positions[i] - positions[j])
        error = abs(length - 1.0)
        max_error = max(max_error, error)
    return max_error < tol, max_error


if __name__ == "__main__":
    # Quick test: triangle
    G = nx.cycle_graph(3)
    area, pos, nodes, faces = optimize_area(G)
    valid, err = verify_edge_lengths(pos, G, nodes)
    print(f"Triangle: area = {area:.6f} (expected {np.sqrt(3)/4:.6f}), "
          f"valid = {valid}, max_edge_error = {err:.2e}")

    # Square
    G = nx.cycle_graph(4)
    area, pos, nodes, faces = optimize_area(G)
    valid, err = verify_edge_lengths(pos, G, nodes)
    print(f"Square: area = {area:.6f} (expected 1.0), "
          f"valid = {valid}, max_edge_error = {err:.2e}")

    # Pentagon
    G = nx.cycle_graph(5)
    area, pos, nodes, faces = optimize_area(G)
    valid, err = verify_edge_lengths(pos, G, nodes)
    expected = 5 / (4 * np.tan(np.pi / 5))
    print(f"Pentagon: area = {area:.6f} (expected {expected:.6f}), "
          f"valid = {valid}, max_edge_error = {err:.2e}")
