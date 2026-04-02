"""
SVG rendering for planar graph configurations.

Produces publication-quality SVG files showing:
  - Unit-length edges as line segments
  - Vertices as small circles
  - Bounded faces shaded to indicate enclosed area
  - Annotations (area, rank, graph type)
"""

import numpy as np
from typing import List, Tuple, Optional
import networkx as nx


# Color palette for bounded faces (muted, distinguishable)
FACE_COLORS = [
    "#4A90D9",  # steel blue
    "#D4A84B",  # amber
    "#6DB56D",  # sage green
    "#C75B5B",  # muted red
    "#9B6FC3",  # soft purple
    "#D98A4A",  # burnt orange
    "#5BC5C5",  # teal
    "#C76BA1",  # mauve
]

EDGE_COLOR = "#2C3E50"
VERTEX_COLOR = "#2C3E50"
VERTEX_RADIUS = 3.5
EDGE_WIDTH = 2.0
BG_COLOR = "#FAFAFA"
ANNOTATION_COLOR = "#34495E"


def positions_to_svg_coords(positions: np.ndarray, width: float = 300,
                             height: float = 300, margin: float = 40) -> np.ndarray:
    """Transform positions to SVG coordinate space with margin."""
    if len(positions) == 0:
        return positions

    pos = positions.copy()

    # Compute bounding box
    x_min, y_min = pos.min(axis=0)
    x_max, y_max = pos.max(axis=0)
    x_range = x_max - x_min if x_max > x_min else 1.0
    y_range = y_max - y_min if y_max > y_min else 1.0

    # Scale to fit within (width - 2*margin) x (height - 2*margin)
    draw_w = width - 2 * margin
    draw_h = height - 2 * margin
    scale = min(draw_w / x_range, draw_h / y_range)

    # Center
    pos[:, 0] = (pos[:, 0] - x_min) * scale + margin + (draw_w - x_range * scale) / 2
    pos[:, 1] = (pos[:, 1] - y_min) * scale + margin + (draw_h - y_range * scale) / 2

    # Flip y-axis (SVG y increases downward)
    pos[:, 1] = height - pos[:, 1]

    return pos


def face_to_path(svg_positions: np.ndarray, face: List[int]) -> str:
    """Convert a face (list of vertex indices) to an SVG path string."""
    if not face:
        return ""
    parts = [f"M {svg_positions[face[0], 0]:.2f} {svg_positions[face[0], 1]:.2f}"]
    for idx in face[1:]:
        parts.append(f"L {svg_positions[idx, 0]:.2f} {svg_positions[idx, 1]:.2f}")
    parts.append("Z")
    return " ".join(parts)


def render_single_config(
    G: nx.Graph,
    positions: np.ndarray,
    node_list: List[int],
    bounded_faces: List[List[int]],
    area: float,
    rank: int,
    label: str = "",
    width: float = 300,
    height: float = 350,
) -> str:
    """Render a single graph configuration as an SVG string."""
    node_to_idx = {n: i for i, n in enumerate(node_list)}
    svg_pos = positions_to_svg_coords(positions, width, height - 50, margin=40)

    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{width}" height="{height}" '
                 f'viewBox="0 0 {width} {height}">')
    lines.append(f'  <rect width="{width}" height="{height}" fill="{BG_COLOR}" '
                 f'rx="8" ry="8"/>')

    # Draw bounded faces
    for i, face in enumerate(bounded_faces):
        color = FACE_COLORS[i % len(FACE_COLORS)]
        path_d = face_to_path(svg_pos, face)
        lines.append(f'  <path d="{path_d}" fill="{color}" fill-opacity="0.25" '
                     f'stroke="{color}" stroke-width="0.5" stroke-opacity="0.4"/>')

    # Draw edges
    for u, v in G.edges():
        i, j = node_to_idx[u], node_to_idx[v]
        x1, y1 = svg_pos[i]
        x2, y2 = svg_pos[j]
        lines.append(f'  <line x1="{x1:.2f}" y1="{y1:.2f}" '
                     f'x2="{x2:.2f}" y2="{y2:.2f}" '
                     f'stroke="{EDGE_COLOR}" stroke-width="{EDGE_WIDTH}" '
                     f'stroke-linecap="round"/>')

    # Draw vertices
    for i in range(len(node_list)):
        x, y = svg_pos[i]
        lines.append(f'  <circle cx="{x:.2f}" cy="{y:.2f}" r="{VERTEX_RADIUS}" '
                     f'fill="{VERTEX_COLOR}"/>')

    # Annotation: rank and area
    text_y = height - 20
    rank_label = f"Rank {rank}" if rank > 0 else ""
    area_label = f"Area = {area:.6f}"
    desc_label = label if label else ""

    if rank_label:
        lines.append(f'  <text x="{width/2}" y="{text_y - 18}" '
                     f'text-anchor="middle" font-family="CMU Serif, Georgia, serif" '
                     f'font-size="13" font-weight="bold" fill="{ANNOTATION_COLOR}">'
                     f'{rank_label}</text>')
    lines.append(f'  <text x="{width/2}" y="{text_y}" '
                 f'text-anchor="middle" font-family="CMU Serif, Georgia, serif" '
                 f'font-size="11" fill="{ANNOTATION_COLOR}">'
                 f'{area_label}</text>')
    if desc_label:
        lines.append(f'  <text x="{width/2}" y="{text_y - 36}" '
                     f'text-anchor="middle" font-family="CMU Serif, Georgia, serif" '
                     f'font-size="10" fill="{ANNOTATION_COLOR}">'
                     f'{desc_label}</text>')

    lines.append('</svg>')
    return "\n".join(lines)


def render_ranking_page(
    configs: List[dict],
    n_edges: int,
    output_path: str,
    cols: int = 4,
    cell_w: float = 300,
    cell_h: float = 350,
    padding: float = 20,
) -> str:
    """Render a full ranking page with all configurations for n edges.

    configs: list of dicts with keys:
        'graph', 'positions', 'node_list', 'bounded_faces', 'area', 'rank', 'label'
    """
    n = len(configs)
    if n == 0:
        return ""

    rows = (n + cols - 1) // cols
    total_w = cols * (cell_w + padding) + padding
    total_h = rows * (cell_h + padding) + padding + 60  # extra for title

    lines = []
    lines.append(f'<svg xmlns="http://www.w3.org/2000/svg" '
                 f'width="{total_w}" height="{total_h}" '
                 f'viewBox="0 0 {total_w} {total_h}">')
    lines.append(f'  <rect width="{total_w}" height="{total_h}" fill="white"/>')

    # Title
    lines.append(f'  <text x="{total_w/2}" y="35" text-anchor="middle" '
                 f'font-family="CMU Serif, Georgia, serif" font-size="20" '
                 f'font-weight="bold" fill="{ANNOTATION_COLOR}">'
                 f'Area-Enclosing Configurations: n = {n_edges} Segments'
                 f'</text>')
    lines.append(f'  <text x="{total_w/2}" y="52" text-anchor="middle" '
                 f'font-family="CMU Serif, Georgia, serif" font-size="12" '
                 f'fill="{ANNOTATION_COLOR}">'
                 f'Ranked by maximum enclosed area (descending)'
                 f'</text>')

    for idx, cfg in enumerate(configs):
        row = idx // cols
        col = idx % cols
        tx = padding + col * (cell_w + padding)
        ty = 60 + padding + row * (cell_h + padding)

        # Render individual config SVG (without outer <svg> wrapper)
        inner = render_single_config(
            cfg['graph'], cfg['positions'], cfg['node_list'],
            cfg['bounded_faces'], cfg['area'], cfg['rank'], cfg['label'],
            width=cell_w, height=cell_h
        )

        # Extract inner content (between <svg> and </svg> tags)
        inner_lines = inner.split('\n')
        inner_content = '\n'.join(inner_lines[1:-1])  # skip <svg> and </svg>

        lines.append(f'  <g transform="translate({tx}, {ty})">')
        lines.append(inner_content)
        lines.append('  </g>')

    lines.append('</svg>')

    svg_content = "\n".join(lines)

    with open(output_path, 'w') as f:
        f.write(svg_content)

    return svg_content
