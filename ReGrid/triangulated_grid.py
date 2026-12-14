"""Single-diagonal grids clipped to analytical boundaries, without Rhino.

Adapted from the user's Grasshopper reference: clip structural segments first,
insert all their boundary intersections, then rebuild the shared perimeter.
The reference quarter is reflected in X and Y instead of repeating one slope.
"""
import copy
import math


def _key(a, b):
    return tuple(sorted((int(a), int(b))))


def _levels(G):
    from geometry import _x_vals_uniform_arc_barrel
    meta = G["meta"]
    geom, B, f = int(meta["geom"]), float(meta["B"]), float(meta["f"])
    nx, ny = int(meta["nx"]), int(meta["ny"])
    half = math.sqrt(2 * B * f) if geom == 2 else B / 2
    xs = list(_x_vals_uniform_arc_barrel(B, nx, -half, half))
    if geom == 1:
        L = float(meta["L"])
        ys = [-L / 2 + L * j / (ny - 1) for j in range(ny)]
    else:
        ys = list(_x_vals_uniform_arc_barrel(B, ny, -half, half))
    # Axes must be grid lines even for even nx/ny: no cell straddles a mirror.
    return tuple(sorted(set([round(float(x), 12) for x in xs] + [0.0]))), tuple(sorted(set([round(float(y), 12) for y in ys] + [0.0])))


def clip_segment_to_domain(G, p, q):
    """Return the interval of p--q inside the circle/rectangle/diamond."""
    meta = G["meta"]
    geom, B = int(meta["geom"]), float(meta["B"])
    dx, dy = q[0] - p[0], q[1] - p[1]
    if dx * dx + dy * dy < 1e-20:
        return None
    if geom == 2:
        radius2 = 2 * B * float(meta["f"])
        a = dx * dx + dy * dy
        b = 2 * (p[0] * dx + p[1] * dy)
        c = p[0] * p[0] + p[1] * p[1] - radius2
        disc = b * b - 4 * a * c
        if disc <= 1e-12:
            return None  # Tangency is a point, not a structural member.
        root = math.sqrt(disc)
        lo, hi = max(0.0, (-b-root)/(2*a)), min(1.0, (-b+root)/(2*a))
    else:
        if geom == 1:
            L = float(meta["L"])
            planes = ((1, 0, B/2), (-1, 0, B/2), (0, 1, L/2), (0, -1, L/2))
        else:
            planes = tuple((sx, sy, B/2) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)))
        lo, hi = 0.0, 1.0
        for ax, ay, limit in planes:
            den = ax * dx + ay * dy
            room = limit - ax * p[0] - ay * p[1]
            if abs(den) < 1e-14:
                if room < -1e-9:
                    return None
            elif den > 0:
                hi = min(hi, room / den)
            else:
                lo = max(lo, room / den)
    if hi - lo <= 1e-10:
        return None
    return tuple((p[0] + t*dx, p[1] + t*dy) for t in (lo, hi))


def on_boundary(G, p):
    meta = G["meta"]
    geom, B = int(meta["geom"]), float(meta["B"])
    x, y = p[:2]
    tol = max(B * 1e-7, 2e-6)
    if geom == 1:
        return abs(abs(x)-B/2) <= tol or abs(abs(y)-float(meta["L"])/2) <= tol
    if geom == 2:
        return abs(math.hypot(x, y) - math.sqrt(2*B*float(meta["f"]))) <= tol
    return abs(abs(x)+abs(y)-B/2) <= tol


def inside_domain(G, p):
    meta = G["meta"]
    geom, B = int(meta["geom"]), float(meta["B"])
    x, y = p[:2]
    if geom == 1:
        return abs(x) <= B/2 + 1e-9 and abs(y) <= float(meta["L"])/2 + 1e-9
    if geom == 2:
        return x*x + y*y <= 2*B*float(meta["f"]) + 1e-9
    return abs(x)+abs(y) <= B/2 + 1e-9


def _refresh_node_sets(G):
    nodes, sets = G["nodes"], G["node_sets"]
    boundary = sorted(n for n, p in nodes.items() if on_boundary(G, p))
    boundary_set = set(boundary)
    internal = sorted(set(nodes) - boundary_set)
    sets["boundary"], sets["internal"] = boundary, internal
    G["nodes_boundary"] = {n: nodes[n] for n in boundary}
    G["nodes_internal"] = {n: nodes[n] for n in internal}
    geom = int(G["meta"]["geom"])
    if geom == 1:
        B, L = float(G["meta"]["B"]), float(G["meta"]["L"])
        tol = max(B, L) * 1e-7
        sets["boundary_sides"] = {
            "x_min": [n for n in boundary if abs(nodes[n][0]+B/2) <= tol],
            "x_max": [n for n in boundary if abs(nodes[n][0]-B/2) <= tol],
            "y_min": [n for n in boundary if abs(nodes[n][1]+L/2) <= tol],
            "y_max": [n for n in boundary if abs(nodes[n][1]-L/2) <= tol],
        }
    else:
        groups = {f"Q{i}" if geom == 2 else f"edge_{i}": [] for i in range(1, 5)}
        for n in boundary:
            x, y, _ = nodes[n]
            if geom == 2:
                quarter = min(4, int((math.atan2(y, x) % (2*math.pi)) / (math.pi/2)) + 1)
                groups[f"Q{quarter}"].append(n)
            else:
                quarter = 1 if x >= -1e-6 and y >= -1e-6 else (2 if x <= 1e-6 and y >= -1e-6 else (3 if x <= 1e-6 and y <= 1e-6 else 4))
                groups[f"edge_{quarter}"].append(n)
        sets["boundary_spokes" if geom == 2 else "boundary_sides"] = groups
        if geom == 3:
            sets["boundary_half"] = {
                "y_ge_0": [n for n in boundary if nodes[n][1] >= -1e-6],
                "y_le_0": [n for n in boundary if nodes[n][1] <= 1e-6],
            }
    sets["diagonal_centers"] = []


def _triangulate_polygon(nodes, polygon):
    """Ear clipping ranked in absolute XY coordinates preserves reflections."""
    polygon = list(polygon)
    triangles, added = [], set()
    def cross(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    while len(polygon) > 3:
        ears = []
        for i, middle in enumerate(polygon):
            a, c = polygon[i-1], polygon[(i+1) % len(polygon)]
            pa, pb, pc = nodes[a], nodes[middle], nodes[c]
            if cross(pa, pb, pc) <= 1e-10:
                continue
            if any(all(v >= -1e-10 for v in (cross(pa, pb, nodes[n]), cross(pb, pc, nodes[n]), cross(pc, pa, nodes[n])))
                   for n in polygon if n not in (a, middle, c)):
                continue
            ends = tuple(sorted((tuple(round(abs(v), 6) for v in pa[:2]), tuple(round(abs(v), 6) for v in pc[:2]))))
            rank = (round((pa[0]-pc[0])**2 + (pa[1]-pc[1])**2, 8), ends)
            ears.append((rank, i, (a, middle, c)))
        if not ears:
            raise ValueError("Cannot triangulate a boundary polygon without crossing its edges.")
        _, index, triangle = min(ears)
        triangles.append(triangle)
        added.add(_key(triangle[0], triangle[2]))
        polygon.pop(index)
    if len(polygon) == 3:
        triangles.append(tuple(polygon))
    return triangles, added


def define_triangulated_mesh(G):
    from mesh import _bounded_plan_faces, _split_members_at_nodes
    nodes = G["nodes"]
    original = set(nodes)
    lookup = {tuple(round(v, 6) for v in p[:2]): n for n, p in nodes.items()}
    xs, ys = _levels(G)
    def add_node(p):
        key = tuple(0.0 if abs(v) < 5e-7 else round(float(v), 6) for v in p)
        if key in lookup:
            return lookup[key]
        nid = max(nodes, default=0) + 1
        z = float(G["z_fun"](*p))
        if int(G["meta"]["geom"]) == 2 and on_boundary(G, p):
            z = 0.0
        nodes[nid] = (*key, round(z, 6))
        lookup[key] = nid
        return nid
    def segment(p, q):
        clipped = clip_segment_to_domain(G, p, q)
        if clipped is None:
            return None
        a, b = (add_node(p) for p in clipped)
        return _key(a, b) if a != b else None
    # Seed vertices inside the domain must be materialized before line splitting.
    for x in xs:
        for y in ys:
            if inside_domain(G, (x, y)):
                add_node((x, y))
    grid_edges, diagonals = set(), set()
    for x in xs:
        edge = segment((x, ys[0]), (x, ys[-1]))
        if edge:
            grid_edges.add(edge)
    for y in ys:
        edge = segment((xs[0], y), (xs[-1], y))
        if edge:
            grid_edges.add(edge)
    for x0, x1 in zip(xs, xs[1:]):
        for y0, y1 in zip(ys, ys[1:]):
            if (x0+x1)*(y0+y1) >= 0:
                edge = segment((x0, y0), (x1, y1))
            else:
                edge = segment((x1, y0), (x0, y1))
            if edge:
                diagonals.add(edge)
    _refresh_node_sets(G)
    boundary_ids = sorted(G["node_sets"]["boundary"], key=lambda n: math.atan2(nodes[n][1], nodes[n][0]))
    boundary = {_key(a, b) for a, b in zip(boundary_ids, boundary_ids[1:] + boundary_ids[:1])}
    grid_edges = set(_split_members_at_nodes(nodes, grid_edges)) | boundary
    diagonals = set(_split_members_at_nodes(nodes, diagonals)) - grid_edges
    members = grid_edges | diagonals
    polygons = _bounded_plan_faces(nodes, members)
    triangles = []
    for polygon in polygons:
        # Pressure integration may triangulate a clipped polygon, but these
        # auxiliary edges must never become beams or redirect a seed diagonal.
        pieces, _ = _triangulate_polygon(nodes, polygon)
        triangles.extend(pieces)
    faces = [(i, *face) for i, face in enumerate(triangles, 1)]
    G["node_sets"]["triangulation_nodes"] = sorted(set(nodes) - original)
    M = {
        "faces": faces, "faces_tri": list(faces), "boundary_edges": sorted(boundary),
        "orthogonal_members": sorted(grid_edges), "diagonal_candidates": sorted(diagonals),
        "structural_cells": [(i, *face) for i, face in enumerate(polygons, 1)],
        "lines": {"x": {}, "y": {}},
        "meta": {"geom": int(G["meta"]["geom"]), "grid": 2, "face_type": "tri3",
                 "member_type": "single-diagonal-quarter-mirrored", "n_faces": len(faces),
                 "n_faces_tri": len(faces), "n_boundary_edges": len(boundary),
                 "n_structural_cells": len(polygons), "load_faces_are_auxiliary": True},
    }
    return rebuild_triangulated_mesh(G, M)


def rebuild_triangulated_mesh(G, M, active_diagonals=None):
    """Apply binary flags to diagonals while keeping split boundary beams."""
    out = copy.deepcopy(M)
    candidates = set(map(tuple, M["diagonal_candidates"]))
    active = candidates if active_diagonals is None else {_key(*pair) for pair in active_diagonals}
    if not active.issubset(candidates):
        raise ValueError("Unknown diagonal candidate.")
    # Fixed CCW load triangles must stay valid after geometry mutations.
    for _, a, b, c in M["faces"]:
        pa, pb, pc = (G["nodes"][n] for n in (a, b, c))
        signed = (pb[0]-pa[0])*(pc[1]-pa[1]) - (pb[1]-pa[1])*(pc[0]-pa[0])
        if signed <= 1e-10:
            raise ValueError("A geometry move inverted or collapsed a mesh triangle.")
    out["members"] = sorted(set(map(tuple, M["orthogonal_members"])) | active)
    out["member_groups"] = {"diagonal": sorted(active)}
    out["active_logical_diagonals"] = sorted(active)
    out["meta"].update(n_members=len(out["members"]), n_diagonal_candidates=len(candidates),
                       n_active_diagonals=len(active), n_diagonal_centers=0)
    return out
