import copy
import math
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from geometry import define_geometry
from mesh import define_mesh, _bounded_plan_faces, _split_members_at_nodes
from genetic_grid_helpers import (
    build_diagonal_mask_spec, apply_diagonal_mask, build_quarter_mirror_move_spec,
    apply_quarter_mirror_moves,
)
from triangulated_grid import clip_segment_to_domain, rebuild_triangulated_mesh, _levels
from OS_Loads import tributary_areas_xy_from_faces
from OS_constraints import apply_costr
from export_dxf import export_dxf
from reuse_genetic_evaluator import build_decision_bounds, evaluate_candidate_design
import test_genetic_diagonals


def area(nodes, polygon):
    return abs(sum(nodes[a][0]*nodes[b][1]-nodes[b][0]*nodes[a][1]
                   for a, b in zip(polygon, polygon[1:] + polygon[:1]))) / 2


class TriangulatedGridTests(unittest.TestCase):
    def geometry(self, geom, nx=11, ny=11):
        return define_geometry(geom, 30.0, 30.0, 3.75, nx, ny, 2)

    def assert_reflected(self, G, M):
        coords = {tuple(round(v, 6) for v in p): n for n, p in G["nodes"].items()}
        members = set(M["members"])
        for a, b in members:
            for sx, sy in ((-1, 1), (1, -1), (-1, -1)):
                mirrored = []
                for nid in (a, b):
                    x, y, z = G["nodes"][nid]
                    mirrored.append(coords[(round(sx*x, 6), round(sy*y, 6), round(z, 6))])
                self.assertIn(tuple(sorted(mirrored)), members)

    def test_structural_cells_cover_domain_and_preserve_quarter_symmetry(self):
        for geom in (1, 2, 3):
            for nx, ny in ((5, 5), (9, 9), (11, 11), (10, 10), (11, 9)):
                with self.subTest(geom=geom, nx=nx, ny=ny):
                    G = self.geometry(geom, nx, ny)
                    M = define_mesh(G, 2)
                    polygons = _bounded_plan_faces(G["nodes"], M["members"])
                    self.assertTrue(all(len(face) >= 3 for face in polygons))
                    self.assertEqual(len(polygons), len(M["structural_cells"]))
                    self.assertAlmostEqual(sum(area(G["nodes"], face) for face in polygons),
                                     sum(area(G["nodes"], list(face[1:])) for face in M["faces"]))
                    self.assertEqual(len(G["nodes"]) - len(M["members"]) + len(polygons), 1)
                    self.assertEqual(set(G["nodes"]), {n for pair in M["members"] for n in pair})
                    self.assert_reflected(G, M)

    def test_all_structural_diagonals_follow_original_seed_direction(self):
        for geom in (1, 2, 3):
            G = self.geometry(geom)
            xs, ys = _levels(G)
            source_seeds = []
            for x0, x1 in zip(xs, xs[1:]):
                for y0, y1 in zip(ys, ys[1:]):
                    p, q = ((x0, y0), (x1, y1)) if (x0+x1)*(y0+y1) >= 0 else ((x1, y0), (x0, y1))
                    clipped = clip_segment_to_domain(G, p, q)
                    if clipped:
                        source_seeds.append((p, q, clipped))
            M = define_mesh(G, 2)
            expected = set()
            by_xy = {tuple(round(v, 6) for v in p[:2]): n for n, p in G["nodes"].items()}
            for p, q, clipped in source_seeds:
                a, b = [by_xy[tuple(0.0 if abs(v) < 5e-7 else round(v, 6) for v in point)] for point in clipped]
                if a != b:
                    expected.add(tuple(sorted((a, b))))
            expected = set(_split_members_at_nodes(G["nodes"], expected)) - set(M["orthogonal_members"])
            self.assertEqual(set(M["diagonal_candidates"]), expected)
            for a, b in M["diagonal_candidates"]:
                pa, pb = G["nodes"][a], G["nodes"][b]
                def follows_seed(seed):
                    p, q, _ = seed
                    dx, dy = q[0]-p[0], q[1]-p[1]
                    tolerance = math.hypot(dx, dy) * 2e-6
                    return all(abs((point[0]-p[0])*dy-(point[1]-p[1])*dx) < tolerance for point in (pa, pb))
                self.assertTrue(any(follows_seed(seed) for seed in source_seeds))

    def test_distinct_grid_and_diagonal_boundary_intersections_are_not_merged(self):
        G = self.geometry(2)
        xs, ys = _levels(G)
        M = define_mesh(G, 2)
        base_boundary = set(G["node_sets"]["boundary"]) - set(G["node_sets"]["triangulation_nodes"])
        new_boundary = set(G["node_sets"]["boundary"]) - base_boundary
        self.assertTrue(new_boundary)
        for nid in new_boundary:
            x, y, _ = G["nodes"][nid]
            self.assertTrue(all(abs(x-level) > 1e-5 for level in xs))
            self.assertTrue(all(abs(y-level) > 1e-5 for level in ys))
            self.assertFalse(any(nid in pair for pair in M["orthogonal_members"] if pair not in M["boundary_edges"]))
            self.assertTrue(any(nid in pair for pair in M["diagonal_candidates"]))
        # The source geometry is retained exactly; new hits never attract a grid end.
        source = self.geometry(2)
        for nid, coords in source["nodes"].items():
            self.assertEqual(G["nodes"][nid], coords)

    def test_dxf_does_not_display_auxiliary_load_edges_as_structural_edges(self):
        G = self.geometry(2)
        M = define_mesh(G, 2)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "mesh.dxf"
            export_dxf(G, M, path=str(target), print_summary=False)
            self.assertNotIn("3DFACE", target.read_text(encoding="utf-8"))
            export_dxf(G, M, path=str(target), print_summary=False, export_load_faces=True)
            self.assertIn("3DFACE", target.read_text(encoding="utf-8"))

    def test_new_diagonal_endpoints_lie_on_analytical_boundary_and_split_ring(self):
        for geom in (2, 3):
            G = self.geometry(geom)
            original_nodes = set(G["nodes"])
            M = define_mesh(G, 2)
            new_boundary = set(G["node_sets"]["boundary"]) - original_nodes
            self.assertTrue(new_boundary)
            boundary_edges = set(M["boundary_edges"])
            for nid in new_boundary:
                x, y, z = G["nodes"][nid]
                if geom == 2:
                    self.assertAlmostEqual(math.hypot(x, y), 15.0, places=5)
                    self.assertEqual(z, 0.0)
                else:
                    self.assertAlmostEqual(abs(x)+abs(y), 15.0, places=5)
                    self.assertAlmostEqual(z, G["z_fun"](x, y), places=5)
                self.assertEqual(sum(nid in pair for pair in boundary_edges), 2)
                self.assertTrue(any(nid in pair for pair in M["diagonal_candidates"]))
            self.assertEqual(set(M["members"]), set(_split_members_at_nodes(G["nodes"], M["members"])))

    def test_analytical_segment_clipping_for_circle_and_diamond(self):
        circle = self.geometry(2)
        p, q = clip_segment_to_domain(circle, (-20, -20), (20, 20))
        for x, y in (p, q):
            self.assertAlmostEqual(math.hypot(x, y), 15.0, places=9)
            self.assertAlmostEqual(x, y)
        diamond = self.geometry(3)
        p, q = clip_segment_to_domain(diamond, (-20, -20), (20, 20))
        self.assertEqual(p, (-7.5, -7.5))
        self.assertEqual(q, (7.5, 7.5))
        self.assertIsNone(clip_segment_to_domain(circle, (20, 20), (30, 30)))

    def test_barrel_has_one_diagonal_per_cell_and_no_centre_nodes(self):
        G = self.geometry(1)
        original = set(G["nodes"])
        M = define_mesh(G, 2)
        self.assertEqual(set(G["nodes"]), original)
        self.assertEqual(len(M["diagonal_candidates"]), 100)
        self.assertEqual(M["meta"]["n_diagonal_centers"], 0)
        for a, b in M["diagonal_candidates"]:
            xa, ya, _ = G["nodes"][a]
            xb, yb, _ = G["nodes"][b]
            self.assertGreaterEqual(((xa+xb)*(ya+yb))*((xb-xa)*(yb-ya)), 0)

    def test_ga_groups_are_four_reflections_and_all_other_members_stay(self):
        for geom in (1, 2, 3):
            G = self.geometry(geom)
            M = define_mesh(G, 2)
            spec = build_diagonal_mask_spec(G, M)
            self.assertTrue(all(len(group["members"]) == 4 for group in spec["groups"]))
            for flags in ([0]*spec["n_var"], [1]*spec["n_var"], [i % 2 for i in range(spec["n_var"])]):
                mesh = apply_diagonal_mask(M, spec["groups"], flags, G=G)
                self.assertTrue(set(M["orthogonal_members"]).issubset(mesh["members"]))
                self.assertTrue(set(M["boundary_edges"]).issubset(mesh["members"]))
                self.assert_reflected(G, mesh)
                self.assertEqual(set(G["nodes"]), {n for pair in mesh["members"] for n in pair})

    def test_independent_mode_can_switch_one_diagonal_without_its_reflections(self):
        G = self.geometry(2)
        M = define_mesh(G, 2)
        independent = build_diagonal_mask_spec(G, M, mode="member")
        symmetric = build_diagonal_mask_spec(G, M, mode="symmetric")
        self.assertEqual(independent["n_var"], 4*symmetric["n_var"])
        self.assertTrue(all(len(group["members"]) == 1 for group in independent["groups"]))
        flags = [1] + [0]*(independent["n_var"]-1)
        result = apply_diagonal_mask(M, independent["groups"], flags, G=G)
        self.assertEqual(result["member_groups"]["diagonal"], list(independent["groups"][0]["members"]))
        self.assertTrue(set(M["orthogonal_members"]).issubset(result["members"]))

    def test_load_area_covers_full_perimeter_and_is_independent_of_ga_flags(self):
        for geom in (1, 2, 3):
            G = self.geometry(geom)
            M = define_mesh(G, 2)
            ring = sorted(G["node_sets"]["boundary"], key=lambda n: math.atan2(G["nodes"][n][1], G["nodes"][n][0]))
            expected = area(G["nodes"], ring)
            if geom == 1:
                self.assertAlmostEqual(expected, 900)
            elif geom == 3:
                self.assertAlmostEqual(expected, 450, places=5)
            else:
                self.assertGreater(expected / (math.pi * 15**2), 0.99)
            spec = build_diagonal_mask_spec(G, M)
            for flag in (0, 1):
                mesh = apply_diagonal_mask(M, spec["groups"], [flag]*spec["n_var"], G=G)
                self.assertAlmostEqual(sum(tributary_areas_xy_from_faces(G, mesh).values()), expected)

    def test_new_boundary_nodes_inherit_constraints(self):
        for geom in (2, 3):
            G = self.geometry(geom)
            define_mesh(G, 2)
            fixed = set()
            with patch("OS_constraints.ops.fix", side_effect=lambda n, *args: fixed.add(n)):
                apply_costr(G, 6, *((1, 1, 1, 0, 0, 0),)*5)
            self.assertTrue(set(G["node_sets"]["boundary"]).issubset(fixed))

    def test_regeneration_and_grid_one_preservation(self):
        for geom in (1, 2, 3):
            G = self.geometry(geom)
            source_nodes = copy.deepcopy(G["nodes"])
            baseline = define_mesh(copy.deepcopy(G), 1)
            first = define_mesh(G, 2)
            nodes = copy.deepcopy(G["nodes"])
            self.assertEqual(first, define_mesh(G, 2))
            self.assertEqual(nodes, G["nodes"])
            self.assertEqual(baseline, define_mesh(G, 1))
            self.assertEqual(source_nodes, G["nodes"])

    def test_geometry_moves_and_evaluator_use_new_mesh(self):
        G = self.geometry(2)
        move = build_quarter_mirror_move_spec(G, x_move_range=(-0.1, 0.1), y_move_range=(-0.1, 0.1))
        M = define_mesh(G, 2)
        self.assertEqual(move["n_var"], build_quarter_mirror_move_spec(G, x_move_range=(-0.1, 0.1), y_move_range=(-0.1, 0.1))["n_var"])
        moved = apply_quarter_mirror_moves(G, move, [0.01]*move["n_var"])
        rebuild_triangulated_mesh(moved, M)
        fixture = test_genetic_diagonals.DiagonalControlTests()
        fixture.setUp()
        ctx = fixture.context(enabled=False)
        ctx.base_G, ctx.base_M, ctx.move_spec = G, M, move
        spec = build_diagonal_mask_spec(G, M)
        ctx.diagonal_mask_enabled = True
        ctx.diagonal_mask_groups = tuple(spec["groups"])
        xl, _ = build_decision_bounds(ctx)
        with patch("reuse_genetic_evaluator._run_mechanical_optimization", return_value={}) as solve:
            evaluate_candidate_design(ctx, [0.0]*len(xl))
        self.assertEqual(solve.call_args.args[2]["members"], M["orthogonal_members"])


if __name__ == "__main__":
    unittest.main()
