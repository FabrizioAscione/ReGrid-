import copy
import unittest
from unittest.mock import patch

from genetic_grid_helpers import (
    apply_diagonal_mask, build_diagonal_mask_spec,
    build_quarter_mirror_diagonal_spec, build_quarter_mirror_move_spec, build_reuse_member_mask_spec,
)
from geometry import define_geometry
from mesh import define_mesh
from reuse_genetic_evaluator import (
    ReuseGeneticEvaluationContext, build_decision_bounds,
    canonicalize_decision_vector, decision_variable_labels,
    evaluate_candidate_design, split_decision_vector,
)


class DiagonalControlTests(unittest.TestCase):
    def setUp(self):
        self.G = define_geometry(1, 12.0, 12.0, 2.0, 5, 5, 1)
        self.M = define_mesh(self.G, 1)
        self.grid_members = set(self.M["members"])
        diagonals = set()
        for _, a, b, c, d in self.M["faces"]:
            diagonals.update((tuple(sorted((a, c))), tuple(sorted((b, d)))))
        self.M["members"] = sorted(self.grid_members | diagonals)
        self.M["member_groups"] = {"diagonal": sorted(diagonals)}
        self.M["meta"]["grid"] = 2
        self.spec = build_diagonal_mask_spec(self.G, self.M)

    def context(self, *, enabled=True, reuse=False):
        ctx = ReuseGeneticEvaluationContext(
            base_G=self.G,
            move_spec=build_quarter_mirror_move_spec(
                self.G, x_move_range=(-0.1, 0.1), y_move_range=(-0.1, 0.1)
            ),
            grid=2, material={"fyk": 355000.0}, catalog={}, units_in="cm", units_out="m",
            c1=(), c2=(), c3=(), c4=(), c5=(), q_load=(), ndm=3, ndf=6,
            init_model=None, define_nodes=None, apply_costr=None, el_ele=None,
            apply_loads=None, run_static=None, base_M=self.M,
            reuse_base_mesh_topology=True, diagonal_mask_enabled=enabled,
            diagonal_mask_groups=tuple(self.spec["groups"]) if enabled else (),
            reuse_member_mask_enabled=reuse,
            reuse_member_mask_groups=tuple(build_reuse_member_mask_spec(
                self.G, self.spec["mesh"], mode="member"
            )["groups"]) if reuse else (),
        )
        return ctx

    def test_only_diagonals_change_and_faces_are_preserved(self):
        original = copy.deepcopy(self.M)
        groups = self.spec["groups"]
        candidates = {m for group in groups for m in group["members"]}
        self.assertTrue(candidates.issubset(self.M["members"]))
        self.assertTrue(candidates.isdisjoint(self.grid_members))
        self.assertEqual(len(candidates), 2 * len(self.M["faces"]))
        for flags in ([0] * len(groups), [1] * len(groups), [i % 2 for i in range(len(groups))]):
            mesh = apply_diagonal_mask(self.M, groups, flags)
            self.assertTrue(self.grid_members.issubset(mesh["members"]))
            self.assertTrue(set(mesh["members"]).issubset(self.M["members"]))
            self.assertEqual(mesh["faces"], self.M["faces"])
            self.assertEqual(mesh["boundary_edges"], self.M["boundary_edges"])
            expected = {m for group, flag in zip(groups, flags) if flag for m in group["members"]}
            self.assertEqual(set(mesh["members"]) - self.grid_members, expected)
        self.assertEqual(self.M, original)

    def test_modes_and_symmetric_groups(self):
        member = build_reuse_member_mask_spec(self.G, {"members": self.M["member_groups"]["diagonal"]}, mode="member")
        independent = build_diagonal_mask_spec(self.G, self.M, mode="member")
        self.assertEqual(independent["n_var"], member["n_var"])
        with self.assertRaisesRegex(ValueError, "mode must"):
            build_diagonal_mask_spec(self.G, self.M, mode="global")
        self.assertEqual(member["n_var"], 2 * len(self.M["faces"]))
        self.assertLess(self.spec["n_var"], member["n_var"])
        nodes = self.G["nodes"]
        for group in self.spec["groups"]:
            edges = set(group["members"])
            for a, b in edges:
                for sx, sy in ((-1, 1), (1, -1), (-1, -1)):
                    reflected = []
                    for nid in (a, b):
                        x, y, z = nodes[nid]
                        reflected.append(next(k for k, p in nodes.items() if
                            all(abs(u-v) < 1e-6 for u, v in zip(p, (sx*x, sy*y, z)))))
                    self.assertIn(tuple(sorted(reflected)), edges)

    def test_existing_classified_diagonals_and_protected_members(self):
        M = {"members": [(1, 2), (1, 3), (2, 3)], "boundary_edges": [(1, 2)], "meta": {"grid": 2},
             "member_groups": {"radial": [(2, 3)], "diagonal": [(1, 2), (1, 3), (2, 3)]}}
        G = {"nodes": {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0)}}
        spec = build_diagonal_mask_spec(G, M)
        self.assertEqual(spec["groups"][0]["members"], ((1, 3),))
        mesh = apply_diagonal_mask(M, spec["groups"], [0])
        self.assertEqual(set(mesh["members"]), {(1, 2), (2, 3)})

    def test_diagonal_bits_do_not_change_reuse_bits(self):
        ctx = self.context(reuse=True)
        xl, xu = build_decision_bounds(ctx)
        self.assertEqual(len(xl), len(decision_variable_labels(ctx)))
        raw = [0.0] * ctx.move_spec["n_var"]
        n_reuse = len(ctx.reuse_member_mask_groups)
        raw += [0.8] * n_reuse + [0.49, 0.5] * (len(ctx.diagonal_mask_groups) // 2)
        if len(raw) < len(xl):
            raw.append(0.8)
        canonical = canonicalize_decision_vector(ctx, raw)
        _, _, reuse_flags = split_decision_vector(ctx, canonical)
        self.assertTrue(all(flag == 1 for flag in reuse_flags.values()))
        self.assertEqual(canonical[-len(ctx.diagonal_mask_groups):],
                         tuple(1.0 if v >= 0.5 else 0.0 for v in raw[-len(ctx.diagonal_mask_groups):]))

    def test_quadrangular_topology_preserves_legacy_gene_order_and_load_faces(self):
        ctx = self.context(enabled=False, reuse=True)
        ctx.grid = 1
        ctx.base_M = define_mesh(self.G, 1)
        ctx.diagonal_topology_spec = build_quarter_mirror_diagonal_spec(self.G, ctx.base_M)
        ctx.diagonal_topology_threshold = 0.7
        groups = ctx.diagonal_topology_spec["groups"]
        n_geom = ctx.move_spec["n_var"]
        n_reuse = len(ctx.reuse_member_mask_groups)
        raw = [0.0] * n_geom + [0.7] + [0.6] * (len(groups) - 1) + [1.0] * n_reuse
        canonical = canonicalize_decision_vector(ctx, raw)
        self.assertEqual(len(build_decision_bounds(ctx)[0]), len(raw))
        self.assertEqual(decision_variable_labels(ctx)[n_geom:n_geom + len(groups)],
                         [group["label"] for group in groups])
        self.assertEqual(canonical[n_geom:n_geom + len(groups)], (1.0,) + (0.0,) * (len(groups) - 1))
        self.assertTrue(all(split_decision_vector(ctx, canonical)[2].values()))

        with patch("reuse_genetic_evaluator._run_mechanical_optimization", return_value={}) as solve:
            evaluate_candidate_design(ctx, canonical)
        mesh = solve.call_args.args[2]
        self.assertEqual(mesh["faces"], ctx.base_M["faces"])
        self.assertEqual(mesh["boundary_edges"], ctx.base_M["boundary_edges"])
        self.assertEqual(set(mesh["members"]) - self.grid_members, set(groups[0]["members"]))

    def test_evaluator_passes_selected_topology_to_mechanical_solver(self):
        ctx = self.context()
        xl, _ = build_decision_bounds(ctx)
        for flag in (0, 1):
            vector = [0.0] * ctx.move_spec["n_var"] + [flag] * len(ctx.diagonal_mask_groups)
            self.assertEqual(len(vector), len(xl))
            with patch("reuse_genetic_evaluator._run_mechanical_optimization", return_value={}) as solve:
                result = evaluate_candidate_design(ctx, vector)
            passed_mesh = solve.call_args.args[2]
            self.assertEqual(passed_mesh, result.moved_M)
            expected = set(self.M["members"]) if flag else self.grid_members
            self.assertEqual(set(passed_mesh["members"]), expected)

    def test_disabled_has_original_bounds_and_mesh(self):
        ctx = self.context(enabled=False)
        xl, _ = build_decision_bounds(ctx)
        self.assertEqual(len(xl), ctx.move_spec["n_var"])
        with patch("reuse_genetic_evaluator._run_mechanical_optimization", return_value={}) as solve:
            evaluate_candidate_design(ctx, [0.0] * len(xl))
        self.assertEqual(solve.call_args.args[2]["members"], self.M["members"])

    def test_inactive_diagonals_never_enter_reuse_matching(self):
        ctx = self.context(reuse=True)
        ctx.reuse_csv_path = "unused.csv"
        sections = {mk: {"name": "test"} for mk in self.grid_members}
        vector = ([0.0] * ctx.move_spec["n_var"]
                  + [1.0] * len(ctx.reuse_member_mask_groups)
                  + [0.0] * len(ctx.diagonal_mask_groups))
        with patch("reuse_genetic_evaluator._run_mechanical_optimization",
                   return_value={"section_by_member": sections}), patch(
                       "reuse_genetic_evaluator.match_reused_members",
                       side_effect=RuntimeError("stop after inspecting matching inputs")) as match:
            evaluate_candidate_design(ctx, vector)
        self.assertEqual(set(match.call_args.kwargs["eligible_members"]), self.grid_members)
        self.assertEqual(set(match.call_args.kwargs["M"]["members"]), self.grid_members)

    def test_plain_quad_grid_does_not_gain_diagonals(self):
        mesh = define_mesh(self.G, 1)
        original = copy.deepcopy(mesh)
        with self.assertRaisesRegex(ValueError, "requires grid=2"):
            build_diagonal_mask_spec(self.G, mesh)
        self.assertEqual(mesh, original)

    def test_only_the_existing_cell_diagonal_is_offered(self):
        mesh = define_mesh(self.G, 1)
        _, a, b, c, d = mesh["faces"][0]
        diagonal = tuple(sorted((a, c)))
        mesh["members"].append(diagonal)
        mesh["meta"]["grid"] = 2
        spec = build_diagonal_mask_spec(self.G, mesh)
        self.assertEqual(spec["n_var"], 1)
        self.assertEqual(spec["groups"][0]["members"], (diagonal,))


if __name__ == "__main__":
    unittest.main()
