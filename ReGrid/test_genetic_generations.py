"""Exercise the real pymoo generation loop with a cheap deterministic evaluator."""
import copy
import unittest
from unittest.mock import patch

from reuse_genetic_evaluator import CandidateEvaluation, ReuseGeneticEvaluationContext, ReuseGeneticObjectives
from reuse_genetic_opt import (
    ReuseGeneticAlgorithmSettings, build_resume_settings, run_reuse_genetic_optimization, _HAS_PYMOO,
)


def evaluation(ctx, vector):
    x,y = map(float,vector)
    return CandidateEvaluation(
        x=tuple(vector),feasible=True,
        objectives=dict(mass=1+x*x+y*y,cost=1+(x-1)**2+(y-1)**2),
        constraints=dict(g_dcr=-.2,g_disp=-.2,g_buckling=-.2,g_merchant_rankine=0.,g_analysis=0.),
        moved_G=None,moved_M=None,opt_result=None,reuse_result=None,final_state=None,
        section_by_member=None,lambda_ref=2.)


@unittest.skipUnless(_HAS_PYMOO,"pymoo is unavailable")
class GenerationCountTests(unittest.TestCase):
    def setUp(self):
        # Keep the real generation loop, but isolate this test from process pools.
        workers = patch("reuse_genetic_opt._resolved_worker_count",return_value=1)
        workers.start()
        self.addCleanup(workers.stop)

    def context(self, objectives=("mass","cost")):
        return ReuseGeneticEvaluationContext(
            base_G={},move_spec=dict(n_var=2,movable_groups=[{}],x_move_range=(-1.,1.),y_move_range=(-1.,1.)),
            grid=1,material={},catalog={},units_in="cm",units_out="m",
            c1=(),c2=(),c3=(),c4=(),c5=(),q_load=(),ndm=3,ndf=6,
            init_model=None,define_nodes=None,apply_costr=None,el_ele=None,apply_loads=None,run_static=None,
            objectives=ReuseGeneticObjectives(names=objectives,multi_objective=len(objectives)>1))

    def settings(self, generations):
        return ReuseGeneticAlgorithmSettings(population_size=4,n_generations=generations,
            seed=42,engine="pymoo",verbose=0,n_workers=1,suppress_evaluation_output=False)

    def test_fresh_run_executes_exact_number_of_generations(self):
        for objectives in (("mass",),("mass","cost")):
            for requested in (1,3):
                with self.subTest(objectives=objectives,requested=requested):
                    with patch("reuse_genetic_opt.evaluate_candidate_design",side_effect=evaluation) as solve:
                        result = run_reuse_genetic_optimization(self.context(objectives),self.settings(requested))
                    self.assertEqual([r["generation"] for r in result.history],list(range(1,requested+1)))
                    self.assertEqual(result.n_evaluations,4*requested)
                    self.assertEqual(solve.call_count,4*requested)
                    self.assertEqual(max(e.meta["generation"] for e in result.all_evaluations),requested)

    def test_continue_adds_exactly_requested_new_generations(self):
        ctx = self.context()
        settings = self.settings(3)
        with patch("reuse_genetic_opt.evaluate_candidate_design",side_effect=evaluation):
            previous = run_reuse_genetic_optimization(ctx,settings)
        for extra in (1,2):
            with self.subTest(extra=extra):
                prior = copy.deepcopy(previous)
                resumed = build_resume_settings(prior,settings,extra)
                with patch("reuse_genetic_opt.evaluate_candidate_design",side_effect=evaluation) as solve:
                    result = run_reuse_genetic_optimization(ctx,resumed)
                self.assertEqual([entry["generation"] for entry in result.history], list(range(1, 4 + extra)))
                self.assertEqual(result.n_evaluations,4*extra)
                self.assertEqual(solve.call_count,4*extra)
                self.assertEqual(result.cache_hits,4)
                new = [e for e in result.all_evaluations if e.meta["candidate_id"]>=resumed.candidate_id_start]
                self.assertEqual({e.meta["generation"] for e in new},set(range(4,4+extra)))

    def test_lhs_runs_two_generations(self):
        settings = self.settings(2)
        settings.sampling = "lhs"
        with patch("reuse_genetic_opt.evaluate_candidate_design",side_effect=evaluation) as solve:
            result = run_reuse_genetic_optimization(self.context(),settings)
        self.assertEqual([r["generation"] for r in result.history],[1,2])
        self.assertEqual(result.n_evaluations,8)
        self.assertEqual(solve.call_count,8)


if __name__ == "__main__":
    unittest.main()
