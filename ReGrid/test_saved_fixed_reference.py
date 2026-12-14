import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fixed_reference_loader import load_saved_fixed_reference, reference_source
from geometry import define_geometry
from mesh import define_mesh
from reuse_genetic_evaluator import ReuseGeneticEvaluationContext
from reuse_genetic_opt import resolve_population_size
from saved_pareto_runtime import _compute_fixed_reference
from unitled_helpers import parse_batch_args


class SavedFixedReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "archive"
        self.folder = self.source / "pareto_nonlinear_runs/run_001_fixed_base_pareto_001_candidate_fixed_base"
        self.folder.mkdir(parents=True)
        self.G = define_geometry(1,12.,12.,1.5,3,3,1)
        self.M = define_mesh(self.G,1)
        self.ctx = ReuseGeneticEvaluationContext(
            base_G=self.G,base_M=self.M,move_spec=dict(n_var=2,movable_groups=[{}],
            x_move_range=(-.5,.5),y_move_range=(-.5,.5)),grid=2,material=dict(fyk=355000.),
            catalog={},units_in="cm",units_out="m",c1=(),c2=(),c3=(),c4=(),c5=(),q_load=(),
            ndm=3,ndf=6,init_model=None,define_nodes=None,apply_costr=None,el_ele=None,
            apply_loads=None,run_static=None,output_dir=str(self.root/"new/genetic_search"))
        (self.folder/"nodes.txt").write_text("\n".join(
            f"{tag} {x} {y} {z}" for tag,(x,y,z) in self.G["nodes"].items()),encoding="utf-8")
        (self.folder/"members.txt").write_text("\n".join(
            f"{i} {a} {b}" for i,(a,b) in enumerate(self.M["members"],1)),encoding="utf-8")
        fields=["member_i","member_j","source","section_units","section_name","section_family",
                "fabrication","section_class","A","Iy","Iz","It","Wel_y","Wel_z"]
        with (self.folder/"sections_new_used.csv").open("w",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,delimiter=";");writer.writeheader()
            for a,b in self.M["members"]:
                writer.writerow(dict(member_i=a,member_j=b,source="new",section_units="m",section_name="CHS",
                    section_family="CHS",fabrication="hot_rolled",section_class=1,A=.002,
                    Iy=1e-6,Iz=1e-6,It=2e-6,Wel_y=2e-5,Wel_z=2e-5))
        weight=sum(math.dist(self.G["nodes"][a],self.G["nodes"][b])*.002*78.5 for a,b in self.M["members"])
        self.reference=dict(reference_mode="fixed_base",label="fixed_base_new",mass=weight,
            mass_tonnes=weight/9.80665,ec=weight/9.80665*2.5,cost=weight/9.80665*1250,
            summary=dict(analysis_ok=True,dcr_max=.64,merchant_rankine=1.02,lambda_ref=2.93,max_abs_uz=.116))
        self.summary_path=self.source/"genetic_fixed_reference_summary.json"
        self.summary_path.write_text(json.dumps(self.reference),encoding="utf-8")

    def namespace(self):
        return dict(genetic_fixed_reference_source=str(self.source),mecc_opt=2,section_num=5,
            opt_max_iter=100,opt_dcr_limit=.8,opt_dlim=.15,check_disp=True,opt_check_buckling=True,
            opt_buckling_lambda_min=1.,opt_buckling_mode=1,opt_check_merchant_rankine=True,
            opt_merchant_rankine_min=1.,opt_merchant_rankine_mode=1,opt_buckling_retries=100,
            opt_buckling_group_limit=None)

    def test_runtime_restores_reference_without_optimization_or_source_changes(self):
        before={p.relative_to(self.source):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.source.rglob("*") if p.is_file()}
        with patch("saved_pareto_runtime.compute_fixed_reference_design",side_effect=AssertionError("must not run")):
            reference=_compute_fixed_reference(self.namespace(),self.ctx)
        for key in ("mass","mass_tonnes","ec","cost","summary"):
            self.assertEqual(reference[key],self.reference[key])
        self.assertEqual(set(reference["M"]["members"]),set(self.M["members"]))
        self.assertEqual(set(reference["opt_result"]["section_by_member"]),set(self.M["members"]))
        self.assertTrue(reference["loaded_from_saved"])
        self.assertEqual(before,{p.relative_to(self.source):hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in self.source.rglob("*") if p.is_file()})

    def test_wrong_geometry_is_rejected(self):
        self.ctx.base_G=define_geometry(1,14.,12.,1.5,3,3,1)
        with self.assertRaisesRegex(ValueError,"geometry differs"):
            load_saved_fixed_reference(self.source,self.ctx)

    def test_wrong_archived_weight_is_rejected(self):
        self.reference["mass"]*=2
        self.summary_path.write_text(json.dumps(self.reference),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"weights"):
            load_saved_fixed_reference(self.source,self.ctx)

    def test_missing_source_never_falls_back_to_optimization(self):
        namespace=self.namespace();namespace["genetic_fixed_reference_source"]=str(self.root/"missing")
        with patch("saved_pareto_runtime.compute_fixed_reference_design") as solve:
            with self.assertRaises(FileNotFoundError):
                _compute_fixed_reference(namespace,self.ctx)
        solve.assert_not_called()

    def test_saved_source_is_preserved_when_reopening_a_run(self):
        output=self.root/"new";output.mkdir()
        (output/"genetic_fixed_reference_summary.json").write_text(json.dumps(
            dict(loaded_from_saved=True,source_directory=str(self.source))),encoding="utf-8")
        namespace=dict(genetic_fixed_reference_source="a_different_default")
        self.assertEqual(reference_source(namespace,output/"genetic_search"),str(self.source))
        namespace["_cli_args"]=SimpleNamespace(fixed_reference_dir="explicit")
        self.assertEqual(reference_source(namespace,output),"explicit")

    def test_population_tracks_active_variables_and_allows_override(self):
        self.assertEqual(resolve_population_size(self.ctx,None),20)
        self.ctx.diagonal_mask_enabled=True
        self.ctx.diagonal_mask_groups=({"label":"diagonal_1"},{"label":"diagonal_2"})
        self.assertEqual(resolve_population_size(self.ctx,None),40)
        self.assertEqual(resolve_population_size(self.ctx,50),50)

    def test_reference_cli_option_does_not_enable_batch_mode_or_change_output(self):
        args=parse_batch_args(["--fixed-reference-dir",str(self.source)])
        self.assertEqual(args.fixed_reference_dir,str(self.source))
        self.assertIsNone(args.batch_config)
        self.assertIsNone(args.output_dir)


if __name__=="__main__":
    unittest.main()
