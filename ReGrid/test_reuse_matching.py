import copy
import math
import tempfile
import unittest
from pathlib import Path

import openseespy.opensees as ops

from import_section import get_section_properties, load_section_catalog
from OS_EC3_structuralcheck import _compute_one_check
from OS_Lobatto import fb_L_ele
from OS_hinge_radau import fb_H_ele
from reuse_matching import (
    _build_single_l_props, _build_double_l_props, _build_four_l_props,
    _candidate_from_components, _candidate_is_admissible, _load_reuse_stock,
    _save_remaining_stock, match_reused_members, write_sections_used_catalog,
)
from fiber_section_shapes import build_fiber_patch_specs
from section_material import material_for_section
from reuse_genetic_evaluator import _constraint_vector


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.required = dict(A=1., Iy=2., Iz=3., It=4., Iw=5., Av=1.,
                             Av_y=2., Av_z=3., Wel_y=4., Wel_z=5.,
                             section_class=3, fyk=355000.)
        self.candidate = dict(length=3., section=dict(self.required), group_size=4, family="4L")

    def admissible(self, candidate=None, required=None):
        return _candidate_is_admissible(candidate or self.candidate, required or self.required, 2., None)

    def test_equal_section_passes_but_each_reduced_property_fails(self):
        self.assertTrue(self.admissible())
        for key in ("A", "Iy", "Iz", "It", "Iw", "Av", "Av_y", "Av_z", "Wel_y", "Wel_z"):
            with self.subTest(property=key):
                candidate = copy.deepcopy(self.candidate)
                candidate["section"][key] *= .99
                self.assertFalse(self.admissible(candidate))

    def test_missing_or_nonfinite_required_properties_are_rejected(self):
        for key in ("Iy", "It", "Wel_y"):
            for invalid in (None, float("nan"), float("inf")):
                with self.subTest(property=key, invalid=invalid):
                    candidate = copy.deepcopy(self.candidate)
                    candidate["section"][key] = invalid
                    self.assertFalse(self.admissible(candidate))

    def test_s275_requires_greater_area_and_moduli_than_s355(self):
        self.candidate["section"]["fyk"] = 275000.
        self.assertFalse(self.admissible())
        for key in ("A", "Av", "Av_y", "Av_z", "Wel_y", "Wel_z"):
            self.candidate["section"][key] *= 355 / 275
        self.assertTrue(self.admissible())

    def test_plastic_reference_is_compared_to_elastic_capacity_of_class3(self):
        self.required.update(section_class=1, Wpl_y=8., Wpl_z=10.)
        self.assertFalse(self.admissible())
        self.candidate["section"].update(Wel_y=8., Wel_z=10.)
        self.assertTrue(self.admissible())

    def test_short_stock_and_excessive_cut_are_rejected(self):
        self.candidate["length"] = 1.9
        self.assertFalse(self.admissible())
        self.candidate["length"] = 3.
        self.assertFalse(_candidate_is_admissible(self.candidate, self.required, 2., .5))

    def test_single_angle_checks_both_principal_inertias(self):
        self.candidate.update(group_size=1, family="L")
        self.candidate["section"].update(Iuu=10., Ivv=2.)
        self.assertFalse(self.admissible())
        self.candidate["section"]["Ivv"] = 3.
        self.assertTrue(self.admissible())


class GeometryAndMaterialTests(unittest.TestCase):
    def test_all_assembled_inertias_and_moduli_agree_with_fiber_geometry(self):
        for builder in (_build_single_l_props, _build_double_l_props, _build_four_l_props):
            sec = builder(.14, .09, .007, .011)
            patches = build_fiber_patch_specs(sec)
            rectangles = [(p["y1"], p["z1"], p["y2"], p["z2"]) for p in patches]
            areas = [(y2-y1)*(z2-z1) for y1, z1, y2, z2 in rectangles]
            area = sum(areas)
            cy = sum(a*(r[0]+r[2])/2 for a, r in zip(areas, rectangles))/area
            cz = sum(a*(r[1]+r[3])/2 for a, r in zip(areas, rectangles))/area
            iy = sum((y2-y1)*(z2-z1)**3/12+a*((z1+z2)/2-cz)**2
                     for a, (y1,z1,y2,z2) in zip(areas, rectangles))
            iz = sum((z2-z1)*(y2-y1)**3/12+a*((y1+y2)/2-cy)**2
                     for a, (y1,z1,y2,z2) in zip(areas, rectangles))
            expected = dict(A=area, Iy=iy, Iz=iz,
                            Wel_y=iy/max(max(abs(r[1]-cz),abs(r[3]-cz)) for r in rectangles),
                            Wel_z=iz/max(max(abs(r[0]-cy),abs(r[2]-cy)) for r in rectangles))
            for key, value in expected.items():
                with self.subTest(family=sec["section_family"], property=key):
                    self.assertAlmostEqual(sec[key]/value, 1., places=10)

    def test_stock_and_assemblies_use_s275_in_each_length_unit(self):
        for units, expected in (("m",275000.),("cm",27.5),("mm",.275)):
            stock, _ = _load_reuse_stock("Database_reuse_2.csv", section_units_in="cm",
                                         units_out=units, length_units_in="m")
            self.assertTrue(all(math.isclose(s["section"]["fyk"], expected) for s in stock))
            for size in (1,2,4):
                section = _candidate_from_components(stock[:size],size)["section"]
                self.assertAlmostEqual(section["fyk"],expected)
                self.assertEqual(section["grade"],275.)

    def test_catalog_and_remaining_stock_roundtrip_preserves_material_and_axes(self):
        section = _build_four_l_props(.14,.09,.007,.011)
        section.update(name="assembled",grade=275.,fyk=275000.)
        section.update(iy=math.sqrt(section["Iy"]/section["A"]),
                       iz=math.sqrt(section["Iz"]/section["A"]))
        with tempfile.TemporaryDirectory() as directory:
            catalog_path = str(Path(directory)/"sections.csv")
            write_sections_used_catalog({(1,2):section},csv_path=catalog_path,gamma_steel=78.5)
            catalog = load_section_catalog(catalog_path)
            for units, scale in (("m",1.),("cm",100.),("mm",1000.)):
                restored = get_section_properties(catalog,"assembled",units_in="cm",units_out=units)
                for key,power in (("A",2),("Iy",4),("Iz",4),("Iw",6),("Wel_y",3),("Wpl_y",3),("Wpl_z",3),("iy",1)):
                    self.assertAlmostEqual(restored[key]/(section[key]*scale**power),1.,places=9)
                self.assertAlmostEqual(restored["fyk"]*scale**2,275000.)
            stock_path = str(Path(directory)/"remaining.csv")
            _save_remaining_stock([dict(id="stock",length=3.,section=section)],stock_path)
            stock,_ = _load_reuse_stock(stock_path,section_units_in="m",units_out="m",length_units_in="m")
            for key in ("Iy","Iz","Iw","iy","iz","fyk"):
                self.assertAlmostEqual(stock[0]["section"][key]/section[key],1.)

    def test_matching_keeps_s355_on_new_members_and_assigns_s275_to_reuse(self):
        stock,_ = _load_reuse_stock("Database_reuse_2.csv",section_units_in="cm",units_out="m",length_units_in="m")
        requirement = dict(stock[0]["section"])
        for key in ("A","Av","Av_y","Av_z","Iy","Iz","It","Iw","Wel_y","Wel_z"):
            requirement[key] *= .001
        requirement.update(name="new",fyk=355000.,grade=355.,is_reused=False)
        result = match_reused_members(
            {"nodes":{1:(0,0,0),2:(1,0,0),3:(2,0,0)}}, {"members":[(1,2),(2,3)]},
            section_by_member={(1,2):requirement,(2,3):requirement},eligible_members=[(1,2)],
            reuse_csv_path="Database_reuse_2.csv",verbose=False)
        self.assertEqual(len(result["reused_records"]),1)
        self.assertEqual(result["section_by_member"][(1,2)]["fyk"],275000.)
        self.assertEqual(result["section_by_member"][(2,3)]["fyk"],355000.)
        self.assertEqual(requirement["fyk"],355000.)

    def test_ec3_uses_member_strength_without_changing_global_material(self):
        section = _build_four_l_props(.14,.09,.007,.011)
        material = dict(type="elastic",fyk=355000.,E=210000000.,G=80000000.)
        options = dict(material=material,gamma_M0=1.05,gamma_M1=1.05,gamma_M2=1.25,
                       kc=1.,beta=1.,alpha_LT_user=.76)
        new = _compute_one_check(section,dict(N_tension=10.),2.,**options)
        reused = _compute_one_check(dict(section,fyk=275000.),dict(N_tension=10.),2.,**options)
        self.assertEqual(new["fyk"],355000.)
        self.assertEqual(reused["fyk"],275000.)
        self.assertAlmostEqual(new["Nt_RD"]/reused["Nt_RD"],355/275)
        self.assertAlmostEqual(new["Mc_RD_y"]/reused["Mc_RD_y"],355/275)
        self.assertEqual(material["fyk"],355000.)

    def test_class3_reuse_combined_instability_runs_with_elastic_moduli(self):
        options = dict(material=dict(fyk=355000.,E=210000000.,G=80000000.),
                       gamma_M0=1.05,gamma_M1=1.05,gamma_M2=1.25,kc=1.,beta=1.,alpha_LT_user=.76)
        actions = dict(N_compression=10.,My=.1,Mz=.15)
        for builder in (_build_single_l_props,_build_double_l_props,_build_four_l_props):
            with self.subTest(family=builder.__name__):
                sec = builder(.14,.09,.007,.011)
                sec.update(fyk=275000.,is_reused=True)
                for axis in ("y","z"):
                    self.assertEqual(sec["Wpl_"+axis],sec["Wel_"+axis])
                expected = _compute_one_check(sec,actions,2.,**options)
                legacy = dict(sec)
                for key in ("Wpl_y","Wpl_z","Wply","Wplz"):
                    legacy.pop(key,None)
                before = dict(legacy)
                checked = _compute_one_check(legacy,actions,2.,**options)
                self.assertEqual(legacy,before)
                self.assertEqual(checked["section_class"],3)
                for axis in ("y","z"):
                    self.assertEqual(checked["Wpl_"+axis],sec["Wel_"+axis])
                for key in ("DCR_MN_inst_1","DCR_MN_inst_2"):
                    self.assertIn(key,checked["checks"])
                    self.assertTrue(math.isfinite(checked["checks"][key]))
                    self.assertAlmostEqual(checked["checks"][key],expected["checks"][key])
                self.assertGreaterEqual(checked["dcr"],max(checked["checks"][k]
                    for k in ("DCR_MN_inst_1","DCR_MN_inst_2")))

    def test_class3_fallback_preserves_supplied_moduli_and_other_classes(self):
        options = dict(material=dict(fyk=275000.,E=210000000.,G=80000000.),
                       gamma_M0=1.05,gamma_M1=1.05,gamma_M2=1.25,kc=1.,beta=1.,alpha_LT_user=.76)
        sec = _build_four_l_props(.14,.09,.007,.011)
        sec["Wpl_y"] = sec["Wel_y"]*1.2
        sec.pop("Wpl_z"); sec.pop("Wplz")
        checked = _compute_one_check(sec,dict(N_compression=10.,My=.1,Mz=.1),2.,**options)
        self.assertEqual(checked["Wpl_y"],sec["Wpl_y"])
        self.assertEqual(checked["Wpl_z"],sec["Wel_z"])
        for cls in (1,2,4):
            with self.subTest(section_class=cls):
                other = dict(sec,section_class=cls)
                checked = _compute_one_check(other,{},2.,**options)
                self.assertIsNone(checked["Wpl_z"])

    def test_perfectly_plastic_material_yield_strains_follow_grade(self):
        material = dict(type="PPmat",E=210000000.,fyk=355000.,epsyP=.00169,epsyN=-.00169)
        resolved = material_for_section(material,dict(fyk=275000.))
        self.assertAlmostEqual(resolved["epsyP"],275000/210000000)
        self.assertAlmostEqual(resolved["epsyN"],-275000/210000000)
        self.assertEqual(material["fyk"],355000.)

    def test_both_fiber_builders_assign_independent_yield_strengths(self):
        section = _build_four_l_props(.14,.09,.007,.011)
        G = {"nodes":{1:(0,0,0),2:(1,0,0),3:(2,0,0),4:(3,0,0)}}
        M = {"members":[(1,2),(2,3),(3,4)]}
        sections = {(1,2):section,(2,3):dict(section,fyk=275000.),(3,4):section}
        material = dict(type="Steel01",E=210000000.,G=80000000.,fyk=355000.,b=0.)
        for builder in (fb_L_ele,fb_H_ele):
            with self.subTest(builder=builder.__name__):
                ops.wipe()
                ops.model("basic","-ndm",3,"-ndf",6)
                for node,xyz in G["nodes"].items():
                    ops.node(node,*xyz)
                _,data = builder(G,M,material,section_by_member=sections,print_ops=False,print_summary=False)
                tags = data["member_material_tags"]
                self.assertEqual(tags[(1,2)],tags[(3,4)])
                self.assertNotEqual(tags[(1,2)],tags[(2,3)])
                for member, expected in (((1,2),355000.),((2,3),275000.),((3,4),355000.)):
                    for element in data["member_subele_tags"][member]:
                        self.assertAlmostEqual(data["yield_strain_by_element"][element],expected/material["E"])
                for member,expected in (((1,2),355000.),((2,3),275000.)):
                    ops.testUniaxialMaterial(tags[member])
                    ops.setStrain(.003)
                    self.assertAlmostEqual(ops.getStress(),expected)
                ops.wipe()

    def test_final_ga_dcr_limit_is_one(self):
        options = dict(disp_ratio=.5,lambda_ref=2.,merchant_rankine_value=None,
                       dcr_limit=1.,lambda_min=1.,merchant_rankine_enabled=False,merchant_rankine_min=1.)
        self.assertLess(_constraint_vector(dcr_max=.9,**options)["g_dcr"],0)
        self.assertGreater(_constraint_vector(dcr_max=1.01,**options)["g_dcr"],0)


if __name__ == "__main__":
    unittest.main()
