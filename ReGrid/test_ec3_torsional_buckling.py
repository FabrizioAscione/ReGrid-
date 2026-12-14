from math import hypot, sqrt
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from ec3_torsional_buckling import compression_resistance, elastic_critical_loads, open_angle_geometry
from OS_EC3_structuralcheck import _compute_one_check
from OS_opt_sections_ec3 import _pick_first_feasible_section_for_group
from reuse_matching import _best_candidate_for_member


class TorsionalBucklingReferenceTest(TestCase):
    def test_equal_angle_published_benchmark(self):
        # FEM Calculator, EC3 steel angle struts. Use the tabulated section
        # properties, which include root/toe fillets absent from our stock model.
        area = 0.0019155421271701738
        inertias = area * np.square([0.0382537629588052, 0.01952180302863427])
        offset = [hypot(0.023222065753059, 0.023222065753059), 0.0]
        for length, coupled, design_resistance in (
            (0.8, 1624.424942, 392.678881),
            (2.5, 734.506341, 178.911519),
        ):
            with self.subTest(length=length):
                result = elastic_critical_loads(
                    inertias, offset, area=area, length=length,
                    E=210000000.0, G=81000000.0, It=6.333333333333333e-8, Iw=0.0,
                )
                self.assertAlmostEqual(result.torsional, 1755.058284, places=5)
                self.assertAlmostEqual(result.flexural_torsional, coupled, places=5)
                _, _, resistance = compression_resistance(
                    min(result.torsional_limit, result.flexural_1, result.flexural_2),
                    area=area, fy=235000.0, gamma_m1=1.0, alpha=0.34,
                )
                self.assertAlmostEqual(resistance, design_resistance, places=5)

    def test_tee_coupled_root_and_no_warping_case(self):
        section = dict(section_family="2L", h=0.18, b=0.09, tw=0.016, tf=0.008, Iy=4e-6, Iz=2e-6)
        inertias, offsets = open_angle_geometry(section)
        props = dict(area=0.002752, E=210000000.0, G=80000000.0, It=1.8e-7, length=3.0)
        result = elastic_critical_loads(inertias, offsets, Iw=1e-10, **props)
        a = result.flexural_1
        b = result.torsional
        ratio = offsets[0] ** 2 / (sum(inertias) / props["area"] + offsets[0] ** 2)
        closed_form = 2 * a * b / (a + b + sqrt((a - b) ** 2 + 4 * a * b * ratio))
        self.assertAlmostEqual(result.flexural_torsional, closed_form, places=10)
        no_warping = elastic_critical_loads(inertias, offsets, Iw=0, **props)
        self.assertLess(no_warping.torsional_limit, result.torsional_limit)

    def test_symmetric_section_has_uncoupled_modes(self):
        result = elastic_critical_loads(
            [1.2e-6, 5e-6], [0, 0], area=0.003, E=210000000.0,
            G=80000000.0, It=1.8e-7, Iw=2e-10, length=3.0,
        )
        self.assertIsNone(result.flexural_torsional)
        self.assertEqual(result.torsional_limit, result.torsional)


class TorsionalBucklingOptimizationTest(TestCase):
    def setUp(self):
        self.material = dict(E=210000000., G=80000000., fyk=355000.)
        self.angle = dict(
            name="angle", section_family="L", section_class=3, fyk=275000.,
            h=.1, b=.1, tf=.008, tw=.008, A=.001536, Iy=1.5e-6, Iz=1.5e-6,
            It=5e-10, Iw=0., Wel_y=2e-5, Wel_z=2e-5, Av=.001,
        )
        self.actions = dict(N_compression=20.)
        self.options = dict(material=self.material, gamma_M0=1., gamma_M1=1.,
                            gamma_M2=1.25, beta=1.)

    def test_torsional_resistance_governs_with_the_reclaimed_grade(self):
        old = _compute_one_check(self.angle, self.actions, 2., kc=1., alpha_LT_user=None, **self.options)
        checked = _compute_one_check(
            self.angle, self.actions, 2., kc=1., alpha_LT_user=None,
            torsional_buckling=True, **self.options,
        )
        self.assertLess(old["dcr"], 1.)
        self.assertGreater(checked["dcr"], 1.)
        self.assertEqual(checked["governing_check"], "DCR_c_b_T")
        self.assertEqual(checked["fyk"], 275000.)
        self.assertLessEqual(checked["Ncr_T_or_TF"], checked["Ncr_T"])

    def test_group_sizing_skips_the_torsionally_weak_candidate(self):
        member = (1, 2)
        with patch("OS_opt_sections_ec3._actions_from_record", return_value=self.actions):
            index, result = _pick_first_feasible_section_for_group(
                group_members=[member], envelopes={member: {}}, lengths={member: 2.},
                candidates=[self.angle, dict(self.angle, It=4e-8)], alpha_LT=None,
                dcr_limit=1., current_index=0, compression_sign="negative",
                torsional_buckling=True, **self.options,
            )
        self.assertEqual(index, 1)
        self.assertLessEqual(result["group_dcr_max"], 1.)

    def test_stock_matching_moves_to_next_eligible_section(self):
        weak = {"section": {"name": "weak"}}
        strong = {"section": {"name": "strong"}}
        with patch("reuse_matching._candidate_is_admissible", return_value=True), patch(
            "reuse_matching._candidate_score", side_effect=[0.1, 0.2],
        ):
            selected, _ = _best_candidate_for_member(
                single_candidate_database={"weak": weak, "strong": strong},
                group_candidate_databases={}, req_sec={}, req_length=2.,
                max_cut_length=None, group_sizes=(1,),
                section_filter=lambda sec: sec["name"] != "weak",
            )
        self.assertIs(selected, strong)
