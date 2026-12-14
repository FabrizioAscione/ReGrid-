import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from deformation_viewer import deformation_scale
from OS_plot import plot_deformed_mesh_mpl, plot_deformed_mesh_tension_compression_mpl


class DeformationViewerTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_auto_scale_caps_maximum_displayed_displacement(self):
        xyz = [(0, 0, 0), (10, 0, 0)]
        u = [(0, 0, 0), (0, 0, -2)]
        sf = deformation_scale(xyz, u)
        self.assertAlmostEqual(sf, 0.15)
        self.assertAlmostEqual(sf*2, 0.03*10)
        self.assertEqual(deformation_scale(xyz, [(0, 0, 0), (0, 0, 1e-6)]), 10)

    def test_manual_real_zero_and_zero_displacement(self):
        xyz, u = [(0, 0, 0), (10, 0, 0)], [(0, 0, 0), (0, 0, -2)]
        for sf in (0, 1, 6):
            self.assertEqual(deformation_scale(xyz, u, sf), sf)
        self.assertEqual(deformation_scale(xyz, [(0, 0, 0)]*2), 1)
        with self.assertRaises(ValueError):
            deformation_scale(xyz, u, -1)

    def model_patches(self):
        coords = {1: [0, 0, 0], 2: [10, 0, 0]}
        disp = {1: [0, 0, 0], 2: [0, 0, -2]}
        return patch.multiple("OS_plot.ops", getNodeTags=lambda: [1, 2],
                              nodeCoord=lambda n: coords[n],
                              nodeDisp=lambda n, dof: disp[n][dof-1],
                              eleNodes=lambda e: [1, 2],
                              eleResponse=lambda *args: [5.0])

    def test_png_geometry_and_html_are_same_saved_state_with_plastic_colors(self):
        with tempfile.TemporaryDirectory() as directory, self.model_patches():
            path = Path(directory) / "deformed.html"
            ax = plot_deformed_mesh_mpl({}, {}, ele_data={"ele_tags": [1]},
                                        plastic_full_ele_tags=[1], html_path=path)
            self.assertAlmostEqual(ax.deformation_scale, 0.15)
            x, y, z = ax.lines[0].get_data_3d()
            np.testing.assert_allclose(z, [0, -0.3])
            self.assertLess(ax.get_zlim()[0], -0.3)
            source = path.read_text(encoding="utf-8")
            data = json.loads(re.search(r'<script id="deformation-data" type="application/json">(.*?)</script>', source, re.S).group(1))
            self.assertEqual(data["segments"][0]["u"][1], [0, 0, -2])
            self.assertEqual(data["segments"][0]["color"], "#ff0000")
            self.assertAlmostEqual(data["scale"], 0.15)
            self.assertIn('type="range"', source)
            self.assertIn('id="real"', source)
            self.assertNotIn('<script src=', source)

    def test_tension_compression_and_manual_scale_share_the_same_controls(self):
        with tempfile.TemporaryDirectory() as directory, self.model_patches():
            path = Path(directory) / "tension.html"
            ax = plot_deformed_mesh_tension_compression_mpl(
                {}, {}, sf=1, ele_data={"ele_tags": [1]}, html_path=path)
            self.assertEqual(ax.deformation_scale, 1)
            np.testing.assert_allclose(ax.lines[0].get_data_3d()[2], [0, -2])
            self.assertTrue(path.is_file())


if __name__ == "__main__":
    unittest.main()
