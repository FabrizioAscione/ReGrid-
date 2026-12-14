import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np

from pareto_plot_style import fit_pareto_3d_axes, save_pareto_figure
from generate_pareto_3d_views import build_combined_pareto
from edit_pareto_plots import apply_settings, default_settings
from refresh_pareto_3d import watch


class Pareto3DLimitsTests(unittest.TestCase):
    def assert_contains(self, ax, coords):
        for index, bounds in enumerate((ax.get_xlim3d(),ax.get_ylim3d(),ax.get_zlim3d())):
            self.assertLess(bounds[0],coords[:,index].min())
            self.assertGreater(bounds[1],coords[:,index].max())

    def test_export_includes_pareto_and_feasible_points_above_old_limits(self):
        fig = Figure()
        ax = fig.add_subplot(111,projection="3d")
        feasible = np.array([[.66,1.28,1.17],[.81,9.42,2.04]])
        front = np.array([[1.212,3.815,2.252],[1.021,8.629,2.499]])
        ax.scatter(*feasible.T)
        ax.scatter(*front.T)
        ax.set(xlabel="pi_mass",ylabel="pi_ec",zlabel="pi_cost")
        ax.set_xlim(0,1); ax.set_ylim(0,5); ax.set_zlim(0,1.5)
        with tempfile.TemporaryDirectory() as directory:
            for index,view in enumerate((None,(20,-120),(35,130))):
                output=Path(directory)/f"view_{index}.png"
                save_pareto_figure(fig,output,is_3d=True,view=view)
                self.assertTrue(output.is_file())
                self.assert_contains(ax,np.vstack((feasible,front)))

    def test_single_point_and_flat_axes_receive_nonzero_padding(self):
        fig=Figure()
        ax=fig.add_subplot(111,projection="3d")
        for coords in (np.array([[1.,8.,2.]]),np.array([[1.,8.,2.],[1.,9.,2.]])):
            with self.subTest(coords=coords.tolist()):
                fit_pareto_3d_axes(ax,coords)
                self.assert_contains(ax,coords)

    def test_nonfinite_points_do_not_break_limits(self):
        fig=Figure()
        ax=fig.add_subplot(111,projection="3d")
        finite=np.array([[-3.,2.,-.1],[4.,10.,.2]])
        fit_pareto_3d_axes(ax,np.vstack((finite,[np.nan,8.,2.],[1.,np.inf,2.])))
        self.assert_contains(ax,finite)
        fit_pareto_3d_axes(ax,[])
        self.assertTrue(np.isfinite([ax.get_xlim3d(),ax.get_ylim3d(),ax.get_zlim3d()]).all())

    def test_2d_export_keeps_its_existing_limits(self):
        fig=Figure()
        ax=fig.add_subplot(111)
        ax.scatter([1.,2.],[3.,4.])
        ax.set_xlim(.5,2.5); ax.set_ylim(2.,5.)
        with tempfile.TemporaryDirectory() as directory:
            save_pareto_figure(fig,Path(directory)/"projection.png")
        self.assertEqual(ax.get_xlim(),(.5,2.5))
        self.assertEqual(ax.get_ylim(),(2.,5.))

    def test_combined_export_and_editor_defaults_include_large_pi(self):
        feasible=np.array([[.7,2.,1.],[1.1,13.,3.]])
        front=np.array([[1.5,12.,2.5]])
        coords=np.vstack((feasible,front))
        names=("pi_mass","pi_ec","pi_cost")
        fig=build_combined_pareto(feasible,front,names)
        self.assert_contains(fig.axes[0],coords)
        apply_settings(fig,default_settings(names,coords))
        self.assert_contains(fig.axes[0],coords)

    def test_watcher_repairs_later_overwrite_by_old_running_process(self):
        names=("pi_mass","pi_ec","pi_cost")
        candidate=SimpleNamespace(feasible=True,objectives=dict(zip(names,(1.5,13.,3.))),meta={})
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/"reuse_genetic_pareto_front.png"
            target.write_bytes(b"old image")
            source=Path(directory)/"reuse_genetic_pareto_front.json"
            source.write_text("[]",encoding="utf-8")
            status=Path(directory)/"watch.json"
            sleeps=[]
            def overwrite_once(interval):
                sleeps.append(interval)
                if len(sleeps)==1:
                    target.write_bytes(b"overwritten by old process")
            with patch("refresh_pareto_3d.load_saved_pareto_front",return_value=([candidate],[candidate],names)), \
                 patch("refresh_pareto_3d.process_alive",side_effect=(True,True,False)), \
                 patch("refresh_pareto_3d.time.sleep",side_effect=overwrite_once),patch("builtins.print"):
                watch(directory,123,interval=0,status_path=status)
            import json
            report=json.loads(status.read_text(encoding="utf-8"))
            self.assertEqual(report["state"],"completed")
            self.assertEqual(report["corrected_images"],2)
            self.assertTrue(target.read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(source.read_text(encoding="utf-8"),"[]")
            self.assertEqual(list(Path(directory).glob("reuse_genetic_pareto_front_*.png")),[])


if __name__ == "__main__":
    unittest.main()
