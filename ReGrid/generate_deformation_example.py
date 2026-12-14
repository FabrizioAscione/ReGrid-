"""Create a real elastic barrel analysis and its PNG/offline HTML viewers."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import openseespy.opensees as ops

from geometry import define_geometry
from mesh import define_mesh
from OS_start import init_model
from OS_nodes import define_nodes
from OS_constraints import apply_costr
from OS_elastic_elements import el_ele
from OS_Loads import sf_load_as_nodal_xy_projection
from OS_run import run_elastic_static_analysis
from OS_plot import plot_deformed_mesh_mpl, plot_deformed_mesh_tension_compression_mpl


def main():
    output = Path("outputs_ai/deformation_viewer_example")
    output.mkdir(parents=True, exist_ok=True)
    G = define_geometry(1, 12, 12, 1.5, 7, 7, 2)
    M = define_mesh(G, 2)
    init_model()
    define_nodes(G, 6)
    apply_costr(G, 6, *((1, 1, 1, 0, 0, 0),)*5)
    _, ele_data = el_ele(G, M, material={"E": 210e6, "G": 80e6},
                         section={"A": 0.005, "Iy": 1e-5, "Iz": 1e-5, "J": 2e-5},
                         print_ops=False, print_summary=False)
    sf_load_as_nodal_xy_projection(G, 10.0, M=M, area_mode="faces",
                                   print_ops=False, print_summary=False, print_components=False)
    _, ok = run_elastic_static_analysis(print_ops=False)
    if ok != 0:
        raise RuntimeError(f"Example elastic analysis failed: {ok}")
    for name, plotter in (("deformed_shape", plot_deformed_mesh_mpl),
                           ("tension_compression_shape", plot_deformed_mesh_tension_compression_mpl)):
        ax = plotter(G, M, sf=None, ele_data=ele_data, show_undeformed=True,
                     html_path=output / (name + ".html"))
        ax.figure.savefig(output / (name + ".png"), dpi=180, bbox_inches="tight")
        print(f"{name}: automatic scale = {ax.deformation_scale:.6g}")
        plt.close(ax.figure)
    snapshot = {"analysis_ok": ok, "coordinates": {n: ops.nodeCoord(n) for n in ops.getNodeTags()},
                "displacements": {n: ops.nodeDisp(n)[:3] for n in ops.getNodeTags()}}
    (output / "elastic_state.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
