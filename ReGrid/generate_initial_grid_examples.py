"""Export clipped triangular starting grids without running optimization."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.ticker import MaxNLocator
import numpy as np

from export_dxf import export_dxf
from genetic_grid_helpers import build_diagonal_mask_spec
from geometry import define_geometry, write_nodes_to_txt
from mesh import define_mesh, write_members_to_txt


BLUE = "#234563"
ORANGE = "#d9812b"
GREEN = "#16856b"


def draw(ax, G, M, *, plan=False):
    nodes = G["nodes"]
    diagonals = set(M["member_groups"]["diagonal"])
    for is_diagonal, color, width in ((False, BLUE, 1.1), (True, ORANGE, 0.8)):
        edges = [edge for edge in M["members"] if (edge in diagonals) == is_diagonal]
        segments = [[nodes[a], nodes[b]] for a, b in edges]
        if plan:
            ax.add_collection(LineCollection([np.array(seg)[:, :2] for seg in segments], colors=color, linewidths=width))
        else:
            ax.add_collection3d(Line3DCollection(segments, colors=color, linewidths=width))
    boundary = set(G["node_sets"]["boundary"])
    ring = set(M["boundary_edges"])
    grid_hits = {n for pair in M["orthogonal_members"] if pair not in ring for n in pair} & boundary
    diagonal_hits = {n for pair in M["diagonal_candidates"] for n in pair} & boundary
    for hits, color, size in ((grid_hits, BLUE, 12), (diagonal_hits, GREEN, 15)):
        points = np.array([nodes[n] for n in sorted(hits)]).reshape((-1, 3))
        if plan:
            ax.scatter(points[:, 0], points[:, 1], s=size, color=color, zorder=4)
        else:
            ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=size, color=color, depthshade=False)
    if plan:
        ax.set_aspect("equal")
    else:
        ax.view_init(elev=29, azim=-54)
        ax.set_proj_type("ortho")
        ax.set_zlabel("Z [m]", labelpad=5)
        ax.zaxis.set_major_locator(MaxNLocator(3))
    xyz = np.array(list(nodes.values()))
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    pad = (hi[:2] - lo[:2]) * 0.06
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    if not plan:
        ax.set_zlim(lo[2] - 0.2, hi[2] + 0.2)
        ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2] + 0.4))
    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.tick_params(labelsize=8)
    ax.grid(alpha=0.15)
    if plan:
        for spine in ax.spines.values():
            spine.set_color("#cbd5df")


def legend(fig):
    fig.legend(handles=[
        Line2D([], [], color=BLUE, lw=2, label="Aste della griglia"),
        Line2D([], [], color=ORANGE, lw=2, label="Diagonali (tutte attive)"),
        Line2D([], [], color=BLUE, marker="o", lw=0, markersize=5, label="Intersezioni griglia/bordo"),
        Line2D([], [], color=GREEN, marker="o", lw=0, markersize=5, label="Intersezioni diagonali/bordo"),
    ], loc="lower center", ncol=4, frameon=False, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="outputs_ai/independent_boundary_examples")
    parser.add_argument("--B", type=float, default=30.0)
    parser.add_argument("--L", type=float, default=30.0)
    parser.add_argument("--f", type=float, default=None)
    parser.add_argument("--nx", type=int, default=11)
    parser.add_argument("--ny", type=int, default=11)
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rise = args.B / 8 if args.f is None else args.f
    overview = plt.figure(figsize=(18, 11), facecolor="white")
    records = []
    for index, (geom, name, title) in enumerate(((1, "volta", "Volta a botte"), (2, "cupola", "Cupola parabolica"), (3, "hypar", "Paraboloide iperbolico"))):
        G = define_geometry(geom, args.B, args.L, rise, args.nx, args.ny, 2)
        M = define_mesh(G, 2)
        spec = build_diagonal_mask_spec(G, M)
        record = dict(geom=geom, name=name, grid=2, B=args.B, L=args.L, f=rise,
                      nx=args.nx, ny=args.ny, structural_cells=len(M["structural_cells"]),
                      load_triangles=len(M["faces"]), diagonals=len(M["diagonal_candidates"]),
                      nodes=len(G["nodes"]),
                      members=len(M["members"]),
                      new_boundary_nodes=len(set(G["node_sets"].get("triangulation_nodes", [])) & set(G["node_sets"]["boundary"])),
                      diagonal_ga_variables=spec["n_var"])
        records.append(record)
        info = f"{record['diagonals']} diagonali · {record['new_boundary_nodes']} nuovi nodi di bordo · {spec['n_var']} geni diagonali"
        fig = plt.figure(figsize=(13, 6.5), facecolor="white")
        ax3d = fig.add_subplot(121, projection="3d")
        axplan = fig.add_subplot(122)
        draw(ax3d, G, M)
        draw(axplan, G, M, plan=True)
        ax3d.set_title("Vista 3D", fontsize=12)
        axplan.set_title("Pianta", fontsize=12)
        fig.suptitle(f"{title} — triangolazione simmetrica\n{info}", fontsize=15, y=0.98)
        fig.subplots_adjust(left=0.02, right=0.96, top=0.83, bottom=0.15, wspace=0.12)
        legend(fig)
        fig.savefig(out / f"{name}_griglia_iniziale.png", dpi=180, facecolor="white")
        fig.savefig(out / f"{name}_griglia_iniziale.pdf", facecolor="white")
        plt.close(fig)
        if geom in (2, 3):
            detail, detail_ax = plt.subplots(figsize=(8, 7), facecolor="white")
            draw(detail_ax, G, M, plan=True)
            detail_ax.set_xlim(args.B * 0.20, args.B * 0.52)
            detail_ax.set_ylim(args.B * 0.02, args.B * 0.38)
            detail_ax.set_title(f"{title} — estremi indipendenti sul bordo", fontsize=13)
            detail.subplots_adjust(left=0.12, right=0.97, top=0.90, bottom=0.17)
            detail.legend(handles=[
                Line2D([], [], color=BLUE, marker="o", lw=1.3, markersize=5, label="Griglia e suoi punti di arrivo"),
                Line2D([], [], color=ORANGE, lw=1.3, label="Diagonali"),
                Line2D([], [], color=GREEN, marker="o", lw=0, markersize=5, label="Punti di arrivo delle diagonali"),
            ], loc="lower center", frameon=False, fontsize=9)
            detail.savefig(out / f"{name}_dettaglio_bordo.png", dpi=180, facecolor="white")
            detail.savefig(out / f"{name}_dettaglio_bordo.pdf", facecolor="white")
            plt.close(detail)
        upper = overview.add_subplot(2, 3, index + 1, projection="3d")
        lower = overview.add_subplot(2, 3, index + 4)
        draw(upper, G, M)
        draw(lower, G, M, plan=True)
        upper.set_title(title, fontsize=14, pad=12)
        lower.set_title(info, fontsize=9, pad=12)
        export_dxf(G, M, path=str(out / f"{name}_griglia_iniziale.dxf"), print_summary=False)
        write_nodes_to_txt(G, str(out / f"{name}_nodi.txt"))
        write_members_to_txt(G, M, str(out / f"{name}_aste.txt"))
        with (out / f"{name}_mesh.json").open("w", encoding="utf-8") as stream:
            json.dump({"parameters": record, "nodes": G["nodes"], "mesh": M}, stream, indent=2)
    overview.suptitle(f"Tre geometrie — diagonali singole specchiate sui quattro quarti\nB = {args.B:g} m · L = {args.L:g} m · f = {rise:g} m · nx = {args.nx}, ny = {args.ny} · grid = 2", fontsize=18, y=0.99)
    overview.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.09, wspace=0.22, hspace=0.32)
    legend(overview)
    overview.savefig(out / "tre_griglie_iniziali.png", dpi=160, facecolor="white")
    overview.savefig(out / "tre_griglie_iniziali.pdf", facecolor="white")
    plt.close(overview)
    with (out / "riepilogo.json").open("w", encoding="utf-8") as stream:
        json.dump(records, stream, indent=2)
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
