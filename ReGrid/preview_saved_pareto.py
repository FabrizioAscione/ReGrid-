"""Render saved Pareto geometries without structural solves or writes to run outputs."""
import argparse
import copy
import hashlib
import html
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
import numpy as np

from genetic_grid_helpers import apply_quarter_mirror_moves, apply_diagonal_mask
from reuse_genetic_evaluator import split_decision_vector
from saved_pareto_runtime import _load_unitled_namespace, _build_genetic_context


GRID = "#425b6b"
DIAGONAL = "#cc762c"
INK = "#223747"


def draw(ax, model, plan=False):
    nodes = {int(k): v for k, v in model["nodes"].items()}
    diagonals = {tuple(sorted(pair)) for pair in model["diagonals"]}
    for is_diag, color in ((False, GRID), (True, DIAGONAL)):
        segments = [np.array([nodes[a], nodes[b]]) for a, b in model["members"]
                    if (tuple(sorted((a, b))) in diagonals) == is_diag]
        if not segments:
            continue
        if plan:
            ax.add_collection(LineCollection([s[:, :2] for s in segments],
                                            colors=color, linewidths=1.2 if is_diag else 0.9))
        else:
            ax.add_collection3d(Line3DCollection(segments, colors=color,
                                                linewidths=1.5 if is_diag else 1.05))
    points = np.array(list(nodes.values()))
    lo, hi = points.min(axis=0), points.max(axis=0)
    margin = max(hi[:2] - lo[:2]) * .055
    ax.set_xlim(lo[0] - margin, hi[0] + margin)
    ax.set_ylim(lo[1] - margin, hi[1] + margin)
    if plan:
        ax.set_aspect("equal")
    else:
        ax.set_zlim(-.6, max(4., hi[2] + .5))
        ax.set_box_aspect((hi[0] - lo[0], hi[1] - lo[1], max(4.6, hi[2] + 1.1)))
        ax.view_init(elev=32, azim=-56)
        ax.set_proj_type("ortho")
        # A neutral floor gives depth without adding structural members.
        floor = [[[lo[0] - margin, lo[1] - margin, -.45],
                  [hi[0] + margin, lo[1] - margin, -.45],
                  [hi[0] + margin, hi[1] + margin, -.45],
                  [lo[0] - margin, hi[1] + margin, -.45]]]
        ax.add_collection3d(Poly3DCollection(floor, facecolors="#f1f4f5", edgecolors="none", zsort="min"))
        ax.computed_zorder = False
    ax.set_axis_off()


def caption(model):
    if model["id"] == "fixed_base":
        return f"{model['mass_tonnes']:.2f} t  |  {len(model['members'])} aste  |  nessuna diagonale"
    obj = model["objectives"]
    return (f"{model['mass_tonnes']:.2f} t  |  riuso aste {100 * model['reuse_ratio_members']:.1f}%"
            f"  |  {len(model['diagonals'])} diagonali\n"
            f"PI massa {obj['pi_mass']:.3f}    PI EC {obj['pi_ec']:.3f}    PI costo {obj['pi_cost']:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="outputs")
    parser.add_argument("--dest", default="outputs_ai/pareto_preview")
    args = parser.parse_args()
    source, dest = Path(args.source).resolve(), Path(args.dest).resolve()
    if source == dest or source in dest.parents:
        raise ValueError("Keep previews outside the live run output folder.")
    # Read once: continuation may replace the checkpoint while rendering.
    snapshot = (source / "reuse_genetic_pareto_front.json").read_bytes()
    records = json.loads(snapshot)
    if not records or not all(r["feasible"] for r in records):
        raise ValueError("Expected a non-empty feasible Pareto front.")
    reference = json.loads((source / "genetic_fixed_reference_summary.json").read_bytes())
    fixed_source = reference.get("source_directory") or str(source)
    with tempfile.TemporaryDirectory(prefix="pareto_preview_") as scratch:
        cli = SimpleNamespace(output_dir=scratch, fixed_reference_dir=fixed_source)
        with patch("unitled_helpers.load_batch_runtime", return_value=(cli, {}, True)):
            namespace = _load_unitled_namespace("unitled.py")
        with patch("saved_pareto_runtime.compute_fixed_reference_design",
                   side_effect=AssertionError("A preview must not optimize the fixed base")):
            ctx = _build_genetic_context(namespace, ("pi_mass", "pi_ec", "pi_cost"), output_dir=scratch)
        fixed = ctx.fixed_reference
        models = [dict(id="fixed_base", title="Fixed base | griglia quadrangolare",
                       nodes=fixed["G"]["nodes"], members=fixed["M"]["members"], diagonals=[],
                       mass_tonnes=fixed["mass_tonnes"], objectives={})]
        for i, record in enumerate(sorted(records, key=lambda r: -r["objectives"]["pi_mass"]), 1):
            meta = record["meta"]
            if not meta.get("diagonal_symmetry") or meta["diagonal_mask_group_count"] != len(ctx.diagonal_mask_groups):
                raise ValueError("Saved diagonal configuration differs from the current settings.")
            vector = record["decision_vector"]
            geom, _, _ = split_decision_vector(ctx, vector)
            G = apply_quarter_mirror_moves(ctx.base_G, ctx.move_spec, geom)
            M = copy.deepcopy(ctx.base_M) if ctx.reuse_base_mesh_topology else ctx.mesh_builder(G, ctx.grid)
            M = apply_diagonal_mask(M, ctx.diagonal_mask_groups, vector[-len(ctx.diagonal_mask_groups):], G=G)
            diagonals = M.get("member_groups", {}).get("diagonal", [])
            if len(diagonals) != meta["active_diagonal_count"]:
                raise ValueError("Reconstructed diagonal count differs from the saved solution.")
            if len(M["members"]) != meta["reused_count"] + meta["unmatched_count"]:
                raise ValueError("Reconstructed member count differs from the saved solution.")
            models.append(dict(id=record["candidate_id"], title=f"P{i:02d} | candidato {record['candidate_id']}",
                               nodes=G["nodes"], members=M["members"], diagonals=diagonals,
                               mass_tonnes=meta["mass_tonnes"], reuse_ratio_members=meta["reuse_ratio_members"],
                               objectives=record["objectives"]))
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "pareto_snapshot.json").write_bytes(snapshot)
    (dest / "models.json").write_text(json.dumps(models, indent=2), encoding="utf-8")
    manifest = dict(source=str(source), snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),
                    pareto_count=len(records), candidate_ids=[m["id"] for m in models[1:]],
                    note="Geometrie dai vettori salvati; nessuna nuova analisi. Spessori grafici uniformi.")
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})
    columns, rows = 3, math.ceil(len(models) / 3)
    fig = plt.figure(figsize=(19.5, rows * 4.6))
    for i, model in enumerate(models):
        ax = fig.add_subplot(rows, columns, i + 1, projection="3d")
        draw(ax, model)
        ax.set_title(model["title"], fontsize=12, fontweight="bold", pad=-8)
        ax.text2D(.5, -.01, caption(model), transform=ax.transAxes, ha="center", va="top", fontsize=9)
    fig.suptitle(f"BARREL | Fixed base e {len(records)} soluzioni di Pareto", fontsize=22, fontweight="bold", y=.985)
    fig.text(.5, .955, "Aste della griglia in blu-grigio  |  Diagonali attive in arancione  |  Stessa scala geometrica",
             ha="center", fontsize=11)
    fig.subplots_adjust(left=.01, right=.99, bottom=.04, top=.93, hspace=.21, wspace=.015)
    fig.savefig(dest / "anteprima_pareto.png", dpi=145)
    fig.savefig(dest / "anteprima_pareto.pdf")
    plt.close(fig)
    cards = []
    for model in models:
        fig = plt.figure(figsize=(13, 6.8))
        draw(fig.add_subplot(1, 2, 1, projection="3d"), model)
        ax = fig.add_subplot(1, 2, 2)
        draw(ax, model, plan=True)
        ax.set_title("Pianta | diagonali attive", fontsize=11)
        fig.suptitle(model["title"], fontsize=18, fontweight="bold", y=.96)
        fig.text(.5, .065, caption(model), ha="center", va="center", fontsize=11)
        fig.subplots_adjust(left=.02, right=.98, top=.88, bottom=.17, wspace=.03)
        name = f"candidate_{model['id']}.png"
        fig.savefig(dest / name, dpi=150)
        plt.close(fig)
        cards.append(f'<article><h2>{html.escape(model["title"])}</h2><a href="{name}"><img src="{name}" loading="lazy"></a></article>')
    page = '''<!doctype html><html lang="it"><meta charset="utf-8"><title>Anteprima Pareto barrel</title>
<style>body{margin:36px auto;max-width:1500px;padding:0 24px;font:16px system-ui;color:#223747;background:#f2f5f7}
h1{font-size:32px}p{line-height:1.6}article{background:white;border-radius:16px;margin:24px 0;padding:20px}
h2{font-size:20px}img{width:100%;height:auto}a{color:#425b6b}</style>
<h1>Barrel | Anteprima delle soluzioni di Pareto</h1>
<p>Fotografia del fronte salvato al momento della generazione dell'anteprima.
Le generazioni aggiuntive possono aggiornare il fronte. Geometrie ricostruite dai vettori salvati,
senza nuove analisi. Blu-grigio: griglia; arancione: diagonali attive.
Spessori grafici uniformi; il colore non distingue aste nuove e riusate.
La percentuale di riuso indicata riguarda il numero di aste.</p>
<p><a href="anteprima_pareto.png">Tavola completa PNG</a> · <a href="anteprima_pareto.pdf">PDF</a></p>
'''+"\n".join(cards)+"</html>"
    (dest / "index.html").write_text(page, encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Preview: {dest / 'anteprima_pareto.png'}")


if __name__ == "__main__":
    main()
