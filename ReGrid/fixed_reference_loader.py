"""Restore an archived new-steel reference without optimization or analysis."""
import csv
import hashlib
import json
import math
from pathlib import Path

from ec3_torsional_buckling import OPEN_ANGLE_FAMILIES
from geometry import define_geometry
from mesh import define_mesh


def load_saved_fixed_reference(source, ctx):
    source = Path(source).resolve()
    summary_path = source if source.is_file() else source / "genetic_fixed_reference_summary.json"
    root = summary_path.parent
    raw = summary_path.read_bytes()
    reference = json.loads(raw.decode("utf-8-sig"))
    for key in ("mass", "mass_tonnes", "ec", "cost"):
        value = float(reference[key])
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"Invalid saved reference {key}: {value}")
    if not reference.get("summary", {}).get("analysis_ok", False):
        raise ValueError("The archived fixed base has no successful structural analysis.")

    models = sorted((root / "pareto_nonlinear_runs").glob("*_fixed_base_*"))
    models = [folder for folder in models if (folder / "sections_new_used.csv").is_file()]
    if not models:
        raise FileNotFoundError(f"No archived fixed-base model under {root}")
    folder = models[0]
    nodes = {}
    with (folder / "nodes.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip() and not line.lstrip().startswith("#"):
                tag, x, y, z = line.split()[:4]
                nodes[int(tag)] = (float(x), float(y), float(z))
    members = set()
    with (folder / "members.txt").open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip() and not line.lstrip().startswith("#"):
                _, a, b = line.split()[:3]
                members.add(tuple(sorted((int(a), int(b)))))

    # Rebuild only load faces and node/support sets; verify against archived nodes/edges.
    meta = ctx.base_G["meta"]
    G = define_geometry(meta["geom"], meta["B"], meta["L"], meta["f"], meta["nx"], meta["ny"], 1)
    M = define_mesh(G, 1)
    if set(G["nodes"]) != set(nodes) or any(
        not all(math.isclose(v, w, abs_tol=1e-6, rel_tol=0) for v, w in zip(G["nodes"][tag], xyz))
        for tag, xyz in nodes.items()
    ):
        raise ValueError("Saved fixed-base geometry differs from the current case study.")
    if set(map(tuple, M["members"])) != members:
        raise ValueError("Saved fixed-base connectivity differs from the reconstructed quadrangular grid.")
    G["nodes"] = nodes
    for key in ("nodes_internal", "nodes_boundary"):
        G[key] = {tag: nodes[tag] for tag in G.get(key, {})}

    numeric = ("w_kN_per_m", "A", "Aeff", "Av", "Av_y", "Av_z", "Iy", "Iz", "Iuu", "Ivv",
               "It", "Iw", "iy", "iz", "Wel_y", "Wel_z", "Wpl_y", "Wpl_z", "Weff_y", "Weff_z",
               "h", "b", "tf", "tw", "r", "dext", "t", "dint")
    sections = {}
    with (folder / "sections_new_used.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            if row["section_units"] != "m" or row["source"] != "new":
                raise ValueError("The archived reference must contain new-steel sections in metres.")
            key = tuple(sorted((int(row["member_i"]), int(row["member_j"]))))
            if key in sections:
                raise ValueError(f"Duplicate archived section assignment: {key}")
            section = {k: None if row.get(k, "").strip() in ("", "ND") else float(row[k]) for k in numeric}
            section.update(name=row["section_name"], section_family=row["section_family"],
                           fabrication=row["fabrication"], section_class=int(row["section_class"]),
                           fyk=355000.0, grade=355.0, is_reused=False)
            if any(section[k] is None or not math.isfinite(section[k]) or section[k] <= 0
                   for k in ("A", "Iy", "Iz", "It")):
                raise ValueError(f"Invalid archived section properties for member {key}")
            section.update(J=section["It"], Wy=section["Wel_y"], Wz=section["Wel_z"],
                           Wply=section["Wpl_y"], Wplz=section["Wpl_z"])
            sections[key] = section
    if set(sections) != members:
        raise ValueError("Archived section assignments do not cover the fixed-base members exactly.")
    if (getattr(ctx, "torsional_buckling", False)
            and not reference.get("torsional_buckling", False)
            and any(s["section_family"].strip().upper() in OPEN_ANGLE_FAMILIES | {"ANGLE", "DOUBLEL"}
                    for s in sections.values())):
        raise ValueError("The archived angle reference predates the torsional check. Recompute the fixed base.")
    weight = sum(math.dist(nodes[a], nodes[b]) * sections[(a, b)]["A"] * float(ctx.gamma_steel)
                 for a, b in members)
    if not math.isclose(weight, float(reference["mass"]), rel_tol=1e-6, abs_tol=1e-5):
        raise ValueError(f"Archived member weights ({weight}) disagree with reference ({reference['mass']}).")
    reference.update(
        G=G, M=M,
        opt_result=dict(section_by_member=sections, props_global=None, mecc_opt=2,
                        section_name_by_member={key: sec["name"] for key, sec in sections.items()},
                        ec3_dcr_max=reference["summary"]["dcr_max"], history=[]),
        disp_limit=float(ctx.constraints.disp_limit), opt_dlim=float(ctx.opt_dlim),
        loaded_from_saved=True, source_directory=str(root), source_summary_path=str(summary_path),
        source_model_directory=str(folder), source_summary_sha256=hashlib.sha256(raw).hexdigest(),
    )
    return reference


def reference_source(namespace, output_dir=None):
    explicit = getattr(namespace.get("_cli_args"), "fixed_reference_dir", None)
    if explicit:
        return explicit
    if output_dir:
        root = Path(output_dir)
        if root.name == "genetic_search":
            root = root.parent
        saved = root / "genetic_fixed_reference_summary.json"
        if saved.is_file():
            data = json.loads(saved.read_text(encoding="utf-8-sig"))
            if data.get("loaded_from_saved") and data.get("source_directory"):
                return data["source_directory"]
    return namespace.get("genetic_fixed_reference_source")
