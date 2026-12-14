"""Rebuild the four-segment SAP2000 gridshells and run the ULS pushdowns."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np
import openseespy.opensees as ops

from export_dxf import export_dxf
from materials import define_material
from Merchant_Rankine import merchant_rankine_factors_from_results
from Merchant_Rankine_plot import plot_merchant_rankine_comparison
from OS_EC3_structuralcheck import run_ec3_check
from OS_hinge_radau import fb_H_ele
from OS_LB_fast import get_tangent_stiffness, linear_buckling_sparse, plot_buckling_modes, vectors_to_modes
from OS_Loads import plot_nodal_load_map
from OS_local_buckling_post_final import postprocess_local_instability
from OS_local_buckling_summary_plots import plot_gmna_vs_local_buckling_normalized
from OS_nodes import define_nodes
from OS_plot import plot_deformed_mesh_mpl, plot_deformed_mesh_tension_compression_mpl
from OS_pushdown import run_gmna_force_control
from OS_pushdown_plot import plot_gmna_results, save_gmna_history_txt
from OS_results import extract_results, write_force_report, write_member_force_report
from OS_run import run_elastic_static_analysis
from OS_start import init_model
from plot import plot_ec3_dcr_plan, plot_nodal_displacement_plan, plot_section_assignment_plan
from py_writer import PyWriter


FIELD = re.compile(r'(\w+)=("(?:[^"]|"")*"|\S+)')


def read_tables(path):
    tables = defaultdict(list)
    name = None
    pending = ""
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("TABLE:"):
            name = line.split('"')[1]
        elif line.startswith("END TABLE"):
            break
        elif name and line:
            if line.endswith("_"):
                pending += line[:-1] + " "
                continue
            tables[name].append({k: v.strip('"') for k, v in FIELD.findall(pending + line)})
            pending = ""
    return tables


def number(row, field, default=None):
    value = row.get(field, default)
    return float(str(value).replace(",", "."))


def edge(a, b):
    return min(a, b), max(a, b)


def section_rectangles(row):
    height, width, tf, tw = (number(row, k) for k in ("t3", "t2", "tf", "tw"))
    gap = number(row, "dis", 0.0)
    shape = row["Shape"]
    # Rectangle bounds in the SAP local 2-3 plane (vertical, horizontal).
    if shape == "Angle":
        return "L", [(0, 0, height, tw), (0, tw, tf, width)]
    if shape not in ("Double Angle", "Double Channel"):
        raise ValueError(f"{row['SectionName']}: unsupported section shape {shape}.")
    half_gap, half_width = gap / 2, width / 2
    web = [
        (-height, -half_gap - tw, 0, -half_gap),
        (-height, half_gap, 0, half_gap + tw),
    ]
    flange = [
        (-tf, -half_width, 0, -half_gap - tw),
        (-tf, half_gap + tw, 0, half_width),
    ]
    if shape == "Double Angle":
        return "2L", web + flange
    bottom = [(-height, z1, -height + tf, z2) for _, z1, _, z2 in flange]
    return "4L", web + flange + bottom


def section_properties(row, material):
    family, rectangles = section_rectangles(row)
    rect = np.array(rectangles, dtype=float)
    depth, width = (rect[:, 2:] - rect[:, :2]).T
    area = depth * width
    centers = (rect[:, 2:] + rect[:, :2]) / 2
    centroid = np.average(centers, weights=area, axis=0)
    y, z = (centers - centroid).T
    i_22 = float(np.sum(area * (z**2 + width**2 / 12)))
    i_33 = float(np.sum(area * (y**2 + depth**2 / 12)))
    product = float(np.sum(area * y * z))
    for key, actual in (("Area", sum(area)), ("I22", i_22), ("I33", i_33), ("I23", -product)):
        if not math.isclose(actual, number(row, key), rel_tol=2e-6, abs_tol=1e-14):
            raise ValueError(f"{row['SectionName']} {key}: reproduced {actual}, SAP {row[key]}")
    # Principal axes keep the elastic core and the fiber patches in the same frame.
    theta = 0.5 * math.atan2(2 * product, i_33 - i_22) if product else 0.0
    c, s = math.cos(theta), math.sin(theta)
    rotation = np.array([[c, s], [-s, c]])
    covariance = rotation @ np.array([[i_33, product], [product, i_22]]) @ rotation.T
    iz, iy = np.diag(covariance)
    patches = []
    for y0, z0, y1, z1 in rectangles:
        corners = np.array([(y0, z0), (y1, z0), (y1, z1), (y0, z1)])
        points = ((corners - centroid) @ rotation.T).tolist()
        nfy, nfz = (8, 2) if y1 - y0 >= z1 - z0 else (2, 8)
        patches.append({"kind": "quad", "nfy": nfy, "nfz": nfz, "points": points})
    extreme_y, extreme_z = np.max(np.abs([p for patch in patches for p in patch["points"]]), axis=0)
    return {
        "name": row["SectionName"], "section_family": family,
        "section_class": 3, "fabrication": "hot_rolled" if family == "L" else "built_up",
        "grade": row["Material"], "fyk": material["fyk"],
        "A": float(sum(area)), "Iy": float(iy), "Iz": float(iz),
        "Iuu": float(max(iy, iz)), "Ivv": float(min(iy, iz)),
        "Wel_y": float(iy / extreme_z), "Wel_z": float(iz / extreme_y),
        "J": number(row, "TorsConst"), "It": number(row, "TorsConst"), "Iw": number(row, "Cw", 0),
        "Av": min(number(row, "AS2"), number(row, "AS3")),
        "h": number(row, "t3"), "b": number(row, "t2"), "tw": number(row, "tw"), "tf": number(row, "tf"),
        "gap_m": number(row, "dis", 0), "principal_angle": theta,
        "w_kN_per_m": float(sum(area)) * material["unit_weight"],
        "fiber_patch_specs": patches,
    }


def local_axes(p1, p2, angle):
    axis = np.subtract(p2, p1)
    axis = axis / np.linalg.norm(axis)
    up = np.array([0., 0., 1.]) if np.linalg.norm(axis[:2]) >= 1e-3 else np.array([1., 0., 0.])
    y = up - np.dot(up, axis) * axis
    y /= np.linalg.norm(y)
    z = np.cross(axis, y)
    return axis, math.cos(angle) * y + math.sin(angle) * z, -math.sin(angle) * y + math.cos(angle) * z


def trace_physical_members(frames, master):
    adjacency = defaultdict(list)
    for i, j in frames:
        adjacency[i].append(j)
        adjacency[j].append(i)
    if any(len(neighbors) != 2 for n, neighbors in adjacency.items() if n not in master):
        raise ValueError("An intermediate SAP joint does not have two incident frames.")
    physical = {}
    seen = set()
    for first in sorted(master):
        for nxt in adjacency[first]:
            if edge(first, nxt) in seen:
                continue
            chain = [first, nxt]
            while chain[-1] not in master:
                prev, current = chain[-2:]
                chain.append(next(n for n in adjacency[current] if n != prev))
            if len(chain) != 5 or edge(chain[0], chain[-1]) in physical:
                raise ValueError(f"Expected a unique four-segment member, got {chain}.")
            physical[edge(chain[0], chain[-1])] = chain
            seen.update(edge(i, j) for i, j in zip(chain, chain[1:]))
    if len(seen) != len(frames):
        raise ValueError("Some SAP frames could not be traced to physical members.")
    return physical


def read_model(path):
    t = read_tables(path)
    if t["PROGRAM CONTROL"][0]["CurrUnits"] != "KN, m, C":
        raise ValueError("This runner expects the exported SAP2000 kN, m database.")
    node_rows = t["JOINT COORDINATES"]
    tags = {r["Joint"]: tag for tag, r in enumerate(node_rows, 1)}
    labels = {tag: label for label, tag in tags.items()}
    if any(r["CoordSys"] != "GLOBAL" or r["CoordType"] != "Cartesian" for r in node_rows):
        raise ValueError("Expected Cartesian SAP coordinates in GLOBAL.")
    nodes = {
        tags[r["Joint"]]: tuple(number(r, k) for k in ("XorR", "Y", "Z")) for r in node_rows
    }
    fixed = {
        tags[r["Joint"]]: tuple(int(r[k] == "Yes") for k in ("U1", "U2", "U3", "R1", "R2", "R3"))
        for r in t["JOINT RESTRAINT ASSIGNMENTS"]
    }
    materials = {r["Material"]: r for r in t["MATERIAL PROPERTIES 02 - BASIC MECHANICAL PROPERTIES"]}
    steel = {r["Material"]: r for r in t["MATERIAL PROPERTIES 03A - STEEL DATA"]}
    definitions = {r["SectionName"]: r for r in t["FRAME SECTION PROPERTIES 01 - GENERAL"]}
    assignments = {r["Frame"]: r for r in t["FRAME SECTION ASSIGNMENTS"]}
    insertions = {r["Frame"]: r for r in t["FRAME INSERTION POINT ASSIGNMENTS"]}
    angles = {r["Frame"]: number(r, "Angle") for r in t["FRAME LOCAL AXES ASSIGNMENTS 1 - TYPICAL"]}
    used = {definitions[r["AnalSect"]]["Material"] for r in assignments.values()}
    if any(r["MatProp"] != "Default" for r in assignments.values()) or len(used) != 1:
        raise ValueError("Expected one steel material shared by the assigned SAP sections.")
    grade = next(iter(used))
    mechanical = materials[grade]
    material = define_material(("steel01", number(steel[grade], "Fy"), number(mechanical, "E1"),
                                number(mechanical, "G12"), 0.0), name=grade)
    material["unit_weight"] = number(mechanical, "UnitWeight")
    profiles = {
        name: section_properties(definitions[name], material)
        for name in sorted({r["AnalSect"] for r in assignments.values()})
    }
    frames, frame_ids, sections, axes = [], {}, {}, {}
    for row in t["CONNECTIVITY - FRAME"]:
        frame = row["Frame"]
        i, j = tags[row["JointI"]], tags[row["JointJ"]]
        insertion = insertions[frame]
        if row["IsCurved"] != "No" or any(v != "No" for k, v in insertion.items() if k.startswith("Mirror")):
            raise ValueError(f"Frame {frame} has curved or mirrored geometry.")
        if insertion["Transform"] != "No":
            raise ValueError(f"Frame {frame} transforms stiffness for insertion offsets.")
        key = edge(i, j)
        section = profiles[assignments[frame]["AnalSect"]]
        axis = local_axes(nodes[i], nodes[j], math.radians(angles.get(frame, 0)) + section["principal_angle"])
        frames.append((i, j))
        frame_ids[key] = frame
        sections[key] = dict(section, beam_vecxz=tuple(map(float, axis[2])))
        axes[key] = axis
    master = {tag for label, tag in tags.items() if label.startswith("Node ")}
    physical = trace_physical_members(frames, master)
    member_sections = {}
    for member, chain in physical.items():
        parts = [sections[edge(i, j)] for i, j in zip(chain, chain[1:])]
        if len({s["name"] for s in parts}) != 1:
            raise ValueError(f"Inconsistent sections within SAP member {member}.")
        member_sections[member] = parts[0]
    return {
        "input": path, "tables": t, "G": {"nodes": nodes}, "frames": frames, "frame_ids": frame_ids,
        "labels": labels, "node_tags": tags, "fixed": fixed, "axes": axes,
        "profiles": profiles, "sections": sections, "material": material,
        "physical": physical, "member_sections": member_sections,
    }


def nodal_loads(model, case):
    tables = model["tables"]
    pattern, = [r for r in tables["CASE - STATIC 1 - LOAD ASSIGNMENTS"] if r["Case"] == case]
    load_name = pattern["LoadName"]
    multiplier, = [number(r, "SelfWtMult") for r in tables["LOAD PATTERN DEFINITIONS"]
                   if r["LoadPat"] == load_name]
    loads = defaultdict(lambda: np.zeros(6))
    applied = {}
    for row in tables["JOINT LOADS - FORCE"]:
        if row["LoadPat"] != load_name:
            continue
        if row["CoordSys"] != "GLOBAL":
            raise ValueError("Expected GLOBAL SAP nodal loads.")
        tag = model["node_tags"][row["Joint"]]
        vector = np.array([number(row, k, 0) for k in ("F1", "F2", "F3", "M1", "M2", "M3")])
        applied[tag] = tuple(vector)
        loads[tag] += vector
    weight = 0.0
    nodes = model["G"]["nodes"]
    for i, j in model["frames"]:
        key = edge(i, j)
        span = math.dist(nodes[i], nodes[j])
        line_load = model["sections"][key]["w_kN_per_m"] * multiplier
        axis = model["axes"][key][0]
        q = np.array([0., 0., -line_load])
        moment = np.cross(axis, q) * span**2 / 12
        force = q * span / 2
        loads[i] += np.r_[force, moment]
        loads[j] += np.r_[force, -moment]
        weight += line_load * span
    return {n: tuple(map(float, v)) for n, v in loads.items()}, applied, weight


def write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow(fields)
        writer.writerows(rows)


def export_import(model, out):
    labels, sections = model["labels"], model["sections"]
    write_rows(out / "nodes.csv", ("opensees_node", "sap_joint", "x_m", "y_m", "z_m", "restraints"),
               ((n, labels[n], *xyz, "".join(map(str, model["fixed"].get(n, (0,) * 6))))
                for n, xyz in model["G"]["nodes"].items()))
    write_rows(out / "members.csv", ("i", "j", "section", "family", "grade", "fy_MPa", "gap_mm", "sap_frames"),
               ((labels[i], labels[j], s["name"], s["section_family"], s["grade"], s["fyk"] / 1000,
                 s["gap_m"] * 1000, " ".join(model["frame_ids"][edge(a, b)] for a, b in zip(chain, chain[1:])))
                for (i, j), chain in model["physical"].items() for s in (sections[edge(*chain[:2])],)))
    write_rows(out / "fiber_sections.csv", ("section", "family", "grade", "A_m2", "Iy_m4", "Iz_m4",
               "J_m4", "Iw_m6", "gap_mm", "angle_deg"),
               ((s["name"], s["section_family"], s["grade"], s["A"], s["Iy"], s["Iz"], s["J"], s["Iw"],
                 1000 * s["gap_m"], math.degrees(s["principal_angle"])) for s in model["profiles"].values()))
    export_dxf(model["G"], {"members": model["frames"]}, path=str(out / "geom_mesh.dxf"), print_summary=False)
    plot_section_assignment_plan(
        model["G"], {"members": list(model["physical"])},
        {key: {"name": s["section_family"]} for key, s in model["member_sections"].items()},
        title="Famiglie di sezione", save_path=out / "section_assignment_plan.png", show=False,
    )
    representatives = {}
    for section in sorted(model["profiles"].values(), key=lambda s: (s["gap_m"], s["A"]), reverse=True):
        representatives.setdefault(section["section_family"], section)
    ordered = [representatives[key] for key in ("L", "2L", "4L") if key in representatives]
    fig, panels = plt.subplots(1, len(ordered), figsize=(3.25 * len(ordered), 3.4), squeeze=False)
    for ax, section in zip(panels[0], ordered):
        for patch in section["fiber_patch_specs"]:
            points = 1000 * np.array(patch["points"])
            ax.add_patch(Polygon(points[:, ::-1], closed=True, facecolor="#8daec5", edgecolor="#284153"))
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_title(section["name"])
        ax.set_xlabel("z locale [mm]")
        ax.set_ylabel("y locale [mm]")
        ax.grid(alpha=0.2)
    fig.tight_layout()
    save_figures([fig], [out / "fiber_sections.png"])
    plt.close("all")


def create_domain(model, nonlinear):
    writer = PyWriter()
    writer.add(init_model())
    G, frames, sections, material = (model[k] for k in ("G", "frames", "sections", "material"))
    writer.add(define_nodes(G, 6)[0])
    for n, dofs in model["fixed"].items():
        ops.fix(n, *dofs)
        writer.add(f"ops.fix({n}, {', '.join(map(str, dofs))})")
    if nonlinear:
        commands, data = fb_H_ele(
            G, {"members": frames}, material, section_by_member=sections, transf_type="Corotational",
            subdivide=1, lp_ratio=0.1, print_ops=False, print_summary=False,
        )
        writer.add(commands)
    else:
        data = {"ele_tags": list(range(1, len(frames) + 1))}
        for tag, (i, j) in enumerate(frames, 1):
            s = sections[edge(i, j)]
            trans = ("PDelta", tag, *s["beam_vecxz"])
            beam = ("elasticBeamColumn", tag, i, j, s["A"], material["E"], material["G"],
                    s["J"], s["Iy"], s["Iz"], tag)
            ops.geomTransf(*trans)
            ops.element(*beam)
            writer.add(f"ops.geomTransf{trans!r}")
            writer.add(f"ops.element{beam!r}")
    by_edge = {edge(*pair): tag for pair, tag in zip(frames, data["ele_tags"])}
    data["seg_to_etag"] = by_edge
    data["force_response"] = "localForce"
    data["member_nodechains"] = model["physical"]
    data["member_subele_tags"] = {
        key: [by_edge[edge(i, j)] for i, j in zip(chain, chain[1:])]
        for key, chain in model["physical"].items()
    }
    data["local_instability"] = {
        key: {"i": chain[0], "j": chain[-1], "m": chain[2], "subEles": data["member_subele_tags"][key]}
        for key, chain in model["physical"].items()
    }
    return writer, data


def apply_loads(loads, writer):
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    writer.add('ops.timeSeries("Linear", 1)\nops.pattern("Plain", 1, 1)')
    for tag, load in sorted(loads.items()):
        if any(load):
            ops.load(tag, *load)
            writer.add(f"ops.load{(tag, *load)!r}")


def read_case(model, case):
    monitor_cfg, = [r for r in model["tables"]["CASE - STATIC 2 - NONLINEAR LOAD APPLICATION"]
                    if r["Case"] == case]
    load_cfg, = [r for r in model["tables"]["CASE - STATIC 1 - LOAD ASSIGNMENTS"] if r["Case"] == case]
    if monitor_cfg["LoadApp"] != "Full Load" or monitor_cfg["MonitorDOF"] != "U3":
        raise ValueError(f"Unexpected SAP pushdown settings in {case}.")
    return load_cfg["LoadName"], number(load_cfg, "LoadSF"), model["node_tags"][monitor_cfg["MonitorJt"]]


def save_figures(figures, paths):
    for figure, path in zip(figures, paths):
        figure.savefig(path, dpi=250, bbox_inches="tight")
        plt.close(figure)


def write_state(out, value):
    out.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_case(model, case, out, *, step, max_load, skip_buckling=False):
    out.mkdir(parents=True, exist_ok=True)
    G, material = model["G"], model["material"]
    mesh = {"members": list(model["physical"])}
    section_map = model["member_sections"]
    pattern, target, control_node = read_case(model, case)
    target = target if max_load is None else min(target, max_load)
    loads, applied, self_weight = nodal_loads(model, pattern)
    total_fz = sum(v[2] for v in loads.values())
    state = {"input_file": str(model["input"]), "sap_case": case, "pattern": pattern,
             "sap_monitor": model["labels"][control_node], "members": len(section_map),
             "sections_by_family": dict(Counter(s["section_family"] for s in section_map.values())),
             "segments": len(model["frames"]), "nodes": len(G["nodes"]),
             "supports": len(model["fixed"]), "grade": material["name"], "fy_MPa": material["fyk"] / 1000,
             "unit_weight_kN_m3": material["unit_weight"], "weight_kN": self_weight,
             "applied_Fz_kN": sum(v[2] for v in applied.values()), "reference_Fz_kN": total_fz,
             "target_LF": target}
    print(f"{model['input'].name} {case} | {state['members']} members | {state['segments']} segments "
          f"| Fz_ref={total_fz:.3f} kN | monitor {state['sap_monitor']}", flush=True)
    plot_nodal_load_map(G, applied, filename=str(out / "applied_load_map.png"), show=False)
    writer, data = create_domain(model, nonlinear=False)
    if not skip_buckling:
        K0, _ = get_tangent_stiffness()
    apply_loads(loads, writer)
    commands, ok = run_elastic_static_analysis(
        set_load_const=False, print_ops=False, algorithm="Newton", tol=1e-6, max_iter=40,
        system="UmfPack",
    )
    if ok != 0:
        raise RuntimeError(f"Elastic reference case {case} returned {ok}.")
    writer.add(commands)
    writer.save(out / "opensees_EL_model_export.py")
    ops.reactions()
    reaction = sum(ops.nodeReaction(n, 3) for n in model["fixed"])
    if not math.isclose(reaction, -total_fz, abs_tol=0.001):
        raise ValueError(f"Vertical reaction {reaction} kN does not balance {total_fz} kN.")
    state.update(reference_Rz_kN=reaction, reference_Uz_mm=1000 * ops.nodeDisp(control_node, 3))
    result = extract_results(G, mesh, ele_data=data, ndf=6, uz_dof=3, uz_ref=1.0)
    plot_nodal_displacement_plan(G, result["disp"], M=mesh, save_path=out / "nodal_displacement_plan.png",
                                 component="uz", show=False)
    write_force_report(result["ele_forces"], filepath=str(out / "force_report.txt"))
    write_member_force_report(result["ele_forces"], ele_data=data, filepath=str(out / "member_force_report.txt"))
    checks, dcr, _, _ = run_ec3_check(
        G, data, result["ele_forces"], material, section_by_member=section_map,
        gamma_M0=1.05, gamma_M1=1.05, gamma_M2=1.25, alpha_LT=0.76,
        print_summary=False, save_txt=str(out / "checks.txt"),
        plot_dcr=True, plot_show=False, plot_save_path=str(out / "DCR.png"),
    )
    plot_ec3_dcr_plan(G, mesh, checks, save_path=out / "DCR_plan.png", show=False)
    state["reference_dcr_max"] = dcr
    if not skip_buckling:
        lam, vec = linear_buckling_sparse(K0, n_modes=5)
        del K0
        modes = vectors_to_modes(vec, 6)
        plot_buckling_modes(G, {"members": model["frames"]}, modes, lam=lam, mode_index=list(range(1, len(lam) + 1)),
                            show=False, save=True, out_dir=str(out), n_curve_points=4)
        mr, _ = merchant_rankine_factors_from_results(dcr, lam, n_modes=len(lam))
        state["buckling_factors"] = lam.tolist()
        state["merchant_rankine_factors"] = mr
    write_state(out / "summary.json", state)
    plt.close("all")

    writer, data = create_domain(model, nonlinear=True)
    extra_labels = ("Node 30", "Node 35", "Node 110")
    extra_tags = [model["node_tags"][label] for label in extra_labels]
    data["extra_monitor_nodes"] = extra_tags
    apply_loads(loads, writer)
    writer.save(out / "opensees_GMNA_model_export.py")
    hist, summary = run_gmna_force_control(
        G, mesh, data, loads, pattern_tag=1, control_node=control_node, control_dof=3,
        dLambda=step, n_steps=math.ceil(target / step), LF_max=target,
        test=("NormUnbalance", 1e-5, 50), algorithm=("Newton",), system="UmfPack", numberer="AMD",
        T_fiber_ele="HingeRadau", fiber_strain_col=4, fiber_chunk_size=5,
        fy=material["fyk"], E=material["E"], monitor_fibers=True,
        print_ops=False, print_step_info=True, print_every=20, writer=writer,
        keyboard_abort=False, ctrlc_abort=False, record_local_response=True,
        force_log_prefix=str(out / "GMNA_solver"),
    )
    writer.save(out / "opensees_GMNA_model_export.py")
    converged = [r for r in hist if r["ok"] == 0]
    last = converged[-1]
    if len(converged) < 2:
        raise RuntimeError(f"No nonzero converged pushdown step in {case}.")

    labels = model["labels"]
    element_frames = {tag: model["frame_ids"][key] for key, tag in data["seg_to_etag"].items()}
    write_rows(out / "element_map.csv", ("opensees_element", "sap_frame", "sap_joint_i", "sap_joint_j"),
               ((tag, element_frames[tag], labels[i], labels[j])
                for tag, (i, j) in zip(data["ele_tags"], model["frames"])))
    write_rows(out / "GMNA_history.csv", ("step", "ok", "LF", "Fz_kN", "Uz_mm", "eps_abs_max",
               "eps_abs_minmax", "eps_max_over_eps_y", "eps_minmax_over_eps_y", "sap_frame_at_max",
               "fiber_section_at_max", "new_onset_sap_frames", "new_full_sap_frames",
               *(f"Uz_{label.replace(' ', '_')}_mm" for label in extra_labels)),
               ((r["step"], r["ok"], r["LF"], r["Ftot"], 1000 * r["Uz"], r["eps_abs_max"], r["eps_abs_minmax"],
                 r["eps_max_over_eps_limit"], r["eps_minmax_over_eps_limit"],
                 element_frames.get((r["info_eps_abs_max"] or {}).get("ele")),
                 (r["info_eps_abs_max"] or {}).get("sec"),
                 " ".join(element_frames[e] for e in r["plastic_onset_new"]),
                 " ".join(element_frames[e] for e in r["plastic_full_new"]),
                 *(1000 * r["extra_Uz"][tag] for tag in extra_tags))
                for r in hist))
    postprocess_local_instability(
        hist=hist, summary=summary, N_use="abs", drop_ratio=0.08, drop_consec=3, d_tol=1e-4,
        dU_eps=1e-5, energy_consec=4, decision_rule="either",
        active_methods=("pdrop_dend", "pdrop_dmid", "energy"), N_peak_min_abs=5.,
        N_peak_min_ratio_global=0.05, d_event_min=1e-4, rb_tol=0.02,
        out_dir=str(out), plot_member_curves=True, plot_member_curves_max=1,
        plot_member_curves_add_raw=True, plot_energy_maps=False, ele_data=data, show_plots=False,
    )
    plot_gmna_results(hist, 1.0, material["fyk"], material["E"], show=False, out_dir=str(out), save_prefix="GMNA")
    save_gmna_history_txt(hist, 1.0, filename=out / "GMNA_history.txt")
    deformation = plot_deformed_mesh_mpl(
        G, mesh, sf=20, ele_data=data, unstable_ele_tags=summary.get("unstable_ele_tags"),
        plastic_onset_ele_tags=summary.get("plastic_onset_ele_tags"),
        plastic_full_ele_tags=summary.get("plastic_full_ele_tags"),
    )
    force_figure = plt.figure()
    plot_deformed_mesh_tension_compression_mpl(
        G, mesh, sf=20, ele_data=data, ax=force_figure.add_subplot(111, projection="3d"), N0=1e-2,
    )
    save_figures([deformation.figure, force_figure],
                 [out / "deformed_shape.png", out / "tension_compression_shape.png"])
    if hist[0].get("local_post_nd"):
        plot_gmna_vs_local_buckling_normalized(hist, show=False, out_dir=str(out))
    if not skip_buckling:
        plot_merchant_rankine_comparison(
            dcr_max=dcr, lam=lam, merchant_rankine_factors=mr, lf_nonlinear=last["LF"],
            show=False, save_path=str(out / "Merchant_Rankine_comparison.png"),
        )
    state.update(last_LF=last["LF"], final_Fz_kN=last["Ftot"], final_Uz_mm=1000 * last["Uz"],
                 final_eps_abs_max=last["eps_abs_max"], final_eps_abs_minmax=last["eps_abs_minmax"],
                 max_eps_abs=max(r["eps_abs_max"] or 0.0 for r in converged),
                 max_eps_utilization=max(r["eps_max_over_eps_limit"] or 0.0 for r in converged),
                 first_yield_LF=next((r["LF"] for r in converged if r["plastic_onset_new"]), None),
                 converged_steps=summary["n_converged_steps"], ok_last=summary["ok_last"],
                 termination=summary.get("termination_reason", "unknown"))
    write_state(out / "summary.json", state)
    plt.close("all")
    print(f"{case} | last converged LF {last['LF']:.4f} | Uz {state['final_Uz_mm']:.2f} mm"
          f" | {state['termination']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=("PD_LC1", "PD_LC2"), action="append")
    parser.add_argument("--step", type=float, default=0.005)
    parser.add_argument("--max-load", type=float)
    parser.add_argument("--skip-buckling", action="store_true")
    args = parser.parse_args()
    model = read_model(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    export_import(model, args.output)
    for case in args.case or ("PD_LC1", "PD_LC2"):
        run_case(model, case, args.output / case, step=args.step, max_load=args.max_load,
                 skip_buckling=args.skip_buckling)


if __name__ == "__main__":
    main()
