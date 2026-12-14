"""Screen the saved gridshell Pareto designs for axial torsional buckling."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from math import isclose
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ec3_torsional_buckling import (
    OPEN_ANGLE_FAMILIES,
    angle_compression_buckling,
    compression_resistance,
    open_angle_geometry,
)


ROOT = Path(__file__).resolve().parent
CASES = (
    ("barrel", "NEW", 10, "new_config.json"),
    ("barrel", "Corr", 10, "barrel_corr_resume_gen_10.json"),
    ("dome", "NEW", 8, "new_config.json"),
    ("dome", "Corr", 8, "corr_config.json"),
    ("hypar", "NEW", 17, "new_config.json"),
    ("hypar", "Corr", 17, "corr_config.json"),
)
FAMILIES = OPEN_ANGLE_FAMILIES


def case_directory(geometry, condition):
    return ROOT / (f"Output_{geometry}_Corr" if condition == "Corr" else f"output_{geometry}_NEW")


def read_rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write_rows(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def require_close(reproduced, saved, name, *, abs_tol=1e-10):
    if not isclose(float(reproduced), float(saved), rel_tol=1e-8, abs_tol=abs_tol):
        raise ValueError(f"{name}: rebuilt {reproduced}, archived {saved}")


def check_member(section, old_check):
    axial = float(old_check["N_compression"])
    area = float(section["A"])
    fy = float(old_check["fyk"])
    gamma = float(old_check["gamma_M1"])
    if section["section_family"] == "L":
        inertias, _ = open_angle_geometry(section)
        require_close(inertias[0], min(section["Iuu"], section["Ivv"]), "minor principal inertia", abs_tol=1e-16)
        require_close(inertias[1], max(section["Iuu"], section["Ivv"]), "major principal inertia", abs_tol=1e-16)
    span = float(old_check["L_0"])
    angle = dict(section, It=float(old_check["It"]), section_class=int(old_check["section_class"]))
    properties = dict(
        E=float(old_check["E"]), G=float(old_check["G"]), length=span, fy=fy, gamma_m1=gamma,
    )
    nominal = angle_compression_buckling(angle, Iw=float(old_check["Iw"]), **properties)
    no_warping = angle_compression_buckling(angle, Iw=0.0, **properties)
    old_flexural = max(old_check["checks"]["DCR_c_b_y"], old_check["checks"]["DCR_c_b_z"])
    return {
        "section_name": section["name"],
        "section_family": section["section_family"],
        "area_m2": area,
        "effective_length_m": span,
        "N_Ed_kN": axial,
        "Ncr_F1_kN": nominal["Ncr_F1"],
        "Ncr_F2_kN": nominal["Ncr_F2"],
        "Ncr_T_kN": nominal["Ncr_T"],
        "Ncr_TF_kN": nominal["Ncr_TF"],
        "Ncr_T_or_TF_Iw0_kN": no_warping["Ncr_T_or_TF"],
        "buckling_curve_T": nominal["buckling_curve_T"],
        "alpha_T": nominal["alpha_T"],
        "alpha_z_original": old_check["alpha_z"],
        "fy_MPa": fy / 1000.0,
        "gamma_M1": gamma,
        "lambda_bar_T": nominal["lambda_bar_T"],
        "chi_T": nominal["chi_T"],
        "Nb_T_Rd_kN": nominal["Nb_T_RD"],
        "DCR_flexural_original": old_flexural,
        "DCR_member_original": old_check["dcr"],
        "DCR_T": axial / nominal["Nb_T_RD"],
        "DCR_T_Iw0": axial / no_warping["Nb_T_RD"],
    }


def run_worker(task, destination):
    geometry, condition, generation, config_name = CASES[task]
    label = f"{geometry}_{condition}"
    case_dir = case_directory(geometry, condition)
    runtime_dir = case_dir / "runtime"
    setup = destination / (label + "_setup")
    setup.mkdir()
    sys.path.insert(0, str(runtime_dir))
    os.chdir(runtime_dir)
    sys.argv = [__file__, "--batch-config", str(case_dir / config_name), "--output-dir", str(setup)]
    from Merchant_Rankine import merchant_rankine_factor
    from saved_pareto_loader import load_saved_pareto_front
    from saved_pareto_runtime import SavedParetoRuntime

    pareto, _, names = load_saved_pareto_front(output_dir=str(case_dir))
    archive = {int(row["candidate_id"]): row for row in read_rows(case_dir / "pareto_candidate_metrics.csv")}
    runtime = SavedParetoRuntime(output_dir=str(setup), objective_names=names, unitled_path=str(runtime_dir / "unitled.py"))
    if condition == "Corr":
        if Path(runtime.ctx.reuse_csv_path).read_bytes() != (case_dir / "Database_reuse_corroded.csv").read_bytes():
            raise ValueError("Rebuilt stock differs from the archived corroded stock.")
    candidate_rows = []
    member_rows = []
    for rank, saved in enumerate(pareto, 1):
        cid = int(saved.meta["candidate_id"])
        original = archive[cid]
        rebuilt = runtime.reconstruct_evaluation(saved)
        if not rebuilt.feasible or not int(original["feasible"]):
            raise ValueError(f"{label} {cid}: original feasibility could not be reproduced.")
        for field in ("pi_mass", "pi_ec", "pi_cost", "dcr_max", "merchant_rankine"):
            require_close(rebuilt.objectives[field], original[field], f"{label} {cid} {field}")
        old_sections = case_dir / f"pareto_material_takeoffs_gen_{generation:02d}" / f"pareto_{rank:03d}_candidate_{cid}_reused"
        takeoff = {
            tuple(sorted((int(r["member_i"]), int(r["member_j"])))): r
            for r in read_rows(old_sections / "sections_reused_used.csv", ";")
        }
        meta = {"geometry": geometry, "condition": condition, "pareto_rank": rank, "candidate_id": cid}
        verified = []
        for key, old_check in rebuilt.final_state["ec3_results"].items():
            section = rebuilt.section_by_member[key]
            if section["section_family"] not in FAMILIES:
                continue
            record = takeoff.pop(key)
            if section["name"] != record["section_name"]:
                raise ValueError(f"{label} {cid} member {key}: rebuilt section name mismatch.")
            for prop in ("A", "Iy", "Iz", "h", "b", "tw", "tf", "It", "Iw"):
                require_close(section[prop], record[prop], f"{label} {cid}, member {key}, {prop}", abs_tol=1e-20)
            if float(old_check["N_compression"]) <= 0.0:
                continue
            result = check_member(section, old_check)
            verified.append({**meta, "member_i": key[0], "member_j": key[1], **result})
        if takeoff:
            raise ValueError(f"{label} {cid}: archived assignments missing from the rebuilt model.")

        worst = max(verified, key=lambda row: row["DCR_T"], default=None)
        dcr_t = worst["DCR_T"] if worst else 0.0
        dcr_bound = max((row["DCR_T_Iw0"] for row in verified), default=0.0)
        dcr_old = float(original["dcr_max"])
        dcr_updated = max(dcr_old, dcr_t)
        dcr_updated_bound = max(dcr_old, dcr_bound)
        eigenvalue = float(rebuilt.meta["merchant_rankine_lambda"])
        mr_updated = merchant_rankine_factor(dcr_max=dcr_updated, linear_buckling_factor=eigenvalue)
        mr_updated_bound = merchant_rankine_factor(dcr_max=dcr_updated_bound, linear_buckling_factor=eigenvalue)
        dcr_limit = float(original["ga_dcr_limit_used"])
        mr_limit = float(original["ga_merchant_rankine_min_used"])
        candidate_rows.append({
            **meta,
            "angles_compressed": len(verified),
            "governing_T_member": f'{worst["member_i"]}-{worst["member_j"]}' if worst else "",
            "governing_T_section": worst["section_name"] if worst else "",
            "DCR_original_max": dcr_old,
            "DCR_T_max": dcr_t,
            "DCR_T_max_Iw0": dcr_bound,
            "DCR_rechecked_max": dcr_updated,
            "DCR_rechecked_max_Iw0": dcr_updated_bound,
            "MR_original": float(original["merchant_rankine"]),
            "MR_rechecked": mr_updated,
            "MR_rechecked_Iw0": mr_updated_bound,
            "DCR_limit": dcr_limit,
            "MR_limit": mr_limit,
            "feasible_rechecked": dcr_updated <= dcr_limit and mr_updated >= mr_limit,
            "feasible_rechecked_Iw0": dcr_updated_bound <= dcr_limit and mr_updated_bound >= mr_limit,
        })
        member_rows.extend(verified)
        print(f"{label} {rank}/{len(pareto)} candidate {cid}: DCR_T={dcr_t:.4f}, Iw=0 {dcr_bound:.4f}", flush=True)

    write_rows(destination / f"{label}_candidate.csv", candidate_rows)
    write_rows(destination / f"{label}_member.csv", member_rows)


def add_stock_grade_checks(candidate_rows, member_rows):
    """Recalculate the added check using the recorded uniform stock grade."""
    grades = {}
    for geometry, condition, *_ in CASES:
        filename = "Database_reuse_corroded.csv" if condition == "Corr" else "runtime/Database_reuse_2.csv"
        values = {float(row["Grade"]) for row in read_rows(case_directory(geometry, condition) / filename, ";")}
        if len(values) != 1:
            raise ValueError(f"{geometry} {condition}: the stock grade must be uniform for this comparison.")
        grades[(geometry, condition)] = values.pop()

    maxima = {}
    for row in member_rows:
        key = (row["geometry"], row["condition"])
        critical = min(float(row["Ncr_T_kN"]), float(row["Ncr_TF_kN"] or "inf"))
        area = float(row["area_m2"])
        inputs = dict(area=area, fy=1000.0 * grades[key], gamma_m1=float(row["gamma_M1"]), alpha=float(row["alpha_T"]))
        _, _, resistance = compression_resistance(critical, **inputs)
        _, _, resistance_no_iw = compression_resistance(float(row["Ncr_T_or_TF_Iw0_kN"]), **inputs)
        axial = float(row["N_Ed_kN"])
        dcr = axial / resistance
        dcr_bound = axial / resistance_no_iw
        row.update(stock_grade_MPa=grades[key], DCR_T_stock_grade=dcr, DCR_T_Iw0_stock_grade=dcr_bound)
        candidate = (*key, row["candidate_id"])
        prev, prev_bound = maxima.get(candidate, (0.0, 0.0))
        maxima[candidate] = max(prev, dcr), max(prev_bound, dcr_bound)

    for row in candidate_rows:
        key = (row["geometry"], row["condition"])
        dcr, bound = maxima.get((*key, row["candidate_id"]), (0.0, 0.0))
        row.update(stock_grade_MPa=grades[key], DCR_T_max_stock_grade=dcr, DCR_T_max_Iw0_stock_grade=bound)


def run_all(output_dir):
    scratch_root = ROOT / ".opstool.output"
    scratch_root.mkdir(exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="ec3_torsional_", dir=scratch_root))
    print(f"Worker logs: {scratch}", flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", MPLBACKEND="Agg")
    def launch(task):
        geometry, condition, _, _ = CASES[task]
        label = f"{geometry}_{condition}"
        log = scratch / f"{label}.log"
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", str(task), str(scratch)]
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f"{label}: see {log}")
        print(f"{label} complete", flush=True)
        return label

    with ThreadPoolExecutor(max_workers=len(CASES)) as executor:
        labels = list(executor.map(launch, range(len(CASES))))
    candidates = [row for label in labels for row in read_rows(scratch / f"{label}_candidate.csv")]
    members = [row for label in labels for row in read_rows(scratch / f"{label}_member.csv")]
    add_stock_grade_checks(candidates, members)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(output_dir / "soluzioni.csv", candidates)
    write_rows(output_dir / "aste_in_compressione.csv", members)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs_ai" / "verifica_instabilita_flesso_torsionale_ec3")
    parser.add_argument("--worker", nargs=2, metavar=("INDEX", "SCRATCH"))
    args = parser.parse_args()
    if args.worker:
        run_worker(int(args.worker[0]), Path(args.worker[1]).resolve())
    else:
        run_all(args.out.resolve())
