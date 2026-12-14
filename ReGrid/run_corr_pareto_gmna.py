"""Run GMNA on the archived Corr candidates with stock grades or uniform S355."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import csv
from datetime import datetime
from functools import partial
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
CASES = {
    "barrel": (10, "barrel_corr_resume_gen_10.json"),
    "dome": (8, "corr_config.json"),
    "hypar": (17, "corr_config.json"),
}
INTEGRATION = "HingeRadauTwo"
HINGE_RATIO = 0.5
UNIFORM_STEEL_FLAG = "--uniform-s355"


def read_csv(path, separator=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=separator))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def load_updated_module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def case_directory(geometry):
    return ROOT / f"Output_{geometry}_Corr"


def row_key(row):
    return tuple(sorted((int(row["member_i"]), int(row["member_j"]))))


def grade_table(path, stock_steel_properties):
    grades = {}
    for row_num, row in enumerate(read_csv(path, ";"), 2):
        thickness = max(float(row[axis].replace(",", ".")) for axis in ("tf_original", "tw_original")) * 10
        props = stock_steel_properties(row["Grade"], thickness)
        grades[f"{row['Name']}__{row_num:04d}"] = props
    return grades


def validate_sections_and_assign_grades(evaluation, takeoff, original_stock, materials, destination, uniform_s355):
    grades = {} if uniform_s355 else grade_table(original_stock, materials.stock_steel_properties)
    records = {row_key(row): row for row in read_csv(takeoff / "sections_reused_used.csv", ";")}
    new = {row_key(row): row for row in read_csv(takeoff / "sections_new_used.csv", ";")}
    reused_members = {tuple(sorted(entry["member"])) for entry in evaluation.reuse_result["reused_records"]}
    if reused_members != records.keys() or (records.keys() | new.keys()) != evaluation.section_by_member.keys():
        raise RuntimeError("The reconstructed member assignments differ from the archive.")
    counts = Counter()
    for key, row in (records | new).items():
        section = evaluation.section_by_member[key]
        if section["name"] != row["section_name"]:
            raise RuntimeError(f"Member {key} has a different section from the archive.")
        for field in ("A", "Iy", "Iz", "It", "Iw"):
            archived = row.get(field)
            if archived and not math.isclose(float(section[field]), float(archived), rel_tol=1e-8, abs_tol=1e-20):
                raise RuntimeError(f"Member {key} has a different {field} from the archive.")
        if uniform_s355:
            section.update(grade="S355", fyk=355000.0, fy=355000.0)
        elif key in records:
            components = []
            for label in row["stock_label"].split(";"):
                name, index = re.sub(r"^(CUT_)+", "", label).split("__", 1)
                components.append(grades[f"{name}__{index.split('_', 1)[0]}"])
            section.update(min(components, key=lambda prop: prop["fyk"]))
        counts[float(section.get("fyk", 355000)) / 1000] += 1
    steel = {
        "new_fy_MPa": 355.0,
        "members_by_fy_MPa": dict(counts),
        "reused_members": len(records),
    }
    if uniform_s355:
        steel["reused_fy_MPa"] = 355.0
    else:
        steel["stock_grade_source"] = str(original_stock)
    write_json(destination / "steel.json", steel)


def run_candidate(geometry, rank, candidate, destination, uniform_s355):
    source = case_directory(geometry)
    runtime_dir = source / "runtime"
    generation, config_name = CASES[geometry]
    sys.path.insert(0, str(runtime_dir))
    with tempfile.TemporaryDirectory(prefix=f"gmna_corr_{geometry}_{candidate}_",
                                     ignore_cleanup_errors=True) as temp, ExitStack() as cleanup:
        run_cwd = Path(temp)
        cleanup.callback(os.chdir, Path.cwd())
        os.chdir(run_cwd)
        config = read_json(source / config_name)
        config.update(corrosion_enabled=False, reuse_corrosion_apply_to_database=False)
        (run_cwd / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for name in ("sections_1.csv", "sections.csv"):
            shutil.copyfile(runtime_dir / name, run_cwd / name)
        shutil.copyfile(source / "Database_reuse_corroded.csv", run_cwd / "Database_reuse_2.csv")
        sys.argv = [__file__, "--batch-config", str(run_cwd / "config.json"),
                    "--output-dir", str(run_cwd / "setup")]
        materials = load_updated_module("materials")
        load_updated_module("OS_fiber_monitor")
        gmna_hinge = load_updated_module("OS_hinge_radau")
        cleanup.callback(gmna_hinge.ops.logFile, os.devnull, "-noEcho")
        gmna_control = load_updated_module("OS_pushdown")
        load_updated_module("OS_pushdown_plot")
        load_updated_module("OS_EC3_structuralcheck")
        from saved_pareto_loader import load_saved_pareto_front
        from saved_pareto_runtime import SavedParetoRuntime

        front, _, names = load_saved_pareto_front(output_dir=str(source))
        saved = front[rank - 1]
        if int(saved.meta["candidate_id"]) != candidate:
            raise RuntimeError(f"Pareto rank {rank} does not match candidate {candidate}.")
        runtime = SavedParetoRuntime(
            output_dir=str(run_cwd / "setup"), objective_names=names, unitled_path=str(runtime_dir / "unitled.py")
        )
        evaluation = runtime.reconstruct_evaluation(saved)
        archived, = [r for r in read_csv(source / "pareto_candidate_metrics.csv") if int(r["candidate_id"]) == candidate]
        for field in ("pi_mass", "pi_cost", "pi_ec", "dcr_max", "merchant_rankine"):
            if not math.isclose(evaluation.objectives[field], float(archived[field]), rel_tol=1e-8, abs_tol=1e-10):
                raise RuntimeError(f"Candidate {candidate} differs from its archived {field}.")
        if not evaluation.feasible:
            raise RuntimeError(f"Candidate {candidate} did not reproduce its archived feasibility.")
        takeoff = source / f"pareto_material_takeoffs_gen_{generation:02d}" / f"pareto_{rank:03d}_candidate_{candidate}_reused"
        validate_sections_and_assign_grades(
            evaluation, takeoff, source / "Database_reuse_corroded.csv", materials, destination, uniform_s355,
        )

        namespace = runtime.namespace

        def build_hinges(*args, **kwargs):
            kwargs.update(lp_ratio=HINGE_RATIO, integration=INTEGRATION)
            return gmna_hinge.fb_H_ele(*args, **kwargs)

        def run_force(*args, **kwargs):
            kwargs.update(T_fiber_ele=INTEGRATION, keyboard_abort=False, ctrlc_abort=False,
                          print_every=20, force_log_prefix=str(destination / "GMNA_solver"))
            history, summary = gmna_control.run_gmna_force_control(*args, **kwargs)
            valid = [step for step in history if step["ok"] == 0 and step["step"] > 0]
            if not valid:
                raise RuntimeError("No nonzero load step converged.")
            last = valid[-1]
            write_json(destination / "solver_result.json", {
                "converged_steps": len(valid),
                "last_converged_LF": last["LF"],
                "last_converged_Uz_m": last["Uz"],
                "last_converged_F_kN": last["Ftot"],
                "last_step_code": summary["ok_last"],
                "termination": summary["termination_reason"],
            })
            with (destination / "GMNA_fiber_history.csv").open("w", newline="", encoding="utf-8-sig") as file:
                headers = ["step", "ok", "LF", "Uz", "eps_abs_max", "eps_abs_minmax",
                           "eps_max_over_eps_limit", "eps_minmax_over_eps_limit"]
                writer = csv.DictWriter(file, fieldnames=headers, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(history)
            return history, summary

        namespace.update(
            T_fiber_ele=INTEGRATION, fb_H_ele=build_hinges, run_gmna_force_control=run_force,
            mat2=materials.define_material(("steel01", 355000, 210000000, 80000000, 0), name="M2"),
        )
        print(f"{geometry} | rank {rank} | candidate {candidate} | validated against the archive", flush=True)
        print(namespace["_run_candidate_gmna_from_evaluation"](evaluation, rank - 1, str(destination)), flush=True)

        if uniform_s355:
            report = dict(line.split(" = ") for line in (destination / "Merchant_Rankine.txt").read_text().splitlines())
            archived_dcr, archived_mr = float(archived["dcr_max"]), float(archived["merchant_rankine"])
            dcr, mr = float(report["DCRmax"]), float(report["Merchant-Rankine factor"])
            if not (math.isclose(dcr, archived_dcr, rel_tol=0.0, abs_tol=5.1e-7)
                    and math.isclose(mr, archived_mr, rel_tol=0.0, abs_tol=5.1e-7)):
                raise RuntimeError(f"S355 report for candidate {candidate} differs from its archived DCR or MR.")
            path = destination / "solver_result.json"
            result = read_json(path)
            result.update(
                dcr_max_s355=dcr,
                linear_buckling_factor=float(report["Linear buckling factor (first)"]),
                mr1_s355=mr,
                mr1_archived=archived_mr,
            )
            write_json(path, result)


def write_progress(target, jobs, uniform_s355):
    keys = ("geometry", "rank", "candidate", "status", "converged_steps", "last_converged_LF",
            "last_converged_Uz_m", "last_converged_F_kN", "last_step_code", "termination", "run_directory")
    if uniform_s355:
        keys += ("dcr_max_s355", "linear_buckling_factor", "mr1_s355", "mr1_archived")
    path = target / "riepilogo.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, keys, delimiter=";", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(jobs)
    temp.replace(path)


def execute_job(target, job, uniform_s355):
    sub = target / job["run_directory"]
    sub.mkdir(parents=True, exist_ok=True)
    stamp = sub / "status.json"
    write_json(stamp, {"status": "running", "started": datetime.now().astimezone().isoformat(timespec="seconds")})
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", job["geometry"],
               str(job["rank"]), str(job["candidate"]), str(sub)]
    if uniform_s355:
        command.append(UNIFORM_STEEL_FLAG)
    with (sub / "execution.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode == 0:
        outcome = {"status": "complete", **read_json(sub / "solver_result.json")}
    else:
        outcome = {"status": "failed", "process_code": result.returncode}
    write_json(stamp, outcome)
    return outcome


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, geometry, rank, candidate, destination, *worker_flags = sys.argv
        run_candidate(geometry, int(rank), int(candidate), Path(destination), UNIFORM_STEEL_FLAG in worker_flags)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(UNIFORM_STEEL_FLAG, action="store_true",
                        help="Use 355 MPa for every member, matching the archived optimization.")
    parser.add_argument("--retry-failed", action="store_true",
                        help="Retry only recorded failures, without writing the shared batch CSV.")
    args = parser.parse_args()
    default_dir = "outputs_pareto_GMNA_Corr_S355" if args.uniform_s355 else "outputs_pareto_GMNA_Corr"
    target = (args.output_dir or ROOT / default_dir).resolve()
    settings_path = target / "settings.json"
    if settings_path.is_file():
        existing_uniform_s355 = read_json(settings_path).get("uniform_fy_MPa") == 355.0
        if existing_uniform_s355 != args.uniform_s355:
            parser.error(f"{target} already contains results using a different steel policy.")
    target.mkdir(parents=True, exist_ok=True)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    jobs = []
    for geometry in CASES:
        for rank, row in enumerate(read_csv(case_directory(geometry) / "pareto_candidate_metrics.csv"), 1):
            candidate = int(row["candidate_id"])
            path = f"{geometry}/pareto_{rank:03d}_candidate_{candidate}"
            stamp = target / path / "status.json"
            previous = read_json(stamp) if stamp.is_file() else {}
            if args.retry_failed and previous.get("status") != "failed":
                continue
            state = previous if previous.get("status") == "complete" else {"status": "queued"}
            jobs.append({"geometry": geometry, "rank": rank, "candidate": candidate, "run_directory": path, **state})
    settings = {
        "candidates": len(jobs), "integration": INTEGRATION, "hinge_fraction_per_end": HINGE_RATIO,
        "subelements_per_member": 4, "material": "Steel01", "hardening_ratio": 0.0, "load_step": 0.005,
        "max_steps": 1000, "algorithm": "Newton", "system": "UmfPack",
        "loading": "Archived Corr ULS load, LC2 as in the paired NEW runs",
        "selected_designs": "All historically archived global Corr Pareto solutions",
    }
    if args.uniform_s355:
        settings["uniform_fy_MPa"] = 355.0
    if not args.retry_failed:
        write_json(settings_path, settings)
        write_progress(target, jobs, args.uniform_s355)
    remaining = [job for job in sorted(jobs, key=lambda j: j["rank"]) if job["status"] != "complete"]
    print(f"{len(jobs)} Pareto candidates, {len(remaining)} pending, {args.workers} workers.", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(execute_job, target, job, args.uniform_s355): job for job in remaining}
        for result in as_completed(pending):
            job = pending[result]
            job.update(result.result())
            print(f"{job['geometry']} | {job['candidate']} | {job['status']} | "
                  f"LF={job.get('last_converged_LF', '-')}", flush=True)
            if not args.retry_failed:
                write_progress(target, jobs, args.uniform_s355)
    print(Counter(job["status"] for job in jobs), flush=True)
    if any(job["status"] != "complete" for job in jobs):
        sys.exit(1)


if __name__ == "__main__":
    main()
