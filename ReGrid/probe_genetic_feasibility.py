"""Isolated serial A/B checks: same inputs, changed diagonals or reuse only."""
import os
os.environ["MPLBACKEND"] = "Agg"
import argparse
import csv
import json
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest.mock import patch


CASES = ("base_all_on_new", "base_all_off_new", "candidate_1_new", "candidate_1_reuse",
         "candidate_mr_fail_new", "candidate_mr_fail_more_iterations_new")


def write_report(output):
    records = []
    for case in CASES:
        path = output / case / "result.json"
        if path.exists():
            records.append(json.loads(path.read_text(encoding="utf-8")))
    lines = ["# Confronti controllati", "", "Stessi carichi, materiali e soglie del file attuale; cambia solo quanto indicato dal caso.",
             "Esecuzioni seriali isolate, con output separati dalla run principale.", "",
             "| Caso | Iterazioni massime | Diagonali attive | DCR | Merchant–Rankine | Ammissibile |",
             "|---|---:|---:|---:|---:|---|"]
    for record in records:
        def fmt(value):
            return "n/a" if value is None else f"{float(value):.4f}"
        lines.append(f"| {record['case']} | {record.get('opt_max_iter', 100)} | {record.get('active_diagonals')} | "
                     f"{fmt(record.get('dcr'))} | {fmt(record.get('merchant_rankine'))} | {'Sì' if record['feasible'] else 'No'} |")
    lines += ["", "## Interpretazione", "",
              "Confrontare candidate_1_new e candidate_1_reuse per isolare l'effetto del matching, a geometria e diagonali invariate.",
              "Confrontare i due casi candidate_mr_fail per isolare l'effetto del limite di iterazioni meccaniche.",
              "Il caso base_all_off_new indica se, con gli stessi parametri attuali, il modello senza diagonali passa tutte le verifiche.",
              "I log per caso includono gli errori nativi rilevabili da faulthandler. Prove seriali senza crash non dimostrano l'assenza di problemi nel pool parallelo.",
              "", "Le soglie non sono state allentate e i parametri di unitled.py non sono stati modificati."]
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_case(args):
    from saved_pareto_runtime import _load_unitled_namespace, _build_genetic_context
    from reuse_genetic_evaluator import evaluate_candidate_design, decision_variable_labels
    from mesh import define_mesh
    import copy
    directory = Path(args.output_dir).resolve() / args.case
    directory.mkdir(parents=True, exist_ok=True)
    overrides = {"output_dir": str(directory), "genetic_reference_mode": "candidate_new",
                 "corrosion_enabled": False, "genetic_select_pareto_for_nl": False,
                 "genetic_headless_exit_after_ga": True}
    runtime = (types.SimpleNamespace(output_dir=str(directory)), overrides, True)
    with patch("unitled_helpers.load_batch_runtime", return_value=runtime):
        namespace = _load_unitled_namespace("unitled.py")
    ctx = _build_genetic_context(namespace, ("mass",), output_dir=str(directory / "candidates"))
    ctx.save_candidate_artifacts = False
    with Path(args.metrics).open(encoding="utf-8-sig", newline="") as stream:
        saved_rows = list(csv.DictReader(stream))
    if args.case.startswith("candidate_mr_fail"):
        row = next(r for r in saved_rows if not r.get("error")
                   and float(r["new_reference_merchant_rankine"]) < float(r["ga_merchant_rankine_min_used"]))
    else:
        row = next(r for r in saved_rows if r.get("candidate_id") == "1")
    if "more_iterations" in args.case:
        ctx.opt_max_iter = 300
    labels = decision_variable_labels(ctx)
    if labels != json.loads(row["decision_labels"]):
        raise ValueError("Current model decision labels differ from the saved run; comparison aborted.")
    saved = json.loads(row["decision_vector"])
    n_diag = len(ctx.diagonal_mask_groups)
    if args.case.startswith("base_"):
        vector = [0.0] * len(labels)
        vector[-n_diag:] = [1.0 if args.case == "base_all_on_new" else 0.0] * n_diag
    else:
        vector = saved
    ctx.reuse_enabled = args.case.endswith("_reuse")
    start = time.perf_counter()
    print(f"PROBE | case={args.case} | reuse={ctx.reuse_enabled} | start", flush=True)
    result = evaluate_candidate_design(ctx, vector)
    opt = result.opt_result or {}
    report = {
        "case": args.case, "elapsed_s": time.perf_counter()-start,
        "source_candidate_id": row["candidate_id"], "opt_max_iter": ctx.opt_max_iter,
        "feasible": result.feasible, "error": result.meta.get("error"),
        "constraints": result.constraints,
        "dcr": result.meta.get("dcr_max"), "merchant_rankine": result.meta.get("merchant_rankine"),
        "lambda": result.lambda_ref, "max_abs_uz": result.meta.get("max_abs_uz"),
        "new_dcr": result.meta.get("new_reference_dcr_max"),
        "new_mr": result.meta.get("new_reference_merchant_rankine"),
        "weight": result.objectives.get("mass"), "new_weight": result.meta.get("new_reference_mass"),
        "active_diagonals": result.meta.get("active_diagonal_count"),
        "mechanical_history_tail": [
            {k: v for k, v in item.items() if isinstance(v, (int, float, str, bool)) or v is None}
            for item in list(opt.get("history", []))[-5:]
        ],
        "mechanical_dcr": opt.get("ec3_dcr_max"), "mechanical_mr": opt.get("merchant_rankine"),
        "new_optimization_dcr_limit": ctx.opt_dcr_limit,
        "final_ga_dcr_limit": ctx.constraints.dcr_limit,
        "matched_members": len((result.reuse_result or {}).get("reused_records", [])),
        "unmatched_members": len((result.reuse_result or {}).get("unmatched_members", [])),
        "member_yield_strengths": sorted({sec.get("fyk", ctx.material["fyk"])
                                           for sec in (result.section_by_member or {}).values()}),
    }
    if args.case == "base_all_off_new" and result.moved_M:
        plain = define_mesh(copy.deepcopy(namespace["G"]), 1)
        report["same_members_as_grid1"] = set(plain["members"]) == set(result.moved_M["members"])
    (directory / "result.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="outputs_ai/feasibility_diagnostics/metrics_snapshot.csv")
    parser.add_argument("--output-dir", default="outputs_ai/feasibility_diagnostics/probes")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.case:
        run_case(args)
        return
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        write_report(output)
        print(output / "comparison.md")
        return
    cases = []
    for case in CASES:
        print(f"PROBE | launching {case}", flush=True)
        with (output / (case + ".log")).open("w", encoding="utf-8") as log:
            try:
                completed = subprocess.run(
                    [sys.executable, "-X", "faulthandler", "-u", str(Path(__file__).resolve()),
                     "--case", case, "--metrics", str(Path(args.metrics).resolve()), "--output-dir", str(output)],
                    stdout=log, stderr=subprocess.STDOUT, timeout=180,
                    env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"},
                )
                status = {"case": case, "returncode": completed.returncode}
            except subprocess.TimeoutExpired:
                status = {"case": case, "error": "timeout_180s"}
        result = output / case / "result.json"
        if result.exists():
            status["result"] = json.loads(result.read_text(encoding="utf-8"))
        cases.append(status)
        (output / "comparison.json").write_text(json.dumps(cases, indent=2), encoding="utf-8")
        print(json.dumps(status, indent=2), flush=True)
    write_report(output)


if __name__ == "__main__":
    main()
