"""Read a snapshot of GA metrics and explain rejected candidates without rerunning."""
import argparse
import collections
import csv
import io
import json
import math
import statistics
from datetime import datetime
from pathlib import Path


CONSTRAINTS = ("g_dcr", "g_disp", "g_buckling", "g_merchant_rankine", "g_analysis")


def number(row, key):
    try:
        return float(row.get(key) or "nan")
    except (ValueError, TypeError):
        return float("nan")


def analyze(rows):
    valid = [r for r in rows if not r.get("error")]
    feasible = [r for r in valid if str(r.get("feasible")).lower() in ("1", "true")]
    def before_ok(row):
        return (number(row, "new_reference_dcr_max") <= number(row, "ga_dcr_limit_used") + 1e-8
                and number(row, "new_reference_max_abs_uz") <= number(row, "ga_disp_limit_used") + 1e-8
                and number(row, "new_reference_lambda_ref") >= number(row, "ga_buckling_lambda_min_used") - 1e-8
                and number(row, "new_reference_merchant_rankine") >= number(row, "ga_merchant_rankine_min_used") - 1e-8)
    before = [r for r in valid if before_ok(r)]
    lost = [r for r in before if r not in feasible]
    ratios = [number(r, "mass") / number(r, "new_reference_mass") for r in valid
              if math.isfinite(number(r, "mass")) and number(r, "new_reference_mass") > 0]
    summary = {
        "recorded": len(rows), "evaluated_without_errors": len(valid), "feasible": len(feasible),
        "feasible_ids": [r["candidate_id"] for r in feasible],
        "errors": dict(collections.Counter(r.get("error", "").split(":")[0] for r in rows if r.get("error"))),
        "failed_constraints": {key: sum(number(r, key) > 1e-8 for r in valid) for key in CONSTRAINTS},
        "failure_combinations": dict(collections.Counter(" + ".join(k for k in CONSTRAINTS if number(r, k) > 1e-8) or "none" for r in valid)),
        "new_only_pass_all": len(before), "pass_new_but_fail_after_reuse": len(lost),
        "new_only_fail_dcr": sum(number(r, "new_reference_dcr_max") > number(r, "ga_dcr_limit_used") + 1e-8 for r in valid),
        "new_only_fail_mr": sum(number(r, "new_reference_merchant_rankine") < number(r, "ga_merchant_rankine_min_used") - 1e-8 for r in valid),
        "median_final_to_new_weight_ratio": statistics.median(ratios) if ratios else None,
    }
    sample_keys = ("candidate_id", "feasible", "dcr_max", "merchant_rankine", "lambda_ref", "max_abs_uz",
                   "new_reference_dcr_max", "new_reference_merchant_rankine", "new_reference_lambda_ref",
                   "mass", "new_reference_mass", "reuse_ratio", "normalized_violation")
    summary["best_candidates"] = [{key: r.get(key) for key in sample_keys}
                                  for r in sorted(valid, key=lambda r: number(r, "normalized_violation"))[:10]]
    summary["new_ok_reuse_failed_examples"] = [{key: r.get(key) for key in sample_keys} for r in lost[:5]]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="outputs/genetic_search/genetic_candidate_metrics.csv")
    parser.add_argument("--output-dir", default="outputs_ai/feasibility_diagnostics")
    args = parser.parse_args()
    source = Path(args.metrics)
    text = source.read_text(encoding="utf-8-sig")
    parsed = csv.DictReader(io.StringIO(text))
    rows = []
    for row in parsed:
        if None in row or any(v is None for v in row.values()):
            continue  # Ignore an incomplete final append, without changing the source.
        try:
            json.loads(row["decision_vector"])
        except (ValueError, KeyError, TypeError):
            continue
        rows.append(row)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics_snapshot.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=parsed.fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    report = analyze(rows)
    report.update(source=str(source.resolve()), snapshot_at=datetime.now().astimezone().isoformat())
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Diagnostica ammissibilità GA", "", f"Snapshot di {len(rows)} record da `{source}`.", "",
             f"- Candidati ammissibili: {report['feasible']}; ID: {', '.join(report['feasible_ids'])}.",
             f"- Valutazioni senza errori: {report['evaluated_without_errors']}.",
             f"- Errori di esecuzione: {report['errors']}.",
             f"- Progetti nuovi che passano tutte le verifiche: {report['new_only_pass_all']}.",
             f"- Progetti che passano nuovi e falliscono dopo il riuso: {report['pass_new_but_fail_after_reuse']}.",
             f"- Progetti nuovi che falliscono Merchant–Rankine: {report['new_only_fail_mr']}.",
             f"- Rapporto mediano peso finale / peso progetto nuovo: {report['median_final_to_new_weight_ratio']}.",
             "", "| Vincolo | Candidati esclusi |", "|---|---:|"]
    lines.extend(f"| {key} | {value} |" for key, value in report["failed_constraints"].items())
    lines += ["", "I conteggi dei vincoli possono sovrapporsi. I pesi sono nelle unità del CSV; il rapporto è adimensionale.",
              "L'aumento di peso è osservato, ma da solo non dimostra la causa delle violazioni.",
              "`broken_process_pool` è un errore di esecuzione, non una verifica strutturale fallita.",
              "Per MR minimo 1, la formula implementata richiede DCR + 1/lambda <= 1: lambda >= 1 da solo non basta.",
              "Nessun parametro della run o file di risultati originale è stato modificato."]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("best_candidates", "new_ok_reuse_failed_examples")}, indent=2))


if __name__ == "__main__":
    main()
