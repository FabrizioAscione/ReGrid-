"""Compare reuse gates on one saved geometry, with one common new-section design."""
import os
os.environ["MPLBACKEND"] = "Agg"
import argparse
import copy
import csv
import json
import time
import types
from pathlib import Path
from unittest.mock import patch


def main():
    from saved_pareto_runtime import _load_unitled_namespace, _build_genetic_context
    from reuse_genetic_evaluator import evaluate_candidate_design,decision_variable_labels

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics",type=Path,default=Path("outputs/genetic_search/genetic_candidate_metrics.csv"))
    parser.add_argument("--candidate-id",default="870")
    parser.add_argument("--output-dir",type=Path,default=Path("outputs_ai/current_run_diagnosis/gate_probe"))
    args=parser.parse_args()
    directory=args.output_dir.resolve();directory.mkdir(parents=True,exist_ok=True)
    with args.metrics.open(encoding="utf-8-sig",newline="") as stream:
        saved=next(r for r in csv.DictReader(stream) if r["candidate_id"]==args.candidate_id)
    overrides=dict(output_dir=str(directory),genetic_reference_mode="candidate_new",
                   genetic_select_pareto_for_nl=False,genetic_headless_exit_after_ga=True)
    runtime=(types.SimpleNamespace(output_dir=str(directory)),overrides,True)
    with patch("unitled_helpers.load_batch_runtime",return_value=runtime):
        namespace=_load_unitled_namespace("unitled.py")
    ctx=_build_genetic_context(namespace,("pi_mass","pi_ec","pi_cost"),output_dir=str(directory))
    ctx.save_candidate_artifacts=False
    assert decision_variable_labels(ctx)==json.loads(saved["decision_labels"])
    assert ctx.reuse_member_mask_enabled and not ctx.diagonal_mask_enabled
    ctx.reference_mode="fixed_base"
    ctx.fixed_reference=json.loads(Path("outputs/genetic_fixed_reference_summary.json").read_text(encoding="utf-8"))
    vector=json.loads(saved["decision_vector"])
    labels=decision_variable_labels(ctx)
    mask_indices=[i for i,label in enumerate(labels) if label.startswith("reuse_")]
    assert len(mask_indices)==len(ctx.reuse_member_mask_groups)
    cached_opt=None
    report=[]
    for mode,flag in (("saved",None),("none",0.),("all",1.)):
        candidate=list(vector)
        if flag is not None:
            for i in mask_indices:
                candidate[i]=flag
        start=time.perf_counter()
        print(f"GATE PROBE | {mode} | start",flush=True)
        if cached_opt is None:
            result=evaluate_candidate_design(ctx,candidate)
            cached_opt=copy.deepcopy(result.opt_result)
        else:
            with patch("reuse_genetic_evaluator._run_mechanical_optimization",return_value=copy.deepcopy(cached_opt)):
                result=evaluate_candidate_design(ctx,candidate)
        if result.meta.get("error"):
            raise RuntimeError(result.meta["error"])
        if mode=="saved":
            for key in ("pi_mass","pi_ec","pi_cost"):
                assert abs(result.objectives[key]-float(saved[key]))<1e-7,(key,result.objectives[key],saved[key])
        total=float(result.objectives["mass"])
        row=dict(mode=mode,source_candidate_id=args.candidate_id,feasible=result.feasible,
                 pi={k:result.objectives[k] for k in ("pi_mass","pi_ec","pi_cost")},
                 mass_tonnes=total/9.80665,ec=result.meta["ec"],cost=result.objectives["cost"],
                 reused_members=result.meta["reused_count"],reuse_ratio_members=result.meta["reuse_ratio_members"],
                 reused_mass_fraction=result.meta["reused_mass"]/total,dcr=result.meta["dcr_max"],
                 mr=result.meta["merchant_rankine"],lambda_ref=result.lambda_ref,constraints=result.constraints,
                 elapsed_s=time.perf_counter()-start,gate_count=len(mask_indices),
                 enabled_gates=sum(candidate[i]>=.5 for i in mask_indices),
                 new_reference_mass=result.meta["new_reference_mass"],
                 new_reference_mr=result.meta["new_reference_merchant_rankine"])
        report.append(row)
        (directory/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(row),flush=True)
    assert len({r["new_reference_mass"] for r in report})==1
    lines=["# Confronto controllato dei gate", "",
           f"Stessa geometria del candidato {args.candidate_id}, stesse diagonali fisse, stesse sezioni nuove iniziali.",
           "Il dimensionamento meccanico viene eseguito una volta e riutilizzato nei due confronti: cambia solo la maschera del matching.","",
           "| Caso | Gate aperti | Ammissibile | Massa t | EC | Costo | PI massa | PI EC | PI costo | DCR | MR |",
           "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in report:
        lines.append(f"| {r['mode']} | {r['enabled_gates']} | {r['feasible']} | {r['mass_tonnes']:.3f} | "
                     f"{r['ec']:.3f} | {r['cost']:.2f} | {r['pi']['pi_mass']:.3f} | {r['pi']['pi_ec']:.3f} | "
                     f"{r['pi']['pi_cost']:.3f} | {r['dcr']:.3f} | {r['mr']:.3f} |")
    (directory/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
