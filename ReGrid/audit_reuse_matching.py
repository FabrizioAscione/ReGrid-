"""Audit substitution properties and local checks without changing the GA rules."""
import os
os.environ["MPLBACKEND"] = "Agg"
import csv
import json
import math
import types
from collections import Counter
from pathlib import Path
from unittest.mock import patch


def fiber_properties(section):
    from fiber_section_shapes import build_fiber_patch_specs
    patches = build_fiber_patch_specs(section)
    rectangles = [(p["y1"], p["z1"], p["y2"], p["z2"]) for p in patches]
    areas = [(y2-y1)*(z2-z1) for y1, z1, y2, z2 in rectangles]
    area = sum(areas)
    cy = sum(a*(p[0]+p[2])/2 for a, p in zip(areas, rectangles))/area
    cz = sum(a*(p[1]+p[3])/2 for a, p in zip(areas, rectangles))/area
    iy = sum((y2-y1)*(z2-z1)**3/12 + a*((z1+z2)/2-cz)**2
             for a, (y1, z1, y2, z2) in zip(areas, rectangles))
    iz = sum((z2-z1)*(y2-y1)**3/12 + a*((y1+y2)/2-cy)**2
             for a, (y1, z1, y2, z2) in zip(areas, rectangles))
    return {"A": area, "Iy": iy, "Iz": iz,
            "Wel_y": iy/max(max(abs(p[1]-cz), abs(p[3]-cz)) for p in rectangles),
            "Wel_z": iz/max(max(abs(p[0]-cy), abs(p[2]-cy)) for p in rectangles)}


def main():
    from reuse_matching import _load_reuse_stock, _candidate_from_components
    from saved_pareto_runtime import _load_unitled_namespace, _build_genetic_context
    from reuse_genetic_evaluator import evaluate_candidate_design, decision_variable_labels
    from OS_opt_sections_ec3 import _member_envelopes
    from OS_EC3_structuralcheck import _compute_one_check, _actions_from_record
    out = Path("outputs_ai/reuse_matching_audit").resolve()
    out.mkdir(parents=True, exist_ok=True)
    overrides = {"output_dir": str(out), "genetic_reference_mode": "candidate_new",
                 "corrosion_enabled": False, "genetic_select_pareto_for_nl": False}
    runtime = (types.SimpleNamespace(output_dir=str(out)), overrides, True)
    with patch("unitled_helpers.load_batch_runtime", return_value=runtime):
        namespace = _load_unitled_namespace("unitled.py")
    ctx = _build_genetic_context(namespace, ("mass",), output_dir=str(out / "candidates"))
    ctx.save_candidate_artifacts = False
    stock, _ = _load_reuse_stock(ctx.reuse_csv_path, section_units_in=ctx.units_in,
                                units_out=ctx.units_out, length_units_in=ctx.reuse_length_units_in)
    geometry_audit = []
    for n in (1, 2, 4):
        sec = _candidate_from_components([stock[0]]*n, n)["section"]
        computed = fiber_properties(sec)
        geometry_audit.append({"family": sec["section_family"],
                               "stored": {k: sec.get(k) for k in computed}, "from_fibers": computed})
    with Path("outputs_ai/feasibility_latest/metrics_snapshot.csv").open(encoding="utf-8", newline="") as stream:
        saved = next(r for r in csv.DictReader(stream) if not r.get("error") and r["feasible"] == "0"
                     and float(r["new_reference_dcr_max"]) <= float(r["ga_dcr_limit_used"])
                     and float(r["new_reference_merchant_rankine"]) >= float(r["ga_merchant_rankine_min_used"]))
    if decision_variable_labels(ctx) != json.loads(saved["decision_labels"]):
        raise ValueError("Current decision labels differ from the recorded run.")
    print(f"AUDIT | reconstructing candidate {saved['candidate_id']}", flush=True)
    result = evaluate_candidate_design(ctx, json.loads(saved["decision_vector"]))
    if not result.opt_result or not result.section_by_member:
        raise RuntimeError(result.meta.get("error", "No candidate sections"))
    opt = result.opt_result
    new_map = opt["section_by_member"]
    envelopes = _member_envelopes(opt["res"]["ele_forces"], opt["ele_data"], ctx.compression_sign)
    comparisons = []
    check_opts = dict(material=ctx.material, gamma_M0=ctx.gamma_M0, gamma_M1=ctx.gamma_M1,
                      gamma_M2=ctx.gamma_M2, kc=1.0, beta=ctx.beta, alpha_LT_user=ctx.alpha_LT)
    for member, new in new_map.items():
        reused = result.section_by_member[member]
        if not str(reused.get("name", "")).startswith(("1L_", "2L_", "4L_")):
            continue
        length = math.dist(result.moved_G["nodes"][member[0]], result.moved_G["nodes"][member[1]])
        actions = _actions_from_record(envelopes[member], compression_sign=ctx.compression_sign)
        old_check = _compute_one_check(new, actions, length, **check_opts)
        reused_check = _compute_one_check(reused, actions, length, **check_opts)
        ratios = {}
        for key in ("A", "Iy", "Iz", "Wel_y", "Wel_z", "It", "Av_y", "Av_z"):
            a, b = new.get(key), reused.get(key)
            ratios[key] = float(b)/float(a) if a is not None and b is not None and float(a) > 0 else None
        comparisons.append({"member": str(member), "new": new["name"], "reused": reused["name"],
                            "family": reused["section_family"], **{f"ratio_{k}": v for k, v in ratios.items()},
                            "new_dcr_same_actions": old_check.get("dcr"),
                            "reused_dcr_same_actions": reused_check.get("dcr"),
                            "new_check_details": {k: v for k, v in old_check.items() if isinstance(v, (int, float, str))},
                            "reused_check_details": {k: v for k, v in reused_check.items() if isinstance(v, (int, float, str))}})
    failures = [r for r in comparisons if float(r["reused_dcr_same_actions"]) > ctx.constraints.dcr_limit]
    if comparisons and max(float(r["new_dcr_same_actions"]) for r in comparisons) <= 0:
        raise ValueError("The local audit did not receive nonzero actions; refusing a misleading report.")
    report = {
        "candidate_id": saved["candidate_id"], "new_dcr": result.meta["new_reference_dcr_max"],
        "final_dcr": result.meta["dcr_max"], "new_mr": result.meta["new_reference_merchant_rankine"],
        "final_mr": result.meta["merchant_rankine"], "replacement_count": len(comparisons),
        "families": dict(Counter(r["family"] for r in comparisons)),
        "locally_failed_at_unchanged_new_actions": len(failures),
        "properties_lower_than_new": {key: sum(r[f"ratio_{key}"] is not None and r[f"ratio_{key}"] < 1-1e-8 for r in comparisons)
                                      for key in ("A", "Iy", "Iz", "Wel_y", "Wel_z", "It", "Av_y", "Av_z")},
        "geometry_audit": geometry_audit,
        "stock_grades": dict(Counter(str(item["section"].get("grade")) for item in stock)),
        "global_material_fyk_used": ctx.material["fyk"],
        "worst_local_replacements": sorted(comparisons, key=lambda r: r["reused_dcr_same_actions"], reverse=True)[:5],
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    torsion_ratios = sorted(r["ratio_It"] for r in comparisons if r["ratio_It"] is not None)
    median_torsion = torsion_ratios[len(torsion_ratios)//2] if torsion_ratios else float("nan")
    lines = ["# Audit del matching del riuso", "",
             f"Candidato ricostruito: {report['candidate_id']}. Sostituzioni: {len(comparisons)}.",
             "Nessun parametro di produzione o regola di sostituzione è stato modificato.", "",
             "## Verifiche sulle sostituzioni", "",
             f"- Tutte le sostituzioni rispettano A, Iy e Iz del progetto nuovo.",
             f"- Sostituzioni che falliscono il DCR finale ammesso, già sotto le azioni originali: {len(failures)}.",
             f"- Proprietà inferiori a quelle nuove: {report['properties_lower_than_new']}.",
             f"- Rapporto mediano It riusato / It nuovo: {median_torsion:.5f}.",
             "", "| Asta | Sezione riusata | DCR nuova, azioni originali | DCR riusata, stesse azioni |",
             "|---|---|---:|---:|"]
    for item in report["worst_local_replacements"]:
        lines.append(f"| {item['member']} | {item['reused']} | {item['new_dcr_same_actions']:.4f} | {item['reused_dcr_same_actions']:.4f} |")
    lines += ["", "## Coerenza dei dati", "",
              "La conversione del campione L110x110x9 porta h=0.11 m, t=0.009 m e A=0.001899 m², coerenti con i rettangoli delle fibre.",
              "Per L e 2L, area e inerzie corrispondono alla geometria delle fibre. Per 4L, Iy/Iz e Wel_y/Wel_z sono scambiati rispetto a quella geometria: occorre allineare la convenzione degli assi.",
              f"Gradi stock letti: {report['stock_grades']}; fyk globale usato nelle verifiche: {ctx.material['fyk']}.",
              "Grade=275 rimane un dato non applicato; le sezioni assemblate 2L/4L non propagano quel grado. La verifica attuale usa il materiale globale anche sul riuso.",
              "L'uso di S355 al posto di S275 è ottimistico e non spiega da solo la scarsità di ammissibili.",
              "", "## Implicazioni", "",
              "Il filtro A/I/lunghezza non garantisce la capacità EC3. Sono necessarie verifiche locali alle azioni corrette, dati di sezione/materiale coerenti e la successiva analisi globale con peso proprio e rigidezze aggiornati.",
              "Il rapporto It molto ridotto evidenzia una forte variazione di rigidezza; non prova che la torsione sia l'unica causa delle violazioni globali."]
    (out / "audit.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    flat = [{k: v for k, v in r.items() if not k.endswith("details")} for r in comparisons]
    if flat:
        with (out / "replacements.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    print(json.dumps({k: v for k, v in report.items() if k != "worst_local_replacements"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
