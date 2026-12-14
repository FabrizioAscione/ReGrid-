"""Resolve section-specific yield strength, in the model's stress units."""
import math


def material_for_section(material, section):
    out = dict(material)
    fy = section.get("fyk")
    if fy is None:
        return out
    fy = float(fy)
    if not math.isfinite(fy) or fy <= 0:
        raise ValueError("Section fyk must be finite and positive.")
    out["fyk"] = fy
    out["fy"] = fy
    if out.get("E"):
        out["epsy"] = fy / float(out["E"])
    if str(out.get("type", "")).lower() in ("ppmat", "elasticpp"):
        strain = fy / float(out["E"])
        out["epsyP"] = strain
        out["epsyN"] = math.copysign(strain, float(out.get("epsyN", strain)))
    return out
