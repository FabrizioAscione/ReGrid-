"""Axial compression screening for the equivalent open angle sections.

The elastic model assumes a prismatic, centroidally loaded member with fork
supports, free warping and equal buckling lengths for the coupled modes.
Section properties use m, kN, and kN/m². Resistance follows EN 1993-1-1:2005
sections 6.3.1.1, 6.3.1.2 and 6.3.1.4 for class 1–3 cross-sections.
"""

from dataclasses import dataclass
from math import hypot, isfinite, pi, sqrt
from typing import Mapping

import numpy as np


OPEN_ANGLE_FAMILIES = frozenset({"L", "2L", "4L"})


@dataclass(frozen=True)
class CriticalLoads:
    flexural_1: float
    flexural_2: float
    torsional: float
    flexural_torsional: float | None

    @property
    def torsional_limit(self):
        if self.flexural_torsional is None:
            return self.torsional
        return min(self.torsional, self.flexural_torsional)


def open_angle_geometry(section: Mapping):
    """Return principal inertias and shear-centre offsets in those axes."""
    family = str(section["section_family"]).upper()
    h, b, tf, tw = (float(section[key]) for key in ("h", "b", "tf", "tw"))
    iy, iz = (float(section[key]) for key in ("Iy", "Iz"))
    if not all(isfinite(value) and value > 0.0 for value in (h, b, tf, tw)):
        raise ValueError("Angle dimensions must be finite and positive.")
    if family == "L" and (b <= tw or h <= tf):
        raise ValueError("Angle legs must extend beyond their intersection.")
    if family == "2L" and (b <= tf or h <= tw):
        raise ValueError("Invalid equivalent tee dimensions.")
    if family == "L":
        # The same two non-overlapping rectangles as the matching model.
        a_web = h * tw
        a_leg = (b - tw) * tf
        area = a_web + a_leg
        dy = b / 2.0
        dz = (tf - h) / 2.0
        centroid_y = tw / 2.0 + a_leg / area * dy
        centroid_z = h / 2.0 + a_leg / area * dz
        iyz = a_web * a_leg / area * dy * dz
        inertias, axes = np.linalg.eigh([[iy, -iyz], [-iyz, iz]])
        # Thin-walled approximation, where the leg centrelines meet.
        local_offset = np.asarray([tw / 2.0 - centroid_y, tf / 2.0 - centroid_z])
        return inertias, axes.T @ local_offset
    if family == "2L":
        # Equivalent tee. In the stored 2L convention tf is the width of
        # the vertical rectangle and tw the thickness of the horizontal leg.
        a_web = h * tf
        a_leg = (b - tf) * tw
        offset_y = -(a_leg / (a_web + a_leg)) * b / 2.0
        return np.asarray([iy, iz]), np.asarray([offset_y, 0.0])
    if family == "4L":
        # The equivalent doubly symmetric I-section has coincident centres.
        return np.asarray([iy, iz]), np.zeros(2)
    raise ValueError(f"Unsupported open angle section: {family}")


def torsional_buckling_curve(section: Mapping):
    """Weak-axis curves for the equivalent shapes in EC3 Table 6.2."""
    family = str(section["section_family"]).upper()
    if family == "L":
        return "b", 0.34
    if family == "2L":
        return "c", 0.49
    if family == "4L":
        # Equivalent welded I, consistent with the full-interaction model.
        return ("c", 0.49) if float(section["tf"]) <= 0.040 else ("d", 0.76)
    raise ValueError(f"Unsupported open angle section: {family}")


def elastic_critical_loads(inertias, offsets, *, area, E, G, It, Iw, length):
    """Compute pure flexural/torsional and coupled flexural–torsional loads."""
    values = (*inertias, area, E, G, It, length)
    if any(not isfinite(value) or value <= 0.0 for value in values):
        raise ValueError("Area, inertias, material moduli and length must be finite and positive.")
    if not isfinite(Iw) or Iw < 0.0 or any(not isfinite(value) for value in offsets):
        raise ValueError("Invalid warping constant or shear-centre offset.")
    wavenumber_sq = (pi / length) ** 2
    radius_sq = sum(inertias) / area + float(np.dot(offsets, offsets))
    torsional = (G * It + E * Iw * wavenumber_sq) / radius_sq
    flexural = E * wavenumber_sq * np.asarray(inertias)
    coupling = np.asarray(offsets) / sqrt(radius_sq)
    active = np.abs(coupling) > 1e-12
    coupled = None
    if np.any(active):
        # det(K - N B) = 0 gives the cubic in TR102. Under the assumed
        # equal-length fork conditions the two coupling coefficients are 1.
        # Remove independent bending modes before picking the coupled root.
        diagonal = np.append(flexural[active], torsional)
        geometric = np.eye(len(diagonal))
        geometric[:-1, -1] = coupling[active]
        geometric[-1, :-1] = coupling[active]
        scale = np.sqrt(diagonal)
        reciprocal = np.linalg.eigvalsh(geometric / np.outer(scale, scale))[-1]
        coupled = 1.0 / float(reciprocal)
    return CriticalLoads(float(flexural[0]), float(flexural[1]), float(torsional), coupled)


def compression_resistance(critical_load, *, area, fy, gamma_m1, alpha):
    """Return relative slenderness, reduction factor and design resistance."""
    if any(not isfinite(value) or value <= 0.0 for value in (critical_load, area, fy, gamma_m1)):
        raise ValueError("Invalid compression resistance inputs.")
    if not isfinite(alpha) or alpha < 0.0:
        raise ValueError("Invalid buckling curve.")
    slenderness = sqrt(area * fy / critical_load)
    phi = 0.5 * (1.0 + alpha * (slenderness - 0.2) + slenderness**2)
    chi = min(1.0, 1.0 / (phi + sqrt(max(0.0, phi**2 - slenderness**2))))
    return slenderness, chi, chi * area * fy / gamma_m1


def angle_compression_buckling(section, *, E, G, fy, gamma_m1, length, Iw):
    """Evaluate the axial torsional/flexural-torsional resistance of an angle."""
    if section["section_class"] not in (1, 2, 3):
        raise ValueError(f"Gross-section check unsupported for class {section['section_class']}.")
    inertias, offsets = open_angle_geometry(section)
    curve, alpha = torsional_buckling_curve(section)
    area = float(section["A"])
    critical = elastic_critical_loads(
        inertias, offsets, area=area, E=E, G=G, It=float(section["It"]), Iw=Iw, length=length,
    )
    slenderness, chi, resistance = compression_resistance(
        critical.torsional_limit, area=area, fy=fy, gamma_m1=gamma_m1, alpha=alpha,
    )
    return {
        "Ncr_F1": critical.flexural_1,
        "Ncr_F2": critical.flexural_2,
        "Ncr_T": critical.torsional,
        "Ncr_TF": critical.flexural_torsional,
        "Ncr_T_or_TF": critical.torsional_limit,
        "buckling_curve_T": curve,
        "alpha_T": alpha,
        "lambda_bar_T": slenderness,
        "chi_T": chi,
        "Nb_T_RD": resistance,
    }
