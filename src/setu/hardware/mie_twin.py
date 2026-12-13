"""A digital twin whose optical sensor is a Mie-scattering particle counter.

Truth, weather, sources and node failures are the base twin's. What changes is
the optics: instead of multiplying the true mass by an empirical humidity
exponent and drawing counts from a fixed log-normal, each hour's aerosol is
described as two log-normal modes with a material (and so a refractive index and
a hygroscopicity) set by the source that dominates it, and the counter reports
what a PSL-calibrated laser-scattering instrument would.

Two consequences matter for testing the pipeline:

* the humidity response depends on the material (ammonium sulphate swells and
  brightens; mineral dust barely moves), so no single exponent describes it;
* soot-bearing particles are undersized and dust is sized about right, so the
  coarse/fine ratio the classifier relies on shifts with composition.

A pipeline fitted on the base twin and scored on this one is being tested on
errors it was not built from.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..twin import MASS_CHANNELS, NUMBER_BINS, DigitalTwin
from .opc import OpticalCounter

#: Fine and coarse mode shapes. The coarse mode is narrower and finer than the
#: base twin's (cmd 5 um, gsigma 2.1), whose mass median is ~26 um: nearly all of
#: that mass lies above PM10, which no PM10-referenced truth can describe.
FINE_SHAPE = (0.20, 1.60)
COARSE_SHAPE = (2.00, 1.90)

RH_GRID = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 85, 90, 93, 96, 98, 99], float)

FINE_MATERIAL = {"open_burning": "soot_mixed", "traffic_combustion": "soot_mixed",
                 "secondary": "ammonium_sulphate"}
COARSE_MATERIAL = {"road_dust": "road_dust", "construction": "mineral_dust"}


class MieTwin(DigitalTwin):
    """Drop-in replacement for DigitalTwin with physics-based optics."""

    def __init__(self, *args, counter: OpticalCounter | None = None, **kw):
        super().__init__(*args, **kw)
        self.counter = counter or OpticalCounter()
        self._fine_frac = self.counter.mass_fraction_between(*FINE_SHAPE, 0.0, 2.5)
        self._coarse_frac = self.counter.mass_fraction_between(*COARSE_SHAPE, 2.5, 10.0)
        self._tables: dict[tuple[str, tuple[float, float]], dict[str, np.ndarray]] = {}

    def _table(self, material: str, shape: tuple[float, float]) -> dict[str, np.ndarray]:
        """Unit response of one material and shape over the humidity grid."""
        key = (material, shape)
        if key not in self._tables:
            rows = [self.counter.unit_response(*shape, material, rh) for rh in RH_GRID]
            self._tables[key] = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        return self._tables[key]

    def _response(self, material: np.ndarray, shape: tuple[float, float],
                  mass: np.ndarray, rh: np.ndarray) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for mat in np.unique(material):
            sel = material == mat
            tab = self._table(str(mat), shape)
            for k, grid in tab.items():
                vals = np.interp(rh[sel], RH_GRID, grid) * mass[sel]
                out.setdefault(k, np.zeros(len(material)))[sel] = vals
        return out

    def raw(self, node) -> pd.DataFrame:
        truth = self.truth(node)
        rh = truth["rh"].to_numpy(dtype=float)
        label = truth["dominant_source"].astype(str).to_numpy()
        fine_mat = np.array([FINE_MATERIAL.get(s, "organic") for s in label])
        coarse_mat = np.array([COARSE_MATERIAL.get(s, "mineral_dust") for s in label])

        # Scale each mode so the truth the pipeline is scored against is the mass
        # inside its defining size range: PM2.5 for the fine mode, 2.5-10 um for
        # the coarse one.
        fine_mass = truth["pm25"].to_numpy(dtype=float) / max(self._fine_frac, 1e-6)
        coarse_mass = truth["coarse"].to_numpy(dtype=float) / max(self._coarse_frac, 1e-6)
        f = self._response(fine_mat, FINE_SHAPE, fine_mass, rh)
        c = self._response(coarse_mat, COARSE_SHAPE, coarse_mass, rh)
        tot = {k: f[k] + c[k] for k in f}

        mass = {ch: tot[ch] for ch in MASS_CHANNELS}
        # The base twin's differential bins are labelled by upper edge; the
        # counter reports cumulative counts per 0.1 L. Convert back per m3.
        gt = {cut: tot[f"gt{cut:g}"] * 1e4 for cut in NUMBER_BINS}
        counts = {"n0.3": np.zeros(len(truth))}          # below the counter's range
        for lo, hi in zip(NUMBER_BINS[:-1], NUMBER_BINS[1:]):
            counts[f"n{hi}"] = np.maximum(gt[lo] - gt[hi], 0.0)
        out = self._apply_sensor(node, truth, mass, counts)
        out.attrs["provenance"] = "digital-twin (Mie optics)"
        return out
