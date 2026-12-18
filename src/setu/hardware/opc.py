"""An optical particle counter, from Mie scattering to reported counts.

What a laser-scattering counter does, and what is modelled here:

1. A particle of diameter d and complex refractive index m crosses a laser beam
   and scatters light. The pulse height at the detector is the scattered power
   collected over the detector's angular window (default 35-145 degrees). Mie
   theory (via `miepython`) gives it exactly for a sphere.
2. The instrument does not know m. It was calibrated with polystyrene latex
   (PSL, m = 1.59), so it converts pulse height to a diameter by the PSL curve:
   the bin thresholds are the pulse heights PSL spheres of the nominal cut sizes
   would produce. A particle with a different refractive index is therefore
   sized wrongly, and it can land in a different bin.
3. Counts above each threshold are reported (the PMS5003 convention). Mass is
   then built from the binned counts by assuming spheres of a fixed density at
   the bin's nominal diameter.

Not modelled: coincidence at high concentration, inlet losses, the shape of the
beam, non-spherical particles, and the instrument's internal size-distribution
extrapolation below its lowest bin. The wavelength and the detector window are
assumptions, set as parameters; they are not manufacturer specifications.

Hygroscopic growth uses kappa-Kohler theory: the wet diameter is the dry one
times (1 + kappa * RH / (1 - RH))^(1/3), and the refractive index moves toward
water's by volume mixing. That replaces the twin's single empirical exponent
with a physical, material-dependent response.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Mapping, Sequence

import miepython
import numpy as np

#: Cumulative count thresholds, um, as the PMS5003 reports them.
CUTS_UM = (0.3, 0.5, 1.0, 2.5, 5.0, 10.0)
#: Mass channels the SPS30 reports, and their upper diameters.
MASS_CUTS_UM = {"pm1": 1.0, "pm25": 2.5, "pm4": 4.0, "pm10": 10.0}

M_PSL = 1.59 + 0.0j
M_WATER = 1.33 + 0.0j

#: Refractive indices at visible wavelengths, used as assumptions (real values
#: depend on composition and wavelength; see docs/HARDWARE_SIMULATION.md).
MATERIALS: Mapping[str, dict[str, float | complex]] = {
    # name: m (complex), kappa (hygroscopicity), density g/cm3
    "ammonium_sulphate": {"m": 1.53 + 0.0j, "kappa": 0.61, "density": 1.77},
    "organic": {"m": 1.50 + 0.005j, "kappa": 0.10, "density": 1.30},
    "soot_mixed": {"m": 1.65 + 0.12j, "kappa": 0.05, "density": 1.50},
    "mineral_dust": {"m": 1.55 + 0.003j, "kappa": 0.03, "density": 2.60},
    "road_dust": {"m": 1.56 + 0.010j, "kappa": 0.02, "density": 2.30},
}


def growth_factor(rh_percent: float, kappa: float) -> float:
    """kappa-Kohler diameter growth factor, clamped away from saturation."""
    rh = min(max(rh_percent, 0.0), 99.0) / 100.0
    return (1.0 + kappa * rh / (1.0 - rh)) ** (1.0 / 3.0)


def wet_refractive_index(m_dry: complex, gf: float) -> complex:
    """Volume-mixing of the dry material with water for a given growth factor."""
    vf_dry = 1.0 / gf ** 3
    return vf_dry * m_dry + (1.0 - vf_dry) * M_WATER


@dataclasses.dataclass(frozen=True)
class Detector:
    wavelength_um: float = 0.659
    angle_deg: tuple[float, float] = (35.0, 145.0)
    n_angles: int = 24

    def mu(self) -> np.ndarray:
        a = np.deg2rad(np.linspace(*self.angle_deg, self.n_angles))
        return np.sort(np.cos(a))


@functools.lru_cache(maxsize=4096)
def _signal_curve(m_real: float, m_imag: float, det: Detector,
                  d_grid: tuple[float, ...]) -> tuple[float, ...]:
    m = complex(m_real, -abs(m_imag))        # miepython uses m = n - ik
    mu = det.mu()
    out = []
    for d in d_grid:
        x = math.pi * d / det.wavelength_um
        _, qsca, _, _ = miepython.efficiencies_mx(m, x)
        phase = miepython.i_unpolarized(m, x, mu, norm="four_pi")
        frac = float(np.trapezoid(phase, mu)) * 2.0 * math.pi / (4.0 * math.pi)
        out.append(qsca * math.pi * (d / 2.0) ** 2 * frac)
    return tuple(out)


def scattering_signal(d_um: Sequence[float], m: complex,
                      det: Detector = Detector()) -> np.ndarray:
    """Detector signal (um^2 of scattering cross-section) for each diameter."""
    grid = tuple(float(x) for x in d_um)
    return np.asarray(_signal_curve(round(m.real, 4), round(abs(m.imag), 4), det, grid))


@dataclasses.dataclass(frozen=True)
class Inlet:
    """Size-dependent transmission of the sensor inlet: 1 / (1 + (d/d50)^k).

    A smooth stand-in for the inlet and flow-path losses that published
    evaluations report for low-cost counters at the coarse end. The form, the
    steepness `k` and the cut-off `d50` are assumptions (see experiments/X009),
    not measurements of any instrument. Applied to the wet particle diameter.
    """
    d50_um: float
    k: float = 3.0

    def transmission(self, d_um: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + (np.asarray(d_um, float) / self.d50_um) ** self.k)


@dataclasses.dataclass(frozen=True)
class Mode:
    """One lognormal aerosol mode: dry mass, count median diameter, material."""
    mass_ugm3: float
    cmd_um: float
    gsigma: float
    material: str


class OpticalCounter:
    """Counts and reported mass for a mixture of modes at a given humidity."""

    def __init__(self, detector: Detector = Detector(), cuts_um: Sequence[float] = CUTS_UM,
                 d_min: float = 0.05, d_max: float = 25.0, n_grid: int = 360,
                 assumed_density: float = 1.65, inlet: Inlet | None = None):
        self.det, self.cuts = detector, tuple(cuts_um)
        self.inlet = inlet
        self.d = np.logspace(math.log10(d_min), math.log10(d_max), n_grid)
        self.assumed_density = assumed_density
        # PSL calibration: the signal a PSL sphere of each nominal cut produces.
        # The curve is made monotone (running maximum) because a counter has a
        # single threshold per bin even where the Mie curve ripples.
        psl = np.maximum.accumulate(scattering_signal(self.d, M_PSL, detector))
        self.thresholds = np.interp(np.log(self.cuts), np.log(self.d), psl)

    def apparent_size_um(self, d_um: Sequence[float], m: complex) -> np.ndarray:
        """The PSL-equivalent diameter the instrument assigns to a particle."""
        psl = np.maximum.accumulate(scattering_signal(self.d, M_PSL, self.det))
        sig = scattering_signal(d_um, m, self.det)
        return np.exp(np.interp(sig, psl, np.log(self.d)))

    def _number_per_m3(self, mode: Mode) -> tuple[np.ndarray, np.ndarray]:
        """dN (per m3) on the diameter grid for a lognormal mode, dry sizes."""
        mat = MATERIALS[mode.material]
        ln_s = math.log(mode.gsigma)
        vol_mean = (math.pi / 6.0) * mode.cmd_um ** 3 * math.exp(4.5 * ln_s ** 2)   # um3
        n_total = mode.mass_ugm3 / (mat["density"] * vol_mean * 1e-12 * 1e6) \
            if mode.mass_ugm3 > 0 else 0.0                                          # per m3
        ln_d = np.log(self.d)
        pdf = np.exp(-0.5 * ((ln_d - math.log(mode.cmd_um)) / ln_s) ** 2) \
            / (ln_s * math.sqrt(2 * math.pi))
        dln = np.gradient(ln_d)
        return self.d, n_total * pdf * dln

    def unit_response(self, cmd_um: float, gsigma: float, material: str,
                      rh_percent: float) -> dict[str, float]:
        """Reported counts (per 0.1 L) and mass per 1 ug/m3 of one mode's dry mass.

        Everything the counter reports is linear in the mass of each mode (number
        is proportional to mass for a fixed shape), so one evaluation per
        (shape, material, humidity) is enough, and an hour's reading is a sum of
        scaled unit responses.
        """
        return self._unit(round(cmd_um, 4), round(gsigma, 4), material,
                          int(round(rh_percent)))

    @functools.lru_cache(maxsize=8192)
    def _unit(self, cmd_um: float, gsigma: float, material: str, rh_int: int
              ) -> dict[str, float]:
        mat = MATERIALS[material]
        gf = growth_factor(rh_int, float(mat["kappa"]))
        m_wet = wet_refractive_index(complex(mat["m"]), gf)
        d_dry, dn = self._number_per_m3(Mode(1.0, cmd_um, gsigma, material))
        sig = scattering_signal(d_dry * gf, m_wet, self.det)
        if self.inlet is not None:
            dn = dn * self.inlet.transmission(d_dry * gf)
        gt = np.array([dn[sig >= thr].sum() for thr in self.thresholds])
        # Mass the way a counter builds it: spheres of a fixed density at the
        # nominal diameter of each differential bin, summed up to the cut.
        edges = np.array(self.cuts)
        mids = np.sqrt(edges[:-1] * edges[1:])
        diff = np.maximum(gt[:-1] - gt[1:], 0.0)
        mass_bin = diff * (math.pi / 6.0) * mids ** 3 * 1e-12 * self.assumed_density * 1e6
        out = {f"gt{c:g}": float(v) * 1e-4 for c, v in zip(self.cuts, gt)}
        for name, top in MASS_CUTS_UM.items():
            out[name] = float(mass_bin[edges[1:] <= top].sum())
        return out

    def measure(self, modes: Sequence[Mode], rh_percent: float) -> dict[str, float]:
        """Cumulative counts per 0.1 L and reported PM mass for one hour."""
        total: dict[str, float] = {}
        for mode in modes:
            if mode.mass_ugm3 <= 0:
                continue
            unit = self.unit_response(mode.cmd_um, mode.gsigma, mode.material, rh_percent)
            for k, v in unit.items():
                total[k] = total.get(k, 0.0) + mode.mass_ugm3 * v
        return total or {**{f"gt{c:g}": 0.0 for c in self.cuts},
                         **{n: 0.0 for n in MASS_CUTS_UM}}

    def mass_fraction_between(self, cmd_um: float, gsigma: float,
                              lo_um: float, hi_um: float) -> float:
        """Share of a lognormal mode's dry *mass* between two true diameters."""
        d, dn = self._number_per_m3(Mode(1.0, cmd_um, gsigma, "mineral_dust"))
        m = dn * d ** 3
        sel = (d >= lo_um) & (d < hi_um)
        return float(m[sel].sum() / m.sum())
