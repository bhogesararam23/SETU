import numpy as np
import pandas as pd
import pytest

from setu.hardware import opc


@pytest.fixture(scope="module")
def counter():
    return opc.OpticalCounter()


def test_a_psl_sphere_is_sized_correctly_by_construction(counter):
    app = counter.apparent_size_um([0.5, 1.0, 2.5], opc.M_PSL)
    assert app == pytest.approx([0.5, 1.0, 2.5], rel=0.05)


def test_a_darker_particle_is_undersized_and_a_matching_one_is_not(counter):
    soot = counter.apparent_size_um([0.5, 1.0], opc.MATERIALS["soot_mixed"]["m"])
    dust = counter.apparent_size_um([0.5, 1.0], opc.MATERIALS["mineral_dust"]["m"])
    assert (soot < np.array([0.5, 1.0])).all()               # absorbing: reads small
    assert soot[1] / 1.0 < soot[0] / 0.5 < 1.0               # and worse as it gets bigger
    assert dust == pytest.approx([0.5, 1.0], rel=0.1)


def test_kappa_koehler_growth_is_monotone_and_material_dependent():
    gf = [opc.growth_factor(rh, 0.6) for rh in (0, 50, 80, 95)]
    assert gf == sorted(gf) and gf[0] == 1.0 and gf[-1] > 1.8
    assert opc.growth_factor(90, 0.6) > 3 * (opc.growth_factor(90, 0.03) - 1) + 1 - 1e-9
    assert opc.growth_factor(100, 0.6) < 10            # clamped away from saturation


def test_water_uptake_pulls_the_refractive_index_toward_water():
    m = opc.wet_refractive_index(1.53 + 0j, 2.0)
    assert 1.33 < m.real < 1.53
    assert opc.wet_refractive_index(1.53 + 0j, 1.0) == pytest.approx(1.53)


def test_reported_quantities_are_linear_in_mass(counter):
    one = counter.measure([opc.Mode(10, 0.2, 1.6, "organic")], 50)
    two = counter.measure([opc.Mode(20, 0.2, 1.6, "organic")], 50)
    for k in one:
        assert two[k] == pytest.approx(2 * one[k], rel=1e-9)


def test_counts_are_cumulative_and_mass_is_ordered(counter):
    r = counter.measure([opc.Mode(20, 0.2, 1.6, "organic"),
                         opc.Mode(20, 2.0, 1.9, "mineral_dust")], 40)
    g = [r[f"gt{c:g}"] for c in opc.CUTS_UM]
    assert all(a >= b for a, b in zip(g, g[1:]))
    assert r["pm1"] <= r["pm25"] <= r["pm4"] <= r["pm10"]


def test_humidity_inflates_the_reported_mass_of_a_hygroscopic_aerosol_more_than_dust(counter):
    def ratio(material, cmd, gs):
        dry = counter.measure([opc.Mode(10, cmd, gs, material)], 30)["pm10"]
        wet = counter.measure([opc.Mode(10, cmd, gs, material)], 95)["pm10"]
        return wet / dry
    assert ratio("ammonium_sulphate", 0.2, 1.6) > 2.0 * ratio("mineral_dust", 0.2, 1.6)


def test_an_empty_hour_reports_zeros(counter):
    r = counter.measure([opc.Mode(0.0, 0.2, 1.6, "organic")], 50)
    assert set(r.values()) == {0.0}


def test_mass_fractions_partition_the_distribution(counter):
    parts = [counter.mass_fraction_between(2.0, 1.9, lo, hi)
             for lo, hi in ((0, 2.5), (2.5, 10), (10, 100))]
    assert sum(parts) == pytest.approx(1.0, abs=0.02)


@pytest.fixture(scope="module")
def pair():
    import os
    from pathlib import Path
    from setu import grid, twin
    from setu.config import load_site
    from setu.hardware.mie_twin import MieTwin
    from setu.io import openmeteo as om
    from setu.io.cache import HttpCache

    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("SETU_CACHE_DIR", str(Path(__file__).resolve().parents[1] / "data/fixtures/upstream"))
        mp.setenv("SETU_OFFLINE", "1")
        site = load_site("rajkot")
        hourly, _ = om.load_hourly(site, HttpCache(), past_days=92, forecast_days=0)
        nodes = grid.instrumented(grid.build_lattice(site))[:6]
        ideal = twin.DigitalTwin(hourly, nodes, site, twin.TwinConfig())
        mie = MieTwin(hourly, nodes, site, twin.TwinConfig(hygroscopic_b=0.0))
        return ideal, mie, nodes


def test_the_mie_twin_has_the_same_columns_and_truth(pair):
    ideal, mie, nodes = pair
    n = nodes[-1]
    a, b = ideal.raw(n), mie.raw(n)
    assert list(a.columns) == list(b.columns) and len(a) == len(b)
    pd.testing.assert_frame_equal(ideal.truth(n), mie.truth(n))
    assert b.attrs["provenance"].endswith("(Mie optics)")


def test_the_mie_twin_keeps_node_failures_and_reports_no_sub_range_bin(pair):
    ideal, mie, nodes = pair
    for n in nodes:
        r = mie.raw(n)
        assert bool(r.attrs.get("dead", False)) == bool(ideal.raw(n).attrs.get("dead", False))
        if not r.attrs.get("dead"):
            assert (r["n0.3"] == 0).all()           # below the counter's range


def test_humidity_response_depends_on_the_material_in_the_twin(pair):
    _, mie, nodes = pair
    n = [x for x in nodes if not mie.raw(x).attrs.get("dead")][-1]
    r, t = mie.raw(n), mie.truth(n)
    wet = t["rh"] > 90
    ratio = (r["pm25"] / t["pm25"])
    assert ratio[wet].median() > 1.5 * ratio[t["rh"] < 50].median()


def test_an_inlet_removes_coarse_particles_and_leaves_fine_ones(counter):
    lossy = opc.OpticalCounter(inlet=opc.Inlet(d50_um=2.5))
    dust = [opc.Mode(20, 2.0, 1.9, "mineral_dust")]
    fine = [opc.Mode(20, 0.2, 1.6, "organic")]
    c_clean, c_lossy = counter.measure(dust, 40), lossy.measure(dust, 40)
    assert c_lossy["pm10"] < 0.5 * c_clean["pm10"]
    f_clean, f_lossy = counter.measure(fine, 40), lossy.measure(fine, 40)
    assert f_lossy["pm25"] == pytest.approx(f_clean["pm25"], rel=0.02)


def test_transmission_is_one_half_at_the_cutoff_and_monotone():
    inlet = opc.Inlet(d50_um=4.0, k=3.0)
    t = inlet.transmission(np.array([0.1, 1.0, 4.0, 8.0, 20.0]))
    assert t[2] == pytest.approx(0.5) and (np.diff(t) < 0).all() and t[0] > 0.99


def test_a_tighter_cutoff_never_reports_more_coarse_mass():
    modes = [opc.Mode(20, 2.0, 1.9, "road_dust")]
    reported = [opc.OpticalCounter(inlet=opc.Inlet(d)).measure(modes, 50)["pm10"]
                for d in (10.0, 6.0, 4.0, 2.5)]
    assert reported == sorted(reported, reverse=True)
