"""Pooled co-location catalog and bound fields (X014)."""

from setu.io import zenodo
from setu.study import pooled_colocation


def test_zenodo_catalog_pins_at_least_four_datasets():
    cat = zenodo.catalog()
    assert len(cat) >= 4
    names = {c["name"] for c in cat}
    assert "casari_sps30_turin" in names
    assert "si_pms5003_calgary" in names
    assert all(len(h) == 64 for c in zenodo.DATASETS.values()
               for h in c["files"].values())


def test_ensure_dataset_rejects_unknown_name():
    try:
        zenodo.ensure_dataset("not_a_real_dataset")
    except zenodo.DatasetError as exc:
        assert "unknown" in str(exc)
    else:
        raise AssertionError("expected DatasetError")


def test_pooled_colocation_reports_bound_fields(monkeypatch):
    fake_units = [
        {"dataset": "casari_sps30_turin", "unit": "sps30-1",
         "sensor_family": "SPS30", "hours": 100, "has_rh": True,
         "mae_raw": 40.0, "mae_humidity": 20.0},
        {"dataset": "si_pms5003_calgary", "unit": "pms-1",
         "sensor_family": "PMS5003", "hours": 100, "has_rh": True,
         "mae_raw": 10.0, "mae_humidity": 6.0},
        {"dataset": "madrid_hyperlocal", "unit": "madrid-1",
         "sensor_family": "hyperlocal_iot", "hours": 100, "has_rh": True,
         "mae_raw": 5.0, "mae_humidity": 8.0},
        {"dataset": "pyonair_southampton_fire", "unit": "pms-fire",
         "sensor_family": "PMS5003", "hours": 5, "has_rh": False,
         "mae_raw": 3.0, "mae_humidity": None},
    ]

    monkeypatch.setattr(pooled_colocation, "LOADERS", {
        "a": lambda directory=None: fake_units,
    })

    out = pooled_colocation.run()
    assert out["H1_humidity_helps_majority"]["within_bound"] is True
    assert out["H2_sps_and_pms_each_helped"]["within_bound"] is True
    assert out["india_search"]["found"] is False
    assert out["n_units"] == 4
