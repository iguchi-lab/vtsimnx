import json
from statistics import median

import pytest

from vtsimnx.models.room_ac import make_room_ac_spec, room_ac_catalog

SIZES = (6, 8, 10, 12, 14, 18)
MAKERS = ("daikin", "mitsubishi_electric", "panasonic")
MODES = ("cooling", "heating")


def test_catalog_has_all_sizes_per_maker_and_verified_sources():
    rows = room_ac_catalog()
    keys = {(row["manufacturer"], row["tatami"]) for row in rows}
    assert len(rows) == len(keys) == 18
    assert keys == {(maker, size) for maker in MAKERS for size in SIZES}
    for row in rows:
        assert row["model_year"] == 2026
        assert row["spec_source"].startswith("https://")
        for mode in MODES:
            q_min, q_rtd, q_max = [row[f"{mode}_capacity_{p}_kw"] for p in ("min", "rtd", "max")]
            p_min, p_rtd, p_max = [row[f"{mode}_power_{p}_w"] for p in ("min", "rtd", "max")]
            assert 0 < q_min < q_rtd < q_max
            assert 0 < p_min <= p_rtd <= p_max
            for side in ("inner", "outer"):
                flow = row[f"{mode}_{side}_m3h"]
                if row["manufacturer"] == "mitsubishi_electric":
                    assert flow > 0 and row["airflow_source"].startswith("https://")
                else:
                    assert flow is None and row["airflow_source"] is None


@pytest.mark.parametrize("size", SIZES)
def test_rac_and_criepi_share_the_standard_machine(size):
    rac = make_room_ac_spec(size, "RAC")
    criepi = make_room_ac_spec(size, "CRIEPI")
    assert criepi == make_room_ac_spec(size, "criepi", profile="mitsubishi_electric")
    for key in ("Q", "P"):
        for mode in MODES:
            for point in ("rtd", "max"):
                assert rac[key][mode][point] == criepi[key][mode][point]
    json.dumps(criepi, allow_nan=False)


def test_reference_units_and_no_shared_mutation():
    spec = make_room_ac_spec(6, "CRIEPI")
    assert spec["P"]["cooling"] == {"min": 0.165, "rtd": 0.655, "max": 0.940}
    assert spec["V_inner"]["cooling"]["rtd"] == pytest.approx(635 / 3600)
    assert spec["V_outer"]["heating"]["rtd"] == pytest.approx(1265 / 3600)
    spec["Q"]["heating"]["rtd"] = 999
    assert make_room_ac_spec(6, "CRIEPI")["Q"]["heating"]["rtd"] == 2.2
    row = room_ac_catalog()[0]
    row["model_id"] = "changed"
    assert room_ac_catalog()[0]["model_id"] == "S226ATES-W"


@pytest.mark.parametrize("size", SIZES)
def test_rac_median(size):
    typical = make_room_ac_spec(size, profile="median")
    specs = [make_room_ac_spec(size, profile=maker) for maker in MAKERS]
    for key in ("Q", "P"):
        for mode in MODES:
            for point in ("rtd", "max"):
                assert typical[key][mode][point] == median(s[key][mode][point] for s in specs)
    assert typical["dualcompressor"] is False


@pytest.mark.parametrize("profile", ("daikin", "panasonic", "median"))
def test_criepi_refuses_unverified_airflow(profile):
    with pytest.raises(ValueError, match="verified"):
        make_room_ac_spec(6, "CRIEPI", profile=profile)


def test_unsupported_inputs_are_not_silently_substituted():
    with pytest.raises(ValueError, match="Unsupported"):
        make_room_ac_spec(6, "DUCT_CENTRAL")
    with pytest.raises(ValueError, match="No room AC catalog entry"):
        make_room_ac_spec(20)
    with pytest.raises(ValueError, match="No room AC catalog entry"):
        make_room_ac_spec(6, profile="other")
