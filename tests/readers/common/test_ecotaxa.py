import datetime
import logging

import numpy as np
import pandas as pd
import pytest

from piflib.readers.common.ecotaxa import (
    InstrumentRules,
    Rule,
    by_zooprocess_software,
    deriving_from,
    describe,
    explain,
    first_of,
    ifcb_pixel_size_um,
    ifcb_volume_liters,
    net_volume_liters,
    number_in,
    object_depths,
    numeric,
    planktoscope_pixel_size_um,
    prefix_source_in,
    rules_for_sensor_family,
    to_pif_metadata,
    uvp6_pixel_size_um,
    wrap_each_rule,
    zooprocess_pixel_size,
)


def object_table(n: int = 1, /, **columns: list) -> pd.DataFrame:
    """An object table with the fixed object fields of `n` objects, plus `columns`."""
    fixed = {
        "img_file_name": [f"{i}.png" for i in range(n)],
        "object_lat": [43.7] * n,
        "object_lon": [7.3] * n,
        "object_date": ["2020-06-01"] * n,
        "object_time": ["10:30:00"] * n,
        "object_depth_min": [0.0] * n,
        "object_depth_max": [10.0] * n,
        "object_annotation_status": ["predicted"] * n,
        "object_annotation_category": ["Copepoda"] * n,
    }
    return pd.DataFrame(fixed | columns)


def assert_values(actual: pd.Series, expected: list) -> None:
    np.testing.assert_allclose(actual.to_numpy(dtype=float), expected)


def pixel_size_rule(sensor_family: str) -> Rule:
    rule = rules_for_sensor_family(sensor_family).pixel_size_um
    assert rule is not None
    return rule


#: The sample's free columns as further sources of position and depth range.
SAMPLE_COLUMNS = InstrumentRules(
    position_columns=(("sample_latitude", "sample_longitude"),),
    depth_range_columns=(("sample_depth_min", "sample_depth_max"),),
)


# --- Building blocks ----------------------------------------------------------


def test_first_of_takes_each_value_from_the_first_rule_that_has_one():
    table = pd.DataFrame({"a": ["1", None, None], "b": ["2", "3", None]})

    assert_values(first_of(number_in("a"), number_in("b"))(table), [1.0, 3.0, np.nan])


def test_first_of_does_not_apply_fallbacks_that_are_not_needed(caplog):
    table = pd.DataFrame({"a": ["1"]})

    with caplog.at_level("INFO"):
        first_of(number_in("a"), number_in("b"))(table)

    assert "has no column 'b'" not in caplog.text


def test_first_of_skips_missing_rules():
    table = pd.DataFrame({"a": [None, "2"], "b": ["1", None]})

    assert_values(first_of(None, number_in("a"), None, number_in("b"))(table), [1, 2])


def test_first_of_needs_a_rule():
    with pytest.raises(ValueError, match="at least one rule"):
        first_of(None, None)


def test_first_of_takes_chains_apart_and_returns_a_single_rule_as_it_is():
    a, b, c = number_in("a"), number_in("b"), number_in("c")

    assert first_of(first_of(a, b), None, c).rules == (a, b, c)  # type: ignore[attr-defined]
    assert first_of(None, a) is a


def at_most_10(rule: Rule) -> Rule:
    return lambda table: rule(table).where(lambda values: values <= 10)


def test_wrap_each_rule_wraps_the_rules_of_nested_chains_one_by_one():
    table = pd.DataFrame(
        {"a": ["20", "1", None], "b": ["30", None, None], "c": ["3", "2", "40"]}
    )
    chain = first_of(first_of(number_in("a"), number_in("b")), number_in("c"))

    assert_values(wrap_each_rule(chain, at_most_10)(table), [3.0, 1.0, np.nan])


def test_wrap_each_rule_wraps_a_rule_that_is_no_chain():
    table = pd.DataFrame({"a": ["20", "1"]})

    assert_values(wrap_each_rule(number_in("a"), at_most_10)(table), [np.nan, 1.0])


def test_zooprocess_pixel_size_columns_can_be_wrapped_one_by_one():
    table = pd.DataFrame(
        {
            "process_software": ["zooprocess"],
            "process_particle_pixel_size_mm": ["20"],
            "process_pixel": ["0.005"],
        }
    )

    assert_values(wrap_each_rule(zooprocess_pixel_size("mm"), at_most_10)(table), [5.0])


def test_number_in_scales_values():
    table = pd.DataFrame({"pixel": ["0.088", "n/a"]})

    assert_values(number_in("pixel", scale=1000)(table), [88.0, np.nan])


def test_number_in_missing_column_is_empty():
    assert number_in("acq_pixel")(object_table(2)).isna().all()


# --- Pixel size ---------------------------------------------------------------


ZOOPROCESS_OUTPUT = pd.DataFrame(
    {
        "process_software": ["zooprocess_pid_to_ecotaxa_7.23"] * 2,
        "process_particle_pixel_size_mm": ["0.0106", None],
        "process_pixel": [None, "0.151"],
    }
)


@pytest.mark.parametrize(
    ("pixel_unit", "expected_um"),
    [("mm", [10.6, 151.0]), ("um", [10.6, 0.151]), (None, [10.6, np.nan])],
)
def test_zooprocess_pixel_size_reads_either_column_in_its_unit(pixel_unit, expected_um):
    rule = zooprocess_pixel_size(pixel_unit=pixel_unit)

    assert_values(rule(ZOOPROCESS_OUTPUT), expected_um)


def test_zooprocess_pixel_size_ignores_other_software():
    table = pd.DataFrame(
        {
            "process_software": ["zooprocess_7.26", "vuescan", None],
            "process_pixel": ["0.1", "0.1", "0.1"],
        }
    )

    assert_values(
        zooprocess_pixel_size(pixel_unit="mm")(table), [100.0, np.nan, np.nan]
    )


@pytest.mark.parametrize(
    "name", ["particle_pixel_size_µm", "particle_pixel_size_ï¿½ï¿½m"]
)
def test_zooprocess_pixel_size_under_another_name_is_in_mm(name):
    table = pd.DataFrame(
        {"process_software": ["zooprocess_7.23"], f"process_{name}": ["0.0106"]}
    )

    assert_values(zooprocess_pixel_size(pixel_unit=None)(table), [10.6])


def test_zooprocess_pixel_size_recognises_zooprocess_by_a_given_rule():
    table = pd.DataFrame(
        {
            "process_software": [None, "zooprocess_7.26", None],
            "process_id": ["zooprocess", "other", "other"],
            "process_particle_pixel_size_mm": ["0.0106"] * 3,
        }
    )

    def by_process_id(t: pd.DataFrame) -> pd.Series:
        return t["process_id"] == "zooprocess"

    assert_values(zooprocess_pixel_size(pixel_unit=None)(table), [np.nan, 10.6, np.nan])
    assert_values(
        zooprocess_pixel_size(pixel_unit=None, is_zooprocess=by_process_id)(table),
        [10.6, np.nan, np.nan],
    )
    assert by_zooprocess_software(table).tolist() == [False, True, False]


def test_pixel_size_of_project_without_processes_is_missing():
    rule = zooprocess_pixel_size(pixel_unit="mm")

    assert rule(object_table(2)).isna().all()


def test_planktoscope_pixel_size_keeps_factory_value_and_1():
    table = pd.DataFrame(
        {
            "process_source": ["github.com/PlanktoScope/PlanktoScope"] * 3,
            "process_pixel": ["1.01", "0.75", "1"],
        }
    )

    assert_values(planktoscope_pixel_size_um(table), [1.01, 0.75, 1.0])


def test_planktoscope_pixel_size_without_source_needs_a_planktoscope():
    table = pd.DataFrame(
        {
            "process_source": [None, None, "other"],
            "process_pixel": ["0.7"] * 3,
            "acq_instrument": ["PlanktonScope v2.2", "other", "PlanktoScope v2.6"],
        }
    )

    assert_values(planktoscope_pixel_size_um(table), [0.7, np.nan, np.nan])


def test_flowcam_pixel_size_from_object_calibration_else_zooprocess():
    table = pd.DataFrame(
        {
            "object_cal_const": ["0.5433", None, "0"],
            "process_software": ["zooprocess_7.26"] * 3,
            "process_pixel": ["1.82"] * 3,
        }
    )

    assert_values(pixel_size_rule("FlowCam")(table), [0.5433, 1.82, 1.82])


def test_flowcam_pixel_size_from_visualspreadsheet_process():
    table = pd.DataFrame(
        {
            "process_software": [None, None, "other"],
            "process_pixel": ["0.73"] * 3,
            "acq_software": ["VisualSpreadsheet5 5.8.12", None, "VisualSpreadsheet5"],
        }
    )

    assert_values(pixel_size_rule("FlowCam")(table), [0.73, np.nan, np.nan])


def test_zoocam_pixel_size_from_zoocam_software():
    table = pd.DataFrame(
        {
            "process_resolution_camera_micron_par_pixel": ["10.3", None],
            "process_software": [None, "zooprocess_pid_to_ecotaxa_8.13"],
            "process_particle_pixel_size_mm": [None, "0.0106"],
        }
    )

    assert_values(pixel_size_rule("ZooCam")(table), [10.3, np.nan])


def test_uvp5_pixel_size_from_process_in_mm():
    table = pd.DataFrame(
        {
            "process_software": ["zooprocess"] * 2,
            "process_pixel": ["0.149", None],
            "acq_pixel": ["0.147", "0.088"],
        }
    )

    assert_values(pixel_size_rule("UVP5")(table), [149.0, np.nan])


def test_uvp6_pixel_size_from_acquisition_in_um():
    table = pd.DataFrame({"acq_pixel": ["73", None, "n/a"]})

    assert_values(uvp6_pixel_size_um(table), [73.0, np.nan, np.nan])


def test_uvp6_pixel_size_below_one_is_read_as_mm():
    table = pd.DataFrame({"acq_pixel": ["0.073", "73"]})

    assert_values(uvp6_pixel_size_um(table), [73.0, 73.0])


def test_uvp6_rules_are_registered():
    assert rules_for_sensor_family("UVP6").pixel_size_um is uvp6_pixel_size_um


def test_ifcb_pixel_size_from_resolution_of_acquisition():
    table = pd.DataFrame(
        {
            "acq_resolution_pixels_per_micron": ["3.4", None, "0", None],
            "acq_resolution_pixel_per_micron": [None, "2.5", None, None],
        }
    )

    assert_values(ifcb_pixel_size_um(table), [1 / 3.4, 0.4, np.nan, np.nan])


def test_ifcb_rules_are_registered():
    assert rules_for_sensor_family("IFCB").pixel_size_um is ifcb_pixel_size_um


# --- Sampled volume -----------------------------------------------------------


def test_net_volume_divides_filtered_volume_among_parts():
    table = pd.DataFrame(
        {"sample_tot_vol": ["26.9", "26.9"], "acq_sub_part": ["2", None]}
    )

    assert_values(net_volume_liters(table), [13450.0, np.nan])


def test_ifcb_volume_from_sampling_time_and_flow_rate():
    table = pd.DataFrame({"acq_run_time": ["1260"], "acq_inhibit_time": ["60"]})

    # 20 min of sampling at 0.25 ml/min
    assert_values(ifcb_volume_liters(table), [0.005])


# --- Rules per instrument -----------------------------------------------------


@pytest.mark.parametrize("sensor_family", ["ISIIS", None, ""])
def test_sensor_family_without_rules_gets_none(sensor_family):
    assert rules_for_sensor_family(sensor_family) == InstrumentRules()


@pytest.mark.parametrize("sensor_family", ["zooscan", "ZOOSCAN", "ZooScan"])
def test_sensor_family_is_matched_regardless_of_case(sensor_family):
    assert rules_for_sensor_family(sensor_family) is rules_for_sensor_family("ZooScan")


@pytest.mark.parametrize(
    ("sensor_family", "pixel", "expected_um"),
    [
        ("UVP5", "0.088", 88.0),
        ("FlowCam", "1.82", 1.82),
        ("Generic Scanner", "10.6", 10.6),
    ],
)
def test_zooprocess_pixel_unit_per_sensor_family(sensor_family, pixel, expected_um):
    table = pd.DataFrame(
        {"process_software": ["zooprocess_7.26", None], "process_pixel": [pixel] * 2}
    )

    assert_values(pixel_size_rule(sensor_family)(table), [expected_um, np.nan])


def test_then_falls_back_to_the_rules_of_the_extension():
    table = pd.DataFrame(
        {
            "process_software": ["zooprocess", None],
            "process_pixel": ["0.149", None],
            "acq_pixel": ["0.147", "0.088"],
        }
    )
    extension = InstrumentRules(pixel_size_um=number_in("acq_pixel", scale=1000))

    rules = rules_for_sensor_family("UVP5").then(extension)

    assert rules.pixel_size_um is not None
    assert_values(rules.pixel_size_um(table), [149.0, 88.0])
    assert rules.bin_volume_liters is None


def test_then_tries_the_extension_first_when_called_on_it():
    table = pd.DataFrame(
        {
            "process_software": ["zooprocess"],
            "process_pixel": ["0.149"],
            "acq_pixel": ["0.147"],
        }
    )
    extension = InstrumentRules(pixel_size_um=number_in("acq_pixel", scale=1000))

    rules = extension.then(rules_for_sensor_family("UVP5"))

    assert rules.pixel_size_um is not None
    assert_values(rules.pixel_size_um(table), [147.0])


def test_then_tries_the_columns_of_both_in_turn():
    first = InstrumentRules(position_columns=(("a_lat", "a_lon"),))
    second = InstrumentRules(position_columns=(("b_lat", "b_lon"),))
    table = object_table(
        2,
        object_lat=[None, None],
        object_lon=[None, None],
        a_lat=["1", None],
        a_lon=["2", None],
        b_lat=["3", "3"],
        b_lon=["4", "4"],
    )

    metadata = to_pif_metadata(table, first.then(second))

    assert_values(metadata["image-latitude"], [1.0, 3.0])
    assert_values(metadata["image-longitude"], [2.0, 4.0])


def test_then_applies_the_placeholder_filters_of_both():
    def drop(value: float):
        def filter_(a: pd.Series, b: pd.Series, source: str):
            return a.mask(a == value), b.mask(a == value)

        return filter_

    rules = InstrumentRules(drop_unknown_depths=drop(-1)).then(
        InstrumentRules(drop_unknown_depths=drop(99))
    )
    table = object_table(
        3, object_depth_min=["-1", "99", "5"], object_depth_max=["-1", "99", "5"]
    )

    metadata = to_pif_metadata(table, rules)

    assert_values(metadata["image-depth-meters"], [np.nan, np.nan, 5.0])


# --- Mapping to the PIF schema ----------------------------------------------


def test_datetime_is_utc_and_missing_time_is_noon():
    table = object_table(3, **{"object_time": ["10:30:00", None, "None"]})

    datetimes = to_pif_metadata(table, InstrumentRules())["image-datetime"]

    assert datetimes.dt.tz == datetime.UTC
    assert datetimes.tolist() == [
        pd.Timestamp("2020-06-01 10:30", tz="UTC"),
        pd.Timestamp("2020-06-01 12:00", tz="UTC"),
        pd.Timestamp("2020-06-01 12:00", tz="UTC"),
    ]


def test_position_and_depth_from_further_columns_where_object_lacks_them():
    table = object_table(
        2,
        **{
            "object_lat": [None, "43.7"],
            "object_lon": [None, "7.3"],
            "object_depth_min": [None, "0"],
            "object_depth_max": [None, "10"],
            "sample_latitude": ["79.1"] * 2,
            "sample_longitude": ["6.1"] * 2,
            "sample_depth_min": ["5"] * 2,
            "sample_depth_max": ["5"] * 2,
        },
    )

    metadata = to_pif_metadata(table, SAMPLE_COLUMNS)

    assert_values(metadata["image-latitude"], [79.1, 43.7])
    assert_values(metadata["image-longitude"], [6.1, 7.3])
    assert_values(metadata["image-depth-meters"], [5.0, 5.0])


def test_further_columns_are_not_looked_up_where_objects_have_position_and_depth(
    caplog,
):
    with caplog.at_level("DEBUG"):
        to_pif_metadata(object_table(2), SAMPLE_COLUMNS)

    assert "has no column 'sample_" not in caplog.text


@pytest.mark.parametrize(
    ("sensor_family", "columns", "expected_depth"),
    [
        # LOKI writes the pressure in 0.1 dbar.
        ("LOKI", {"object_pressure": ["5480"]}, 548.0),
        ("PIScO", {"object_pressure": ["58.71"]}, 58.71),
        # The family's rule is more specific than further depth columns.
        ("LOKI", {"object_pressure": ["5480"], "sample_depth_min": ["0"]}, 548.0),
    ],
)
def test_depth_rule_where_object_lacks_depth(sensor_family, columns, expected_depth):
    table = object_table(
        **{"object_depth_min": [None], "object_depth_max": [None]} | columns
    )
    rules = rules_for_sensor_family(sensor_family).then(SAMPLE_COLUMNS)

    metadata = to_pif_metadata(table, rules)

    assert_values(metadata["image-depth-meters"], [expected_depth])


def test_depth_is_mean_of_depth_range():
    metadata = to_pif_metadata(object_table(), InstrumentRules())

    assert metadata["image-depth-meters"].tolist() == [5.0]


def test_depth_given_as_only_one_bound_is_used_for_both():
    table = object_table(
        4,
        **{
            "object_depth_min": [20.0, None, None, 0.0],
            "object_depth_max": [None, 50.0, None, None],
            "acq_id": ["a", "b", "c", "d"],
        },
    )
    rules = InstrumentRules(bin_volume_liters=lambda t: pd.Series([1.0] * 4))

    metadata = to_pif_metadata(table, rules)

    assert_values(metadata["image-depth-meters"], [20.0, 50.0, np.nan, 0.0])
    assert_values(metadata["image-bin-depth-min"], [20.0, 50.0, np.nan, 0.0])
    assert_values(metadata["image-bin-depth-max"], [20.0, 50.0, np.nan, 0.0])


def test_values_that_may_stand_for_unknown_are_taken_as_given():
    """Placeholders are not the same in all projects, so the general rules pass
    them through; rules for a group of projects can drop them."""
    table = object_table(
        4,
        **{
            "object_lat": ["-90", "0", "90", "54.2"],
            "object_lon": ["0", "0", "-90", "7.1"],
            "object_depth_min": ["99999", "-1", "0", "9999"],
            "object_depth_max": ["99999", "-1", None, "9999"],
            "process_software": ["zooprocess"] * 4,
            "process_particle_pixel_size_mm": ["20", "0.0106", "0.0106", "0.0106"],
            "sample_tot_vol": ["99999", "26.9", "26.9", "26.9"],
            "acq_sub_part": ["1", "999999", "2", "2"],
            "acq_id": ["a", "b", "c", "d"],
        },
    )

    metadata = to_pif_metadata(table, rules_for_sensor_family("ZooScan"))

    assert_values(metadata["image-latitude"], [-90.0, 0.0, 90.0, 54.2])
    assert_values(metadata["image-longitude"], [0.0, 0.0, -90.0, 7.1])
    assert_values(metadata["image-depth-meters"], [99999.0, -1.0, 0.0, 9999.0])
    assert_values(metadata["image-pixel-size-um"], [20000.0, 10.6, 10.6, 10.6])
    assert_values(
        metadata["image-bin-volume-liters"],
        [99999000.0, 26900 / 999999, 13450.0, 13450.0],
    )


def test_coordinates_out_of_range_are_unknown(caplog):
    table = object_table(
        3, object_lat=["91", "54.2", "54.2"], object_lon=["7.1", "181", "-180"]
    )

    metadata = to_pif_metadata(table, InstrumentRules())

    assert_values(metadata["image-latitude"], [np.nan, np.nan, 54.2])
    assert_values(metadata["image-longitude"], [np.nan, np.nan, -180.0])
    assert "2 coordinates out of range in object_lat/object_lon" in caplog.text


def test_only_validated_classifications_become_annotations():
    table = object_table(
        3,
        **{
            "object_annotation_status": ["validated", "predicted", "validated"],
            "object_annotation_category": ["Copepoda", "Copepoda", None],
        },
    )

    annotations = to_pif_metadata(table, InstrumentRules())["image-annotations"]

    assert annotations.tolist() == [
        [{"labels": ["Copepoda"], "shape": "whole_image"}],
        None,
        None,
    ]


def test_bin_columns_only_for_instruments_with_a_sampled_volume():
    without_volume = to_pif_metadata(object_table(), InstrumentRules())

    assert not any(c.startswith("image-bin-") for c in without_volume.columns)


def test_bin_is_the_acquisition_and_bounds_are_the_object_itself():
    table = object_table(**{"sample_id": ["st_1"], "acq_id": ["d1_abc"]})
    rules = InstrumentRules(bin_volume_liters=lambda t: pd.Series([2.5]))

    metadata = to_pif_metadata(table, rules)

    assert metadata.loc[0, "image-bin-id"] == "st_1/d1_abc"
    assert metadata.loc[0, "image-bin-volume-liters"] == 2.5
    for bound in ("start", "end"):
        assert (
            metadata.loc[0, f"image-bin-datetime-{bound}"]
            == metadata.loc[0, "image-datetime"]
        )
    assert metadata.loc[0, "image-bin-lat-min"] == metadata.loc[0, "image-bin-lat-max"]
    assert metadata.loc[0, "image-bin-depth-min"] == 0.0
    assert metadata.loc[0, "image-bin-depth-max"] == 10.0


def test_an_empty_acquisition_id_gives_no_bin_id():
    table = object_table(2, **{"acq_id": ["", "d1_abc"]})
    rules = InstrumentRules(bin_volume_liters=lambda t: pd.Series([2.5, 2.5]))

    bin_ids = to_pif_metadata(table, rules)["image-bin-id"]

    assert pd.isna(bin_ids[0])
    assert bin_ids[1] == "d1_abc"


def test_acquisitions_of_the_same_name_in_other_samples_are_other_bins():
    table = object_table(
        3, sample_id=["st_1", "st_2", ""], acq_id=["d1_abc", "d1_abc", "d1_abc"]
    )
    rules = InstrumentRules(bin_volume_liters=lambda t: pd.Series([2.5, 5.0, 1.0]))

    bin_ids = to_pif_metadata(table, rules)["image-bin-id"]

    # Without a sample, the acquisition's own ID is all there is.
    assert bin_ids.tolist() == ["st_1/d1_abc", "st_2/d1_abc", "d1_abc"]


def test_object_area_in_um2_from_area_in_pixels_and_pixel_size():
    table = object_table(**{"object_area": ["50"]})

    def pixel_size_um(t: pd.DataFrame) -> pd.Series:
        return pd.Series([10.0])

    with_area = to_pif_metadata(
        table,
        InstrumentRules(
            pixel_size_um=pixel_size_um, area_pixels=lambda t: numeric(t["object_area"])
        ),
    )
    without_area = to_pif_metadata(table, InstrumentRules(pixel_size_um=pixel_size_um))

    assert with_area.loc[0, "image-source-area-um"] == 5000.0
    assert "image-source-area-um" not in without_area.columns


@pytest.mark.parametrize(
    ("sensor_family", "columns"),
    [
        pytest.param("ZooScan", {}, id="project-without-processes"),
        pytest.param(
            "ZooScan",
            {"process_software": [None], "process_particle_pixel_size_mm": [None]},
            id="columns-without-values",
        ),
        pytest.param(
            "PlanktoScope",
            {"process_source": ["other software"], "process_pixel": ["1"]},
            id="only-values-of-other-software",
        ),
    ],
)
def test_field_without_any_value_is_not_set(sensor_family, columns, caplog):
    """So that conversion takes it from `[image-defaults]` or, if it is required,
    fails, rather than reporting it as partly missing."""
    table = object_table(**columns)

    metadata = to_pif_metadata(table, rules_for_sensor_family(sensor_family))

    assert not {"image-pixel-size-um", "image-source-area-um"} & set(metadata.columns)
    assert "image-pixel-size-um is not set" in caplog.text


def test_field_with_some_values_is_set():
    table = object_table(
        2,
        **{
            "process_software": ["zooprocess_7.26"] * 2,
            "process_particle_pixel_size_mm": ["0.0106", None],
        },
    )

    metadata = to_pif_metadata(table, rules_for_sensor_family("ZooScan"))

    assert_values(metadata["image-pixel-size-um"], [10.6, np.nan])


# --- Unreadable and placeholder values ----------------------------------------


def datetimes_of(table: pd.DataFrame) -> list:
    return to_pif_metadata(table, InstrumentRules())["image-datetime"].tolist()


def test_compact_date_and_time_as_in_imported_tsvs():
    table = object_table(
        5,
        **{
            "object_date": [
                "20200601",
                "20200601",
                "2020-06-02",
                "20200603",
                "2020-06-04",
            ],
            "object_time": ["103000", None, "10:30:00.250", "0930", "09:30"],
        },
    )

    assert datetimes_of(table) == [
        pd.Timestamp("2020-06-01 10:30", tz="UTC"),
        pd.Timestamp("2020-06-01 12:00", tz="UTC"),
        pd.Timestamp("2020-06-02 10:30:00.250", tz="UTC"),
        pd.Timestamp("2020-06-03 09:30", tz="UTC"),
        pd.Timestamp("2020-06-04 09:30", tz="UTC"),
    ]


def test_unreadable_date_only_affects_its_object(caplog):
    table = object_table(3, **{"object_date": ["2020-06-01", "01/06/2020", ""]})

    assert datetimes_of(table) == [
        pd.Timestamp("2020-06-01 10:30", tz="UTC"),
        pd.NaT,
        pd.NaT,
    ]
    assert "1 values of object_date have none of the formats" in caplog.text


def test_unreadable_time_is_taken_as_noon(caplog):
    table = object_table(2, **{"object_time": ["103000", "25:61"]})

    assert datetimes_of(table) == [
        pd.Timestamp("2020-06-01 10:30", tz="UTC"),
        pd.Timestamp("2020-06-01 12:00", tz="UTC"),
    ]
    assert "1 values of object_time have none of the formats" in caplog.text


def depths_of(table: pd.DataFrame, rules: InstrumentRules = SAMPLE_COLUMNS):
    return object_depths(table, rules)


def test_a_lone_depth_bound_is_not_completed_from_the_sample():
    table = object_table(
        **{
            "object_depth_min": ["5"],
            "object_depth_max": [None],
            "sample_depth_min": ["0"],
            "sample_depth_max": ["200"],
        }
    )

    depth_min, depth_max = depths_of(table)

    assert_values(depth_min, [5.0])
    assert_values(depth_max, [5.0])


def test_a_lone_depth_bound_is_not_completed_from_the_family_rule():
    table = object_table(
        **{
            "object_depth_min": [None],
            "object_depth_max": ["30"],
            "object_pressure": ["54.8"],
        }
    )

    depth_min, depth_max = depths_of(table, rules_for_sensor_family("LOKI"))

    assert_values(depth_min, [30.0])
    assert_values(depth_max, [30.0])


def test_a_lone_sample_depth_bound_is_completed_from_the_sample():
    table = object_table(
        **{
            "object_depth_min": [None],
            "object_depth_max": [None],
            "sample_depth_min": [None],
            "sample_depth_max": ["40"],
        }
    )

    depth_min, depth_max = depths_of(table)

    assert_values(depth_min, [40.0])
    assert_values(depth_max, [40.0])


def test_latitude_and_longitude_come_from_the_same_source(caplog):
    table = object_table(
        3,
        **{
            "object_lat": ["54.2", None, "54.2"],
            "object_lon": [None, "10.9", "10.9"],
            "sample_latitude": ["79.1", "79.1", "79.1"],
            "sample_longitude": ["4.3", None, "4.3"],
        },
    )

    metadata = to_pif_metadata(table, SAMPLE_COLUMNS)

    assert_values(metadata["image-latitude"], [79.1, np.nan, 54.2])
    assert_values(metadata["image-longitude"], [4.3, np.nan, 10.9])
    assert "2 coordinates without the other one in object_lat/object_lon" in (
        caplog.text
    )


def test_net_volume_with_non_positive_values_is_unknown(caplog):
    table = pd.DataFrame(
        {
            "sample_tot_vol": ["26.9", "0", "-26.9", "26.9", "26.9"],
            "acq_sub_part": ["2", "2", "2", "0", "-2"],
        }
    )

    assert_values(net_volume_liters(table), [13450.0] + [np.nan] * 4)
    assert "2 values of sample_tot_vol are not positive" in caplog.text
    assert "2 values of acq_sub_part are not positive" in caplog.text


def test_ifcb_volume_without_sampling_time_is_unknown():
    table = pd.DataFrame(
        {"acq_run_time": ["60", "60"], "acq_inhibit_time": ["60", "90"]}
    )

    assert_values(ifcb_volume_liters(table), [np.nan, np.nan])


def test_non_positive_volumes_of_any_rule_are_unknown(caplog):
    table = object_table(2, **{"acq_id": ["a", "b"]})
    rules = InstrumentRules(bin_volume_liters=lambda t: pd.Series([0.0, -1.0]))

    metadata = to_pif_metadata(table, rules)

    assert not any(c.startswith("image-bin-") for c in metadata.columns)
    assert "2 values of image-bin-* are not positive" in caplog.text


@pytest.mark.parametrize("pixel", ["-1", "0"])
def test_uvp6_pixel_size_placeholder_is_unknown(pixel):
    table = pd.DataFrame({"acq_pixel": [pixel, "0.073"]})

    assert_values(uvp6_pixel_size_um(table), [np.nan, 73.0])


def test_non_positive_pixel_size_falls_back_to_the_next_source():
    table = pd.DataFrame(
        {
            "object_cal_const": ["0", "-1"],
            "process_software": ["zooprocess"] * 2,
            "process_pixel": ["1.82", "0"],
        }
    )

    assert_values(pixel_size_rule("FlowCam")(table), [1.82, np.nan])


@pytest.mark.parametrize(
    "rule",
    [
        pytest.param(lambda t: numeric(t["process_pixel"]), id="custom-rule"),
        pytest.param(number_in("process_image_pixel_size"), id="number_in"),
        pytest.param(planktoscope_pixel_size_um, id="planktoscope"),
    ],
)
def test_non_positive_pixel_sizes_are_unknown(rule):
    table = object_table(
        3,
        **{
            "process_pixel": ["0.7", "0", "-1"],
            "process_image_pixel_size": ["0.7", "0", "-1"],
            "process_source": ["PlanktoScope"] * 3,
        },
    )

    metadata = to_pif_metadata(table, InstrumentRules(pixel_size_um=rule))

    assert_values(metadata["image-pixel-size-um"], [0.7, np.nan, np.nan])


# --- Empty cells as a TSV export gives them -----------------------------------


def test_empty_process_software_counts_as_missing():
    # read_tsv gives an empty cell in a column with values as "", the API as None.
    table = object_table(
        2,
        process_software=[None, ""],
        acq_software=["VisualSpreadsheet5"] * 2,
        process_pixel=["0.73", "0.73"],
    )

    metadata = to_pif_metadata(table, rules_for_sensor_family("FlowCam"))

    assert_values(metadata["image-pixel-size-um"], [0.73, 0.73])


def test_empty_process_source_counts_as_missing():
    table = object_table(
        2,
        process_source=["PlanktoScope 2.5", " "],
        acq_instrument=["PlanktoScope", "PlanktoScope"],
        process_pixel=["0.75", "0.75"],
    )

    metadata = to_pif_metadata(table, rules_for_sensor_family("PlanktoScope"))

    assert_values(metadata["image-pixel-size-um"], [0.75, 0.75])


def test_flowcam_analysis_time_is_not_the_datetime():
    table = object_table(
        1,
        object_date=[""],
        object_timestamp=["2018-03-12 13:42:29.421"],
        acq_start_time=["2018-03-12 13:40:00"],
    )

    metadata = to_pif_metadata(table, rules_for_sensor_family("FlowCam"))

    assert "image-datetime" not in metadata


# --- Finding where values come from -------------------------------------------


def test_describe_lists_the_rules_of_a_chain_in_the_order_they_are_tried():
    chain = first_of(
        number_in("a", positive=True), zooprocess_pixel_size("um"), net_volume_liters
    )

    assert describe(chain) == (
        "first_of(\n"
        "    number_in('a', positive=True),\n"
        "    particle_pixel_size_* (mm) of processes by_zooprocess_software,\n"
        "    process_pixel (um) of processes by_zooprocess_software,\n"
        "    net_volume_liters,\n"
        ")"
    )
    assert repr(chain) == describe(chain)


def test_instrument_rules_show_the_rule_of_each_field_that_is_set():
    rules = InstrumentRules(
        pixel_size_um=number_in("x", scale=1000), position_columns=(("a", "b"),)
    )

    assert str(rules) == (
        "pixel_size_um: number_in('x', scale=1000)\nposition_columns: (('a', 'b'),)"
    )


def test_explain_shows_what_each_rule_gives_and_which_gave_the_value():
    table = object_table(3, a=["1", "", None], b=["7", "2", None])

    explained = explain(first_of(number_in("a"), number_in("b")), table)

    assert list(explained.columns) == [
        "number_in('a')",
        "number_in('b')",
        "value",
        "taken from",
    ]
    assert_values(explained["number_in('b')"], [7.0, 2.0, np.nan])
    assert_values(explained["value"], [1.0, 2.0, np.nan])
    assert explained["taken from"].tolist()[:2] == ["number_in('a')", "number_in('b')"]
    assert pd.isna(explained["taken from"].iloc[2])


def test_explain_tells_rules_that_look_alike_apart():
    explained = explain(first_of(number_in("a"), number_in("a")), object_table(a=["1"]))

    assert list(explained.columns)[:2] == ["number_in('a')", "number_in('a')'"]


def test_warnings_name_the_source_of_the_table(caplog):
    table = object_table(object_lat=["100"])

    to_pif_metadata(table, rules_for_sensor_family("ZooScan"), source="bundle 3")
    to_pif_metadata(table, rules_for_sensor_family("ZooScan"))

    named, unnamed = [
        r.getMessage() for r in caplog.records if "out of range" in r.getMessage()
    ]
    assert named == f"bundle 3: {unnamed}"


@pytest.mark.parametrize(
    ("message", "args"), [("100% done", ()), ("%d%% done", (100,))]
)
def test_rules_of_other_modules_name_the_source_too(message, args, caplog):
    logger = logging.getLogger("test_ecotaxa.own_rules")
    prefix_source_in(logger)

    with deriving_from("bundle 3"):
        logger.warning(message, *args)

    assert caplog.records[-1].getMessage() == "bundle 3: 100% done"
