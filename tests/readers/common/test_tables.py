"""Tests for the annotation-table helpers shared by the generic and CPICS readers:
what counts as an annotation, and how many entries of a file found an image.
"""

import logging

import pandas as pd

from piflib.readers.common.utils import (
    log_annotation_join,
    read_annotation_key_value_table,
)


def _write_csv(path, rows: str):
    path.write_text(rows)
    return path


def test_reduces_to_key_and_value(tmp_path):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "Id,Filename,LabelPredicted,LabelTrue\n1,a.tif,detritus,copepod\n",
    )

    table = read_annotation_key_value_table(csv, "Id", "LabelTrue")

    assert list(table.columns) == ["Id", "LabelTrue"]
    assert table["LabelTrue"].tolist() == ["copepod"]


def test_renames_both_columns(tmp_path):
    csv = _write_csv(tmp_path / "labels.csv", "image,class\na.jpg,copepod\n")

    table = read_annotation_key_value_table(
        csv, "image", "class", rename_key_to="_fn", rename_value_to="_label"
    )

    assert list(table.columns) == ["_fn", "_label"]


def test_drops_rows_without_a_label(tmp_path):
    """A LabelChecker export lists every particle and leaves `LabelTrue` blank
    until someone reviews it; those rows are not annotations."""
    csv = _write_csv(
        tmp_path / "labels.csv",
        "Id,LabelTrue\n1,copepod\n2,\n3,\n",
    )

    table = read_annotation_key_value_table(csv, "Id", "LabelTrue")

    assert table["Id"].tolist() == [1]


def test_drops_rows_with_a_whitespace_only_label(tmp_path):
    """`read_csv` only reads an empty cell as missing; a cell holding spaces would
    otherwise be stored as a label made of spaces."""
    csv = _write_csv(
        tmp_path / "labels.csv",
        "Id,LabelTrue\n1,copepod\n2,  \n",
    )

    table = read_annotation_key_value_table(csv, "Id", "LabelTrue")

    assert table["Id"].tolist() == [1]


def test_drops_labelled_rows_without_a_key(tmp_path, caplog):
    """pandas would join a missing key onto every image whose own key is
    missing."""
    csv = _write_csv(
        tmp_path / "labels.csv",
        "Id,LabelTrue\n1,copepod\n,polychaete\n",
    )

    with caplog.at_level(logging.WARNING):
        table = read_annotation_key_value_table(csv, "Id", "LabelTrue")

    assert table["LabelTrue"].tolist() == ["copepod"]
    assert "have no 'Id'" in caplog.text


def test_keeps_first_of_duplicate_keys(tmp_path, caplog):
    csv = _write_csv(
        tmp_path / "labels.csv",
        "Id,LabelTrue\n1,copepod\n1,polychaete\n",
    )

    with caplog.at_level(logging.WARNING):
        table = read_annotation_key_value_table(csv, "Id", "LabelTrue")

    assert table["LabelTrue"].tolist() == ["copepod"]
    assert "duplicate" in caplog.text


def test_unlabelled_duplicate_does_not_mask_the_label(tmp_path):
    """Blank rows are dropped before de-duplication, so a particle that appears
    once unreviewed and once labelled keeps its label."""
    csv = _write_csv(
        tmp_path / "labels.csv",
        "Id,LabelTrue\n1,\n1,copepod\n",
    )

    table = read_annotation_key_value_table(csv, "Id", "LabelTrue")

    assert table["LabelTrue"].tolist() == ["copepod"]


def _merge(metadata: pd.DataFrame, annotations: pd.DataFrame) -> pd.DataFrame:
    return pd.merge(metadata, annotations, on="image-name", how="left")


def test_reports_matched_entries_not_labelled_rows(caplog):
    """Two images share a join key, so one annotation entry labels both. The
    entry count must come from the keys -- counting labels would report -1
    unmatched entries."""
    metadata = pd.DataFrame({"image-name": ["a.jpg", "a.jpg", "b.jpg"]})
    annotations = pd.DataFrame({"image-name": ["a.jpg"], "label": ["copepod"]})

    with caplog.at_level(logging.INFO):
        n_matched = log_annotation_join(
            "bundle",
            _merge(metadata, annotations),
            annotations,
            value_column="label",
            join_key="image-name",
            source="labels.csv",
        )

    assert n_matched == 1
    assert "annotated 2 of 3 image(s)" in caplog.text
    assert "0 of its 1 entries matched no image" in caplog.text


def test_reports_entries_that_matched_no_image(caplog):
    """Annotation keys in a different format than the metadata's -- here without
    the extension -- join nothing, which is what the count has to surface."""
    metadata = pd.DataFrame({"image-name": ["a.jpg", "b.jpg"]})
    annotations = pd.DataFrame({"image-name": ["a", "b"], "label": ["x", "y"]})

    with caplog.at_level(logging.INFO):
        n_matched = log_annotation_join(
            "bundle",
            _merge(metadata, annotations),
            annotations,
            value_column="label",
            join_key="image-name",
            source="labels.csv",
        )

    assert n_matched == 0
    assert "annotated 0 of 2 image(s)" in caplog.text
    assert "2 of its 2 entries matched no image" in caplog.text
