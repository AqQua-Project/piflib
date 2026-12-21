from pathlib import Path

import pytest

from piflib.core import Repository, RepositoryCatalog
from piflib.readers.cpics import CPICSImageBundle, CPICSImageSet


@pytest.fixture
def repo_path(repo_catalog_path):
    return Path(repo_catalog_path, "cpics")


@pytest.fixture
def cpics_image_set_path(repo_path):
    return Path(repo_path, "cpics_image_set")


@pytest.fixture
def cpics_repo_catalog(repo_catalog_path):
    return RepositoryCatalog(repo_catalog_path, inclusion_patterns=["cpics"])


@pytest.fixture
def cpics_repo(repo_path, cpics_repo_catalog):
    return Repository.from_path(repo_path, cpics_repo_catalog)


@pytest.fixture
def cpics_image_set(cpics_repo, cpics_image_set_path):
    yield CPICSImageSet.from_path(cpics_image_set_path, cpics_repo)


@pytest.fixture
def cpics_bundle(cpics_image_set):
    roicoords_path = cpics_image_set.data_path / "ROICoords" / "sample.roicoords.txt"
    return CPICSImageBundle(roicoords_path, cpics_image_set)
